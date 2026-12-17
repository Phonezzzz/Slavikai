from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import Literal, cast

from aiohttp import web

from llm.chatgpt_plan import ChatGPTPlanError
from llm.types import ModelConfig
from server import http_api as api
from server.http.common.auth import _key_access_for_request, _owner_principal_id
from server.http.common.chat_payload import (
    _extract_decision_payload,
    _normalize_trace_id,
    _project_agent_response,
    _ui_messages_to_llm,
)
from server.http.common.key_delegation import ProviderKeyDelegationRequired
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import (
    RuntimeModelStateProtocol,
    SessionModelChangedError,
    _resolve_runtime_main_for_session,
    _validate_chatgpt_plan_grant,
)
from server.http.handlers.chatgpt_plan import chatgpt_plan_error
from server.http_api import (
    UI_GITHUB_REQUIRED_CATEGORIES,
    UI_PROJECT_COMMANDS,
    UI_SESSION_HEADER,
    _agent_lock_for_request,
    _agent_scope,
    _apply_agent_runtime_state,
    _build_github_import_approval_request,
    _build_ui_approval_decision,
    _decision_is_pending_blocking,
    _decision_workflow_context,
    _model_not_selected_response,
    _normalize_auto_state,
    _normalize_mode_value,
    _normalize_plan_payload,
    _normalize_task_payload,
    _normalize_ui_decision,
    _parse_github_import_args,
    _provider_key_handle,
    _publish_agent_activity,
    _resolve_agent_for_ui_session,
    _resolve_provider_api_key,
    _resolve_ui_session_id_for_principal,
    _selected_model_snapshot,
    _serialize_approval_request,
    _session_not_found_response,
    _set_current_plan_step_status,
    _sync_session_runtime_override,
)
from server.observability import correlation_fields, log_event
from server.principal_storage import principal_storage_paths
from server.ui_hub import UIHub
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")
WORKSPACE_LANE: Literal["workspace"] = "workspace"


def _workspace_inception_runtime_config(config: ModelConfig) -> ModelConfig:
    if config.provider != "inception":
        return config
    return replace(
        config,
        reasoning_effort="instant",
        reasoning_summary=True,
        reasoning_summary_wait=False,
        diffusing=True,
    )


async def handle_ui_project_command(request: web.Request) -> web.Response:
    session_store = request.app["session_store"]
    hub: UIHub = request.app["ui_hub"]

    session_id: str | None = None
    status_opened = False
    error = False
    try:
        try:
            payload = await request.json()
        except Exception as exc:  # noqa: BLE001
            return error_response(
                status=400,
                message=f"Некорректный JSON: {exc}",
                error_type="invalid_request_error",
                code="invalid_json",
            )
        if not isinstance(payload, dict):
            return error_response(
                status=400,
                message="JSON должен быть объектом.",
                error_type="invalid_request_error",
                code="invalid_json",
            )

        command = str(payload.get("command") or "").strip().lower()
        args_raw = str(payload.get("args") or "").strip()
        if command not in UI_PROJECT_COMMANDS:
            return error_response(
                status=400,
                message="Поддерживаются project команды: find, index, github_import.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        user_command = f"/project {command}"
        if args_raw:
            user_command = f"{user_command} {args_raw}"

        resolved_session_id, session_error = await _resolve_ui_session_id_for_principal(
            request,
            hub,
        )
        if session_error is not None:
            return session_error
        if resolved_session_id is None:
            return _session_not_found_response()
        session_id = resolved_session_id
        model_state = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
        selected_model_metadata = await hub.get_session_model(session_id)
        try:
            await _sync_session_runtime_override(
                request,
                session_id,
                selected_model_metadata,
            )
            async with _agent_lock_for_request(request, session_id):
                if await hub.get_session_model(session_id) != selected_model_metadata:
                    raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.")
                expected_model_revision = await model_state.get_session_revision(session_id)
            agent, selected_main_config = await _resolve_agent_for_ui_session(
                request,
                session_id,
            )
            if selected_main_config is not None:
                await _validate_chatgpt_plan_grant(request, selected_main_config.provider)
        except SessionModelChangedError as exc:
            return error_response(
                status=409,
                message=str(exc),
                error_type="conflict_error",
                code="session_model_changed",
            )
        except ProviderKeyDelegationRequired as exc:
            return error_response(
                status=403,
                message=str(exc),
                error_type="invalid_request_error",
                code=ProviderKeyDelegationRequired.code,
                details={"provider": exc.provider, "purpose": exc.purpose},
            )
        except PermissionError:
            return error_response(
                status=403,
                message="Owner access required for this provider.",
                error_type="invalid_request_error",
                code="owner_required",
            )
        except ChatGPTPlanError as exc:
            return chatgpt_plan_error(exc)
        except Exception as exc:  # noqa: BLE001
            return error_response(
                status=400,
                message=f"Не удалось применить модель сессии: {exc}",
                error_type="configuration_error",
                code="model_config_invalid",
            )
        if agent is None or selected_main_config is None:
            return _model_not_selected_response()
        agent_lock = _agent_lock_for_request(request, session_id)
        selected_model = _selected_model_snapshot(selected_main_config)
        async with agent_lock:
            if (
                await model_state.get_session_revision(session_id) != expected_model_revision
                or await _resolve_runtime_main_for_session(request, session_id)
                != selected_main_config
            ):
                return error_response(
                    status=409,
                    message="Модель сессии изменилась. Повторите запрос.",
                    error_type="conflict_error",
                    code="session_model_changed",
                )
            workflow = await hub.get_session_workflow(session_id)
            mode = _normalize_mode_value(workflow.get("mode"), default="ask")
            active_plan = _normalize_plan_payload(workflow.get("active_plan"))
            active_task = _normalize_task_payload(workflow.get("active_task"))
            await hub.set_session_status(session_id, "busy")
            status_opened = True
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="request.received",
                detail="project",
            )

            approved_categories = await session_store.get_categories(
                _agent_scope(request, session_id)
            )
            user_message = hub.create_message(
                role="user", content=user_command, lane=WORKSPACE_LANE
            )
            await hub.append_message(session_id, user_message, lane=WORKSPACE_LANE)
            user_message_id_raw = user_message.get("message_id")
            user_message_id = (
                user_message_id_raw
                if isinstance(user_message_id_raw, str) and user_message_id_raw
                else None
            )
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="context.prepared",
                detail="project",
            )

            if command == "github_import":
                try:
                    repo_url, branch = _parse_github_import_args(args_raw)
                except ValueError as exc:
                    return error_response(
                        status=400,
                        message=str(exc),
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                missing_categories = [
                    category
                    for category in UI_GITHUB_REQUIRED_CATEGORIES
                    if category not in approved_categories
                ]
                if missing_categories:
                    approval_request_obj = _build_github_import_approval_request(
                        session_id=session_id,
                        repo_url=repo_url,
                        branch=branch,
                        required_categories=missing_categories,
                    )
                    approval_payload = _serialize_approval_request(approval_request_obj)
                    approval_decision = _build_ui_approval_decision(
                        approval_request=approval_payload or {},
                        session_id=session_id,
                        source_endpoint="project.command",
                        resume_payload={
                            "source_request": {
                                "command": command,
                                "args": args_raw,
                            },
                            "user_message_id": user_message_id,
                            "selected_model_snapshot": dict(selected_model),
                        },
                        workflow_context=_decision_workflow_context(
                            mode=mode,
                            active_plan=active_plan,
                            active_task=active_task,
                        ),
                    )
                    if _decision_is_pending_blocking(approval_decision):
                        await _set_current_plan_step_status(
                            hub=hub, session_id=session_id, status="waiting_approval"
                        )
                    await hub.set_session_decision(session_id, approval_decision)
                    messages = await hub.get_messages(session_id, lane="chat")
                    workspace_messages = await hub.get_messages(session_id, lane="workspace")
                    current_decision = await hub.get_session_decision(session_id)
                    current_model = await hub.get_session_model(session_id) or dict(selected_model)
                    current_workflow = await hub.get_session_workflow(session_id)
                    response = json_response(
                        {
                            "session_id": session_id,
                            "lane": WORKSPACE_LANE,
                            "messages": messages,
                            "workspace_messages": workspace_messages,
                            "decision": _normalize_ui_decision(
                                current_decision, session_id=session_id
                            ),
                            "selected_model": current_model,
                            "trace_id": None,
                            "approval_request": approval_payload,
                            "mode": _normalize_mode_value(
                                current_workflow.get("mode"), default="ask"
                            ),
                            "active_plan": _normalize_plan_payload(
                                current_workflow.get("active_plan")
                            ),
                            "active_task": _normalize_task_payload(
                                current_workflow.get("active_task")
                            ),
                            "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                            "run_stop": current_workflow.get("run_stop"),
                            "plan_cancel": current_workflow.get("plan_cancel"),
                            "active_generation": current_workflow.get("active_generation"),
                            "generation_snapshot_seq": current_workflow.get(
                                "generation_snapshot_seq"
                            ),
                            "generation_snapshot_epoch": current_workflow.get(
                                "generation_snapshot_epoch"
                            ),
                        },
                    )
                    response.headers[UI_SESSION_HEADER] = session_id
                    await _publish_agent_activity(
                        hub,
                        session_id=session_id,
                        phase="approval.required",
                        detail="project/github_import",
                    )
                    return response

                principal_id = _agent_scope(request, session_id).principal_id
                owner_principal_id = _owner_principal_id(request.app["auth_config"])
                principal_root = api._principal_workspace_root(principal_id, owner_principal_id)
                try:
                    target_path, relative_target = api._resolve_github_target(
                        repo_url, workspace_root=principal_root
                    )
                except ValueError as exc:
                    return error_response(
                        status=400,
                        message=str(exc),
                        error_type="invalid_request_error",
                        code="invalid_request_error",
                    )
                await _publish_agent_activity(
                    hub,
                    session_id=session_id,
                    phase="github.clone.start",
                    detail=repo_url,
                )
                cloned, clone_result = await api._clone_github_repository(
                    repo_url=repo_url,
                    branch=branch,
                    target_path=target_path,
                )
                indexed: bool | None = None
                index_error_code: str | None = None
                if not cloned:
                    response_text = f"Командный режим (без MWV)\n{clone_result}"
                else:
                    await _publish_agent_activity(
                        hub,
                        session_id=session_id,
                        phase="github.index.start",
                        detail=relative_target,
                    )
                    # Indexing walks the tree and may call the
                    # embeddings provider: keep it off the event loop.
                    indexed, index_result, index_error_code = await asyncio.to_thread(
                        api._index_imported_project,
                        relative_target,
                        workspace_root=principal_root,
                        vectors_db_path=principal_storage_paths(
                            principal_id=principal_id,
                            owner_principal_id=owner_principal_id,
                            memory_root=api.PROJECT_ROOT / "memory",
                        ).vectors_db,
                        embeddings_api_key_provider=_provider_key_handle(
                            "openai",
                            access=_key_access_for_request(request),
                            purpose="embeddings",
                        ),
                    )
                    await _publish_agent_activity(
                        hub,
                        session_id=session_id,
                        phase="github.index.end",
                        detail=index_result,
                    )
                    if indexed:
                        response_text = (
                            "Командный режим (без MWV)\n"
                            f"GitHub import completed: {repo_url}\n"
                            f"Path: {relative_target}\n"
                            f"Index: {index_result}"
                        )
                    else:
                        code_suffix = f" [{index_error_code}]" if index_error_code else ""
                        response_text = (
                            "Командный режим (без MWV)\n"
                            f"GitHub import completed with indexing errors: {repo_url}\n"
                            f"Path: {relative_target}\n"
                            f"Index error: {index_result}{code_suffix}"
                        )
                await hub.append_message(
                    session_id,
                    hub.create_message(
                        role="assistant",
                        content=response_text,
                        lane=WORKSPACE_LANE,
                        parent_user_message_id=user_message_id,
                    ),
                    lane=WORKSPACE_LANE,
                )
                await hub.set_session_decision(session_id, None)
                messages = await hub.get_messages(session_id, lane="chat")
                workspace_messages = await hub.get_messages(session_id, lane="workspace")
                current_decision = await hub.get_session_decision(session_id)
                current_model = await hub.get_session_model(session_id) or dict(selected_model)
                current_workflow = await hub.get_session_workflow(session_id)
                response = json_response(
                    {
                        "session_id": session_id,
                        "lane": WORKSPACE_LANE,
                        # Structured indexing status, same shape the
                        # decision-resume path returns: a delegation
                        # refusal is distinguishable by code, not only
                        # by warning text; a successful clone stays ok.
                        "github_import": {
                            "cloned": cloned,
                            "indexed": indexed,
                            "index_error_code": index_error_code,
                        },
                        "messages": messages,
                        "workspace_messages": workspace_messages,
                        "decision": _normalize_ui_decision(current_decision, session_id=session_id),
                        "selected_model": current_model,
                        "trace_id": None,
                        "approval_request": None,
                        "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                        "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                        "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                        "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                        "run_stop": current_workflow.get("run_stop"),
                        "plan_cancel": current_workflow.get("plan_cancel"),
                        "active_generation": current_workflow.get("active_generation"),
                        "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                        "generation_snapshot_epoch": current_workflow.get(
                            "generation_snapshot_epoch"
                        ),
                    },
                )
                response.headers[UI_SESSION_HEADER] = session_id
                await _publish_agent_activity(
                    hub,
                    session_id=session_id,
                    phase="response.ready",
                    detail="project/github_import",
                )
                return response

            llm_messages = _ui_messages_to_llm(
                await hub.get_messages(session_id, lane=WORKSPACE_LANE)
            )

            mwv_report: dict[str, JSONValue] | None = None
            ui_decision: dict[str, JSONValue] | None = None
            try:
                model_config = _workspace_inception_runtime_config(selected_main_config)
                _resolve_provider_api_key(
                    selected_model["provider"],
                    access=_key_access_for_request(request),
                    purpose="chat",
                    embedded_api_key=model_config.api_key,
                )
                agent.reconfigure_models(
                    model_config,
                    main_api_key=None,
                    persist=False,
                    main_api_key_provider=_provider_key_handle(
                        selected_model["provider"],
                        access=_key_access_for_request(request),
                        purpose="chat",
                        embedded_api_key=selected_main_config.api_key,
                    ),
                )
            except ProviderKeyDelegationRequired:
                raise
            except Exception as exc:  # noqa: BLE001
                return error_response(
                    status=400,
                    message=f"Не удалось применить модель сессии: {exc}",
                    error_type="configuration_error",
                    code="model_config_invalid",
                )
            try:
                await _apply_agent_runtime_state(agent=agent, hub=hub, session_id=session_id)
                agent.set_session_context(session_id, approved_categories)
            except Exception:  # noqa: BLE001
                log_event(
                    logger,
                    logging.WARNING,
                    "session.context_failed",
                    "Failed to set session context for ui project command",
                    component="project_command",
                    state="failed",
                    reason_code="session_context_failed",
                    exc_info=True,
                    **correlation_fields(session_id=session_id),
                )
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="agent.respond.start",
                detail="project",
            )
            agent_response = agent.respond(llm_messages)
            response_text, mwv_report = _project_agent_response(agent_response)
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="agent.respond.end",
                detail="project",
            )
            trace_id = getattr(agent, "last_chat_interaction_id", None)
            approval_request = _serialize_approval_request(
                getattr(agent, "last_approval_request", None),
            )
            decision_raw = _extract_decision_payload(response_text)
            ui_decision = _normalize_ui_decision(
                decision_raw,
                session_id=session_id,
                trace_id=_normalize_trace_id(trace_id),
            )
            if approval_request is not None:
                ui_decision = _build_ui_approval_decision(
                    approval_request=approval_request,
                    session_id=session_id,
                    source_endpoint="project.command",
                    resume_payload={
                        "source_request": {
                            "command": command,
                            "args": args_raw,
                        },
                        "user_message_id": user_message_id,
                        "selected_model_snapshot": dict(selected_model),
                    },
                    trace_id=_normalize_trace_id(trace_id),
                    workflow_context=_decision_workflow_context(
                        mode=mode,
                        active_plan=active_plan,
                        active_task=active_task,
                    ),
                )

            if _decision_is_pending_blocking(ui_decision):
                await _set_current_plan_step_status(
                    hub=hub, session_id=session_id, status="waiting_approval"
                )
                await hub.set_session_decision(session_id, ui_decision)
                await _publish_agent_activity(
                    hub,
                    session_id=session_id,
                    phase="approval.required",
                    detail="project",
                )
                messages = await hub.get_messages(session_id, lane="chat")
                workspace_messages = await hub.get_messages(session_id, lane="workspace")
                current_decision = await hub.get_session_decision(session_id)
                current_model = await hub.get_session_model(session_id) or dict(selected_model)
                current_workflow = await hub.get_session_workflow(session_id)
                response = json_response(
                    {
                        "session_id": session_id,
                        "lane": WORKSPACE_LANE,
                        "messages": messages,
                        "workspace_messages": workspace_messages,
                        "decision": _normalize_ui_decision(current_decision, session_id=session_id),
                        "selected_model": current_model,
                        "trace_id": trace_id,
                        "approval_request": approval_request,
                        "mwv_report": mwv_report,
                        "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                        "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                        "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                        "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                        "run_stop": current_workflow.get("run_stop"),
                        "plan_cancel": current_workflow.get("plan_cancel"),
                        "active_generation": current_workflow.get("active_generation"),
                        "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                        "generation_snapshot_epoch": current_workflow.get(
                            "generation_snapshot_epoch"
                        ),
                    }
                )
                response.headers[UI_SESSION_HEADER] = session_id
                await _publish_agent_activity(
                    hub,
                    session_id=session_id,
                    phase="response.ready",
                    detail="project",
                )
                return response

            await hub.append_message(
                session_id,
                hub.create_message(
                    role="assistant",
                    content=response_text,
                    lane=WORKSPACE_LANE,
                    trace_id=trace_id if isinstance(trace_id, str) else None,
                    parent_user_message_id=user_message_id,
                ),
                lane=WORKSPACE_LANE,
            )
            await hub.set_session_decision(session_id, ui_decision)
            messages = await hub.get_messages(session_id, lane="chat")
            workspace_messages = await hub.get_messages(session_id, lane="workspace")
            current_decision = await hub.get_session_decision(session_id)
            current_model = await hub.get_session_model(session_id) or dict(selected_model)
            current_workflow = await hub.get_session_workflow(session_id)
            response = json_response(
                {
                    "session_id": session_id,
                    "lane": WORKSPACE_LANE,
                    "messages": messages,
                    "workspace_messages": workspace_messages,
                    "decision": _normalize_ui_decision(current_decision, session_id=session_id),
                    "selected_model": current_model,
                    "trace_id": trace_id,
                    "approval_request": approval_request,
                    "mwv_report": mwv_report,
                    "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                    "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                    "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                    "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                    "run_stop": current_workflow.get("run_stop"),
                    "plan_cancel": current_workflow.get("plan_cancel"),
                    "active_generation": current_workflow.get("active_generation"),
                    "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                    "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
                },
            )
            response.headers[UI_SESSION_HEADER] = session_id
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="response.ready",
                detail="project",
            )
            return response
    except Exception as exc:  # noqa: BLE001
        error = True
        if status_opened and session_id is not None:
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="error",
                detail=f"project: {exc}",
            )
            await hub.set_session_status(session_id, "error")
        return error_response(
            status=500,
            message=f"Project command error: {exc}",
            error_type="internal_error",
            code="agent_error",
        )
    finally:
        if status_opened and session_id is not None and not error:
            await hub.set_session_status(session_id, "ok")
