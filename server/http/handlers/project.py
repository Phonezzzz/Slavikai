from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from dataclasses import replace
from typing import Any, Literal, cast

from aiohttp import web

from llm.chatgpt_plan import ChatGPTPlanError
from llm.types import ModelConfig
from server import http_api as api
from server.http.common.auth import (
    _key_access_for_request,
    _owner_principal_id,
    _request_principal_id,
)
from server.http.common.chat_payload import (
    _extract_decision_payload,
    _normalize_trace_id,
    _project_agent_response,
    _ui_messages_to_llm,
)
from server.http.common.json_body import json_object_or_error
from server.http.common.key_delegation import ProviderKeyDelegationRequired
from server.http.common.plan_quota import (
    plan_quota_is_locked,
    plan_quota_locked_response,
    proven_provider_success,
    record_plan_quota_outcome,
)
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
    _load_effective_session_security,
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
    _workspace_root_for_session,
)
from server.observability import correlation_fields, log_event
from server.principal_storage import principal_storage_paths
from server.ui_hub import SessionReplacedError, UIHub
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")
WORKSPACE_LANE: Literal["workspace"] = "workspace"


class _IncarnationRefusal(Exception):
    """Typed refusal: the commanded session was replaced meanwhile.

    Raised at incarnation-bound commit points and rechecks inside
    the project command handler, caught at its edge: a
    same-principal successor answers 409 session_replaced, a
    foreign or absent one 404 session_not_found (no existence
    oracle, no successor state in the answer), and nothing of the
    successor was mutated or started by the stale command.
    """

    def __init__(self, response: web.Response) -> None:
        super().__init__("session incarnation replaced")
        self.response = response


def _session_replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


def _workspace_inception_runtime_config(config: ModelConfig) -> ModelConfig:
    if config.provider != "inception":
        return config
    return replace(
        config,
        reasoning_effort=config.reasoning_effort or "instant",
        reasoning_summary=True if config.reasoning_summary is None else config.reasoning_summary,
        reasoning_summary_wait=False,
        diffusing=True,
    )


async def handle_ui_project_command(request: web.Request) -> web.Response:
    session_store = request.app["session_store"]
    hub: UIHub = request.app["ui_hub"]

    session_id: str | None = None
    principal_id = ""
    incarnation: str | None = None
    status_opened = False
    error = False
    replaced_foreign = False
    try:
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None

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
        # Bind the command to the incarnation resolve just
        # verified, before any further await: import
        # replace/merge-overwrite (which takes no agent lock) can
        # install a successor carrying an identical model/workflow
        # copy in every window below, and the model/workflow
        # checks alone would pass it -- the stale command would
        # run the agent or the clone against the successor,
        # including a foreign principal's, and recreate an absent
        # id. Every hub mutation/publication below therefore
        # verifies principal+incarnation atomically under the hub
        # lock, and external effects (agent respond, clone)
        # recheck it at admission.
        principal_id = _request_principal_id(request) or ""
        incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
        if incarnation is None:
            return _session_not_found_response()

        async def _recheck() -> None:
            """Refuse typed if the captured incarnation was replaced."""
            assert session_id is not None and incarnation is not None
            current = await hub.capture_owned_session_incarnation(session_id, principal_id)
            if current is None:
                raise _IncarnationRefusal(_session_not_found_response())
            if current != incarnation:
                raise _IncarnationRefusal(_session_replaced_response())

        async def _bound(awaitable: Awaitable[Any]) -> Any:
            """Await an incarnation-bound hub mutation, typed refusal."""
            try:
                return await awaitable
            except SessionReplacedError:
                raise _IncarnationRefusal(_session_replaced_response()) from None
            except KeyError:
                raise _IncarnationRefusal(_session_not_found_response()) from None

        async def _bound_committed(awaitable: Awaitable[object]) -> bool:
            """Bound final write after the effect committed.

            A successor refuses the write (nothing of it is mutated
            or published) but not the committed result: an own
            successor is reported the result without successor
            state and without inviting a duplicate command, a
            foreign or absent one answers 404 at the end. Returns
            True when written.
            """
            nonlocal replaced_foreign
            try:
                await awaitable
            except SessionReplacedError:
                return False
            except KeyError:
                replaced_foreign = True
                return False
            return True

        async def _sandwich(awaitable: Awaitable[Any]) -> Any:
            """Read sandwich-checked against replacement (no leak)."""
            try:
                await _recheck()
            except _IncarnationRefusal:
                close = getattr(awaitable, "close", None)
                if callable(close):
                    close()
                raise
            value = await awaitable
            await _recheck()
            return value

        async def _committed_read(awaitable: Awaitable[Any], fallback: Any) -> Any:
            """Post-commit read: successor state never lends itself."""
            nonlocal replaced_foreign
            try:
                return await _sandwich(awaitable)
            except _IncarnationRefusal as refusal:
                if refusal.response.status == 404:
                    replaced_foreign = True
                return fallback

        async def _activity(phase: str, detail: str | None = None) -> None:
            assert session_id is not None
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase=phase,
                detail=detail,
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )

        model_state = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
        selected_model_metadata = await _sandwich(hub.get_session_model(session_id))
        try:
            await _sync_session_runtime_override(
                request,
                session_id,
                selected_model_metadata,
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
            async with _agent_lock_for_request(request, session_id):
                if await _sandwich(hub.get_session_model(session_id)) != selected_model_metadata:
                    raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.")
                expected_model_revision = await _sandwich(
                    model_state.get_session_revision(session_id)
                )
            await _recheck()
            agent, selected_main_config = await _resolve_agent_for_ui_session(
                request,
                session_id,
            )
            await _recheck()
            if selected_main_config is not None:
                await _validate_chatgpt_plan_grant(request, selected_main_config.provider)
                await _recheck()
        except _IncarnationRefusal:
            raise
        except SessionReplacedError:
            raise _IncarnationRefusal(_session_replaced_response()) from None
        except KeyError:
            raise _IncarnationRefusal(_session_not_found_response()) from None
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
        await _recheck()
        if agent is None or selected_main_config is None:
            return _model_not_selected_response()
        agent_lock = _agent_lock_for_request(request, session_id)
        selected_model = _selected_model_snapshot(selected_main_config)
        if command != "github_import" and await plan_quota_is_locked(
            hub, principal_id, selected_model["provider"]
        ):
            return plan_quota_locked_response(selected_model["provider"])
        async with agent_lock:
            await _recheck()
            if (
                await _sandwich(model_state.get_session_revision(session_id))
                != expected_model_revision
                or await _sandwich(_resolve_runtime_main_for_session(request, session_id))
                != selected_main_config
            ):
                return error_response(
                    status=409,
                    message="Модель сессии изменилась. Повторите запрос.",
                    error_type="conflict_error",
                    code="session_model_changed",
                )
            workflow = await _sandwich(hub.get_session_workflow(session_id))
            mode = _normalize_mode_value(workflow.get("mode"), default="ask")
            active_plan = _normalize_plan_payload(workflow.get("active_plan"))
            active_task = _normalize_task_payload(workflow.get("active_task"))
            # Predecessor snapshots for the committed-result answer:
            # if a successor lands at the final writes, the result
            # is reported from these, never from successor state.
            predecessor_messages = await _sandwich(hub.get_messages(session_id, lane="chat"))
            predecessor_workspace = await _sandwich(
                hub.get_messages(session_id, lane=WORKSPACE_LANE)
            )
            await _bound(
                hub.set_session_status(
                    session_id,
                    "busy",
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            )
            status_opened = True
            await _activity("request.received", "project")

            approved_categories = await session_store.get_categories(
                _agent_scope(request, session_id)
            )
            await _recheck()
            user_message = hub.create_message(
                role="user", content=user_command, lane=WORKSPACE_LANE
            )
            appended_user_message = await _bound(
                hub.append_message(
                    session_id,
                    user_message,
                    lane=WORKSPACE_LANE,
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            )
            user_message_id_raw = user_message.get("message_id")
            user_message_id = (
                user_message_id_raw
                if isinstance(user_message_id_raw, str) and user_message_id_raw
                else None
            )
            await _activity("context.prepared", "project")

            async def _final_response(
                *,
                decision_value: dict[str, JSONValue] | None,
                write_decision: bool,
                assistant_message: dict[str, JSONValue] | None = None,
                trace_id: object = None,
                approval_request: dict[str, JSONValue] | None = None,
                mwv_report: dict[str, JSONValue] | None = None,
                include_mwv: bool = False,
                github_import: dict[str, JSONValue] | None = None,
                activity_detail: str = "project",
            ) -> web.Response:
                """Final writes + snapshot after the effect committed.

                The writes bind to the captured incarnation: an own
                successor keeps its state untouched and is reported
                the committed result from predecessor snapshots
                (no duplicate invitation); a foreign or absent
                successor answers 404. ``write_decision=False`` is
                the github approval gate, whose decision was
                already published as the admission effect itself.
                """
                assert session_id is not None
                if assistant_message is not None:
                    await _bound_committed(
                        hub.append_message(
                            session_id,
                            assistant_message,
                            lane=WORKSPACE_LANE,
                            principal_id=principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
                if write_decision:
                    await _bound_committed(
                        hub.set_session_decision(
                            session_id,
                            decision_value,
                            principal_id=principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
                fallback_workspace = [
                    *predecessor_workspace,
                    appended_user_message,
                ]
                if assistant_message is not None:
                    fallback_workspace.append(assistant_message)
                messages = await _committed_read(
                    hub.get_messages(session_id, lane="chat"), predecessor_messages
                )
                workspace_messages = await _committed_read(
                    hub.get_messages(session_id, lane=WORKSPACE_LANE), fallback_workspace
                )
                current_decision = await _committed_read(
                    hub.get_session_decision(session_id), decision_value
                )
                current_model = await _committed_read(
                    hub.get_session_model(session_id), dict(selected_model)
                ) or dict(selected_model)
                current_workflow = await _committed_read(
                    hub.get_session_workflow(session_id), workflow
                )
                if replaced_foreign:
                    raise _IncarnationRefusal(_session_not_found_response())
                body: dict[str, JSONValue] = {
                    "session_id": session_id,
                    "lane": WORKSPACE_LANE,
                    "messages": messages,
                    "workspace_messages": workspace_messages,
                    "decision": _normalize_ui_decision(current_decision, session_id=session_id),
                    "selected_model": current_model,
                    "trace_id": cast(JSONValue, trace_id),
                    "approval_request": approval_request,
                    "mode": _normalize_mode_value(current_workflow.get("mode"), default="ask"),
                    "active_plan": _normalize_plan_payload(current_workflow.get("active_plan")),
                    "active_task": _normalize_task_payload(current_workflow.get("active_task")),
                    "auto_state": _normalize_auto_state(current_workflow.get("auto_state")),
                    "run_stop": current_workflow.get("run_stop"),
                    "plan_cancel": current_workflow.get("plan_cancel"),
                    "active_generation": current_workflow.get("active_generation"),
                    "generation_snapshot_seq": current_workflow.get("generation_snapshot_seq"),
                    "generation_snapshot_epoch": current_workflow.get("generation_snapshot_epoch"),
                }
                if github_import is not None:
                    # Structured indexing status, same shape the
                    # decision-resume path returns: a delegation
                    # refusal is distinguishable by code, not only
                    # by warning text; a successful clone stays ok.
                    body["github_import"] = github_import
                if include_mwv:
                    body["mwv_report"] = mwv_report
                response = json_response(body)
                response.headers[UI_SESSION_HEADER] = session_id
                await _activity("response.ready", activity_detail)
                return response

            if command == "github_import":
                await _recheck()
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
                            hub=hub,
                            session_id=session_id,
                            status="waiting_approval",
                            principal_id=principal_id,
                            expected_incarnation=incarnation,
                        )
                    # The approval decision is the admission effect
                    # itself: a successor here refuses typed and
                    # receives no approval to answer.
                    await _bound(
                        hub.set_session_decision(
                            session_id,
                            approval_decision,
                            principal_id=principal_id,
                            expected_incarnation=incarnation,
                        )
                    )
                    await _activity("approval.required", "project/github_import")
                    return await _final_response(
                        decision_value=approval_decision,
                        write_decision=False,
                        approval_request=approval_payload,
                        activity_detail="project/github_import",
                    )

                import_principal_id = _agent_scope(request, session_id).principal_id
                owner_principal_id = _owner_principal_id(request.app["auth_config"])
                principal_root = api._principal_workspace_root(
                    import_principal_id, owner_principal_id
                )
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
                # Clone admission rechecks the incarnation: a
                # successor installed meanwhile gets no clone or
                # index started for it. Once the clone commits,
                # indexing finishes the same committed effect and
                # the final writes decide own-report vs 404.
                await _recheck()
                await _activity("github.clone.start", repo_url)
                await _recheck()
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
                    await _activity("github.index.start", relative_target)
                    # Indexing walks the tree and may call the
                    # embeddings provider: keep it off the event loop.
                    indexed, index_result, index_error_code = await asyncio.to_thread(
                        api._index_imported_project,
                        relative_target,
                        workspace_root=principal_root,
                        vectors_db_path=principal_storage_paths(
                            principal_id=import_principal_id,
                            owner_principal_id=owner_principal_id,
                            memory_root=api.PROJECT_ROOT / "memory",
                        ).vectors_db,
                        embeddings_api_key_provider=_provider_key_handle(
                            "openai",
                            access=_key_access_for_request(request),
                            purpose="embeddings",
                        ),
                    )
                    await _activity("github.index.end", index_result)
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
                return await _final_response(
                    decision_value=None,
                    write_decision=True,
                    assistant_message=hub.create_message(
                        role="assistant",
                        content=response_text,
                        lane=WORKSPACE_LANE,
                        parent_user_message_id=user_message_id,
                    ),
                    github_import={
                        "cloned": cloned,
                        "indexed": indexed,
                        "index_error_code": index_error_code,
                    },
                    activity_detail="project/github_import",
                )

            llm_messages = _ui_messages_to_llm(
                await _sandwich(hub.get_messages(session_id, lane=WORKSPACE_LANE))
            )

            mwv_report: dict[str, JSONValue] | None = None
            ui_decision: dict[str, JSONValue] | None = None
            await _recheck()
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
            # Fresh runtime snapshots, sandwich-checked: a
            # successor must not lend its security/root/workflow
            # to this agent (the apply below then reads nothing
            # by id).
            apply_security = await _sandwich(
                _load_effective_session_security(hub=hub, session_id=session_id)
            )
            apply_root = await _sandwich(_workspace_root_for_session(hub, session_id))
            apply_workflow = await _sandwich(hub.get_session_workflow(session_id))
            try:
                await _apply_agent_runtime_state(
                    agent=agent,
                    hub=hub,
                    session_id=session_id,
                    security_snapshot=apply_security,
                    workspace_root_snapshot=apply_root,
                    workflow_snapshot=apply_workflow,
                )
                await _recheck()
                agent.set_session_context(session_id, approved_categories)
            except _IncarnationRefusal:
                raise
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
            await _activity("agent.respond.start", "project")
            # Agent admission rechecks the incarnation: a successor
            # installed meanwhile is not responded to.
            await _recheck()
            agent_response = agent.respond(llm_messages)
            await record_plan_quota_outcome(
                hub,
                principal_id,
                selected_model["provider"],
                typed_error=(
                    agent_response.failure.typed_error
                    if agent_response.failure is not None
                    else None
                ),
                proven_success=proven_provider_success(agent_response),
            )
            response_text, mwv_report = _project_agent_response(agent_response)
            await _activity("agent.respond.end", "project")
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
                    hub=hub,
                    session_id=session_id,
                    status="waiting_approval",
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
                await _activity("approval.required", "project")
                return await _final_response(
                    decision_value=ui_decision,
                    write_decision=True,
                    trace_id=trace_id,
                    approval_request=approval_request,
                    mwv_report=mwv_report,
                    include_mwv=True,
                )

            return await _final_response(
                decision_value=ui_decision,
                write_decision=True,
                assistant_message=hub.create_message(
                    role="assistant",
                    content=response_text,
                    lane=WORKSPACE_LANE,
                    trace_id=trace_id if isinstance(trace_id, str) else None,
                    parent_user_message_id=user_message_id,
                ),
                trace_id=trace_id,
                approval_request=approval_request,
                mwv_report=mwv_report,
                include_mwv=True,
            )
    except _IncarnationRefusal as refusal:
        # Typed refusal: the successor keeps its status, messages
        # and decision; the finally status write is bound and
        # would refuse anyway, and error=True skips it outright.
        error = True
        return refusal.response
    except Exception as exc:  # noqa: BLE001
        error = True
        if status_opened and session_id is not None and incarnation is not None:
            await _publish_agent_activity(
                hub,
                session_id=session_id,
                phase="error",
                detail=f"project: {exc}",
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
            try:
                await hub.set_session_status(
                    session_id,
                    "error",
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            except (SessionReplacedError, KeyError):
                pass
        return error_response(
            status=500,
            message=f"Project command error: {exc}",
            error_type="internal_error",
            code="agent_error",
        )
    finally:
        if status_opened and session_id is not None and incarnation is not None and not error:
            try:
                await hub.set_session_status(
                    session_id,
                    "ok",
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            except (SessionReplacedError, KeyError):
                # A successor installed after the committed result
                # keeps its own status; the stale command does not
                # mark it ok and does not recreate an absent id.
                pass
