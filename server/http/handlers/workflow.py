from __future__ import annotations

from pathlib import Path

from aiohttp import web

from core.mwv.verifier_runtime import has_canonical_repo_verifier
from server.http.common.auth import _require_owner
from server.http.common.chat_cancellation import ChatCancellationRegistry
from server.http.common.mode_transitions import build_mode_transitions
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import SessionApprovalStore
from server.http.common.workflow_runtime import get_plan_loop_checkpoints
from server.http_api import (
    SESSION_MODES,
    UI_SESSION_HEADER,
    _agent_lock_for_request,
    _agent_scope,
    _apply_agent_runtime_state,
    _load_effective_session_security,
    _normalize_auto_state,
    _normalize_mode_value,
    _normalize_plan_payload,
    _normalize_task_payload,
    _normalize_ui_decision,
    _resolve_agent,
    _resolve_ui_session_id_for_principal,
    _session_not_found_response,
    _workspace_root_for_session,
)
from server.ui_hub import UIHub, workflow_identity_fields
from shared.models import JSONValue


async def _active_generation_payload(
    request: web.Request, session_id: str, workflow: dict[str, JSONValue]
) -> JSONValue:
    """Live chat generation fact for resync snapshots.

    ``{stream_id, cancelling}`` while a generation is registered for
    the session, else None. The hub workflow snapshot already
    carries it, read under the shared hub/registry lock in the same
    section as run_stop, so the pair cannot split across a
    generation change. Only a hub wired without the provider
    (field absent) falls back to a separate registry read.
    """
    if "active_generation" in workflow:
        return workflow["active_generation"]
    registry: ChatCancellationRegistry = request.app["chat_cancellation_registry"]
    snapshot = await registry.snapshot(session_id)
    if snapshot is None:
        return None
    return {
        "stream_id": snapshot["stream_id"],
        "cancelling": snapshot["cancelling"],
    }


async def handle_ui_status(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    workspace_root = await _workspace_root_for_session(hub, session_id)
    effective_tools, policy = await _load_effective_session_security(hub=hub, session_id=session_id)
    workflow = await hub.get_session_workflow(session_id)
    decision = _normalize_ui_decision(
        await hub.get_session_decision(session_id),
        session_id=session_id,
    )
    selected_model = await hub.get_session_model(session_id)
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    active_plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    auto_state = _normalize_auto_state(workflow.get("auto_state"))
    response = json_response(
        {
            "ok": True,
            "session_id": session_id,
            "decision": decision,
            "selected_model": selected_model,
            "workspace_root": str(workspace_root),
            "policy": policy,
            "tools_state": effective_tools,
            "mode": mode,
            "active_plan": active_plan,
            "active_task": active_task,
            "auto_state": auto_state,
            "auto_state_revision": workflow.get("auto_state_revision", 0),
            "run_stop": workflow.get("run_stop"),
            "plan_cancel": workflow.get("plan_cancel"),
            "active_generation": await _active_generation_payload(request, session_id, workflow),
            "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
            # Resync snapshot: mode and its transitions travel together,
            # built from the same normalized values as the payload.
            "mode_transitions": build_mode_transitions(
                current_mode=mode,
                active_plan=active_plan,
                active_task=active_task,
                auto_state=auto_state,
            ),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_state(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    workflow = await hub.get_session_workflow(session_id)
    decision = _normalize_ui_decision(
        await hub.get_session_decision(session_id),
        session_id=session_id,
    )
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    active_plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    auto_state = _normalize_auto_state(workflow.get("auto_state"))
    payload: dict[str, JSONValue] = {
        "ok": True,
        "session_id": session_id,
        "mode": mode,
        "active_plan": active_plan,
        "active_task": active_task,
        "auto_state": auto_state,
        "auto_state_revision": workflow.get("auto_state_revision", 0),
        "run_stop": workflow.get("run_stop"),
        "plan_cancel": workflow.get("plan_cancel"),
        "active_generation": await _active_generation_payload(request, session_id, workflow),
        "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
        "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
        # Resync snapshot: mode and its transitions travel together,
        # built from the same normalized values as the payload, so a
        # client recovering from a lost SSE event restores the mode
        # switches from this response alone.
        "mode_transitions": build_mode_transitions(
            current_mode=mode,
            active_plan=active_plan,
            active_task=active_task,
            auto_state=auto_state,
        ),
        "decision": decision,
        "pending_decision": decision,
    }
    response = json_response(payload)
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_mode(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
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
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    mode_raw = payload.get("mode")
    if not isinstance(mode_raw, str) or mode_raw.strip().lower() not in SESSION_MODES:
        return error_response(
            status=400,
            message="mode должен быть ask|plan|act|auto|desktop.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    next_mode = _normalize_mode_value(mode_raw, default="ask")
    if next_mode == "desktop":
        # Desktop mode drives the owner's host: owner-only. Members
        # keep ask/plan/act/auto.
        owner_error = _require_owner(request)
        if owner_error is not None:
            return owner_error
    workflow = await hub.get_session_workflow(session_id)
    current_mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    active_plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    auto_state = _normalize_auto_state(workflow.get("auto_state"))
    mode_transitions = build_mode_transitions(
        current_mode=current_mode,
        active_plan=active_plan,
        active_task=active_task,
        auto_state=auto_state,
    )
    targets = mode_transitions.get("targets")
    target = targets.get(next_mode) if isinstance(targets, dict) else None
    target_allowed = bool(isinstance(target, dict) and target.get("allowed") is True)
    target_message = target.get("message") if isinstance(target, dict) else None
    target_reason = target.get("reason_code") if isinstance(target, dict) else None
    target_requires_confirm = bool(
        isinstance(target, dict) and target.get("requires_confirm") is True
    )
    if not target_allowed:
        return error_response(
            status=409,
            message=(
                target_message
                if isinstance(target_message, str) and target_message.strip()
                else "Переход между режимами сейчас недоступен."
            ),
            error_type="invalid_request_error",
            code=target_reason if isinstance(target_reason, str) else "mode_transition_not_allowed",
        )
    if next_mode == "act" and target_requires_confirm:
        confirm = payload.get("confirm") is True
        if not confirm:
            return error_response(
                status=409,
                message="Для перехода к выполнению плана нужно подтверждение (confirm=true).",
                error_type="invalid_request_error",
                code="mode_confirm_required",
            )
    # Identity this transition was decided against. The write
    # below is a CAS on it (plan_revision omitted: runner progress
    # increments it without changing what the transition destroys):
    # execute does not hold the agent lock, so a running task that
    # started after the snapshot must refuse the switch instead of
    # being cleared by it. The decision snapshot bounds the desktop
    # decision cleanup the same way.
    mode_identity = {
        key: value
        for key, value in workflow_identity_fields(
            workflow.get("mode"), active_plan, active_task
        ).items()
        if key != "plan_revision"
    }
    decision_snapshot = await hub.get_session_decision(session_id)
    mode_agent = None
    if current_mode == "desktop" and next_mode != "desktop":
        cancellation_registry = request.app["chat_cancellation_registry"]
        await cancellation_registry.request_cancel(session_id)
        mode_agent = await _resolve_agent(request, session_id)
    async with _agent_lock_for_request(request, session_id):
        session_store: SessionApprovalStore = request.app["session_store"]
        if next_mode == "ask":
            applied, updated = await hub.set_session_workflow_if_current(
                session_id,
                expected_workflow=mode_identity,
                mode="ask",
                active_task=None,
            )
        elif next_mode == "auto":
            applied, updated = await hub.set_session_workflow_if_current(
                session_id,
                expected_workflow=mode_identity,
                mode="auto",
                active_plan=None,
                active_task=None,
            )
        elif next_mode == "desktop":
            applied, updated = await hub.set_session_workflow_if_current(
                session_id,
                expected_workflow=mode_identity,
                mode="desktop",
                active_plan=None,
                active_task=None,
                auto_state=None,
            )
        else:
            applied, updated = await hub.set_session_workflow_if_current(
                session_id, expected_workflow=mode_identity, mode=next_mode
            )
        if not applied:
            return error_response(
                status=409,
                message=(
                    "Состояние плана изменилось, проверьте актуальную версию и повторите переход."
                ),
                error_type="invalid_request_error",
                code="plan_state_conflict",
                details={"workflow": updated},
            )
        if current_mode == "desktop" and next_mode != "desktop":
            await session_store.clear_desktop_rules(_agent_scope(request, session_id))
            snapshot_decision_id = (
                decision_snapshot.get("id") if decision_snapshot is not None else None
            )
            snapshot_decision_status = (
                decision_snapshot.get("status") if decision_snapshot is not None else None
            )
            cleared = await hub.clear_session_decision_if_current(
                session_id,
                expected_id=(
                    snapshot_decision_id if isinstance(snapshot_decision_id, str) else None
                ),
                expected_status=(
                    snapshot_decision_status if isinstance(snapshot_decision_status, str) else None
                ),
            )
            if not cleared:
                # A decision appeared/changed after the snapshot:
                # preserving it is what the CAS is for. The mode
                # switch above is already committed; the runtime
                # re-apply below does not touch the decision.
                pass
        elif current_mode != "desktop" and next_mode == "desktop":
            await session_store.clear_desktop_rules(_agent_scope(request, session_id))
        if current_mode == "desktop" and next_mode != "desktop":
            if mode_agent is not None:
                await _apply_agent_runtime_state(agent=mode_agent, hub=hub, session_id=session_id)
    response = json_response(
        {
            "ok": True,
            "session_id": session_id,
            "mode": _normalize_mode_value(updated.get("mode"), default="ask"),
            "active_plan": _normalize_plan_payload(updated.get("active_plan")),
            "active_task": _normalize_task_payload(updated.get("active_task")),
            "auto_state": _normalize_auto_state(updated.get("auto_state")),
            "run_stop": updated.get("run_stop"),
            "plan_cancel": updated.get("plan_cancel"),
            "active_generation": updated.get("active_generation"),
            "generation_snapshot_seq": updated.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": updated.get("generation_snapshot_epoch"),
            "mode_transitions": build_mode_transitions(
                current_mode=_normalize_mode_value(updated.get("mode"), default="ask"),
                active_plan=_normalize_plan_payload(updated.get("active_plan")),
                active_task=_normalize_task_payload(updated.get("active_task")),
                auto_state=_normalize_auto_state(updated.get("auto_state")),
            ),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


def _runtime_readiness(
    *,
    agent: object | None,
    workspace_root: Path,
) -> dict[str, JSONValue]:
    model_available = agent is not None and getattr(agent, "brain", None) is not None
    tool_registry_integrity = False
    registered_tools = 0
    if agent is not None:
        registry = getattr(agent, "tool_registry", None)
        list_tools = getattr(registry, "list_tools", None)
        if callable(list_tools):
            try:
                tools = list_tools()
            except Exception:  # noqa: BLE001
                tools = []
            if isinstance(tools, dict):
                registered_tools = len(tools)
                tool_registry_integrity = registered_tools > 0
            elif isinstance(tools, list):
                registered_tools = len(tools)
                tool_registry_integrity = registered_tools > 0
    verifier_available = has_canonical_repo_verifier(Path.cwd())
    workspace_root_valid = workspace_root.exists() and workspace_root.is_dir()
    return {
        "model_available": model_available,
        "verifier_available": verifier_available,
        "tool_registry_integrity": tool_registry_integrity,
        "registered_tools": registered_tools,
        "workspace_root_valid": workspace_root_valid,
    }


async def handle_ui_runtime_init(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_store = request.app["session_store"]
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
    if payload.get("confirm") is not True:
        return error_response(
            status=400,
            message="Для runtime init требуется confirm=true.",
            error_type="invalid_request_error",
            code="confirm_required",
        )
    force = payload.get("force") is True
    reset_reason_raw = payload.get("reset_reason")
    reset_reason = (
        reset_reason_raw.strip()
        if isinstance(reset_reason_raw, str) and reset_reason_raw.strip()
        else "manual_runtime_init"
    )

    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()

    # Проверяем занятость ДО взятия agent lock: _resolve_agent держит scope-lock
    # на всё время выполнения активной задачи, поэтому если проверять после,
    # при настроенной модели guard всегда ждёт завершения задачи и видит
    # completed вместо running — защита runtime_busy перестаёт работать.
    workflow_before = await hub.get_session_workflow(session_id)
    active_task_before = _normalize_task_payload(workflow_before.get("active_task"))
    if (
        active_task_before is not None
        and active_task_before.get("status") == "running"
        and not force
    ):
        return error_response(
            status=409,
            message="Нельзя выполнить runtime init: активная задача ещё выполняется.",
            error_type="invalid_request_error",
            code="runtime_busy",
            details={
                "next_steps": [
                    "Дождитесь завершения active task.",
                    "Либо повторите runtime init с force=true.",
                ],
                "reset_reason": reset_reason,
            },
        )

    agent = await _resolve_agent(request, session_id)

    workspace_root = await _workspace_root_for_session(hub, session_id)
    # The response reports the reset's own result: set_session_workflow
    # returns the workflow it just established. Re-reading it afterwards
    # is a TOCTOU — a concurrent plan runner can rewrite the mode back
    # to "act" between the reset and the read, so the response would
    # report a state the reset never established.
    workflow = await hub.set_session_workflow(
        session_id,
        mode="ask",
        active_plan=None,
        active_task=None,
        auto_state=None,
    )
    await hub.set_session_decision(session_id, None)
    # Паузы canonical loop сессии сбрасываются вместе с workflow (паритет
    # reset_runtime_transient_state у MWV-чекпоинтов).
    get_plan_loop_checkpoints(request.app).clear_session(session_id)
    await hub.set_session_status(session_id, "ok")

    reset_report: dict[str, JSONValue] = {
        "agent_transient_reset": False,
        "workflow_reset": True,
        "decision_reset": True,
        "runtime_reapplied": False,
        "reset_reason": reset_reason,
        "force": force,
    }
    if agent is not None:
        resetter = getattr(agent, "reset_runtime_transient_state", None)
        if callable(resetter):
            resetter()
            reset_report["agent_transient_reset"] = True
        approved_categories = await session_store.get_categories(_agent_scope(request, session_id))
        try:
            await _apply_agent_runtime_state(agent=agent, hub=hub, session_id=session_id)
            agent.set_session_context(session_id, approved_categories)
            reset_report["runtime_reapplied"] = True
        except Exception as exc:  # noqa: BLE001
            reset_report["runtime_reapplied"] = False
            reset_report["runtime_error"] = str(exc)

    tools_state, policy = await _load_effective_session_security(hub=hub, session_id=session_id)
    response = json_response(
        {
            "ok": True,
            "session_id": session_id,
            "reset": reset_report,
            "readiness": _runtime_readiness(agent=agent, workspace_root=workspace_root),
            "policy": policy,
            "tools_state": tools_state,
            "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
            "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
            "active_task": _normalize_task_payload(workflow.get("active_task")),
            "auto_state": _normalize_auto_state(workflow.get("auto_state")),
            "run_stop": workflow.get("run_stop"),
            "plan_cancel": workflow.get("plan_cancel"),
            "active_generation": workflow.get("active_generation"),
            "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
            "mode_transitions": build_mode_transitions(
                current_mode=_normalize_mode_value(workflow.get("mode"), default="ask"),
                active_plan=_normalize_plan_payload(workflow.get("active_plan")),
                active_task=_normalize_task_payload(workflow.get("active_task")),
                auto_state=_normalize_auto_state(workflow.get("auto_state")),
            ),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response
