from __future__ import annotations

import asyncio
import uuid
from copy import deepcopy
from typing import cast

from aiohttp import web

from core.mwv.verifier_runtime import canonical_check_command, has_canonical_repo_verifier
from core.plan_compiler import PlanCompilationError
from llm.chatgpt_plan import ChatGPTPlanError
from llm.route_contract import classify_provider_error
from server.http.common.auth import _request_principal_id
from server.http.common.idempotency import (
    IdempotencyStore,
    duplicate_idempotency_key_refusal,
    fingerprint_json_payload,
    idempotency_refusal,
    read_idempotency_key_header,
)
from server.http.common.json_body import (
    StrictJsonError,
    json_object_or_error,
    read_json_object,
)
from server.http.common.json_numbers import is_json_int
from server.http.common.mode_transitions import build_mode_transitions
from server.http.common.plan_cancellation import PlanCancellationRegistry
from server.http.common.plan_quota import (
    plan_quota_is_locked,
    plan_quota_locked_response,
    record_plan_quota_outcome,
)
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import (
    RuntimeModelStateProtocol,
    SessionModelChangedError,
    _resolve_runtime_main_for_session,
    _set_model_bound_decision,
    _validate_chatgpt_plan_grant,
)
from server.http.common.singleton_headers import AmbiguousHeaderError
from server.http.common.workflow_runtime import get_plan_loop_checkpoints
from server.http.handlers.chatgpt_plan import chatgpt_plan_error
from server.http_api import (
    UI_SESSION_HEADER,
    _agent_lock_for_request,
    _agent_scope,
    _apply_agent_runtime_state,
    _build_plan_draft,
    _build_plan_execute_decision,
    _compile_plan_to_task_packet,
    _load_effective_session_security,
    _model_not_selected_response,
    _normalize_json_value,
    _normalize_mode_value,
    _normalize_plan_payload,
    _normalize_task_payload,
    _normalize_ui_decision,
    _plan_apply_edit_operation,
    _plan_revision_value,
    _plan_with_status,
    _resolve_agent,
    _resolve_ui_session_id_for_principal,
    _run_plan_readonly_audit,
    _run_plan_runner,
    _serialize_task_packet_payload,
    _session_not_found_response,
    _task_with_status,
    _utc_now_iso,
    _workspace_root_for_session,
)
from server.ui_hub import SessionReplacedError, UIHub, workflow_identity_fields
from shared.models import JSONValue


def _plan_binding_error(
    payload: dict[str, JSONValue], plan: dict[str, JSONValue] | None = None
) -> web.Response | None:
    keys = ("plan_id", "plan_hash", "plan_revision")
    if any(key not in payload for key in keys):
        return error_response(
            status=428,
            message="Нужны plan_id, plan_hash и plan_revision показанного плана.",
            error_type="invalid_request_error",
            code="plan_precondition_required",
        )
    revision = payload["plan_revision"]
    if (
        not isinstance(payload["plan_id"], str)
        or not payload["plan_id"].strip()
        or not isinstance(payload["plan_hash"], str)
        or not payload["plan_hash"].strip()
        or type(revision) is not int
        or revision <= 0
    ):
        return error_response(
            status=400,
            message="Некорректная привязка версии плана.",
            error_type="invalid_request_error",
            code="invalid_plan_precondition",
        )
    if plan is not None and any(payload[key] != plan.get(key) for key in keys):
        details: dict[str, JSONValue] | None = None
        plan_revision = plan.get("plan_revision")
        if is_json_int(plan_revision) and revision != plan_revision:
            details = {
                "expected_revision": plan_revision,
                "actual_revision": revision,
            }
        return error_response(
            status=409,
            message="План изменился. Проверьте актуальную версию перед действием.",
            error_type="invalid_request_error",
            code="plan_binding_mismatch",
            details=details,
        )
    return None


def _mode_transitions_payload(workflow: dict[str, JSONValue]) -> dict[str, JSONValue]:
    current_mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    active_plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    auto_state = workflow.get("auto_state")
    normalized_auto_state = auto_state if isinstance(auto_state, dict) else None
    return build_mode_transitions(
        current_mode=current_mode,
        active_plan=active_plan,
        active_task=active_task,
        auto_state=normalized_auto_state,
    )


def _session_replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


async def _capture_incarnation(
    request: web.Request, hub: UIHub, session_id: str
) -> tuple[str, str, web.Response | None]:
    """Bind to the incarnation resolve verified, before snapshots.

    A successor installed in a later await window (body,
    compilation) is refused typed at the plan CAS instead of
    receiving the stale draft/approval/edit; a foreign/absent
    successor already in place captures ``None`` and reads 404.
    """
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return principal_id, "", _session_not_found_response()
    return principal_id, incarnation, None


async def _incarnation_refusal(
    hub: UIHub, session_id: str, principal_id: str, incarnation: str
) -> web.Response | None:
    current = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if current is None:
        return _session_not_found_response()
    if current != incarnation:
        return _session_replaced_response()
    return None


async def handle_ui_plan_draft(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    principal_id, incarnation, capture_error = await _capture_incarnation(request, hub, session_id)
    if capture_error is not None:
        return capture_error
    workflow = await hub.get_session_workflow(session_id)
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    # Identity this draft replaces: compilation is long and execute
    # does not hold the agent lock, so the write below is a CAS on
    # this snapshot instead of overwriting a plan/task that appeared
    # or changed meanwhile.
    draft_identity = workflow_identity_fields(
        workflow.get("mode"),
        _normalize_plan_payload(workflow.get("active_plan")),
        _normalize_task_payload(workflow.get("active_task")),
    )
    if mode != "plan":
        return error_response(
            status=409,
            message="Draft доступен только в plan-режиме.",
            error_type="invalid_request_error",
            code="mode_not_plan",
        )
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    goal_raw = payload.get("goal")
    if not isinstance(goal_raw, str) or not goal_raw.strip():
        return error_response(
            status=400,
            message="goal обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )

    model_state = cast(RuntimeModelStateProtocol, request.app["runtime_model_state"])
    expected_model_revision = await model_state.get_session_revision(session_id)
    expected_model = await _resolve_runtime_main_for_session(request, session_id)
    try:
        agent = await _resolve_agent(request, session_id)
        if agent is None:
            return _model_not_selected_response()
        if expected_model is not None:
            await _validate_chatgpt_plan_grant(request, expected_model.provider)
            if await plan_quota_is_locked(hub, principal_id, expected_model.provider):
                return plan_quota_locked_response(expected_model.provider)
        root = await _workspace_root_for_session(hub, session_id)
        async with _agent_lock_for_request(request, session_id):
            if (
                await model_state.get_session_revision(session_id) != expected_model_revision
                or await _resolve_runtime_main_for_session(request, session_id) != expected_model
            ):
                raise SessionModelChangedError("Модель сессии изменилась. Повторите запрос.")
            # Refuse before the audit/apply read session state by
            # id: a successor installed during body/model awaits
            # must not lend its root/policy/workflow to the audit.
            # The bound CAS below stays the atomic gate for a
            # successor installed during compilation.
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            security_snapshot = await _load_effective_session_security(
                hub=hub, session_id=session_id
            )
            await _apply_agent_runtime_state(
                agent=agent,
                hub=hub,
                session_id=session_id,
                security_snapshot=security_snapshot,
                workspace_root_snapshot=root,
                workflow_snapshot=workflow,
            )
            audit_log, usage = _run_plan_readonly_audit(
                root=root,
                call_tool=lambda tool_request: agent.call_tool(
                    tool_request.name,
                    tool_request.args,
                    raw_input="ui:plan-audit",
                ),
            )
            steps = await asyncio.to_thread(agent.compile_plan_steps, goal_raw.strip(), audit_log)
            if expected_model is not None:
                await record_plan_quota_outcome(
                    hub, principal_id, expected_model.provider, proven_success=True
                )
            verifier: dict[str, JSONValue] = {}
            if has_canonical_repo_verifier(root):
                verifier = {"command": canonical_check_command(), "cwd": str(root)}
            draft = _build_plan_draft(
                goal=goal_raw.strip(),
                audit_log=audit_log,
                steps=steps,
                verifier=verifier,
            )
            try:
                applied, updated = await hub.set_session_workflow_if_current(
                    session_id,
                    expected_workflow=draft_identity,
                    active_plan=draft,
                    active_task=None,
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            except SessionReplacedError:
                return _session_replaced_response()
            except KeyError:
                return _session_not_found_response()
            if not applied:
                return error_response(
                    status=409,
                    message=(
                        "План изменился во время формирования draft, "
                        "проверьте актуальную версию и повторите."
                    ),
                    error_type="invalid_request_error",
                    code="plan_state_conflict",
                    details={"workflow": updated},
                )
    except SessionModelChangedError as exc:
        return error_response(
            status=409, message=str(exc), error_type="conflict_error", code="session_model_changed"
        )
    except PlanCompilationError as exc:
        return error_response(
            status=409,
            message=exc.message,
            error_type="configuration_error",
            code=exc.code,
        )
    except ChatGPTPlanError as exc:
        if expected_model is not None:
            await record_plan_quota_outcome(
                hub,
                principal_id,
                expected_model.provider,
                typed_error=classify_provider_error(exc).to_ui_dict(),
            )
        return chatgpt_plan_error(exc)
    except Exception as exc:  # noqa: BLE001
        return error_response(
            status=400,
            message=f"Не удалось сформировать structured plan: {exc}",
            error_type="invalid_request_error",
            code="plan_compilation_failed",
        )
    response = json_response(
        {
            "ok": True,
            "session_id": session_id,
            "mode": _normalize_mode_value(updated.get("mode"), default="plan"),
            "active_plan": _normalize_plan_payload(updated.get("active_plan")),
            "active_task": _normalize_task_payload(updated.get("active_task")),
            "audit_usage": usage,
            "run_stop": updated.get("run_stop"),
            "plan_cancel": updated.get("plan_cancel"),
            "active_generation": updated.get("active_generation"),
            "generation_snapshot_seq": updated.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": updated.get("generation_snapshot_epoch"),
            "mode_transitions": _mode_transitions_payload(updated),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_plan_approve(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    principal_id, incarnation, capture_error = await _capture_incarnation(request, hub, session_id)
    if capture_error is not None:
        return capture_error
    workflow = await hub.get_session_workflow(session_id)
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    if mode != "plan":
        return error_response(
            status=409,
            message="Утвердить план можно только в режиме «План».",
            error_type="invalid_request_error",
            code="mode_not_plan",
        )
    plan = _normalize_plan_payload(workflow.get("active_plan"))
    if plan is None:
        return error_response(
            status=404,
            message="Draft plan не найден.",
            error_type="invalid_request_error",
            code="plan_not_found",
        )
    if plan.get("status") != "draft":
        return error_response(
            status=409,
            message="План должен быть в статусе draft.",
            error_type="invalid_request_error",
            code="plan_not_draft",
        )
    if not request.can_read_body:
        payload: dict[str, JSONValue] = {}
    else:
        try:
            raw_payload = await read_json_object(request)
        except StrictJsonError:
            return error_response(
                status=400,
                message="Ожидается JSON object с привязкой плана.",
                error_type="invalid_request_error",
                code="invalid_plan_precondition",
            )
        payload = {str(key): _normalize_json_value(value) for key, value in raw_payload.items()}
    binding_error = _plan_binding_error(payload, plan)
    if binding_error is not None:
        return binding_error
    raw_plan = workflow.get("active_plan")
    assert isinstance(raw_plan, dict)
    approved = _plan_with_status(plan, status="approved")
    try:
        updated = await hub.approve_plan_if_current(
            session_id,
            expected_plan=deepcopy(raw_plan),
            approved_plan=approved,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except KeyError:
        return _session_not_found_response()
    if updated is None:
        return error_response(
            status=409,
            message="План изменился до записи согласования.",
            error_type="invalid_request_error",
            code="plan_binding_mismatch",
        )
    response = json_response(
        {
            "ok": True,
            "session_id": session_id,
            "mode": _normalize_mode_value(updated.get("mode"), default="plan"),
            "active_plan": _normalize_plan_payload(updated.get("active_plan")),
            "active_task": _normalize_task_payload(updated.get("active_task")),
            "run_stop": updated.get("run_stop"),
            "plan_cancel": updated.get("plan_cancel"),
            "active_generation": updated.get("active_generation"),
            "generation_snapshot_seq": updated.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": updated.get("generation_snapshot_epoch"),
            "mode_transitions": _mode_transitions_payload(updated),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_plan_edit(request: web.Request) -> web.Response:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    principal_id, incarnation, capture_error = await _capture_incarnation(request, hub, session_id)
    if capture_error is not None:
        return capture_error
    workflow = await hub.get_session_workflow(session_id)
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    if mode != "plan":
        return error_response(
            status=409,
            message="Plan edit доступен только в plan-режиме.",
            error_type="invalid_request_error",
            code="mode_not_plan",
        )
    raw_plan = workflow.get("active_plan")
    current_plan = _normalize_plan_payload(raw_plan)
    if current_plan is None:
        return error_response(
            status=404,
            message="План не найден.",
            error_type="invalid_request_error",
            code="plan_not_found",
        )
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    binding_error = _plan_binding_error(payload, current_plan)
    if binding_error is not None:
        return binding_error
    operation_raw = payload.get("operation")
    if not isinstance(operation_raw, dict):
        return error_response(
            status=400,
            message="operation обязателен и должен быть объектом.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    operation = {str(key): _normalize_json_value(value) for key, value in operation_raw.items()}
    try:
        updated_plan = _plan_apply_edit_operation(plan=current_plan, operation=operation)
    except ValueError as exc:
        return error_response(
            status=400,
            message=str(exc),
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    assert isinstance(raw_plan, dict)
    try:
        committed, reason = await hub.edit_plan_if_current(
            session_id,
            expected_plan=deepcopy(raw_plan),
            updated_plan=updated_plan,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _session_replaced_response()
    except KeyError:
        return _session_not_found_response()
    if committed is None:
        if reason == "not_draft":
            return error_response(
                status=409,
                message="План должен быть в статусе draft.",
                error_type="invalid_request_error",
                code="plan_not_draft",
            )
        if reason == "task_running":
            return error_response(
                status=409,
                message="План уже выполняется.",
                error_type="invalid_request_error",
                code="task_already_running",
            )
        if reason == "mode_mismatch":
            return error_response(
                status=409,
                message="Plan edit доступен только в plan-режиме.",
                error_type="invalid_request_error",
                code="mode_not_plan",
            )
        # Details only when the stored and requested revisions actually
        # differ: reaching the CAS means the binding pre-check passed, so
        # the revisions are usually equal — reporting them as
        # expected/actual would state a difference that does not exist
        # (e.g. session deleted, or content replaced at the same revision).
        stored_revision = _plan_revision_value(current_plan)
        requested_revision = payload.get("plan_revision")
        details: dict[str, JSONValue] | None = None
        if stored_revision != requested_revision:
            details = {
                "expected_revision": stored_revision,
                "actual_revision": requested_revision,
            }
        return error_response(
            status=409,
            message="План изменился. Проверьте актуальную версию перед действием.",
            error_type="invalid_request_error",
            code="plan_binding_mismatch",
            details=details,
        )
    response = json_response(
        {
            "ok": True,
            "session_id": session_id,
            "mode": _normalize_mode_value(committed.get("mode"), default="plan"),
            "active_plan": _normalize_plan_payload(committed.get("active_plan")),
            "active_task": _normalize_task_payload(committed.get("active_task")),
            "run_stop": committed.get("run_stop"),
            "plan_cancel": committed.get("plan_cancel"),
            "active_generation": committed.get("active_generation"),
            "generation_snapshot_seq": committed.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": committed.get("generation_snapshot_epoch"),
            "mode_transitions": _mode_transitions_payload(committed),
        }
    )
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_plan_execute(request: web.Request) -> web.Response:
    try:
        idempotency_key, _legacy_key = read_idempotency_key_header(request)
    except AmbiguousHeaderError:
        status, code, message = duplicate_idempotency_key_refusal()
        return error_response(
            status=status,
            message=message,
            error_type="invalid_request_error",
            code=code,
        )
    hub: UIHub = request.app["ui_hub"]
    idempotency_store: IdempotencyStore = request.app["idempotency_store"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    # Bind to the incarnation resolve verified, before snapshot
    # and body awaits: the plan id/hash/revision and workflow
    # identity CASes below pass an imported successor carrying an
    # identical approved plan, so admission, the decision
    # publication, the task start and the decision cleanup are
    # incarnation-bound at their commit points.
    principal_id, incarnation, capture_error = await _capture_incarnation(request, hub, session_id)
    if capture_error is not None:
        return capture_error
    decision_model = await _resolve_runtime_main_for_session(request, session_id)
    workflow = await hub.get_session_workflow(session_id)
    # Decision this execute may clear on start: only the one present
    # at the snapshot, never a decision that appears meanwhile.
    decision_snapshot = await hub.get_session_decision(session_id)
    mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    if plan is None:
        return error_response(
            status=404,
            message="План не найден.",
            error_type="invalid_request_error",
            code="plan_not_found",
        )
    if not request.can_read_body:
        raw_payload: dict[str, JSONValue] = {}
    else:
        try:
            raw_payload = await read_json_object(request)
        except StrictJsonError:
            return error_response(
                status=400,
                message="Ожидается JSON object с привязкой плана.",
                error_type="invalid_request_error",
                code="invalid_plan_precondition",
            )
    normalized_payload = {
        str(key): _normalize_json_value(value) for key, value in raw_payload.items()
    }
    binding_error = _plan_binding_error(normalized_payload)
    if binding_error is not None:
        return binding_error
    expected_revision = normalized_payload["plan_revision"]
    requested_revision = (
        expected_revision if is_json_int(expected_revision) and expected_revision > 0 else None
    )
    actual_revision = _plan_revision_value(plan)
    if idempotency_key is None:
        return error_response(
            status=400,
            message="Idempotency-Key обязателен для plan/execute.",
            error_type="invalid_request_error",
            code="idempotency_key_required",
        )
    execute_key: str = idempotency_key

    async def _begin_refusal(state: str, fingerprint: str) -> web.Response | None:
        # A successor installed around the idempotency begin must
        # not receive a replay of the predecessor's result, an
        # in-progress/conflict signal, or a fresh admission; a
        # just-created entry is aborted so the refusal itself
        # records nothing under the session id.
        refusal = await _incarnation_refusal(hub, session_id, principal_id, incarnation)
        if refusal is not None and state == "execute":
            await idempotency_store.abort(
                endpoint="ui.plan.execute",
                session_id=session_id,
                key=execute_key,
                fingerprint=fingerprint,
            )
        return refusal

    if (
        incarnation_refusal := await _incarnation_refusal(
            hub, session_id, principal_id, incarnation
        )
    ) is not None:
        return incarnation_refusal
    if mode == "act" and active_task is not None and active_task.get("status") == "running":
        running_act_fingerprint = fingerprint_json_payload(
            {
                "mode": "act",
                "session_id": session_id,
                "plan_id": plan.get("plan_id"),
                "plan_hash": plan.get("plan_hash"),
                "plan_revision": requested_revision,
                "request": normalized_payload,
            }
        )
        state, replay = await idempotency_store.begin(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=running_act_fingerprint,
        )
        if (
            incarnation_refusal := await _begin_refusal(state, running_act_fingerprint)
        ) is not None:
            return incarnation_refusal
        if state == "replay" and replay is not None:
            response = json_response(replay.payload, status=replay.status)
            response.headers[UI_SESSION_HEADER] = session_id
            return response
        refusal = idempotency_refusal(state)
        if refusal is not None:
            status, code, message = refusal
            return error_response(
                status=status,
                message=message,
                error_type="invalid_request_error",
                code=code,
            )
        await idempotency_store.abort(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=running_act_fingerprint,
        )
        return error_response(
            status=409,
            message="План уже выполняется.",
            error_type="invalid_request_error",
            code="task_already_running",
        )
    binding_error = _plan_binding_error(normalized_payload, plan)
    if binding_error is not None:
        return binding_error
    if plan.get("status") != "approved":
        return error_response(
            status=409,
            message="Сначала утвердите план.",
            error_type="invalid_request_error",
            code="plan_not_approved",
        )
    workflow_auto_state = workflow.get("auto_state")
    transition_contract = build_mode_transitions(
        current_mode=mode,
        active_plan=plan,
        active_task=active_task,
        auto_state=workflow_auto_state if isinstance(workflow_auto_state, dict) else None,
    )
    transition_targets = transition_contract.get("targets")
    act_transition = transition_targets.get("act") if isinstance(transition_targets, dict) else None

    if mode == "plan":
        if not (isinstance(act_transition, dict) and act_transition.get("allowed") is True):
            act_message = (
                act_transition.get("message") if isinstance(act_transition, dict) else None
            )
            act_reason = (
                act_transition.get("reason_code") if isinstance(act_transition, dict) else None
            )
            return error_response(
                status=409,
                message=(
                    act_message
                    if isinstance(act_message, str) and act_message.strip()
                    else "Переход к выполнению плана сейчас недоступен."
                ),
                error_type="invalid_request_error",
                code=act_reason if isinstance(act_reason, str) else "mode_transition_not_allowed",
            )
        plan_fingerprint: str = fingerprint_json_payload(
            {
                "mode": "plan",
                "session_id": session_id,
                "plan_id": plan.get("plan_id"),
                "plan_hash": plan.get("plan_hash"),
                "plan_revision": requested_revision,
                "request": normalized_payload,
            }
        )
        state, replay = await idempotency_store.begin(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=plan_fingerprint,
        )
        if (incarnation_refusal := await _begin_refusal(state, plan_fingerprint)) is not None:
            return incarnation_refusal
        if state == "replay" and replay is not None:
            response = json_response(replay.payload, status=replay.status)
            response.headers[UI_SESSION_HEADER] = session_id
            return response
        refusal = idempotency_refusal(state)
        if refusal is not None:
            status, code, message = refusal
            return error_response(
                status=status,
                message=message,
                error_type="invalid_request_error",
                code=code,
            )
        decision = _build_plan_execute_decision(
            session_id=session_id,
            plan=plan,
            mode=mode,
            active_task=active_task,
        )
        decision_error = await _set_model_bound_decision(
            request,
            session_id,
            decision,
            decision_model,
            expected_workflow=workflow_identity_fields(workflow.get("mode"), plan, active_task),
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
        if decision_error is not None:
            await idempotency_store.abort(
                endpoint="ui.plan.execute",
                session_id=session_id,
                key=idempotency_key,
                fingerprint=plan_fingerprint,
            )
            return decision_error
        response_payload: dict[str, JSONValue] = {
            "error": {
                "message": "Сначала перейдите к выполнению плана.",
                "type": "invalid_request_error",
                "code": "switch_to_act_required",
                "trace_id": None,
                "details": {
                    "session_id": session_id,
                    "plan_id": plan.get("plan_id"),
                    "plan_revision": actual_revision,
                },
            },
            "session_id": session_id,
            "decision": _normalize_ui_decision(decision, session_id=session_id),
            "mode": mode,
            "active_plan": plan,
            "active_task": active_task,
            "run_stop": workflow.get("run_stop"),
            "plan_cancel": workflow.get("plan_cancel"),
            "active_generation": workflow.get("active_generation"),
            "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
            "mode_transitions": transition_contract,
        }
        await idempotency_store.complete(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=plan_fingerprint,
            status=409,
            payload=response_payload,
        )
        response = json_response(response_payload, status=409)
        response.headers[UI_SESSION_HEADER] = session_id
        return response

    if mode != "act":
        return error_response(
            status=409,
            message="Выполнение возможно только в режиме «Выполнение плана».",
            error_type="invalid_request_error",
            code="mode_not_act",
        )
    if decision_model is not None and await plan_quota_is_locked(
        hub, principal_id, decision_model.provider
    ):
        return plan_quota_locked_response(decision_model.provider)

    act_fingerprint: str = fingerprint_json_payload(
        {
            "mode": "act",
            "session_id": session_id,
            "plan_id": plan.get("plan_id"),
            "plan_hash": plan.get("plan_hash"),
            "plan_revision": requested_revision,
            "request": normalized_payload,
        }
    )
    state, replay = await idempotency_store.begin(
        endpoint="ui.plan.execute",
        session_id=session_id,
        key=idempotency_key,
        fingerprint=act_fingerprint,
    )
    if (incarnation_refusal := await _begin_refusal(state, act_fingerprint)) is not None:
        return incarnation_refusal
    if state == "replay" and replay is not None:
        response = json_response(replay.payload, status=replay.status)
        response.headers[UI_SESSION_HEADER] = session_id
        return response
    refusal = idempotency_refusal(state)
    if refusal is not None:
        status, code, message = refusal
        return error_response(
            status=status,
            message=message,
            error_type="invalid_request_error",
            code=code,
        )

    task: dict[str, JSONValue] = {
        "task_id": f"task-{uuid.uuid4().hex}",
        "plan_id": plan.get("plan_id"),
        "plan_hash": plan.get("plan_hash"),
        "current_step_id": None,
        "status": "running",
        "started_at": _utc_now_iso(),
        "updated_at": _utc_now_iso(),
    }
    # No await since the _begin_refusal check above, so the
    # incarnation cannot have changed; a successor installed
    # during the root/categories reads below is refused typed
    # at the atomic task-start CAS and the compiled packet is
    # discarded with the aborted idempotency entry.
    workspace_root = await _workspace_root_for_session(hub, session_id)
    session_store = request.app["session_store"]
    approved_categories = sorted(
        await session_store.get_categories(_agent_scope(request, session_id))
    )
    # Пакет компилируется из running-плана: plan_with_status инкрементит
    # ревизию, и контекст пакета должен совпадать с сохранённым планом.
    running_plan = _plan_with_status(plan, status="running")
    try:
        compiled_packet = _compile_plan_to_task_packet(
            plan=running_plan,
            session_id=session_id,
            trace_id=str(uuid.uuid4()),
            workspace_root=str(workspace_root),
            approved_categories=approved_categories,
        )
    except ValueError as exc:
        await idempotency_store.abort(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=act_fingerprint,
        )
        return error_response(
            status=409,
            message=str(exc),
            error_type="invalid_request_error",
            code="plan_contract_invalid",
        )
    task["task_packet"] = _serialize_task_packet_payload(compiled_packet)
    try:
        started, updated_workflow, start_error = await hub.start_plan_task_if_possible(
            session_id,
            expected_mode="act",
            expected_plan_id=str(plan.get("plan_id")),
            expected_plan_hash=str(plan.get("plan_hash")),
            expected_plan_revision=actual_revision,
            running_plan=running_plan,
            task_payload=task,
            next_mode="act",
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except (SessionReplacedError, KeyError):
        await idempotency_store.abort(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=act_fingerprint,
        )
        if (
            incarnation_refusal := await _incarnation_refusal(
                hub, session_id, principal_id, incarnation
            )
        ) is not None:
            return incarnation_refusal
        return _session_not_found_response()
    if not started:
        await idempotency_store.abort(
            endpoint="ui.plan.execute",
            session_id=session_id,
            key=idempotency_key,
            fingerprint=act_fingerprint,
        )
        if start_error == "task_already_running":
            return error_response(
                status=409,
                message="План уже выполняется.",
                error_type="invalid_request_error",
                code="task_already_running",
            )
        if start_error == "plan_not_found":
            return error_response(
                status=404,
                message="План не найден.",
                error_type="invalid_request_error",
                code="plan_not_found",
            )
        if start_error == "plan_not_approved":
            return error_response(
                status=409,
                message="Сначала утвердите план.",
                error_type="invalid_request_error",
                code="plan_not_approved",
            )
        if start_error == "mode_mismatch":
            return error_response(
                status=409,
                message="Выполнение возможно только в режиме «Выполнение плана».",
                error_type="invalid_request_error",
                code="mode_not_act",
            )
        return error_response(
            status=409,
            message="Состояние плана изменилось, обновите страницу и повторите.",
            error_type="invalid_request_error",
            code="plan_state_conflict",
            details={"workflow": updated_workflow},
        )
    snapshot_decision_id = decision_snapshot.get("id") if decision_snapshot is not None else None
    snapshot_decision_status = (
        decision_snapshot.get("status") if decision_snapshot is not None else None
    )
    try:
        cleared = await hub.clear_session_decision_if_current(
            session_id,
            expected_id=snapshot_decision_id if isinstance(snapshot_decision_id, str) else None,
            expected_status=(
                snapshot_decision_status if isinstance(snapshot_decision_status, str) else None
            ),
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except (SessionReplacedError, KeyError):
        # The task start already committed on the captured
        # incarnation; a successor installed since keeps its
        # decision untouched.
        cleared = False
    if not cleared:
        # The snapshot decision was replaced meanwhile (e.g. a
        # waiting-approval decision published after the snapshot):
        # preserving it is exactly what the CAS is for. The task
        # start above is already committed, so the runner must
        # still launch; nothing here may clear the newer decision.
        pass
    plan_id_raw = task.get("plan_id")
    task_id_raw = task.get("task_id")
    if (
        isinstance(plan_id_raw, str)
        and isinstance(task_id_raw, str)
        and await _incarnation_refusal(hub, session_id, principal_id, incarnation) is None
    ):
        asyncio.create_task(
            _run_plan_runner(
                app=request.app,
                session_id=session_id,
                plan_id=plan_id_raw,
                task_id=task_id_raw,
            )
        )
    response_payload = {
        "ok": True,
        "session_id": session_id,
        "mode": _normalize_mode_value(updated_workflow.get("mode"), default="act"),
        "active_plan": _normalize_plan_payload(updated_workflow.get("active_plan")),
        "active_task": _normalize_task_payload(updated_workflow.get("active_task")),
        "run_stop": updated_workflow.get("run_stop"),
        "plan_cancel": updated_workflow.get("plan_cancel"),
        "active_generation": updated_workflow.get("active_generation"),
        "generation_snapshot_seq": updated_workflow.get("generation_snapshot_seq"),
        "generation_snapshot_epoch": updated_workflow.get("generation_snapshot_epoch"),
        "mode_transitions": _mode_transitions_payload(updated_workflow),
    }
    await idempotency_store.complete(
        endpoint="ui.plan.execute",
        session_id=session_id,
        key=idempotency_key,
        fingerprint=act_fingerprint,
        status=200,
        payload=response_payload,
    )
    response = json_response(response_payload)
    response.headers[UI_SESSION_HEADER] = session_id
    return response


# Bounded settlement wait for a delivered plan-cancel signal: the same
# 10 s the chat cancel waits for its generation's ``finished`` event
# (and the registries' shutdown waits). A plan step that ignores the
# token longer than that is reported unconfirmed, never cancelled.
PLAN_CANCEL_SETTLEMENT_TIMEOUT_SECONDS = 10.0

_PLAN_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def _plan_cancel_fact(
    *,
    settled: bool,
    plan_id: str | None,
    task_id: str | None,
    reason_code: str | None,
) -> dict[str, JSONValue]:
    """Typed plan-cancel settlement fact (workflow state).

    ``attempted`` is always True for a recorded fact: the user asked
    for the stop. ``settled`` is True only with evidence -- the
    runner published a terminal state, the paused checkpoint was
    discarded under the agent lock, or no execution existed to settle
    (draft/approved). Otherwise ``unconfirmed`` is True and the
    plan/task keep their running status.
    """
    return {
        "attempted": True,
        "settled": settled,
        "unconfirmed": not settled,
        "plan_id": plan_id,
        "task_id": task_id,
        "reason_code": reason_code,
    }


def _plan_cancel_response(
    *,
    session_id: str,
    workflow: dict[str, JSONValue],
    cancelled: bool,
    reason_code: str | None = None,
    expected_plan_id: str | None = None,
    expected_task_id: str | None = None,
) -> web.Response:
    payload: dict[str, JSONValue] = {
        "ok": True,
        "session_id": session_id,
        "cancelled": cancelled,
        "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
        "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
        "active_task": _normalize_task_payload(workflow.get("active_task")),
        "run_stop": workflow.get("run_stop"),
        "plan_cancel": workflow.get("plan_cancel"),
        "active_generation": workflow.get("active_generation"),
        "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
        "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
        "mode_transitions": _mode_transitions_payload(workflow),
    }
    if reason_code is not None:
        # Typed refusal (expected-id mismatch): the workflow above
        # is the current snapshot the caller refreshes from; the
        # echoed expected ids name what it had shown.
        payload["reason_code"] = reason_code
        payload["expected_plan_id"] = expected_plan_id
        payload["expected_task_id"] = expected_task_id
    response = json_response(payload)
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def _read_expected_plan_cancel_ids(
    request: web.Request,
) -> tuple[str | None, str | None, web.Response | None]:
    """The plan/task the caller saw, from the optional JSON body.

    Absent body / absent fields is the legacy unnamed cancel
    (older client). A present but unreadable id refuses
    fail-closed: degrading it to an unconditional cancel would
    stop whatever plan happens to be current, which is the exact
    failure the binding exists to prevent.
    """
    try:
        payload = await read_json_object(request, allow_empty=True)
    except StrictJsonError:
        # Present but unreadable body (including duplicate expected
        # ids) refuses fail-closed; only an absent body is legacy.
        return (
            None,
            None,
            error_response(
                status=400,
                message="Тело запроса отмены плана должно быть JSON-объектом.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            ),
        )
    if payload is None:
        return None, None, None
    expected: list[str | None] = []
    for field in ("expected_plan_id", "expected_task_id"):
        if field not in payload:
            expected.append(None)
            continue
        value = payload[field]
        if not isinstance(value, str) or not value.strip():
            return (
                None,
                None,
                error_response(
                    status=400,
                    message=f"{field} должен быть непустой строкой.",
                    error_type="invalid_request_error",
                    code="invalid_request_error",
                ),
            )
        expected.append(value.strip())
    return expected[0], expected[1], None


async def handle_ui_plan_cancel(request: web.Request) -> web.Response:
    """Cancel the current plan, claiming only proven settlement.

    Transition table (plan/task status x signal outcome):

    - expected plan/task id mismatch (the plan/task on screen was
      replaced before this handler's snapshot): typed 200
      ``plan_mismatch`` with the current workflow and its
      ``plan_cancel`` fact; nothing is signalled, recorded or
      cleaned up, and a repeat cancel names the plan now shown.
      The comparison is against the same snapshot every later
      step binds to (signal by task id, fact guard by plan/task
      ids, settlement re-read and the hub identity CAS), so a
      replacement after the snapshot cannot be cancelled either.
      No expected id keeps the legacy unconditional behaviour; an
      unreadable id is a 400, never a degraded unconditional
      cancel.
    - terminal plan: idempotent; workflow and any recorded fact are
      returned untouched, nothing is invented or overwritten.
    - draft/approved (no running task): a pure workflow transition;
      no execution exists to settle, so cancelled is written with a
      settled fact (reason ``not_running``) and decision/checkpoint
      cleanup in the same commit.
    - running, signal delivered, execution finishes and the workflow
      shows the runner's terminal state: settled fact; the terminal
      status is the runner's own publication, never rewritten here.
    - running, signal delivered but no settlement within the bounded
      timeout: unconfirmed fact (``settlement_timeout``); plan/task
      stay running, decision/checkpoint are untouched, cancel can be
      repeated. A later terminal publication settles the fact.
    - running, signal not delivered because the execution is paused
      in ``waiting_approval`` (finished, checkpoint held): discarding
      the checkpoint/decision under the agent lock is the settlement;
      cancelled is written with a settled fact
      (``execution_paused``).
    - running, signal not delivered for any other reason (no
      execution registered, or another task is executing):
      unconfirmed fact (``execution_not_active`` /
      ``execution_mismatch``); plan/task stay running and
      decision/checkpoint are untouched.
    - running, execution finishes but the workflow still shows a
      non-terminal, non-paused task: unconfirmed fact
      (``execution_finished_without_terminal``); cancelled is not
      invented over an unproven outcome.
    - not running at snapshot, but execute started a running task
      before settlement (execute does not hold the agent lock, so
      the snapshot decision is stale): unconfirmed fact
      (``execution_started_during_cancel``) naming the appeared
      task; cancelled is never written over the live execution
      without a signal, and a repeat cancel signals that task.
    - not running at snapshot and the plan identity changed
      meanwhile without an execution starting (edit/approve/mode):
      409 ``plan_state_conflict`` with the current workflow; the
      user repeats the cancel against the plan they now see.

    The settled write itself is a hub CAS on the re-read workflow
    identity (mode/plan id/revision/status, task id/status,
    execution status) plus the decision identity, checked under
    the hub lock: an execute that commits between the re-read and
    the write refuses the cancelled transition instead of being
    overwritten by it.

    The fact is recorded as workflow state (session.workflow SSE,
    /ui/api/state, /ui/api/status, persisted additively), guarded by
    the plan/task ids it names: a settlement that arrives after a
    new plan/execute is this response's answer only.
    """
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    # Bind to the incarnation resolve verified, before the body
    # await and the workflow snapshot: a successor installed
    # meanwhile (import takes no agent lock) must not have its
    # plan cancelled by this stale request -- the snapshot/CAS
    # identity below cannot tell an imported copy apart, and a
    # foreign successor's workflow must not leak in the answer.
    # The signal and every settlement write below are likewise
    # incarnation-bound at their commit points.
    principal_id, incarnation, capture_error = await _capture_incarnation(request, hub, session_id)
    if capture_error is not None:
        return capture_error
    expected_plan_id, expected_task_id, body_error = await _read_expected_plan_cancel_ids(request)
    if body_error is not None:
        return body_error
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    registry: PlanCancellationRegistry = request.app["plan_cancellation_registry"]
    scope = _agent_scope(request, session_id)
    snapshot = await hub.get_session_workflow(session_id)
    # Successor installed during the snapshot read itself: the
    # snapshot may already be the successor's workflow, so refuse
    # before comparing/answering with it.
    if (
        refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
    ) is not None:
        return refusal
    requested_plan = _normalize_plan_payload(snapshot.get("active_plan"))
    requested_plan_id = requested_plan.get("plan_id") if requested_plan is not None else None
    requested_task = _normalize_task_payload(snapshot.get("active_task"))
    requested_task_id = requested_task.get("task_id") if requested_task is not None else None
    if (expected_plan_id is not None and expected_plan_id != requested_plan_id) or (
        expected_task_id is not None and expected_task_id != requested_task_id
    ):
        # The plan/task the user saw is not the current one: this
        # refusal precedes every action -- no signal, no recorded
        # fact, no decision/checkpoint cleanup -- and answers the
        # current workflow so the caller refreshes what it shows
        # instead of stopping a plan it never saw.
        return _plan_cancel_response(
            session_id=session_id,
            workflow=snapshot,
            cancelled=False,
            reason_code="plan_mismatch",
            expected_plan_id=expected_plan_id,
            expected_task_id=expected_task_id,
        )
    if not isinstance(requested_plan_id, str) or requested_plan is None:
        return _plan_cancel_response(session_id=session_id, workflow=snapshot, cancelled=False)
    if requested_plan.get("status") in _PLAN_TERMINAL_STATUSES:
        return _plan_cancel_response(
            session_id=session_id,
            workflow=snapshot,
            cancelled=requested_plan.get("status") == "cancelled",
        )
    task_id = requested_task_id if isinstance(requested_task_id, str) else None
    running = requested_plan.get("status") == "running" or (
        requested_task is not None and requested_task.get("status") == "running"
    )
    requested_identity = workflow_identity_fields(
        snapshot.get("mode"), requested_plan, requested_task
    )

    async def record_unconfirmed(
        reason_code: str, fact_task_id: str | None = task_id
    ) -> web.Response:
        fact = _plan_cancel_fact(
            settled=False,
            plan_id=requested_plan_id,
            task_id=fact_task_id,
            reason_code=reason_code,
        )
        try:
            recorded = await hub.record_plan_cancel(
                session_id,
                plan_cancel=fact,
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
        except SessionReplacedError:
            return _session_replaced_response()
        except KeyError:
            return _session_not_found_response()
        if (
            refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
        ) is not None:
            return refusal
        updated = await hub.get_session_workflow(session_id)
        if (
            refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
        ) is not None:
            return refusal
        if not recorded:
            # The workflow moved on to another plan/task: this
            # unconfirmed fact must not become that execution's
            # workflow fact. The answer below is the current
            # workflow with cancelled=False; no cleanup runs over
            # the state that refused the fact.
            pass
        return _plan_cancel_response(session_id=session_id, workflow=updated, cancelled=False)

    async def settle_under_agent_lock(*, signal_delivered: bool) -> web.Response | str:
        """Re-read under the agent lock and settle if evidence allows.

        Returns a response, or the string ``"retry"`` when a matching
        execution registered while waiting for the lock and the
        caller must signal/wait for it instead of touching the
        checkpoint/decision.
        """
        lock = _agent_lock_for_request(request, session_id)
        try:
            await asyncio.wait_for(lock.acquire(), timeout=PLAN_CANCEL_SETTLEMENT_TIMEOUT_SECONDS)
        except TimeoutError:
            # The agent lock is held (a runner executing, a draft
            # compiling): name the task that exists now, so an
            # execution that started after the snapshot gets an
            # unconfirmed fact for itself, not a fact the hub guard
            # refuses because it names no task.
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            current = await hub.get_session_workflow(session_id)
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            current_plan = _normalize_plan_payload(current.get("active_plan"))
            current_task = _normalize_task_payload(current.get("active_task"))
            if current_plan is None or current_plan.get("plan_id") != requested_plan_id:
                return _plan_cancel_response(
                    session_id=session_id, workflow=current, cancelled=False
                )
            current_task_id = current_task.get("task_id") if current_task is not None else None
            current_running = current_plan.get("status") == "running" or (
                current_task is not None and current_task.get("status") == "running"
            )
            if current_running and (not running or current_task_id != task_id):
                return await record_unconfirmed(
                    "execution_started_during_cancel",
                    current_task_id if isinstance(current_task_id, str) else None,
                )
            return await record_unconfirmed(
                "settlement_timeout",
                current_task_id if isinstance(current_task_id, str) else task_id,
            )
        try:
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            workflow = await hub.get_session_workflow(session_id)
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            plan = _normalize_plan_payload(workflow.get("active_plan"))
            task = _normalize_task_payload(workflow.get("active_task"))
            if plan is None or plan.get("plan_id") != requested_plan_id:
                # A new plan superseded this cancel; its workflow is
                # the answer, the old settlement is not recorded.
                return _plan_cancel_response(
                    session_id=session_id, workflow=workflow, cancelled=False
                )
            actual_task_id_raw = task.get("task_id") if task is not None else None
            actual_task_id = actual_task_id_raw if isinstance(actual_task_id_raw, str) else None
            if task_id is not None and actual_task_id != task_id:
                changed_running = plan.get("status") == "running" or (
                    task is not None and task.get("status") == "running"
                )
                changed_terminal = plan.get("status") in _PLAN_TERMINAL_STATUSES or (
                    task is not None and task.get("status") in _PLAN_TERMINAL_STATUSES
                )
                if changed_running and not changed_terminal:
                    # A different execution started during this
                    # cancel: it was never signalled, so the fact
                    # is unconfirmed for the appeared task.
                    return await record_unconfirmed(
                        "execution_started_during_cancel", actual_task_id
                    )
                return _plan_cancel_response(
                    session_id=session_id, workflow=workflow, cancelled=False
                )
            # The snapshot decision is stale by construction: execute
            # does not hold the agent lock, so a task may have
            # started (or the plan may have been edited/approved)
            # between the snapshot and this re-read. Recompute
            # running from the re-read workflow; the snapshot value
            # only says what this cancel has signalled so far.
            current_running = plan.get("status") == "running" or (
                task is not None and task.get("status") == "running"
            )
            identity = workflow_identity_fields(workflow.get("mode"), plan, task)
            if plan.get("status") in _PLAN_TERMINAL_STATUSES or (
                task is not None and task.get("status") in _PLAN_TERMINAL_STATUSES
            ):
                # The runner published the terminal state itself:
                # that publication is the settlement evidence. The
                # status is never rewritten here.
                if running:
                    fact = _plan_cancel_fact(
                        settled=True,
                        plan_id=requested_plan_id,
                        task_id=actual_task_id,
                        reason_code=None,
                    )
                    try:
                        recorded = await hub.record_plan_cancel(
                            session_id,
                            plan_cancel=fact,
                            principal_id=principal_id,
                            expected_incarnation=incarnation,
                        )
                    except SessionReplacedError:
                        return _session_replaced_response()
                    except KeyError:
                        return _session_not_found_response()
                    if (
                        refusal := await _incarnation_refusal(
                            hub, session_id, principal_id, incarnation
                        )
                    ) is not None:
                        return refusal
                    workflow = await hub.get_session_workflow(session_id)
                    if (
                        refusal := await _incarnation_refusal(
                            hub, session_id, principal_id, incarnation
                        )
                    ) is not None:
                        return refusal
                    if not recorded:
                        # A new plan/task superseded this cancel
                        # between the terminal re-read and the fact
                        # write: answer with the current workflow,
                        # never claim the old plan's cancellation
                        # over it.
                        return _plan_cancel_response(
                            session_id=session_id, workflow=workflow, cancelled=False
                        )
                return _plan_cancel_response(
                    session_id=session_id,
                    workflow=workflow,
                    cancelled=plan.get("status") == "cancelled",
                )
            if current_running and not running:
                # Execute started after the snapshot: this cancel
                # never signalled the appeared execution, so writing
                # cancelled/settled ``not_running`` over it would
                # claim a stop that never happened. Record the
                # honest unconfirmed fact naming the appeared task;
                # a repeat cancel signals it.
                return await record_unconfirmed("execution_started_during_cancel", actual_task_id)
            if not running and identity != requested_identity:
                # The plan the user cancelled changed meanwhile
                # (edit/approve/mode switch) without an execution
                # starting: refuse rather than cancel a revision
                # they have not seen. The current workflow travels
                # with the conflict so the repeat is informed.
                return error_response(
                    status=409,
                    message=(
                        "План изменился во время отмены, проверьте "
                        "актуальную версию и повторите отмену."
                    ),
                    error_type="invalid_request_error",
                    code="plan_state_conflict",
                    details={"workflow": workflow},
                )
            execution = task.get("execution") if task is not None else None
            paused = isinstance(execution, dict) and execution.get("status") == "waiting_approval"
            if running and not paused:
                if signal_delivered:
                    return await record_unconfirmed("execution_finished_without_terminal")
                active_task_id = registry.active_task_id(scope)
                if active_task_id is not None and active_task_id != task_id:
                    return await record_unconfirmed("execution_mismatch")
                return await record_unconfirmed("execution_not_active")
            if running and paused and task_id is not None:
                if registry.execution_for(scope, task_id) is not None:
                    # A resume registered while this cancel waited
                    # for the lock: signal and wait for that
                    # execution; do not discard its checkpoint.
                    return "retry"
            # Settled by construction: draft/approved has no
            # execution to settle, and a paused execution is settled
            # by discarding its checkpoint/decision under this lock
            # (no runner can resume it concurrently).
            decision = await hub.get_session_decision(session_id)
            checkpoint_id = execution.get("checkpoint_id") if isinstance(execution, dict) else None
            next_decision = decision
            if isinstance(decision, dict):
                context = decision.get("context")
                if (
                    isinstance(context, dict)
                    and context.get("source_endpoint") == "plan.execute_runner"
                ):
                    next_decision = None
            cancelled_plan = _plan_with_status(plan, status="cancelled")
            cancelled_task = (
                _task_with_status(task, status="cancelled", current_step_id=None)
                if task is not None
                else None
            )
            expected_id = decision.get("id") if decision is not None else None
            expected_status = decision.get("status") if decision is not None else None
            try:
                committed = await hub.set_session_workflow_and_decision(
                    session_id,
                    mode=_normalize_mode_value(workflow.get("mode"), default="ask"),
                    active_plan=cancelled_plan,
                    active_task=cancelled_task,
                    decision=next_decision,
                    expected_decision_id=expected_id if isinstance(expected_id, str) else None,
                    expected_decision_status=(
                        expected_status if isinstance(expected_status, str) else None
                    ),
                    plan_cancel=_plan_cancel_fact(
                        settled=True,
                        plan_id=requested_plan_id,
                        task_id=actual_task_id,
                        reason_code="execution_paused" if running else "not_running",
                    ),
                    # CAS under the hub lock on the identity this
                    # settlement was decided against: an execute (or
                    # edit/approve/mode change) committing between the
                    # re-read above and this write refuses the cancelled
                    # transition instead of being overwritten by it.
                    expected_workflow=identity,
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            except SessionReplacedError:
                return _session_replaced_response()
            except ValueError:
                return _session_not_found_response()
            if not committed:
                if (
                    refusal := await _incarnation_refusal(
                        hub, session_id, principal_id, incarnation
                    )
                ) is not None:
                    return refusal
                fresh = await hub.get_session_workflow(session_id)
                if (
                    refusal := await _incarnation_refusal(
                        hub, session_id, principal_id, incarnation
                    )
                ) is not None:
                    return refusal
                fresh_plan = _normalize_plan_payload(fresh.get("active_plan"))
                fresh_task = _normalize_task_payload(fresh.get("active_task"))
                fresh_running = fresh_plan is not None and (
                    fresh_plan.get("status") == "running"
                    or (fresh_task is not None and fresh_task.get("status") == "running")
                )
                fresh_task_id = fresh_task.get("task_id") if fresh_task is not None else None
                if (
                    fresh_plan is not None
                    and fresh_plan.get("plan_id") == requested_plan_id
                    and fresh_running
                    and (not running or fresh_task_id != task_id)
                ):
                    return await record_unconfirmed(
                        "execution_started_during_cancel",
                        fresh_task_id if isinstance(fresh_task_id, str) else None,
                    )
                return error_response(
                    status=409,
                    message="Состояние плана изменилось, повторите отмену.",
                    error_type="invalid_request_error",
                    code="plan_state_conflict",
                    details={"workflow": fresh},
                )
            if isinstance(checkpoint_id, str):
                # Пауза canonical loop (E01-T06) хранится отдельно от MWV.
                get_plan_loop_checkpoints(request.app).take(checkpoint_id)
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            updated = await hub.get_session_workflow(session_id)
            if (
                refusal := await _incarnation_refusal(hub, session_id, principal_id, incarnation)
            ) is not None:
                return refusal
            return _plan_cancel_response(session_id=session_id, workflow=updated, cancelled=True)
        finally:
            lock.release()

    if not running:
        result = await settle_under_agent_lock(signal_delivered=False)
        assert isinstance(result, web.Response)
        return result
    if task_id is None:
        # Plan claims running but no task exists to signal or settle.
        return await record_unconfirmed("execution_not_active")
    for _attempt in range(3):
        # Signal atomically with the incarnation check under the
        # hub lock (import takes the same lock; the registry signal
        # is synchronous): a successor's execution registered under
        # the same scope/task id is never signalled by this stale
        # cancel.
        try:
            execution, delivered = await hub.run_if_incarnation_current(
                session_id,
                principal_id,
                incarnation,
                lambda: (
                    registry.execution_for(scope, task_id),
                    registry.request_cancel(scope, task_id),
                ),
            )
        except SessionReplacedError:
            return _session_replaced_response()
        except KeyError:
            return _session_not_found_response()
        if delivered and execution is not None:
            try:
                await asyncio.wait_for(
                    execution.finished.wait(),
                    timeout=PLAN_CANCEL_SETTLEMENT_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                return await record_unconfirmed("settlement_timeout")
            result = await settle_under_agent_lock(signal_delivered=True)
        elif delivered:
            # Signal claimed delivered but no execution handle to
            # wait on: settlement cannot be proven.
            return await record_unconfirmed("execution_not_active")
        else:
            result = await settle_under_agent_lock(signal_delivered=False)
        if isinstance(result, web.Response):
            return result
        # "retry": a matching execution registered meanwhile; loop
        # signals it and waits for its settlement.
    return await record_unconfirmed("settlement_timeout")
