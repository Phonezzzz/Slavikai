from __future__ import annotations

import asyncio
import json
import logging
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Literal, cast

from aiohttp import web

from core.agent_computer import execute_local_commit
from core.approval_policy import ApprovalRequired
from core.auto_preset import reject_stored_pause
from core.decision.session_end import is_session_end_decision
from core.desktop_policy import (
    DesktopApprovalCapacityError,
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyStore,
    RuleSource,
)
from core.managed_workspace import ManagedWorkspacePool
from core.task_run_storage import TaskRunStore
from server.agent_provider import ScopedAgentProvider
from server.http.common.ask_approval_binding import ask_binding_payload, reject_bound_ask
from server.http.common.auth import (
    _owner_principal_id,
    _request_principal_id,
    _require_owner,
    _session_not_found_response,
)
from server.http.common.idempotency import fingerprint_json_payload
from server.http.common.json_body import json_object_or_error
from server.http.common.json_numbers import is_json_int
from server.http.common.key_delegation import ProviderKeyDelegationRequired
from server.http.common.manual_terminal import run_manual_desktop_terminal
from server.http.common.mode_transitions import build_mode_transitions
from server.http.common.plan_quota import (
    PLAN_QUOTA_LOCKED_CODE,
    PLAN_QUOTA_LOCKED_MESSAGE,
    plan_quota_is_locked,
    plan_quota_locked_details,
    plan_quota_locked_response,
)
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import AgentProtocol, ApprovalStoreCapacityError
from server.http.common.session_end import resolve_session_end
from server.http.common.workflow_runtime import get_plan_loop_checkpoints
from server.http.common.workspace_git import (
    GitMutationService,
    git_commit,
    git_stage,
    git_unstage,
    parse_git_operation_paths,
)
from server.http.common.workspace_target import ExpectedWorkspaceTarget, verify_target
from server.http.handlers.ui_chat import (
    _drain_auto_progress,
    handle_ui_approval_continue,
    handle_ui_send_resume,
)
from server.http_api import (
    MAX_CONTENT_CHARS,
    PROJECT_ROOT,
    UI_DECISION_RESPONSES,
    _agent_lock_for_request,
    _agent_scope,
    _apply_agent_runtime_state,
    _clone_github_repository,
    _compile_plan_to_task_packet,
    _decision_categories,
    _decision_mismatch_response,
    _decision_type_value,
    _decision_with_status,
    _ensure_session_owned,
    _index_imported_project,
    _key_access_for_request,
    _load_effective_session_security,
    _normalize_auto_state,
    _normalize_json_value,
    _normalize_mode_value,
    _normalize_plan_payload,
    _normalize_policy_profile,
    _normalize_task_payload,
    _normalize_ui_decision,
    _parse_github_import_args,
    _plan_apply_edit_operation,
    _plan_mark_step,
    _plan_revision_value,
    _plan_with_status,
    _principal_workspace_root,
    _provider_key_handle,
    _resolve_agent,
    _resolve_github_target,
    _resolve_provider_api_key,
    _resolve_workspace_root_candidate,
    _run_plan_runner,
    _serialize_approval_request,
    _serialize_task_packet_payload,
    _set_current_plan_step_status,
    _task_with_status,
    _utc_now_iso,
    _workspace_root_for_session,
)
from server.metrics import increment_metric
from server.observability import correlation_fields, log_event
from server.principal_storage import principal_storage_paths
from server.ui_hub import SessionReplacedError, workflow_identity_fields
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.task_run import RunScope, RunState
from shared.workspace_binding import WorkspaceUnavailable
from tools.workspace_tools import set_workspace_root as set_runtime_workspace_root

_log = logging.getLogger(__name__)


class _IncarnationRefusal(Exception):
    """Typed refusal: the answered session was replaced meanwhile.

    Raised at incarnation-bound commit points and rechecks inside
    the decision handler, caught at its edge: a same-principal
    successor answers 409 session_replaced, a foreign or absent
    one 404 session_not_found (no existence oracle, no successor
    decision/workflow in the answer), and nothing of the
    successor was mutated or started by the stale answer.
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


def _decision_state_body(
    workflow: dict[str, JSONValue],
    normalized: dict[str, JSONValue] | None,
    resolved_status: str,
    resume_payload_response: dict[str, JSONValue] | None,
) -> dict[str, JSONValue]:
    return {
        "ok": True,
        "decision": normalized,
        "status": resolved_status,
        "resume_started": False,
        "already_resolved": resolved_status in {"resolved", "rejected"},
        "resume": resume_payload_response,
        "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
        "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
        "active_task": _normalize_task_payload(workflow.get("active_task")),
        "auto_state": _normalize_auto_state(workflow.get("auto_state")),
        "run_stop": workflow.get("run_stop"),
        "plan_cancel": workflow.get("plan_cancel"),
        "active_generation": workflow.get("active_generation"),
        "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
        "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
        "mode_transitions": _mode_transitions_payload(workflow),
    }


class _AgentCallGateway:
    """Bridges agent.call_tool() to the call(ToolRequest) interface for execute_local_commit."""

    def __init__(self, agent: AgentProtocol) -> None:
        self._agent = agent

    def call(self, request: ToolRequest) -> ToolResult:
        return self._agent.call_tool(request.name, dict(request.args))


def _mode_transitions_payload(workflow: dict[str, JSONValue]) -> dict[str, JSONValue]:
    current_mode = _normalize_mode_value(workflow.get("mode"), default="ask")
    active_plan = _normalize_plan_payload(workflow.get("active_plan"))
    active_task = _normalize_task_payload(workflow.get("active_task"))
    auto_state = _normalize_auto_state(workflow.get("auto_state"))
    return build_mode_transitions(
        current_mode=current_mode,
        active_plan=active_plan,
        active_task=active_task,
        auto_state=auto_state,
    )


def _normalize_message_lane(value: object) -> Literal["chat", "workspace"]:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "workspace":
            return "workspace"
    return "chat"


def _ticketed_git_packet(resume_payload: dict[str, JSONValue]) -> bool:
    # A qualified packet remains one-shot even after the in-memory service
    # disappears or restarts. A null ticket belongs only to the compatible
    # unqualified legacy path; a malformed non-null ticket cannot downgrade.
    return resume_payload.get("git_ticket") is not None or "expected_target" in resume_payload


def _decision_is_expired(decision: dict[str, JSONValue]) -> bool:
    expires_at_raw = decision.get("expires_at")
    if not isinstance(expires_at_raw, str) or not expires_at_raw.strip():
        return False
    try:
        normalized = expires_at_raw.replace("Z", "+00:00")
        expires_at = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    else:
        expires_at = expires_at.astimezone(UTC)
    return datetime.now(UTC) >= expires_at


async def _trace_desktop_approval_choice(
    request: web.Request,
    *,
    session_id: str,
    choice: str,
    scope: DesktopApprovalScope,
) -> None:
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    agent = await provider.get_existing_for_current_task(_agent_scope(request, session_id))
    if agent is None:
        return
    tracer = getattr(agent, "tracer", None)
    log = getattr(tracer, "log", None)
    if not callable(log):
        return
    log(
        "desktop_approval_decision",
        choice,
        {
            "session_id": session_id,
            "choice": choice,
            "scope": scope.to_dict(),
        },
    )


def _claimed_approval_rejection_response(run_id: str) -> web.Response:
    return error_response(
        status=409,
        message="Не удалось отозвать согласование: пауза уже продолжена активным Run.",
        error_type="server_error",
        code="approval_rejection_failed",
        details={
            "reason_code": "resume_already_claimed",
            "run_id": run_id,
        },
    )


async def handle_ui_decision_respond(request: web.Request) -> web.Response:
    request_cancellation = asyncio.Event()
    owned_session: asyncio.Future[tuple[str, str, str]] = asyncio.get_running_loop().create_future()
    operation = asyncio.create_task(
        _complete_ui_decision(request, request_cancellation, owned_session)
    )
    try:
        return await asyncio.shield(operation)
    except _IncarnationRefusal as refusal:
        return refusal.response
    except asyncio.CancelledError:
        request_cancellation.set()
        if owned_session.done():
            # The teardown cancel binds to the incarnation whose
            # decision was being answered: a successor installed
            # meanwhile keeps its generation -- the token commit
            # shares the hub/registry lock section with the
            # incarnation check, exactly like chat cancel.
            session_id, principal_id, incarnation = owned_session.result()
            registry = request.app["chat_cancellation_registry"]
            try:
                outcome = await request.app["ui_hub"].run_if_incarnation_current(
                    session_id,
                    principal_id,
                    incarnation,
                    lambda: registry.request_cancel_now(session_id),
                )
            except (SessionReplacedError, KeyError):
                outcome = None
            stream_id = getattr(outcome, "stream_id", None)
            if isinstance(stream_id, str):
                await registry.request_cancel(session_id, expected_stream_id=stream_id)
        else:
            operation.cancel()
        try:
            while not operation.done():
                try:
                    await asyncio.shield(operation)
                except asyncio.CancelledError:
                    continue
            try:
                operation.result()
            except _IncarnationRefusal:
                pass
        finally:
            raise


async def _complete_ui_decision(
    request: web.Request,
    request_cancellation: asyncio.Event,
    owned_session: asyncio.Future[tuple[str, str, str]],
) -> web.Response:
    hub = request.app["ui_hub"]
    session_store = request.app["session_store"]

    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    allowed_keys = {"session_id", "decision_id", "choice", "edited_action", "edited_plan"}
    forbidden_keys = sorted(
        {str(key).strip() for key in payload if str(key).strip() not in allowed_keys}
    )
    if forbidden_keys:
        return error_response(
            status=400,
            message=(
                "Допустимы session_id, decision_id, choice, edited_action, edited_plan. "
                f"Запрещённые поля: {', '.join(forbidden_keys)}."
            ),
            error_type="invalid_request_error",
            code="invalid_request_error",
            details={"forbidden_fields": forbidden_keys},
        )

    session_id_raw = payload.get("session_id")
    decision_id_raw = payload.get("decision_id")
    choice_raw = payload.get("choice")
    if not isinstance(session_id_raw, str) or not session_id_raw.strip():
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(decision_id_raw, str) or not decision_id_raw.strip():
        return error_response(
            status=400,
            message="decision_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(choice_raw, str) or choice_raw not in UI_DECISION_RESPONSES:
        return error_response(
            status=400,
            message=f"choice должен быть одним из: {', '.join(sorted(UI_DECISION_RESPONSES))}.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    session_id = session_id_raw.strip()
    agent_lock = _agent_lock_for_request(request, session_id)
    decision_id = decision_id_raw.strip()
    choice = choice_raw
    edited_action_raw = payload.get("edited_action")
    edited_plan_raw = payload.get("edited_plan")
    if edited_action_raw is not None and not isinstance(edited_action_raw, dict):
        return error_response(
            status=400,
            message="edited_action должен быть объектом или null.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if edited_plan_raw is not None and not isinstance(edited_plan_raw, dict):
        return error_response(
            status=400,
            message="edited_plan должен быть объектом или null.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    edited_action = edited_action_raw if isinstance(edited_action_raw, dict) else None
    edited_plan = edited_plan_raw if isinstance(edited_plan_raw, dict) else None
    ownership_error = await _ensure_session_owned(request, hub, session_id)
    if ownership_error is not None:
        return ownership_error
    # Bind the answer to the incarnation ownership just verified.
    # The session id alone does not name an incarnation: import
    # replace/merge-overwrite (which takes no agent lock) can
    # install a successor carrying an identical decision copy in
    # any await window below, and every CAS here compares only
    # decision id/status or plan identity, which the copy passes.
    # All hub mutations below therefore verify
    # principal+incarnation atomically under the hub lock, and
    # external effects/delegates recheck it at admission: a
    # same-principal successor refuses 409 session_replaced, a
    # foreign or absent one 404 session_not_found, and the stale
    # answer mutates and starts nothing of the successor.
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return _session_not_found_response()
    owned_session.set_result((session_id, principal_id, incarnation))

    async def _recheck() -> None:
        current = await hub.capture_owned_session_incarnation(session_id, principal_id)
        if current is None:
            raise _IncarnationRefusal(_session_not_found_response())
        if current != incarnation:
            raise _IncarnationRefusal(_session_replaced_response())

    async def _transition(
        *, expected_status: str, next_decision: dict[str, JSONValue]
    ) -> tuple[bool, dict[str, JSONValue] | None]:
        try:
            updated, latest = await hub.transition_session_decision(
                session_id,
                expected_id=decision_id,
                expected_status=expected_status,
                next_decision=next_decision,
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
        except SessionReplacedError:
            raise _IncarnationRefusal(_session_replaced_response()) from None
        if not updated and latest is None:
            # Foreign/absent successor: missing, no decision leak.
            raise _IncarnationRefusal(_session_not_found_response())
        return updated, latest

    async def _bound(awaitable: Any) -> Any:
        """Await an incarnation-bound hub mutation, typed refusal."""
        try:
            return await awaitable
        except SessionReplacedError:
            raise _IncarnationRefusal(_session_replaced_response()) from None
        except KeyError:
            raise _IncarnationRefusal(_session_not_found_response()) from None
        except ValueError as exc:
            if str(exc) == "session_not_found":
                raise _IncarnationRefusal(_session_not_found_response()) from None
            raise

    async def _safe_workflow() -> dict[str, JSONValue]:
        """Workflow for a response body, or {} once replaced.

        Used after an effect already committed on the captured
        incarnation: the answer keeps its committed result but
        never lends the successor workflow to the body.
        """
        try:
            await _recheck()
            workflow: dict[str, JSONValue] = await hub.get_session_workflow(session_id)
            await _recheck()
        except _IncarnationRefusal:
            return {}
        return workflow

    async def _finish_auto_reject(
        store: TaskRunStore, run_id: str, payload: dict[str, JSONValue]
    ) -> web.Response | None:
        """Settle durable ownership before local or legacy cancellation is visible."""
        scope = RunScope(principal_id, session_id)
        identity = payload.get("continuation_id")
        if not isinstance(identity, str) or not identity:
            return error_response(
                status=409,
                message="Auto pause identity is missing.",
                error_type="conflict_error",
                code="approval_rejection_failed",
            )
        async with agent_lock:
            await _recheck()
            try:
                settled = await asyncio.to_thread(store.settle_rejected_auto_pause, scope, run_id)
                operating = await asyncio.to_thread(store.run_state, scope, run_id)
                pause = operating.continuation
                if (
                    settled.state != RunState.ABORTED
                    or operating.outcome is None
                    or operating.outcome.phase != "terminal"
                    or operating.outcome.terminal_reason != "cancelled"
                    or pause is None
                    or not pause.run_id
                ):
                    raise ValueError("Cancellation settlement is not confirmed")
            except Exception:  # noqa: BLE001 - unsettled STOP/claimed/storage is never cancellation
                return error_response(
                    status=409,
                    message="Не удалось подтвердить остановку запуска.",
                    error_type="server_error",
                    code="approval_rejection_failed",
                )
            await _recheck()
            try:
                applied = await _bound(
                    hub.settle_rejected_auto_workflow(
                        session_id,
                        decision_id=decision_id,
                        durable_run_id=run_id,
                        legacy_run_id=pause.run_id,
                        continuation_id=identity,
                        principal_id=principal_id,
                        expected_incarnation=incarnation,
                    )
                )
            except _IncarnationRefusal:
                raise
            except Exception:  # noqa: BLE001 - durable result remains; exact retry may reconcile
                applied = False
            if not applied:
                return error_response(
                    status=409,
                    message="Auto workflow changed before settlement.",
                    error_type="conflict_error",
                    code="approval_rejection_failed",
                )
            # Agent cleanup drops only the matching continuation. It is not
            # the projection authority, including after a cold restart.
            await _recheck()
            provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
            agent = await provider.get_existing_for_current_task(_agent_scope(request, session_id))
            await _recheck()
            if agent is not None:
                cancelled = await asyncio.to_thread(agent.cancel_chat_approval, identity)
                if isinstance(cancelled, dict) and (
                    cancelled.get("status") == "already_claimed"
                    or cancelled.get("error_code") == "resume_already_claimed"
                ):
                    return _claimed_approval_rejection_response(run_id)
                # Local progress is already represented by the durable result.
                # Do not publish a late snapshot onto a different Auto run.
                if isinstance(cancelled, dict) and cancelled.get("run_id") == pause.run_id:
                    drain = getattr(agent, "drain_auto_progress_events", None)
                    if callable(drain):
                        drain()
        return None

    async def _read_decision_checked() -> dict[str, JSONValue] | None:
        """Decision snapshot sandwich-checked against replacement.

        A successor installed between a safe-workflow/snapshot
        check and this read would otherwise lend its decision
        packet to the stale answer; the recheck after the read
        refuses typed instead.
        """
        await _recheck()
        decision: dict[str, JSONValue] | None = await hub.get_session_decision(session_id)
        await _recheck()
        return decision

    async def _safe_decision(
        fallback: dict[str, JSONValue] | None,
    ) -> dict[str, JSONValue] | None:
        try:
            return _normalize_ui_decision(await _read_decision_checked(), session_id=session_id)
        except _IncarnationRefusal:
            return fallback

    async def _safe_snapshot() -> tuple[dict[str, JSONValue], list[Any], Any]:
        """(workflow, messages, output) or empties once replaced."""
        try:
            await _recheck()
            workflow: dict[str, JSONValue] = await hub.get_session_workflow(session_id)
            messages = await hub.get_messages(session_id, lane="chat")
            output = await hub.get_session_output(session_id)
            await _recheck()
        except _IncarnationRefusal:
            return {}, [], None
        return workflow, messages, output

    if choice == "always_allow":
        owner_error = _require_owner(request)
        if owner_error is not None:
            return owner_error

    current_decision = _normalize_ui_decision(
        await hub.get_session_decision(session_id),
        session_id=session_id,
    )
    # The snapshot may already be a successor copy installed after
    # the capture: refuse typed before any answer embeds it.
    await _recheck()
    if current_decision is None:
        return error_response(
            status=404,
            message="Pending decision not found.",
            error_type="invalid_request_error",
            code="decision_not_found",
        )
    current_id = current_decision.get("id")
    if not isinstance(current_id, str) or current_id != decision_id:
        return _decision_mismatch_response(
            expected_id=decision_id,
            actual_decision=current_decision,
        )
    current_status = current_decision.get("status")
    if current_status == "pending" and _decision_is_expired(current_decision):
        expired = _decision_with_status(current_decision, status="expired", resolved=True)
        _, latest_expired = await _transition(expected_status="pending", next_decision=expired)
        normalized_expired = _normalize_ui_decision(latest_expired, session_id=session_id)
        return error_response(
            status=410,
            message="Decision packet протух и больше не может быть применён.",
            error_type="invalid_request_error",
            code="decision_expired",
            details={"decision": normalized_expired},
        )
    if current_status != "pending":
        status_value = current_status if isinstance(current_status, str) else "unknown"
        if status_value == "expired":
            # Истёкший decision отвечает одинаково, кто бы ни выполнил
            # переход: ленивый путь выше, hub по сроку expires_at (E02-T04)
            # или GET сессии.
            return error_response(
                status=410,
                message="Decision packet протух и больше не может быть применён.",
                error_type="invalid_request_error",
                code="decision_expired",
                details={"decision": current_decision},
            )
        if status_value in {"resolved", "rejected"}:
            if status_value == "rejected" and choice == "reject":
                retry_context_raw = current_decision.get("context")
                retry_context = retry_context_raw if isinstance(retry_context_raw, dict) else {}
                retry_source_raw = retry_context.get("source_endpoint")
                retry_source = retry_source_raw if isinstance(retry_source_raw, str) else ""
                retry_payload_raw = retry_context.get("resume_payload")
                retry_payload = retry_payload_raw if isinstance(retry_payload_raw, dict) else {}
                if ask_binding_payload(current_decision) is not None:
                    async with agent_lock:
                        rejected_ask = await reject_bound_ask(
                            request,
                            hub=hub,
                            scope=RunScope(principal_id, session_id),
                            incarnation=incarnation,
                            decision=current_decision,
                        )
                    if isinstance(rejected_ask, web.Response):
                        return rejected_ask
                    return json_response(
                        _decision_state_body(await _safe_workflow(), rejected_ask, "rejected", None)
                    )
                retry_run_raw = retry_payload.get("durable_run_id")
                retry_run_id = (
                    retry_run_raw.strip()
                    if isinstance(retry_run_raw, str) and retry_run_raw.strip()
                    else ""
                )
                if retry_run_id and retry_source in {"chat.tool_continue", "auto.run"}:
                    retry_store = request.app.get("task_run_store")
                    if retry_store is None:
                        return error_response(
                            status=409,
                            message="Не удалось отозвать согласование.",
                            error_type="server_error",
                            code="approval_rejection_failed",
                        )
                    retry_scope = _agent_scope(request, session_id)
                    await _recheck()
                    try:
                        async with agent_lock:
                            await _recheck()
                            retry_result = await asyncio.to_thread(
                                reject_stored_pause,
                                retry_store,
                                RunScope(retry_scope.principal_id, session_id),
                                retry_run_id,
                            )
                    except _IncarnationRefusal:
                        raise
                    except Exception:  # noqa: BLE001 - no success with an active grant
                        log_event(
                            _log,
                            logging.WARNING,
                            "decision.pause_rejection_failed",
                            "Stored pause rejection retry failed",
                            component="decision",
                            state="failed",
                            reason_code="stored_pause_retry_failed",
                            exc_info=True,
                            **correlation_fields(session_id=session_id, run_id=retry_run_id),
                        )
                        return error_response(
                            status=409,
                            message="Не удалось отозвать согласование.",
                            error_type="server_error",
                            code="approval_rejection_failed",
                        )
                    if retry_result == "claimed":
                        return _claimed_approval_rejection_response(retry_run_id)
                    if (
                        retry_source == "chat.tool_continue"
                        and retry_payload.get("execution_mode") == "auto"
                        and _decision_type_value(current_decision) == "tool_approval"
                    ):
                        refusal = await _finish_auto_reject(
                            retry_store, retry_run_id, retry_payload
                        )
                        if refusal is not None:
                            return refusal
                    normalized_retry = _normalize_ui_decision(
                        current_decision, session_id=session_id
                    )
                    retry_workflow = await _safe_workflow()
                    return json_response(
                        _decision_state_body(
                            retry_workflow,
                            normalized_retry if normalized_retry is not None else current_decision,
                            "rejected",
                            None,
                        )
                    )
            return error_response(
                status=409,
                message="Decision уже завершён и не может быть выполнен повторно.",
                error_type="invalid_request_error",
                code="decision_already_resolved",
                details={"decision_status": status_value},
            )
        return error_response(
            status=409,
            message="Decision не находится в pending состоянии.",
            error_type="invalid_request_error",
            code="decision_not_pending",
            details={"decision_status": status_value},
        )
    decision_type = _decision_type_value(current_decision)
    generic_decision_choices = {
        "ask_user",
        "proceed_safe",
        "retry",
        "abort",
        "select_skill",
        "adjust_threshold",
        "create_candidate",
    }
    effective_choice = choice
    tool_source_endpoint = ""
    ticketed_git_packet = False
    if decision_type == "tool_approval":
        context_raw = current_decision.get("context")
        context = context_raw if isinstance(context_raw, dict) else {}
        source_endpoint_raw = context.get("source_endpoint")
        tool_source_endpoint = source_endpoint_raw if isinstance(source_endpoint_raw, str) else ""
        resume_raw = context.get("resume_payload")
        if tool_source_endpoint == "workspace.git" and isinstance(resume_raw, dict):
            ticketed_git_packet = _ticketed_git_packet(resume_raw)
        if tool_source_endpoint == "workspace.tool" and not _decision_categories(current_decision):
            return error_response(
                status=404,
                message="Pending decision not found.",
                error_type="invalid_request_error",
                code="decision_not_found",
            )
    if decision_type == "plan_execute":
        if choice not in {"approve_once", "edit_plan", "reject"}:
            return error_response(
                status=400,
                message="Для plan_execute доступны approve_once|edit_plan|reject.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    elif decision_type == "end_session":
        if choice not in {"confirm", "reject", "abort"}:
            return error_response(
                status=400,
                message="Для завершения сессии доступны confirm|reject|abort.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    elif decision_type == "memory_save":
        if choice not in {"confirm", "edit_and_confirm", "reject"}:
            return error_response(
                status=400,
                message="Для memory_save доступны confirm|edit_and_confirm|reject.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if choice == "edit_and_confirm" and edited_action is None:
            return error_response(
                status=400,
                message="edit_and_confirm требует edited_action.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if choice == "edit_and_confirm" and edited_action is not None:
            edited_text_raw = edited_action.get("text")
            if isinstance(edited_text_raw, str) and len(edited_text_raw) > MAX_CONTENT_CHARS:
                return error_response(
                    status=413,
                    message=(f"edited_action.text превышает лимит {MAX_CONTENT_CHARS} символов."),
                    error_type="invalid_request_error",
                    code="payload_too_large",
                )
    elif decision_type == "tool_approval":
        if choice in {"edit_plan"}:
            return error_response(
                status=400,
                message="edit_plan доступен только для plan_execute decision.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if choice not in {
            "approve_once",
            "approve_session",
            "always_allow",
            "edit_and_approve",
            "reject",
        }:
            return error_response(
                status=400,
                message=(
                    "Для tool decision доступны "
                    "approve_once|approve_session|always_allow|edit_and_approve|reject."
                ),
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    elif decision_type == "user_auth":
        # E02-T04: «Готово» (confirm), явный повтор входа (retry) или отмена.
        if choice not in {"confirm", "retry", "reject"}:
            return error_response(
                status=400,
                message="Для user_auth доступны confirm|retry|reject.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    elif decision_type == "computer_commit":
        if choice not in {"approve_once", "reject"}:
            return error_response(
                status=400,
                message="Для computer_commit доступны approve_once|reject.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    else:
        if choice == "reject":
            effective_choice = "abort"
        if effective_choice not in generic_decision_choices:
            return error_response(
                status=400,
                message=(
                    "Для agent_decision доступны "
                    "ask_user|proceed_safe|retry|abort|select_skill|adjust_threshold|create_candidate."
                ),
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    if (
        tool_source_endpoint in {"chat.send", "workspace.send", "chat.tool_continue"}
        and choice == "edit_and_approve"
    ):
        return error_response(
            status=400,
            message="Редактирование tool call при повторном chat send не поддерживается.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if tool_source_endpoint == "chat.run_root":
        if choice == "approve_session":
            return error_response(
                status=400,
                message="approve_session не поддерживается для chat.run_root.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if choice not in {"approve_once", "reject"}:
            return error_response(
                status=400,
                message="Для chat.run_root доступны approve_once|reject.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    if (
        tool_source_endpoint == "workspace.git"
        and (
            ticketed_git_packet
            or isinstance(request.app.get("workspace_git_mutations"), GitMutationService)
        )
        and choice not in {"approve_once", "reject"}
    ):
        return error_response(
            status=400,
            message="Git operation approval is one-time and cannot be edited or broadened.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if tool_source_endpoint == "chat.run_missing_file" and choice not in {"approve_once", "reject"}:
        return error_response(
            status=400,
            message="Для chat.run_missing_file доступны approve_once|reject.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if tool_source_endpoint == "plan.execute_runner":
        if choice == "edit_and_approve":
            return error_response(
                status=400,
                message="edit_and_approve не поддерживается для plan.execute_runner.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        if choice not in {"approve_once", "approve_session", "reject"}:
            return error_response(
                status=400,
                message="Для plan.execute_runner доступны approve_once|approve_session|reject.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )

    async def _resolve_tool_decision() -> dict[str, JSONValue]:
        context_raw = current_decision.get("context")
        context = context_raw if isinstance(context_raw, dict) else {}
        source_endpoint_raw = context.get("source_endpoint")
        source_endpoint = source_endpoint_raw if isinstance(source_endpoint_raw, str) else ""
        resume_payload_raw = context.get("resume_payload")
        resume_payload = resume_payload_raw if isinstance(resume_payload_raw, dict) else {}

        required_categories = _decision_categories(current_decision)
        git_service = request.app.get("workspace_git_mutations")
        qualified_git = source_endpoint == "workspace.git" and (
            _ticketed_git_packet(resume_payload) or isinstance(git_service, GitMutationService)
        )
        if qualified_git:
            # Never grant a session category or Desktop rule for a one-use
            # Git packet, even when the service vanished after outer validation.
            if _require_owner(request) is not None or choice != "approve_once":
                return {
                    "ok": False,
                    "error": "git_approval_scope_changed",
                    "source_endpoint": source_endpoint,
                }
            if not isinstance(git_service, GitMutationService):
                return {
                    "ok": False,
                    "error": "git_mutation_unavailable",
                    "source_endpoint": source_endpoint,
                }
        proposed_raw = current_decision.get("proposed_action")
        proposed = proposed_raw if isinstance(proposed_raw, dict) else {}
        scope_raw = proposed.get("scope")
        desktop_scope: DesktopApprovalScope | None = None
        if isinstance(scope_raw, dict):
            try:
                desktop_scope = DesktopApprovalScope.from_dict(scope_raw)
            except ValueError:
                return {
                    "ok": False,
                    "error": "invalid_desktop_approval_scope",
                    "source_endpoint": source_endpoint,
                }
        manual_terminal = (
            source_endpoint == "workspace.tool"
            and resume_payload.get("tool_name") == "desktop_shell"
        )
        bound_diagnostic = (
            source_endpoint == "workspace.tool"
            and resume_payload.get("tool_name") == "workspace_terminal_run"
            and "expected_target" in resume_payload
        )
        if bound_diagnostic and (_require_owner(request) is not None or choice != "approve_once"):
            return {
                "ok": False,
                "error": "workspace_target_changed",
                "source_endpoint": source_endpoint,
            }

        if manual_terminal and (
            _require_owner(request) is not None
            or choice not in {"approve_once", "approve_session"}
            or desktop_scope is None
        ):
            return {
                "ok": False,
                "error": "desktop_terminal_approval_context_changed",
                "source_endpoint": source_endpoint,
            }
        if choice == "always_allow" and desktop_scope is None:
            return {
                "ok": False,
                "error": "always_allow requires a scoped Desktop approval.",
                "source_endpoint": source_endpoint,
            }
        if (
            choice == "always_allow"
            and desktop_scope is not None
            and not desktop_scope.supports_persistent_allow
        ):
            return {
                "ok": False,
                "error": "always_allow is not permitted for command-based Desktop scopes.",
                "source_endpoint": source_endpoint,
            }
        if source_endpoint == "chat.tool_continue":
            await _recheck()
            if desktop_scope is not None:
                await _trace_desktop_approval_choice(
                    request,
                    session_id=session_id,
                    choice=choice,
                    scope=desktop_scope,
                )
                await _recheck()
            return await handle_ui_approval_continue(
                request,
                session_id=session_id,
                resume_payload={str(key): value for key, value in resume_payload.items()},
                desktop_scope=desktop_scope,
                choice=choice,
                request_cancellation=request_cancellation,
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
        if source_endpoint in {"chat.send", "workspace.send", "auto.run"}:
            return {
                "ok": False,
                "error": "approval_continuation_unavailable",
                "resume_started": False,
            }

        if source_endpoint == "plan.execute_runner":
            workflow = await hub.get_session_workflow(session_id)
            current_plan = _normalize_plan_payload(workflow.get("active_plan"))
            current_task = _normalize_task_payload(workflow.get("active_task"))
            plan_id_raw = resume_payload.get("plan_id")
            task_id_raw = resume_payload.get("task_id")
            if current_plan is None or current_task is None:
                return {
                    "ok": False,
                    "error": "plan_state_conflict",
                    "source_endpoint": source_endpoint,
                }
            if (
                not isinstance(plan_id_raw, str)
                or not plan_id_raw.strip()
                or current_plan.get("plan_id") != plan_id_raw
            ):
                return {
                    "ok": False,
                    "error": "plan_state_conflict",
                    "source_endpoint": source_endpoint,
                }
            if (
                not isinstance(task_id_raw, str)
                or not task_id_raw.strip()
                or current_task.get("task_id") != task_id_raw
            ):
                return {
                    "ok": False,
                    "error": "task_already_running",
                    "source_endpoint": source_endpoint,
                }
            checkpoint_id = resume_payload.get("checkpoint_id")
            if not isinstance(checkpoint_id, str) or not checkpoint_id:
                return {
                    "ok": False,
                    "error": "approval_continuation_unavailable",
                    "resume_started": False,
                }
            runner_config = await request.app["runtime_model_resolver"].resolve_main(session_id)
            if runner_config is not None and await plan_quota_is_locked(
                hub, principal_id, runner_config.provider
            ):
                return {
                    "ok": False,
                    "error": PLAN_QUOTA_LOCKED_CODE,
                    "details": plan_quota_locked_details(runner_config.provider),
                    "source_endpoint": source_endpoint,
                    "resume_started": False,
                }
            await _recheck()
            started = await _run_plan_runner(
                app=request.app,
                session_id=session_id,
                plan_id=plan_id_raw,
                task_id=task_id_raw,
                resume_checkpoint_id=checkpoint_id,
                cancellation_token=request_cancellation,
                session_categories=set(required_categories)
                if choice == "approve_session"
                else None,
            )
            return {
                "ok": started,
                "source_endpoint": source_endpoint,
                "error": None if started else "approval_continuation_unavailable",
                "resume_started": started,
            }

        try:
            if manual_terminal or qualified_git:
                # A manual Desktop grant follows revalidation below; a Git
                # packet is authorized only via its original one-use ticket.
                pass
            elif desktop_scope is not None and choice in {
                "approve_once",
                "approve_session",
                "always_allow",
                "edit_and_approve",
            }:
                await _recheck()
                if choice == "always_allow":
                    persistent_store: DesktopPolicyStore = request.app["desktop_policy_store"]
                    rule_principal_id = _request_principal_id(request)
                    if rule_principal_id is None:
                        return {
                            "ok": False,
                            "error": "request_principal_missing",
                            "source_endpoint": source_endpoint,
                        }
                    persistent_store.add_rule(
                        DesktopApprovalRule.create(
                            effect="allow",
                            scope=desktop_scope,
                            source="persistent",
                            description="Approved from Desktop UI",
                            subject_principal_id=rule_principal_id,
                        )
                    )
                else:
                    source: RuleSource = "session" if choice == "approve_session" else "once"
                    await session_store.add_desktop_rule(
                        _agent_scope(request, session_id),
                        DesktopApprovalRule.create(
                            effect="allow",
                            scope=desktop_scope,
                            source=source,
                            description="Approved from Desktop UI",
                        ),
                    )
            elif choice == "approve_session" and required_categories:
                await _recheck()
                await session_store.approve(_agent_scope(request, session_id), required_categories)
        except (ApprovalStoreCapacityError, DesktopApprovalCapacityError):
            increment_metric("request_resource_denials_total", reason="approval_limit")
            return {
                "ok": False,
                "error": "approval_capacity_exceeded",
                "source_endpoint": source_endpoint,
            }
        except ValueError:
            return {
                "ok": False,
                "error": "invalid_desktop_approval_scope",
                "source_endpoint": source_endpoint,
            }
        if desktop_scope is not None:
            await _trace_desktop_approval_choice(
                request,
                session_id=session_id,
                choice=choice,
                scope=desktop_scope,
            )
        approved_categories = await session_store.get_categories(_agent_scope(request, session_id))
        one_call_categories = (
            approved_categories | required_categories
            if choice in {"approve_once", "edit_and_approve"}
            else approved_categories
        )

        if source_endpoint == "workspace.root_select":
            if choice == "edit_and_approve":
                return {
                    "ok": False,
                    "error": "edit_and_approve поддерживается только для workspace.tool.",
                    "source_endpoint": source_endpoint,
                }
            root_raw = resume_payload.get("root_path")
            if not isinstance(root_raw, str) or not root_raw.strip():
                return {
                    "ok": False,
                    "error": "resume_payload.root_path is missing.",
                    "source_endpoint": source_endpoint,
                }
            _, effective_policy = await _load_effective_session_security(
                hub=hub,
                session_id=session_id,
            )
            profile = _normalize_policy_profile(effective_policy.get("profile"))
            try:
                target_root = _resolve_workspace_root_candidate(
                    root_raw.strip(),
                    policy_profile=profile,
                    workspace_root=_principal_workspace_root(
                        _agent_scope(request, session_id).principal_id,
                        _owner_principal_id(request.app["auth_config"]),
                    ),
                )
            except ValueError as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "source_endpoint": source_endpoint,
                }
            async with _agent_lock_for_request(request, session_id):
                await _bound(
                    hub.set_workspace_root(
                        session_id,
                        str(target_root),
                        principal_id=principal_id,
                        expected_incarnation=incarnation,
                    )
                )
            return {
                "ok": True,
                "source_endpoint": source_endpoint,
                "data": {"root_path": str(target_root)},
            }

        if source_endpoint == "project.command":
            source_request_raw = resume_payload.get("source_request")
            if not isinstance(source_request_raw, dict):
                return {
                    "ok": False,
                    "error": "resume_payload.source_request is missing.",
                    "source_endpoint": source_endpoint,
                }
            command_raw = source_request_raw.get("command")
            args_raw = source_request_raw.get("args")
            if not isinstance(command_raw, str) or not command_raw.strip():
                return {
                    "ok": False,
                    "error": "resume_payload.source_request.command is missing.",
                    "source_endpoint": source_endpoint,
                }
            if not isinstance(args_raw, str):
                return {
                    "ok": False,
                    "error": "resume_payload.source_request.args is missing.",
                    "source_endpoint": source_endpoint,
                }
            command = command_raw.strip()
            if command == "github_import":
                try:
                    repo_url, branch = _parse_github_import_args(args_raw)
                except ValueError as exc:
                    return {
                        "ok": False,
                        "error": str(exc),
                        "source_endpoint": source_endpoint,
                    }
                import_principal_id = _agent_scope(request, session_id).principal_id
                owner_principal_id = _owner_principal_id(request.app["auth_config"])
                principal_root = _principal_workspace_root(import_principal_id, owner_principal_id)
                try:
                    target_path, relative_target = _resolve_github_target(
                        repo_url, workspace_root=principal_root
                    )
                except ValueError as exc:
                    return {
                        "ok": False,
                        "error": str(exc),
                        "source_endpoint": source_endpoint,
                    }
                await _recheck()
                cloned, clone_result = await _clone_github_repository(
                    repo_url=repo_url,
                    branch=branch,
                    target_path=target_path,
                )
                index_error_code: str | None = None
                if not cloned:
                    response_text = f"GitHub import failed: {clone_result}"
                else:
                    # Indexing walks the tree and may call the
                    # embeddings provider: keep it off the event loop.
                    indexed, index_result, index_error_code = await asyncio.to_thread(
                        _index_imported_project,
                        relative_target,
                        workspace_root=principal_root,
                        vectors_db_path=principal_storage_paths(
                            principal_id=import_principal_id,
                            owner_principal_id=owner_principal_id,
                            memory_root=PROJECT_ROOT / "memory",
                        ).vectors_db,
                        embeddings_api_key_provider=_provider_key_handle(
                            "openai",
                            access=_key_access_for_request(request),
                            purpose="embeddings",
                        ),
                    )
                    if indexed:
                        response_text = f"GitHub import completed. {index_result}"
                    else:
                        code_suffix = f" [{index_error_code}]" if index_error_code else ""
                        response_text = (
                            f"GitHub import completed (index warning: {index_result}{code_suffix})"
                        )
                assistant_message = hub.create_message(
                    role="assistant",
                    content=response_text,
                )
                await _bound(
                    hub.append_message(
                        session_id,
                        assistant_message,
                        lane="workspace",
                        principal_id=principal_id,
                        expected_incarnation=incarnation,
                    )
                )
                if cloned:
                    async with _agent_lock_for_request(request, session_id):
                        await _bound(
                            hub.set_workspace_root(
                                session_id,
                                str(target_path),
                                principal_id=principal_id,
                                expected_incarnation=incarnation,
                            )
                        )
                return {
                    "ok": cloned,
                    "source_endpoint": source_endpoint,
                    "data": {
                        "command": command,
                        "repo_url": repo_url,
                        "branch": branch,
                        "target_path": str(target_path),
                        "relative_target": relative_target,
                        "result": response_text,
                        "index_error_code": index_error_code,
                        "root_applied": str(target_path) if cloned else None,
                    },
                }
            return {
                "ok": False,
                "error": f"decision_resume_not_supported: project.command '{command}'",
                "source_endpoint": source_endpoint,
            }

        if source_endpoint == "workspace.git":
            operation_raw = resume_payload.get("operation")
            if not isinstance(operation_raw, str) or not operation_raw.strip():
                return {
                    "ok": False,
                    "error": "resume_payload.operation is missing.",
                    "source_endpoint": source_endpoint,
                }
            operation = operation_raw.strip()
            session_root = await _workspace_root_for_session(hub, session_id)
            await _recheck()

            service = request.app.get("workspace_git_mutations")
            if isinstance(service, GitMutationService):
                if _require_owner(request) is not None or not await hub.allows_manual_git_mutation(
                    session_id, principal_id, incarnation, session_root
                ):
                    return {
                        "ok": False,
                        "source_endpoint": source_endpoint,
                        "data": {
                            "operation": operation,
                            "message": "Manual Git policy or root changed.",
                        },
                    }
                ticket = resume_payload.get("git_ticket")
                if not isinstance(ticket, str):
                    return {
                        "ok": False,
                        "source_endpoint": source_endpoint,
                        "data": {"operation": operation, "message": "Git approval has expired."},
                    }
                try:
                    paths, all_flag, message = None, False, None
                    if operation in {"stage", "unstage"}:
                        paths, all_flag = parse_git_operation_paths(
                            resume_payload.get("paths"), resume_payload.get("all")
                        )
                    elif operation == "commit":
                        message_raw = resume_payload.get("message")
                        if not isinstance(message_raw, str):
                            raise ValueError("commit message required")
                        message = message_raw.strip()
                    else:
                        raise ValueError("unsupported Git operation")
                except ValueError:
                    return {
                        "ok": False,
                        "source_endpoint": source_endpoint,
                        "data": {
                            "operation": operation,
                            "message": "Git approval payload invalid.",
                        },
                    }
                if "expected_target" in resume_payload:
                    try:
                        expected = ExpectedWorkspaceTarget.parse(resume_payload["expected_target"])
                    except ValueError:
                        return {
                            "ok": False,
                            "error": "workspace_target_changed",
                            "source_endpoint": source_endpoint,
                        }
                    selection = await hub.capture_owned_workspace_selection(
                        session_id, principal_id
                    )
                    if (
                        selection is None
                        or selection[0] != incarnation
                        or not verify_target(
                            request, expected, session_root, principal_id, session_id, selection
                        )
                    ):
                        return {
                            "ok": False,
                            "error": "workspace_target_changed",
                            "source_endpoint": source_endpoint,
                        }
                ok, msg = service.execute(
                    ticket,
                    session_root,
                    principal_id,
                    session_id,
                    incarnation,
                    operation,
                    paths=paths,
                    all_files=all_flag,
                    message=message,
                )
                return {
                    "ok": ok,
                    "source_endpoint": source_endpoint,
                    "data": {"operation": operation, "message": msg},
                }

            if qualified_git or _ticketed_git_packet(resume_payload):
                # The qualified backend may have disappeared while the
                # decision was waiting on root/ownership/policy reads.
                # Never reinterpret a bound packet through legacy Git stubs.
                return {
                    "ok": False,
                    "error": "git_mutation_unavailable",
                    "source_endpoint": source_endpoint,
                }

            if operation == "stage":
                try:
                    paths, all_flag = parse_git_operation_paths(
                        resume_payload.get("paths"),
                        resume_payload.get("all"),
                    )
                except ValueError as exc:
                    return {"ok": False, "error": str(exc), "source_endpoint": source_endpoint}
                ok, msg = git_stage(session_root, paths, all_files=all_flag)
                return {
                    "ok": ok,
                    "source_endpoint": source_endpoint,
                    "data": {"operation": operation, "message": msg},
                }

            if operation == "unstage":
                try:
                    upaths, uall_flag = parse_git_operation_paths(
                        resume_payload.get("paths"),
                        resume_payload.get("all"),
                    )
                except ValueError as exc:
                    return {"ok": False, "error": str(exc), "source_endpoint": source_endpoint}
                ok, msg = git_unstage(session_root, upaths, all_files=uall_flag)
                return {
                    "ok": ok,
                    "source_endpoint": source_endpoint,
                    "data": {"operation": operation, "message": msg},
                }

            if operation == "commit":
                message_raw = resume_payload.get("message")
                if not isinstance(message_raw, str) or not message_raw.strip():
                    return {
                        "ok": False,
                        "error": "resume_payload.message is missing.",
                        "source_endpoint": source_endpoint,
                    }
                ok, msg = git_commit(session_root, message_raw.strip())
                return {
                    "ok": ok,
                    "source_endpoint": source_endpoint,
                    "data": {"operation": operation, "message": msg},
                }

            return {
                "ok": False,
                "error": f"decision_resume_not_supported: workspace.git '{operation}'",
                "source_endpoint": source_endpoint,
            }

        if source_endpoint != "workspace.tool":
            return {
                "ok": False,
                "error": f"decision_resume_not_supported: {source_endpoint or 'unknown'}",
                "source_endpoint": source_endpoint,
            }

        tool_name_raw = resume_payload.get("tool_name")
        if not isinstance(tool_name_raw, str) or not tool_name_raw.strip():
            return {
                "ok": False,
                "error": "resume_payload.tool_name is missing.",
                "source_endpoint": source_endpoint,
            }
        tool_name = tool_name_raw.strip()
        args_raw = resume_payload.get("args")
        args = args_raw if isinstance(args_raw, dict) else {}
        raw_input_raw = resume_payload.get("raw_input")
        raw_input = raw_input_raw if isinstance(raw_input_raw, str) else f"decision:{tool_name}"

        if choice == "edit_and_approve":
            if edited_action is None:
                return {
                    "ok": False,
                    "error": "edited_action обязателен для edit_and_approve.",
                    "source_endpoint": source_endpoint,
                }
            invalid_edit_keys = sorted({str(key) for key in edited_action if str(key) != "args"})
            if invalid_edit_keys:
                return {
                    "ok": False,
                    "error": (
                        "edit_and_approve может менять только args. "
                        f"Запрещённые поля: {', '.join(invalid_edit_keys)}."
                    ),
                    "source_endpoint": source_endpoint,
                }
            edited_args_raw = edited_action.get("args")
            if edited_args_raw is not None and not isinstance(edited_args_raw, dict):
                return {
                    "ok": False,
                    "error": "edited_action.args должен быть объектом.",
                    "source_endpoint": source_endpoint,
                }
            if isinstance(edited_args_raw, dict):
                args = edited_args_raw

        agent = await _resolve_agent(request, session_id)
        if agent is None:
            return {
                "ok": False,
                "error": "model_not_selected",
                "source_endpoint": source_endpoint,
            }
        async with agent_lock:
            await _recheck()
            session_root = await _workspace_root_for_session(hub, session_id)
            await _recheck()
            set_runtime_workspace_root(session_root)
            try:
                security_snapshot = await _load_effective_session_security(
                    hub=hub, session_id=session_id
                )
                mode, _, _, _ = await _apply_agent_runtime_state(
                    agent=agent,
                    hub=hub,
                    session_id=session_id,
                    security_snapshot=security_snapshot,
                    workspace_root_snapshot=session_root,
                )
                agent.set_session_context(session_id, one_call_categories)
                expected_terminal_target: ExpectedWorkspaceTarget | None = None
                if (
                    tool_name in {"desktop_shell", "workspace_terminal_run"}
                    and "expected_target" in resume_payload
                ):
                    try:
                        expected_terminal_target = ExpectedWorkspaceTarget.parse(
                            resume_payload["expected_target"]
                        )
                    except ValueError:
                        return {
                            "ok": False,
                            "error": "workspace_target_changed",
                            "source_endpoint": source_endpoint,
                        }
                    selection = await hub.capture_owned_workspace_selection(
                        session_id, principal_id
                    )
                    if (
                        selection is None
                        or selection[0] != incarnation
                        or not verify_target(
                            request,
                            expected_terminal_target,
                            session_root,
                            principal_id,
                            session_id,
                            selection,
                        )
                    ):
                        return {
                            "ok": False,
                            "error": "workspace_target_changed",
                            "source_endpoint": source_endpoint,
                        }
                if tool_name == "desktop_shell":
                    if (
                        mode != "desktop"
                        or not security_snapshot[0].get("workspace_run", True)
                        or desktop_scope is None
                        or args.get("cwd") != str(session_root)
                        or choice == "edit_and_approve"
                    ):
                        return {
                            "ok": False,
                            "error": "desktop_terminal_approval_context_changed",
                            "source_endpoint": source_endpoint,
                        }
                    set_policy = getattr(agent, "set_desktop_policy_context", None)
                    if not callable(set_policy):
                        return {
                            "ok": False,
                            "error": "desktop_policy_context_unavailable",
                            "source_endpoint": source_endpoint,
                        }
                    scope = _agent_scope(request, session_id)
                    desktop_rules = await session_store.get_desktop_rules(scope)
                    await _recheck()
                    manual_rule = DesktopApprovalRule.create(
                        effect="allow",
                        scope=desktop_scope,
                        source="session" if choice == "approve_session" else "once",
                        description="Approved Desktop terminal command",
                    )
                    if choice == "approve_session":
                        try:
                            await session_store.add_desktop_rule(scope, manual_rule)
                        except (ApprovalStoreCapacityError, DesktopApprovalCapacityError):
                            return {
                                "ok": False,
                                "error": "approval_capacity_exceeded",
                                "source_endpoint": source_endpoint,
                            }
                    # Once grants never enter persistent/session storage. The
                    # runtime receives them for exactly this call then clears.
                    desktop_rules = [*desktop_rules, manual_rule]
                    await _recheck()
                try:
                    normalized_args = {
                        str(key): _normalize_json_value(value) for key, value in args.items()
                    }
                    if tool_name == "desktop_shell":
                        result = await run_manual_desktop_terminal(
                            request,
                            agent,
                            session_id=session_id,
                            principal_id=principal_id,
                            incarnation=incarnation,
                            args=normalized_args,
                            desktop_rules=desktop_rules,
                            expected_selection=expected_terminal_target.selection
                            if expected_terminal_target is not None
                            else None,
                        )
                    else:
                        binding = (
                            expected_terminal_target.binding(principal_id, session_id)
                            if expected_terminal_target is not None
                            else None
                        )
                        if binding is not None:
                            pool = request.app.get("managed_workspace_pool")
                            try:
                                if not isinstance(pool, ManagedWorkspacePool):
                                    raise WorkspaceUnavailable("managed workspace absent")
                                owner = pool.for_principal(principal_id, create=False)
                                if owner.root != session_root or not pool.owns(principal_id, owner):
                                    raise WorkspaceUnavailable("managed workspace changed")
                                with owner.inspection(binding):
                                    result = agent.call_tool(
                                        tool_name, args=normalized_args, raw_input=raw_input
                                    )
                            except WorkspaceUnavailable:
                                return {
                                    "ok": False,
                                    "error": "workspace_target_changed",
                                    "source_endpoint": source_endpoint,
                                }
                        else:
                            result = agent.call_tool(
                                tool_name,
                                args=normalized_args,
                                raw_input=raw_input,
                            )
                except ApprovalRequired as exc:
                    approval_payload = _serialize_approval_request(exc.request)
                    return {
                        "ok": False,
                        "error": "approval_required",
                        "approval_request": approval_payload,
                        "source_endpoint": source_endpoint,
                        "tool_name": tool_name,
                    }
            finally:
                if tool_name == "desktop_shell":
                    drain = getattr(agent, "drain_consumed_desktop_rule_ids", None)
                    clear = getattr(agent, "clear_desktop_policy_context", None)
                    try:
                        if callable(drain):
                            consumed = set(drain())
                            if consumed:
                                await session_store.remove_desktop_rules(
                                    _agent_scope(request, session_id), consumed
                                )
                    finally:
                        if callable(clear):
                            clear()
                set_runtime_workspace_root(None)
        if not result.ok:
            return {
                "ok": False,
                "error": result.error or "tool failed",
                "source_endpoint": source_endpoint,
                "tool_name": tool_name,
                "data": _normalize_json_value(result.data),
            }
        return {
            "ok": True,
            "source_endpoint": source_endpoint,
            "tool_name": tool_name,
            "data": _normalize_json_value(result.data),
        }

    async def _resolve_agent_decision() -> dict[str, JSONValue]:
        context_raw = current_decision.get("context")
        context = context_raw if isinstance(context_raw, dict) else {}
        source_endpoint_raw = context.get("source_endpoint")
        source_endpoint = (
            source_endpoint_raw.strip()
            if isinstance(source_endpoint_raw, str) and source_endpoint_raw.strip()
            else "chat.agent_decision"
        )
        resume_payload_raw = context.get("resume_payload")
        resume_payload = resume_payload_raw if isinstance(resume_payload_raw, dict) else {}

        if effective_choice in {
            "ask_user",
            "abort",
            "select_skill",
            "adjust_threshold",
            "create_candidate",
        }:
            return {
                "ok": True,
                "source_endpoint": source_endpoint,
                "data": {"action": effective_choice, "acknowledged": True},
                "resume_started": False,
            }

        source_request_raw = resume_payload.get("source_request")
        source_request = source_request_raw if isinstance(source_request_raw, dict) else None
        if source_request is None:
            return {
                "ok": False,
                "source_endpoint": source_endpoint,
                "error": "resume_payload_missing",
                "resume_started": False,
            }
        content_raw = source_request.get("content")
        if not isinstance(content_raw, str) or not content_raw.strip():
            return {
                "ok": False,
                "source_endpoint": source_endpoint,
                "error": "resume_payload_missing",
                "resume_started": False,
            }
        force_canvas_raw = source_request.get("force_canvas")
        force_canvas = force_canvas_raw is True
        lane = _normalize_message_lane(source_request.get("lane"))
        attachments_raw = source_request.get("attachments")
        attachments = attachments_raw if isinstance(attachments_raw, list) else []
        content = content_raw
        if effective_choice == "proceed_safe":
            safe_hint = (
                "SAFE MODE: only read-only/safe guidance. "
                "Do not run risky actions, commands, writes, or network steps "
                "unless explicitly approved."
            )
            content = f"{safe_hint}\n\n{content_raw}"
        resume_request_payload: dict[str, JSONValue] = {
            "content": content,
            "force_canvas": force_canvas,
            "lane": lane,
            "attachments": attachments,
        }
        await _recheck()
        resumed_response = await handle_ui_send_resume(
            request,
            payload=resume_request_payload,
            lane=lane,
            bypass_root_gate=False,
            expected_session_id=session_id,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
        parsed_resume_payload: dict[str, JSONValue] = {}
        body_raw = resumed_response.text
        if isinstance(body_raw, str) and body_raw.strip():
            try:
                parsed = json.loads(body_raw)
                if isinstance(parsed, dict):
                    parsed_resume_payload = {
                        str(key): _normalize_json_value(value) for key, value in parsed.items()
                    }
            except json.JSONDecodeError:
                parsed_resume_payload = {}
        resume_ok = resumed_response.status < 400
        if resume_ok:
            return {
                "ok": True,
                "source_endpoint": source_endpoint,
                "data": {
                    "status_code": resumed_response.status,
                    "trace_id": parsed_resume_payload.get("trace_id"),
                    "output": parsed_resume_payload.get("output"),
                    "auto_state": parsed_resume_payload.get("auto_state"),
                    "decision": parsed_resume_payload.get("decision"),
                },
                "resume_started": True,
            }
        error_raw = parsed_resume_payload.get("error")
        resume_error: str | None = None
        if isinstance(error_raw, dict):
            # A delegation refusal from the resumed send is retryable:
            # propagate its code so the decision is restored to
            # pending instead of being resolved as a failed resume.
            if error_raw.get("code") in {
                ProviderKeyDelegationRequired.code,
                PLAN_QUOTA_LOCKED_CODE,
            }:
                details_raw = error_raw.get("details")
                return {
                    "ok": False,
                    "source_endpoint": source_endpoint,
                    "error": str(error_raw.get("code")),
                    "details": details_raw if isinstance(details_raw, dict) else {},
                    "resume_started": False,
                }
            message_raw = error_raw.get("message")
            if isinstance(message_raw, str) and message_raw.strip():
                resume_error = message_raw.strip()
        if resume_error is None:
            resume_error = f"{source_endpoint} failed: {resumed_response.status}"
        return {
            "ok": False,
            "source_endpoint": source_endpoint,
            "error": resume_error,
            "resume_started": True,
        }

    async def _resolve_memory_save_decision() -> dict[str, JSONValue]:
        if choice == "reject":
            return {
                "ok": True,
                "source_endpoint": "memory.save",
                "data": {"action": "reject", "saved": False, "claims": []},
                "resume_started": False,
            }
        proposed_raw = current_decision.get("proposed_action")
        proposed_action = dict(proposed_raw) if isinstance(proposed_raw, dict) else {}
        agent = await _resolve_agent(request, session_id)
        if agent is None:
            return {
                "ok": False,
                "source_endpoint": "memory.save",
                "error": "model_not_selected",
                "resume_started": False,
            }
        async with agent_lock:
            await _recheck()
            if choice == "edit_and_confirm":
                edited_text_raw = edited_action.get("text") if edited_action is not None else None
                if not isinstance(edited_text_raw, str) or not edited_text_raw.strip():
                    return {
                        "ok": False,
                        "source_endpoint": "memory.save",
                        "error": "invalid_memory_edit",
                        "resume_started": False,
                    }
                proposed_action = agent.build_memory_save_preview(
                    edited_text_raw.strip(),
                    source_kind="chat.explicit_remember",
                    source_id=session_id,
                    deterministic_only=True,
                )
            try:
                result = agent.apply_confirmed_memory_save(
                    proposed_action,
                    source_kind="chat.explicit_remember",
                    source_id=session_id,
                )
            except Exception:  # noqa: BLE001
                log_event(
                    request.app["http_api_logger"],
                    logging.ERROR,
                    "decision.memory_save_failed",
                    "Confirmed Memory tool call failed unexpectedly",
                    component="decision",
                    state="failed",
                    reason_code="memory_save_failed",
                    exc_info=True,
                    **correlation_fields(session_id=session_id),
                )
                return {
                    "ok": False,
                    "source_endpoint": "memory.save",
                    "error": "memory_write_failed",
                    "resume_started": False,
                }
            if not result.ok:
                result_meta = result.meta if isinstance(result.meta, dict) else {}
                result_code_raw = result_meta.get("code")
                result_code = (
                    result_code_raw
                    if isinstance(result_code_raw, str) and result_code_raw.strip()
                    else "memory_write_failed"
                )
                message_raw = result_meta.get("message")
                details = (
                    {"message": message_raw}
                    if isinstance(message_raw, str) and message_raw.strip()
                    else None
                )
                return {
                    "ok": False,
                    "source_endpoint": "memory.save",
                    "error": result_code,
                    "details": details,
                    "resume_started": False,
                }
            applied_raw = result.data.get("claims")
            applied = applied_raw if isinstance(applied_raw, list) else []
            index_status_raw = result.data.get("index_status")
            index_status = index_status_raw if isinstance(index_status_raw, str) else "complete"
            index_errors_raw = result.data.get("index_errors")
            index_errors = index_errors_raw if isinstance(index_errors_raw, list) else []
        return {
            "ok": True,
            "source_endpoint": "memory.save",
            "data": {
                "action": choice,
                "saved": True,
                "claims": applied,
                "proposed_action": proposed_action,
                "index_status": index_status,
                "index_errors": index_errors,
            },
            "resume_started": False,
        }

    async def _resolve_plan_execute_decision() -> dict[str, JSONValue]:
        workflow = await hub.get_session_workflow(session_id)
        mode = _normalize_mode_value(workflow.get("mode"), default="ask")
        raw_plan = workflow.get("active_plan")
        plan = _normalize_plan_payload(raw_plan)
        task = _normalize_task_payload(workflow.get("active_task"))
        transitions = build_mode_transitions(
            current_mode=mode,
            active_plan=plan,
            active_task=task,
            auto_state=_normalize_auto_state(workflow.get("auto_state")),
        )
        transition_targets = transitions.get("targets")
        act_transition = (
            transition_targets.get("act") if isinstance(transition_targets, dict) else None
        )
        if plan is None:
            return {"ok": False, "error": "plan_not_found"}
        decision_context_raw = current_decision.get("context")
        decision_context = decision_context_raw if isinstance(decision_context_raw, dict) else {}
        resume_payload_raw = decision_context.get("resume_payload")
        resume_payload = resume_payload_raw if isinstance(resume_payload_raw, dict) else {}
        expected_revision = resume_payload.get("plan_revision")
        if (
            type(expected_revision) is not int
            or expected_revision <= 0
            or any(
                not isinstance(resume_payload.get(key), str) or not resume_payload.get(key)
                for key in ("plan_id", "plan_hash")
            )
            or any(
                resume_payload.get(key) != plan.get(key)
                for key in ("plan_id", "plan_hash", "plan_revision")
            )
        ):
            return {"ok": False, "error": "plan_binding_mismatch"}
        if choice == "edit_plan":
            if mode != "plan":
                return {"ok": False, "error": "mode_not_plan"}
            if edited_plan is None:
                return {"ok": False, "error": "edited_plan обязателен для edit_plan."}
            revision_raw = edited_plan.get("plan_revision")
            if not is_json_int(revision_raw) or revision_raw <= 0:
                return {"ok": False, "error": "edited_plan.plan_revision обязателен."}
            current_revision = _plan_revision_value(plan)
            if revision_raw != current_revision:
                return {
                    "ok": False,
                    "error": "plan_revision_mismatch",
                    "details": {
                        "expected_revision": current_revision,
                        "actual_revision": revision_raw,
                    },
                }
            operation_raw = edited_plan.get("operation")
            if not isinstance(operation_raw, dict):
                return {"ok": False, "error": "edited_plan.operation обязателен."}
            operation = {
                str(key): _normalize_json_value(value) for key, value in operation_raw.items()
            }
            try:
                updated_plan = _plan_apply_edit_operation(plan=plan, operation=operation)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            # Decision-time edit is a separate contract from /ui/api/plan/edit
            # (PLAN-02 draft-only): the user explicitly confirmed the edit at
            # execute confirmation, so an approved plan may be edited back to
            # draft — but only through the same CAS (one lock acquisition,
            # rollback on persist failure, response from the committed
            # payload). The decision itself is NOT cleared here: the respond
            # handler owns the decision lifecycle (pending -> executing ->
            # resolved/pending), so clear_decision=False.
            assert isinstance(raw_plan, dict)
            committed, cas_reason = await _bound(
                hub.edit_plan_if_current(
                    session_id,
                    expected_plan=deepcopy(raw_plan),
                    updated_plan=updated_plan,
                    allow_approved=True,
                    clear_decision=False,
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            )
            if committed is None:
                if cas_reason == "not_draft":
                    return {"ok": False, "error": "plan_not_draft"}
                if cas_reason == "task_running":
                    return {"ok": False, "error": "task_already_running"}
                if cas_reason == "mode_mismatch":
                    return {"ok": False, "error": "mode_not_plan"}
                return {"ok": False, "error": "plan_binding_mismatch"}
            committed_plan = committed.get("active_plan")
            if not isinstance(committed_plan, dict):
                committed_plan = updated_plan
            return {
                "ok": True,
                "action": "edit_plan",
                "plan_id": committed_plan.get("plan_id"),
                "plan_revision": _plan_revision_value(committed_plan),
            }

        if not (isinstance(act_transition, dict) and act_transition.get("allowed") is True):
            reason_code = (
                act_transition.get("reason_code") if isinstance(act_transition, dict) else None
            )
            if reason_code == "plan_not_approved":
                return {"ok": False, "error": "plan_not_approved"}
            return {"ok": False, "error": "switch_to_act_required"}
        running_plan = _plan_with_status(plan, status="running")
        task_payload: dict[str, JSONValue] = {
            "task_id": f"task-{uuid.uuid4().hex}",
            "plan_id": running_plan.get("plan_id"),
            "plan_hash": running_plan.get("plan_hash"),
            "current_step_id": None,
            "status": "running",
            "started_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
        workspace_root = await _workspace_root_for_session(hub, session_id)
        approved_categories = sorted(
            await session_store.get_categories(_agent_scope(request, session_id))
        )
        try:
            compiled_packet = _compile_plan_to_task_packet(
                plan=running_plan,
                session_id=session_id,
                trace_id=str(uuid.uuid4()),
                workspace_root=str(workspace_root),
                approved_categories=approved_categories,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        task_payload["task_packet"] = _serialize_task_packet_payload(compiled_packet)
        # ADR-0007 preflight before the plan task starts: without a
        # chat delegation the decision stays pending (restored by the
        # dispatch wrapper) instead of a started-then-failed plan.
        plan_main_config = await request.app["runtime_model_resolver"].resolve_main(session_id)
        if plan_main_config is not None and await plan_quota_is_locked(
            hub, principal_id, plan_main_config.provider
        ):
            return {
                "ok": False,
                "error": PLAN_QUOTA_LOCKED_CODE,
                "details": plan_quota_locked_details(plan_main_config.provider),
                "resume_started": False,
            }
        if plan_main_config is not None:
            _resolve_provider_api_key(
                plan_main_config.provider,
                access=_key_access_for_request(request),
                purpose="chat",
                embedded_api_key=plan_main_config.api_key,
            )
        started, _, start_error = await _bound(
            hub.start_plan_task_if_possible(
                session_id,
                expected_mode="plan",
                expected_plan_id=str(plan.get("plan_id")),
                expected_plan_hash=str(plan.get("plan_hash")),
                expected_plan_revision=_plan_revision_value(plan),
                running_plan=running_plan,
                task_payload=task_payload,
                next_mode="act",
                principal_id=principal_id,
                expected_incarnation=incarnation,
            )
        )
        if not started:
            if start_error == "mode_mismatch":
                return {"ok": False, "error": "mode_not_plan"}
            if start_error == "plan_mismatch":
                return {"ok": False, "error": "plan_state_conflict"}
            return {"ok": False, "error": start_error or "plan_state_conflict"}
        plan_id_raw = task_payload.get("plan_id")
        task_id_raw = task_payload.get("task_id")
        if isinstance(plan_id_raw, str) and isinstance(task_id_raw, str):
            # The start committed on the captured incarnation; a
            # successor installed since must not be run by the
            # runner launch (it addresses the session by id).
            try:
                await _recheck()
            except _IncarnationRefusal:
                pass
            else:
                asyncio.create_task(
                    _run_plan_runner(
                        app=request.app,
                        session_id=session_id,
                        plan_id=plan_id_raw,
                        task_id=task_id_raw,
                    )
                )
        return {
            "ok": True,
            "action": "approve_once",
            "plan_id": running_plan.get("plan_id"),
            "task_id": task_payload.get("task_id"),
            "mode": "act",
            "previous_task": task,
        }

    if (
        decision_type == "tool_approval"
        and tool_source_endpoint == "chat.run_missing_file"
        and choice == "approve_once"
    ):
        resolved = _decision_with_status(current_decision, status="resolved", resolved=True)
        updated, latest = await _transition(expected_status="pending", next_decision=resolved)
        normalized_latest = _normalize_ui_decision(latest, session_id=session_id)
        if not updated:
            return _decision_mismatch_response(
                expected_id=decision_id,
                actual_decision=normalized_latest,
            )
        workflow = await _safe_workflow()
        return json_response(
            {
                "ok": True,
                "decision": normalized_latest,
                "status": "resolved",
                "resume_started": True,
                "already_resolved": True,
                "resume": {
                    "ok": True,
                    "source_endpoint": "chat.run_missing_file",
                    "data": {"acknowledged": True},
                },
                "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
                "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
                "active_task": _normalize_task_payload(workflow.get("active_task")),
                "auto_state": _normalize_auto_state(workflow.get("auto_state")),
                "run_stop": workflow.get("run_stop"),
                "plan_cancel": workflow.get("plan_cancel"),
                "active_generation": workflow.get("active_generation"),
                "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
                "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
                "mode_transitions": _mode_transitions_payload(workflow),
            }
        )

    if (
        decision_type == "tool_approval"
        and tool_source_endpoint == "chat.run_root"
        and choice == "approve_once"
    ):
        context_raw = current_decision.get("context")
        context = context_raw if isinstance(context_raw, dict) else {}
        resume_payload_raw = context.get("resume_payload")
        resume_payload = resume_payload_raw if isinstance(resume_payload_raw, dict) else {}
        durable_request_key = resume_payload.get("durable_request_key")
        if (
            not isinstance(durable_request_key, str)
            or len(durable_request_key) != 64
            or any(char not in "0123456789abcdef" for char in durable_request_key)
        ):
            return error_response(
                status=409,
                message="Исходная identity root checkpoint недоступна.",
                error_type="invalid_request_error",
                code="task_run_continuation_unavailable",
            )
        saved_security = resume_payload.get("security_fingerprint")
        if not isinstance(saved_security, str) or len(saved_security) != 64:
            return error_response(
                status=409,
                message="Security root checkpoint недоступна.",
                error_type="invalid_request_error",
                code="task_run_continuation_unavailable",
            )
        saved_mode = resume_payload.get("mode")
        saved_model_raw = resume_payload.get("selected_model_snapshot")
        if (
            not isinstance(saved_mode, str)
            or not isinstance(saved_model_raw, dict)
            or not isinstance(saved_model_raw.get("provider"), str)
            or not isinstance(saved_model_raw.get("model"), str)
        ):
            return error_response(
                status=409,
                message="Контекст root approval недоступен.",
                error_type="invalid_request_error",
                code="task_run_continuation_unavailable",
            )
        saved_model = {
            "provider": str(saved_model_raw["provider"]),
            "model": str(saved_model_raw["model"]),
        }
        if await plan_quota_is_locked(hub, principal_id, saved_model["provider"]):
            return plan_quota_locked_response(saved_model["provider"])
        root_raw = resume_payload.get("root_path")
        if not isinstance(root_raw, str) or not root_raw.strip():
            return error_response(
                status=400,
                message="resume_payload.root_path is missing.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        source_request_raw = resume_payload.get("source_request")
        if not isinstance(source_request_raw, dict):
            return error_response(
                status=400,
                message="resume_payload.source_request is missing.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        try:
            root_candidate = _resolve_workspace_root_candidate(
                root_raw.strip(),
                policy_profile="yolo",
            )
        except ValueError as exc:
            return error_response(
                status=400,
                message=str(exc),
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        async with _agent_lock_for_request(request, session_id):
            workflow_now = await hub.get_session_workflow(session_id)
            model_now = await hub.get_session_model(session_id)
            current_security = await _load_effective_session_security(
                hub=hub, session_id=session_id
            )
            current_categories = await session_store.get_categories(
                _agent_scope(request, session_id)
            )
            current_fingerprint = fingerprint_json_payload(
                {
                    "tools": current_security[0],
                    "policy": current_security[1],
                    "approved_categories": sorted(current_categories),
                }
            )
            if (
                workflow_now.get("mode") != saved_mode
                or model_now != saved_model
                or current_fingerprint != saved_security
            ):
                return error_response(
                    status=409,
                    message="Контекст root approval изменился.",
                    error_type="invalid_request_error",
                    code="task_run_context_changed",
                )
            await _bound(
                hub.set_workspace_root(
                    session_id,
                    str(root_candidate),
                    principal_id=principal_id,
                    expected_incarnation=incarnation,
                )
            )
            resolved = _decision_with_status(current_decision, status="resolved", resolved=True)
            updated, latest = await _transition(expected_status="pending", next_decision=resolved)
        normalized_latest = _normalize_ui_decision(latest, session_id=session_id)
        if not updated:
            return _decision_mismatch_response(
                expected_id=decision_id,
                actual_decision=normalized_latest,
            )

        resume_request_payload: dict[str, JSONValue] = {
            "content": source_request_raw.get("content"),
            "web_search": source_request_raw.get("web_search"),
            "force_canvas": source_request_raw.get("force_canvas"),
            "lane": _normalize_message_lane(source_request_raw.get("lane")),
            "attachments": source_request_raw.get("attachments"),
        }
        resume_lane = _normalize_message_lane(source_request_raw.get("lane"))
        await _recheck()
        resumed_response = await handle_ui_send_resume(
            request,
            payload=resume_request_payload,
            lane=resume_lane,
            bypass_root_gate=True,
            durable_request_key=durable_request_key,
            root_context=(saved_mode, saved_model, saved_security),
            expected_session_id=session_id,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
        resume_data: dict[str, JSONValue] | None = None
        resume_ok = resumed_response.status < 400
        resume_error: str | None = None
        parsed_resume_payload: dict[str, JSONValue] = {}
        body_raw = resumed_response.text
        if isinstance(body_raw, str) and body_raw.strip():
            try:
                parsed = json.loads(body_raw)
                if isinstance(parsed, dict):
                    parsed_resume_payload = {
                        str(key): _normalize_json_value(value) for key, value in parsed.items()
                    }
            except json.JSONDecodeError:
                parsed_resume_payload = {}
        if resume_ok:
            resume_data = {
                "status_code": resumed_response.status,
                "trace_id": parsed_resume_payload.get("trace_id"),
                "output": parsed_resume_payload.get("output"),
                "auto_state": parsed_resume_payload.get("auto_state"),
                "decision": parsed_resume_payload.get("decision"),
            }
        else:
            error_raw = parsed_resume_payload.get("error")
            if isinstance(error_raw, dict):
                message_raw = error_raw.get("message")
                if isinstance(message_raw, str) and message_raw.strip():
                    resume_error = message_raw.strip()
            if resume_error is None:
                resume_error = f"chat.run_root failed: {resumed_response.status}"

        workflow = await _safe_workflow()
        latest_decision = normalized_latest
        if workflow:
            latest_decision = await _safe_decision(normalized_latest)
        return json_response(
            {
                "ok": True,
                "decision": latest_decision,
                "status": "resolved",
                "resume_started": True,
                "already_resolved": True,
                "resume": {
                    "ok": resume_ok,
                    "source_endpoint": "chat.run_root",
                    "data": resume_data,
                    "error": resume_error,
                },
                "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
                "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
                "active_task": _normalize_task_payload(workflow.get("active_task")),
                "auto_state": _normalize_auto_state(workflow.get("auto_state")),
                "run_stop": workflow.get("run_stop"),
                "plan_cancel": workflow.get("plan_cancel"),
                "active_generation": workflow.get("active_generation"),
                "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
                "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
                "mode_transitions": _mode_transitions_payload(workflow),
            }
        )

    if choice == "reject" and decision_type in {"tool_approval", "plan_execute", "user_auth"}:
        context_raw = current_decision.get("context")
        context = context_raw if isinstance(context_raw, dict) else {}
        source_endpoint_raw = context.get("source_endpoint")
        source_endpoint = source_endpoint_raw if isinstance(source_endpoint_raw, str) else ""
        resume_payload_raw = context.get("resume_payload")
        resume_payload = resume_payload_raw if isinstance(resume_payload_raw, dict) else {}
        if ask_binding_payload(current_decision) is not None:
            async with agent_lock:
                rejected_ask = await reject_bound_ask(
                    request,
                    hub=hub,
                    scope=RunScope(principal_id, session_id),
                    incarnation=incarnation,
                    decision=current_decision,
                )
            if isinstance(rejected_ask, web.Response):
                return rejected_ask
            return json_response(
                _decision_state_body(await _safe_workflow(), rejected_ask, "rejected", None)
            )
        proposed_raw = current_decision.get("proposed_action")
        proposed = proposed_raw if isinstance(proposed_raw, dict) else {}
        scope_raw = proposed.get("scope")
        if decision_type == "tool_approval" and isinstance(scope_raw, dict):
            try:
                rejected_scope = DesktopApprovalScope.from_dict(scope_raw)
            except ValueError:
                rejected_scope = None
            if rejected_scope is not None:
                await _recheck()
                await _trace_desktop_approval_choice(
                    request,
                    session_id=session_id,
                    choice=choice,
                    scope=rejected_scope,
                )
        rejected = _decision_with_status(current_decision, status="rejected", resolved=True)
        if source_endpoint == "plan.execute_runner":
            provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
            agent = await provider.get_existing_for_current_task(_agent_scope(request, session_id))
            async with agent_lock:
                workflow_before = await hub.get_session_workflow(session_id)
                plan_before = _normalize_plan_payload(workflow_before.get("active_plan"))
                task_before = _normalize_task_payload(workflow_before.get("active_task"))
                # Identity this rejection fails: the write below is
                # a CAS on it, so a plan/task that changed after
                # this re-read is not overwritten with failed.
                reject_identity = workflow_identity_fields(
                    workflow_before.get("mode"), plan_before, task_before
                )
                if plan_before is None or task_before is None:
                    return _decision_mismatch_response(
                        expected_id=decision_id,
                        actual_decision=_normalize_ui_decision(
                            await _read_decision_checked(), session_id=session_id
                        ),
                    )
                step_id = task_before.get("current_step_id")
                if isinstance(step_id, str) and step_id.strip():
                    plan_before = _plan_mark_step(plan_before, step_id=step_id, status="failed")
                plan_before = _plan_with_status(plan_before, status="failed")
                task_before = _task_with_status(task_before, status="failed", current_step_id=None)
                execution_raw = task_before.get("execution")
                execution = dict(execution_raw) if isinstance(execution_raw, dict) else {}
                execution["status"] = "failed"
                execution["stop_reason_code"] = "APPROVAL_REQUIRED"
                execution["rejected_step_id"] = resume_payload.get("blocked_step_id")
                task_before["execution"] = execution
                updated = await _bound(
                    hub.set_session_workflow_and_decision(
                        session_id,
                        mode="act",
                        active_plan=plan_before,
                        active_task=task_before,
                        decision=rejected,
                        expected_decision_id=decision_id,
                        expected_decision_status="pending",
                        expected_workflow=reject_identity,
                        principal_id=principal_id,
                        expected_incarnation=incarnation,
                    )
                )
                # Checkpoint remains resumable unless the CAS commit
                # landed: on refusal (workflow/decision identity
                # changed meanwhile) the checkpoint is kept, the
                # current decision is re-read below, and the shared
                # ``if not updated`` returns the 409 mismatch.
                checkpoint_id = resume_payload.get("checkpoint_id")
                if updated and isinstance(checkpoint_id, str):
                    # Пауза canonical loop (E01-T06) хранится отдельно от MWV.
                    get_plan_loop_checkpoints(request.app).take(checkpoint_id)
                latest = rejected if updated else await _read_decision_checked()
        else:
            updated, latest = await _transition(expected_status="pending", next_decision=rejected)
        normalized_latest = _normalize_ui_decision(latest, session_id=session_id)
        if not updated:
            return _decision_mismatch_response(
                expected_id=decision_id,
                actual_decision=normalized_latest,
            )
        durable_run_id_raw = resume_payload.get("durable_run_id")
        durable_run_id = (
            durable_run_id_raw.strip()
            if isinstance(durable_run_id_raw, str) and durable_run_id_raw.strip()
            else ""
        )
        if durable_run_id and source_endpoint in {"chat.tool_continue", "auto.run"}:
            run_store = request.app.get("task_run_store")
            if run_store is None:
                return error_response(
                    status=409,
                    message="Не удалось отозвать согласование.",
                    error_type="server_error",
                    code="approval_rejection_failed",
                )
            rejection_scope = _agent_scope(request, session_id)
            await _recheck()
            try:
                async with agent_lock:
                    await _recheck()
                    rejection_result = await asyncio.to_thread(
                        reject_stored_pause,
                        run_store,
                        RunScope(rejection_scope.principal_id, session_id),
                        durable_run_id,
                    )
            except _IncarnationRefusal:
                raise
            except Exception:  # noqa: BLE001 - no success with an active grant
                log_event(
                    _log,
                    logging.WARNING,
                    "decision.pause_rejection_failed",
                    "Stored pause rejection failed",
                    component="decision",
                    state="failed",
                    reason_code="stored_pause_rejection_failed",
                    exc_info=True,
                    **correlation_fields(session_id=session_id, run_id=durable_run_id),
                )
                return error_response(
                    status=409,
                    message="Не удалось отозвать согласование.",
                    error_type="server_error",
                    code="approval_rejection_failed",
                )
            if rejection_result == "claimed":
                return _claimed_approval_rejection_response(durable_run_id)
        durable_auto_rejection = (
            bool(durable_run_id)
            and source_endpoint == "chat.tool_continue"
            and resume_payload.get("execution_mode") == "auto"
            and decision_type == "tool_approval"
        )
        if durable_auto_rejection:
            refusal = await _finish_auto_reject(
                request.app["task_run_store"], durable_run_id, resume_payload
            )
            if refusal is not None:
                return refusal
        elif source_endpoint == "chat.tool_continue":
            identity = resume_payload.get("continuation_id")
            if isinstance(identity, str):
                provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
                agent = await provider.get_existing_for_current_task(
                    _agent_scope(request, session_id)
                )
                if agent is not None:
                    async with _agent_lock_for_request(request, session_id):
                        await _recheck()
                        cancelled = await asyncio.to_thread(agent.cancel_chat_approval, identity)
                        if isinstance(cancelled, dict) and (
                            cancelled.get("status") == "already_claimed"
                            or cancelled.get("error_code") == "resume_already_claimed"
                        ):
                            return _claimed_approval_rejection_response(durable_run_id)
                        if resume_payload.get("execution_mode") == "auto":
                            # Record the rejection as the approval fact before
                            # the run is cancelled, so the durable pause shows
                            # "rejected" and the grant is revoked with it.
                            auto_state = _normalize_auto_state(
                                getattr(agent, "last_auto_state", None)
                            )
                            if auto_state is not None:
                                try:
                                    await _bound(
                                        hub.set_session_workflow(
                                            session_id,
                                            auto_state=auto_state,
                                            principal_id=principal_id,
                                            expected_incarnation=incarnation,
                                        )
                                    )
                                except _IncarnationRefusal:
                                    pass
                            await _drain_auto_progress(
                                hub=hub,
                                session_id=session_id,
                                agent=agent,
                                principal_id=principal_id,
                                expected_incarnation=incarnation,
                            )
        normalized = (
            normalized_latest
            if normalized_latest is not None
            else _normalize_ui_decision(rejected, session_id=session_id)
        )
        resolved_status_raw = normalized.get("status") if isinstance(normalized, dict) else None
        resolved_status = (
            resolved_status_raw if isinstance(resolved_status_raw, str) else "rejected"
        )
        resume_payload_response: dict[str, JSONValue] | None = None
        if source_endpoint == "auto.run":
            run_id_raw = resume_payload.get("run_id")
            run_id = (
                run_id_raw.strip() if isinstance(run_id_raw, str) and run_id_raw.strip() else ""
            )
            if run_id:
                provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
                agent = await provider.get_existing_for_current_task(
                    _agent_scope(request, session_id)
                )
                if agent is not None:
                    async with agent_lock:
                        await _recheck()
                        await _apply_agent_runtime_state(
                            agent=agent,
                            hub=hub,
                            session_id=session_id,
                        )
                        cancel_method = getattr(agent, "cancel_auto_run", None)
                        if callable(cancel_method):
                            fact_getter = getattr(agent, "rejected_approval_fact", None)
                            rejected_fact = fact_getter(run_id) if callable(fact_getter) else None
                            cancelled = cancel_method(
                                run_id,
                                reason="rejected_by_user",
                                reject_fact=rejected_fact,
                            )
                            if isinstance(cancelled, dict) and (
                                cancelled.get("status") == "already_claimed"
                                or cancelled.get("error_code") == "resume_already_claimed"
                            ):
                                return _claimed_approval_rejection_response(run_id)
                            cancelled_state = _normalize_auto_state(cancelled)
                            if cancelled_state is not None:
                                try:
                                    await _bound(
                                        hub.set_session_workflow(
                                            session_id,
                                            auto_state=cancelled_state,
                                            principal_id=principal_id,
                                            expected_incarnation=incarnation,
                                        )
                                    )
                                    await _bound(
                                        hub.publish(
                                            session_id,
                                            {
                                                "type": "auto.progress",
                                                "payload": {
                                                    "session_id": session_id,
                                                    "auto_state": cancelled_state,
                                                },
                                            },
                                            principal_id=principal_id,
                                            expected_incarnation=incarnation,
                                        )
                                    )
                                except _IncarnationRefusal:
                                    pass
                                resume_payload_response = {
                                    "ok": True,
                                    "source_endpoint": source_endpoint,
                                    "data": {
                                        "run_id": run_id,
                                        "status": "cancelled",
                                    },
                                }
        workflow = await _safe_workflow()
        return json_response(
            _decision_state_body(
                workflow,
                normalized,
                resolved_status,
                resume_payload_response,
            )
        )

    async def _resolve_user_auth_decision() -> dict[str, JSONValue]:
        context_raw = current_decision.get("context")
        context = context_raw if isinstance(context_raw, dict) else {}
        resume_payload_raw = context.get("resume_payload")
        resume_payload = resume_payload_raw if isinstance(resume_payload_raw, dict) else {}
        if context.get("source_endpoint") != "chat.tool_continue":
            return {
                "ok": False,
                "error": "approval_continuation_unavailable",
                "resume_started": False,
            }
        await _recheck()
        return await handle_ui_approval_continue(
            request,
            session_id=session_id,
            resume_payload={str(key): value for key, value in resume_payload.items()},
            choice=choice,
            request_cancellation=request_cancellation,
            user_auth_choice="done" if choice == "confirm" else "retry",
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )

    async def _resolve_computer_commit_decision() -> dict[str, JSONValue]:
        if effective_choice == "reject":
            return {
                "ok": True,
                "source_endpoint": "computer.commit",
                "data": {"action": "reject", "acknowledged": True},
                "resume_started": False,
            }
        proposed_raw = current_decision.get("proposed_action")
        proposed = proposed_raw if isinstance(proposed_raw, dict) else {}
        files_raw = proposed.get("changed_files")
        changed_files: list[str] = (
            [f for f in files_raw if isinstance(f, str)] if isinstance(files_raw, list) else []
        )
        commit_msg_raw = proposed.get("proposed_commit_message")
        commit_msg = commit_msg_raw.strip() if isinstance(commit_msg_raw, str) else ""
        if not changed_files or not commit_msg:
            return {
                "ok": False,
                "source_endpoint": "computer.commit",
                "error": "invalid_commit_data",
                "resume_started": False,
            }
        agent = await _resolve_agent(request, session_id)
        if agent is None:
            return {
                "ok": False,
                "source_endpoint": "computer.commit",
                "error": "invalid_commit_data",
                "resume_started": False,
            }
        await _recheck()
        result = execute_local_commit(commit_msg, changed_files, _AgentCallGateway(agent))
        output = result.data.get("output") if isinstance(result.data, dict) else None
        return {
            "ok": result.ok,
            "source_endpoint": "computer.commit",
            "data": {"committed": result.ok, "output": output},
            "resume_started": False,
        }

    executing = _decision_with_status(current_decision, status="executing")
    if is_session_end_decision(current_decision):
        session_end_context_raw = executing.get("context")
        session_end_context = (
            dict(session_end_context_raw) if isinstance(session_end_context_raw, dict) else {}
        )
        executing["context"] = {**session_end_context, "session_end_choice": choice}
    updated, latest = await _transition(expected_status="pending", next_decision=executing)
    normalized_latest = _normalize_ui_decision(latest, session_id=session_id)
    if not updated:
        return _decision_mismatch_response(
            expected_id=decision_id,
            actual_decision=normalized_latest,
        )

    try:
        if is_session_end_decision(current_decision):
            await _recheck()
            resume = await resolve_session_end(
                request,
                session_id,
                current_decision,
                choice,
                edited_action,
                request_cancellation,
            )
        elif decision_type == "plan_execute":
            resume = await _resolve_plan_execute_decision()
        elif decision_type == "tool_approval":
            resume = await _resolve_tool_decision()
        elif decision_type == "user_auth":
            resume = await _resolve_user_auth_decision()
        elif decision_type == "computer_commit":
            resume = await _resolve_computer_commit_decision()
        elif decision_type == "memory_save":
            resume = await _resolve_memory_save_decision()
        else:
            resume = await _resolve_agent_decision()
    except ProviderKeyDelegationRequired as exc:
        # The decision already moved pending -> executing. A key-gate
        # refusal from any resume branch (memory save, tool approval,
        # computer commit, plan execute, ...) is retryable once access
        # is restored: report it through the validation-restore path
        # below instead of stranding the decision in "executing".
        resume = {
            "ok": False,
            "error": ProviderKeyDelegationRequired.code,
            "details": {"provider": exc.provider, "purpose": exc.purpose},
            "resume_started": False,
        }

    current_context_raw = current_decision.get("context")
    current_context = current_context_raw if isinstance(current_context_raw, dict) else {}
    current_source_endpoint_raw = current_context.get("source_endpoint")
    current_source_endpoint = (
        current_source_endpoint_raw if isinstance(current_source_endpoint_raw, str) else ""
    )
    if decision_type == "tool_approval" and current_source_endpoint != "plan.execute_runner":
        await _set_current_plan_step_status(
            hub=hub,
            session_id=session_id,
            status="done" if resume.get("ok") is True else "blocked",
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    validation_error_codes = {
        "approval_continuation_unavailable",
        "approval_continuation_not_started",
        # Restart-path refusals (E05-T05): the decision a user answered must stay
        # pending, because the run was not continued and may still be resumed.
        "approval_session_grant_unavailable",
        # The run's pause record is not there (its write is best-effort): the
        # resume refused before the claim, so the same answer can be retried.
        "auto_continuation_unavailable",
        "policy_mismatch",
        "policy_unrecorded",
        "resume_already_claimed",
        "resume_approval_not_pending",
        "resume_batch_unavailable",
        "resume_deadline_unprovable",
        "resume_pause_not_claimed",
        "resume_postconditions_unavailable",
        "resume_runtime_root_changed",
        "resume_subject_unavailable",
        "resume_targets_unreconciled",
        "resume_version_unsupported",
        "run_state_corrupt",
        "chat_generation_in_progress",
        "resume_payload_missing",
        "plan_revision_mismatch",
        "plan_binding_mismatch",
        "plan_not_draft",
        "plan_not_approved",
        "switch_to_act_required",
        "task_already_running",
        "mode_not_plan",
        "mode_not_act",
        "plan_state_conflict",
        "invalid_memory_edit",
        "memory_preview_invalid",
        "model_not_selected",
        "memory_write_failed",
        "session_summary_failed",
        "session_summary_empty",
        "session_end_cancelled",
        "session_end_state_changed",
        "model_access_denied",
        ProviderKeyDelegationRequired.code,
        "user_auth_attempt_expired",
        "user_auth_retry_unavailable",
        # Bounded approval stores: the grant was refused before
        # any effect, so the answered pause stays pending and
        # can be retried once capacity frees.
        "approval_capacity_exceeded",
        "invalid_desktop_approval_scope",
        PLAN_QUOTA_LOCKED_CODE,
    }
    resume_error_code: str | None = None
    if isinstance(resume, dict):
        error_raw = resume.get("error")
        if isinstance(error_raw, str) and error_raw.strip():
            resume_error_code = error_raw.strip()
    if (
        isinstance(resume, dict)
        and resume.get("ok") is False
        and resume_error_code in validation_error_codes
    ):
        pending = _decision_with_status(executing, status="pending")
        restored, latest_restored = await _transition(
            expected_status="executing", next_decision=pending
        )
        if not restored:
            # The decision moved on meanwhile (resolved/replaced):
            # it is not pending again, so do not answer with a
            # retryable validation error over its current state.
            return _decision_mismatch_response(
                expected_id=decision_id,
                actual_decision=_normalize_ui_decision(latest_restored, session_id=session_id),
            )
        message_by_code = {
            "resume_payload_missing": "Невозможно продолжить: отсутствует resume_payload.",
            "plan_revision_mismatch": "План изменился, требуется обновление состояния.",
            "plan_binding_mismatch": "План изменился; подтвердите актуальный план.",
            "plan_not_draft": "План должен быть в статусе draft.",
            "plan_not_approved": "Сначала approve план.",
            "switch_to_act_required": "Для выполнения нужно перейти в act.",
            "task_already_running": "План уже выполняется.",
            "mode_not_plan": "Операция доступна только в plan-режиме.",
            "mode_not_act": "Операция доступна только в act-режиме.",
            "plan_state_conflict": "Состояние плана изменилось, повторите действие.",
            "invalid_memory_edit": "Для сохранения Memory нужен непустой edited_action.text.",
            "memory_preview_invalid": "Memory preview недействителен; создайте новый preview.",
            "model_not_selected": "Сначала выберите модель, затем повторите подтверждение.",
            "memory_write_failed": "Не удалось сохранить Memory; подтверждение можно повторить.",
            "session_summary_failed": (
                "Не удалось подготовить резюме. Повторите или завершите без сохранения."
            ),
            "session_summary_empty": "Нет данных для резюме. Можно завершить без сохранения.",
            "session_end_cancelled": "Подготовка отменена. Сессия остаётся открытой.",
            "session_end_state_changed": "Текущий запрос изменился. Обновите состояние сессии.",
            "model_access_denied": "Нет доступа к выбранной модели.",
            ProviderKeyDelegationRequired.code: (
                "Для использования ключа провайдера нужно явное "
                "делегирование владельца этому principal."
            ),
            "user_auth_attempt_expired": (
                "Попытка входа истекла, окно закрыто. Нажми «Повторить вход»."
            ),
            "user_auth_retry_unavailable": (
                "Окно входа ещё открыто: войди в Chromium на ПК и нажми «Готово»."
            ),
            "approval_capacity_exceeded": (
                "Хранилище подтверждений заполнено. Подтверждение можно повторить позже."
            ),
            "invalid_desktop_approval_scope": (
                "Область подтверждения слишком велика для сохранения."
            ),
            PLAN_QUOTA_LOCKED_CODE: PLAN_QUOTA_LOCKED_MESSAGE,
        }
        details_raw = resume.get("details")
        details = details_raw if isinstance(details_raw, dict) else None
        return error_response(
            status=(
                503
                if resume_error_code in {"memory_write_failed", "approval_capacity_exceeded"}
                else 403
                if resume_error_code in {"model_access_denied", ProviderKeyDelegationRequired.code}
                else 409
            ),
            message=message_by_code.get(
                resume_error_code,
                "Невозможно продолжить: конфликт состояния.",
            ),
            error_type="invalid_request_error",
            code=resume_error_code,
            details=details,
        )
    resume_started = True
    if isinstance(resume, dict) and "resume_started" in resume:
        resume_started = resume.get("resume_started") is True
        resume = {key: value for key, value in resume.items() if key != "resume_started"}

    published_decision = resume.pop("published_decision", None)
    if isinstance(published_decision, dict) and is_session_end_decision(current_decision):
        _workflow, messages, output = await _safe_snapshot()
        return json_response(
            {
                "ok": True,
                "decision": _normalize_ui_decision(published_decision, session_id=session_id),
                "status": "pending",
                "messages": messages,
                "output": output,
                "resume_started": False,
                "already_resolved": False,
                "resume": resume,
            }
        )
    session_end_result_data = resume.get("data")
    completed_session_end = (
        is_session_end_decision(current_decision)
        and resume.get("ok") is True
        and isinstance(session_end_result_data, dict)
        and session_end_result_data.get("closed") is True
    )
    resolved = _decision_with_status(executing, status="resolved", resolved=True)
    final_refusal: web.Response | None = None
    try:
        updated_resolved, latest_resolved = await hub.transition_session_decision(
            session_id,
            expected_id=decision_id,
            expected_status="executing",
            next_decision=resolved,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
        if not updated_resolved and latest_resolved is None:
            # Foreign/absent successor at the final write.
            final_refusal = _session_not_found_response()
    except SessionReplacedError:
        # Own successor at the final write: the resume effect
        # already committed on the captured incarnation, so the
        # answer below reports it without touching -- or lending
        # -- the successor, instead of inviting a duplicate answer
        # to the successor copy.
        updated_resolved = False
        latest_resolved = None
        final_refusal = _session_replaced_response()
    except Exception:  # noqa: BLE001
        if not completed_session_end:
            raise
        log_event(
            request.app["http_api_logger"],
            logging.ERROR,
            "session.decision_persistence_failed",
            "Session closed; decision persistence failed",
            component="decision",
            state="failed",
            reason_code="decision_persistence_failed",
            exc_info=True,
            **correlation_fields(session_id=session_id),
        )
        if isinstance(session_end_result_data, dict):
            session_end_result_data["decision_persistence_failed"] = True
        updated_resolved = False
        try:
            latest_resolved = await _read_decision_checked()
        except _IncarnationRefusal as exc:
            latest_resolved = None
            final_refusal = exc.response

    normalized_resolved = _normalize_ui_decision(latest_resolved, session_id=session_id)
    if final_refusal is not None:
        # A foreign/absent successor reads 404 even though the
        # resume committed: the requester cannot re-answer a
        # foreign copy, so no duplicate is invited, and the
        # refusal carries no successor signal. An own successor
        # copy could be re-answered, so its committed result is
        # reported below instead of inviting that duplicate.
        if resume.get("ok") is not True or final_refusal.status == 404:
            raise _IncarnationRefusal(final_refusal)
        return json_response(
            {
                "ok": True,
                "decision": _normalize_ui_decision(resolved, session_id=session_id),
                "status": "resolved",
                "messages": [],
                "output": None,
                "resume_started": resume_started,
                "already_resolved": True,
                "resume": resume,
                "mode": "ask",
                "active_plan": None,
                "active_task": None,
                "auto_state": None,
                "run_stop": None,
                "plan_cancel": None,
                "active_generation": None,
                "generation_snapshot_seq": None,
                "generation_snapshot_epoch": None,
                "mode_transitions": _mode_transitions_payload({}),
            }
        )
    if not updated_resolved:
        nested_chat_resume = (
            decision_type in {"tool_approval", "user_auth"}
            and current_source_endpoint
            in {"chat.send", "workspace.send", "chat.tool_continue", "plan.execute_runner"}
            and resume.get("ok") is True
        )
        # Закрытие уже выполнено; запись (если была) подтверждена ToolResult.
        if decision_type == "agent_decision" or nested_chat_resume or completed_session_end:
            workflow, messages, output = await _safe_snapshot()
            latest_decision = normalized_resolved
            if workflow:
                latest_decision = await _safe_decision(normalized_resolved)
            latest_status = latest_decision["status"] if latest_decision else "resolved"
            return json_response(
                {
                    "ok": True,
                    "decision": latest_decision,
                    "status": latest_status,
                    "messages": messages,
                    "output": output,
                    "resume_started": resume_started,
                    "already_resolved": latest_status in {"resolved", "rejected"},
                    "resume": resume,
                    "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
                    "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
                    "active_task": _normalize_task_payload(workflow.get("active_task")),
                    "auto_state": _normalize_auto_state(workflow.get("auto_state")),
                    "run_stop": workflow.get("run_stop"),
                    "plan_cancel": workflow.get("plan_cancel"),
                    "active_generation": workflow.get("active_generation"),
                    "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
                    "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
                    "mode_transitions": _mode_transitions_payload(workflow),
                }
            )
        return _decision_mismatch_response(
            expected_id=decision_id,
            actual_decision=normalized_resolved,
        )
    workflow, messages, output = await _safe_snapshot()
    return json_response(
        {
            "ok": True,
            "decision": normalized_resolved,
            "status": "resolved",
            "messages": messages,
            "output": output,
            "resume_started": resume_started,
            "already_resolved": True,
            "resume": resume,
            "mode": _normalize_mode_value(workflow.get("mode"), default="ask"),
            "active_plan": _normalize_plan_payload(workflow.get("active_plan")),
            "active_task": _normalize_task_payload(workflow.get("active_task")),
            "auto_state": _normalize_auto_state(workflow.get("auto_state")),
            "run_stop": workflow.get("run_stop"),
            "plan_cancel": workflow.get("plan_cancel"),
            "active_generation": workflow.get("active_generation"),
            "generation_snapshot_seq": workflow.get("generation_snapshot_seq"),
            "generation_snapshot_epoch": workflow.get("generation_snapshot_epoch"),
            "mode_transitions": _mode_transitions_payload(workflow),
        }
    )
