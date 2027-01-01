"""Exact durable settlement for a rejected Auto approval pause.

Both the decision endpoint and legacy chat-cancel must use this path:
a local decision transition alone is never proof that the durable Run
stopped, and a claimed pause or unresolved STOP must stay a typed 409.
Caller holds the scoped Agent lock.
"""

from __future__ import annotations

import asyncio
from typing import cast

from aiohttp import web

from core.task_run_storage import TaskRunStore
from server.agent_provider import AgentScope, ScopedAgentProvider
from server.http.common.auth import _session_not_found_response
from server.http.common.responses import error_response
from server.http.common.runtime_contract import AgentProtocol
from server.ui_hub import SessionReplacedError, UIHub
from shared.models import JSONValue
from shared.task_run import RunScope, RunState


def claimed_approval_rejection_response(run_id: str) -> web.Response:
    return error_response(
        status=409,
        message="Не удалось отозвать согласование: пауза уже продолжена активным Run.",
        error_type="server_error",
        code="approval_rejection_failed",
        details={"reason_code": "resume_already_claimed", "run_id": run_id},
    )


def _replaced_response() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


async def finish_auto_rejection(
    request: web.Request,
    *,
    hub: UIHub,
    session_id: str,
    principal_id: str,
    incarnation: str,
    decision_id: str,
    store: TaskRunStore,
    run_id: str,
    payload: dict[str, JSONValue],
) -> web.Response | None:
    """Settle durable ownership before local cancellation is visible.

    Returns None only after the exact Run is ABORTED with the terminal
    cancelled outcome and the exact workflow cut was published. Agent
    cleanup is best-effort local state dropping (absent after restart);
    it never substitutes for the durable settlement.
    """
    scope = RunScope(principal_id, session_id)
    identity = payload.get("continuation_id")
    if not isinstance(identity, str) or not identity:
        return error_response(
            status=409,
            message="Auto pause identity is missing.",
            error_type="conflict_error",
            code="approval_rejection_failed",
        )

    async def incarnation_refusal() -> web.Response | None:
        current = await hub.capture_owned_session_incarnation(session_id, principal_id)
        if current is None:
            return _session_not_found_response()
        if current != incarnation:
            return _replaced_response()
        return None

    if (refusal := await incarnation_refusal()) is not None:
        return refusal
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
    if (refusal := await incarnation_refusal()) is not None:
        return refusal
    try:
        applied = await hub.settle_rejected_auto_workflow(
            session_id,
            decision_id=decision_id,
            durable_run_id=run_id,
            legacy_run_id=pause.run_id,
            continuation_id=identity,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return _replaced_response()
    except KeyError:
        return _session_not_found_response()
    except Exception:  # noqa: BLE001 - durable result remains; exact retry may reconcile
        applied = False
    if not applied:
        return error_response(
            status=409,
            message="Auto workflow changed before settlement.",
            error_type="conflict_error",
            code="approval_rejection_failed",
        )
    await hub.clear_terminal_auto_pointer(session_id, principal_id, incarnation, settled)
    # Agent cleanup drops only the matching continuation. It is not
    # the projection authority, including after a cold restart.
    if (refusal := await incarnation_refusal()) is not None:
        return refusal
    provider = cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])
    agent = await provider.get_existing_for_current_task(AgentScope(principal_id, session_id))
    if (refusal := await incarnation_refusal()) is not None:
        return refusal
    if agent is not None:
        cancelled = await asyncio.to_thread(agent.cancel_chat_approval, identity)
        if isinstance(cancelled, dict) and (
            cancelled.get("status") == "already_claimed"
            or cancelled.get("error_code") == "resume_already_claimed"
        ):
            return claimed_approval_rejection_response(run_id)
        if isinstance(cancelled, dict) and cancelled.get("run_id") == pause.run_id:
            drain = getattr(agent, "drain_auto_progress_events", None)
            if callable(drain):
                drain()
    return None
