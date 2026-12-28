"""Live-only browser Ask approval correlation and exact rejection settlement.

The published canonical_run_id is a read correlation, not resume authority.
The actual Agent's pending continuation owns the live binding. Any durable
Ask rejection is fenced by this exact live proof; a matching persisted
rejection receipt can be read again but never authorizes another mutation.
"""

from __future__ import annotations

import sqlite3
from typing import cast
from uuid import UUID

from aiohttp import web

from core.agent_tools import ChatApprovalUnavailable
from core.run_state_projection import RunSnapshot
from core.task_run_storage import RunConflictError, TaskRunStore
from server.agent_provider import AgentScope, ScopedAgentProvider
from server.http.common.auth import _session_not_found_response
from server.http.common.idempotency import fingerprint_json_payload
from server.http.common.responses import error_response
from server.http.common.runtime_contract import AgentProtocol
from server.http.common.ui_runtime import _decision_with_status
from server.ui_hub import SessionReplacedError, UIHub
from shared.models import JSONValue
from shared.task_run import RunScope, RunState, TaskRun


def ask_binding_payload(decision: dict[str, JSONValue] | None) -> dict[str, JSONValue] | None:
    if decision is None:
        return None
    context = decision.get("context")
    if not isinstance(context, dict) or context.get("source_endpoint") != "chat.tool_continue":
        return None
    payload = context.get("resume_payload")
    if not isinstance(payload, dict) or "canonical_run_id" not in payload:
        return None
    # Malformed reserved fields are still recognized so that their
    # decision cannot fall through to a legacy unbound effect.
    return payload


def _binding_ids(decision: dict[str, JSONValue], scope: RunScope) -> tuple[str, str, str]:
    payload = ask_binding_payload(decision)
    context = decision.get("context")
    if (
        payload is None
        or not isinstance(context, dict)
        or context.get("session_id") != scope.session_id
        or context.get("mode") != "ask"
        or decision.get("decision_type") != "tool_approval"
        or payload.get("execution_mode") != "ask"
        or "durable_run_id" in payload
    ):
        raise ChatApprovalUnavailable("approval_continuation_unavailable")
    identity = payload.get("continuation_id")
    run_id = payload.get("canonical_run_id")
    decision_id = decision.get("id")
    if (
        not isinstance(identity, str)
        or not identity
        or not isinstance(decision_id, str)
        or not decision_id
        or not isinstance(run_id, str)
    ):
        raise ChatApprovalUnavailable("approval_continuation_unavailable")
    try:
        if str(UUID(run_id)) != run_id:
            raise ValueError("Noncanonical run ref")
    except ValueError as exc:
        raise ChatApprovalUnavailable("approval_continuation_unavailable") from exc
    return identity, run_id, decision_id


def _live_binding(
    agent: AgentProtocol | None, scope: RunScope, incarnation: str, identity: str, run_id: str
) -> TaskRun:
    if agent is None or agent.last_approval_request is None:
        raise ChatApprovalUnavailable("approval_continuation_unavailable")
    run = agent.chat_approval_run(identity, expected_incarnation=incarnation)
    if (
        run is None
        or run.scope != scope
        or run.task_run_id != run_id
        or run.state != RunState.RUNNING
    ):
        raise ChatApprovalUnavailable("approval_continuation_unavailable")
    return run


def _provider(request: web.Request) -> ScopedAgentProvider[AgentProtocol]:
    return cast(ScopedAgentProvider[AgentProtocol], request.app["agent_provider"])


async def live_ask_waiting_decision(
    request: web.Request, hub: UIHub, snapshot: RunSnapshot, incarnation: str
) -> str | None:
    """Return one observed exact live pending decision; no agent creation or replay."""
    if snapshot.state != RunState.RUNNING or request.app.get("effects_disabled"):
        return None
    scope = snapshot.scope
    agent_scope = AgentScope(scope.principal_id, scope.session_id)
    provider = _provider(request)
    lock = provider.lock_for(agent_scope)
    # A busy worker is not evidence that it is still waiting for the
    # previously published approval. Never block this read on generation.
    if lock.locked():
        return None
    async with lock:
        try:
            decision = await hub.get_session_decision(
                scope.session_id, principal_id=scope.principal_id, expected_incarnation=incarnation
            )
            if decision is None or decision.get("status") != "pending":
                return None
            if ask_binding_payload(decision) is None:
                return None
            identity, run_id, decision_id = _binding_ids(decision, scope)
            if run_id != snapshot.task_run_id:
                return None
            agent = await provider.get_existing_for_current_task(agent_scope)
            bound = _live_binding(agent, scope, incarnation, identity, run_id)
            if bound.version != snapshot.version or bound.attempt_id != snapshot.attempt_id:
                return None
            store = cast(TaskRunStore, request.app["task_run_store"])
            if (
                store.get(scope, run_id) != bound
                or store.run_stop_requested(scope.principal_id, run_id)
                or not store.run_targets_reconciled(scope, run_id)
            ):
                return None
            if decision != await hub.get_session_decision(
                scope.session_id, principal_id=scope.principal_id, expected_incarnation=incarnation
            ):
                return None
        except (ChatApprovalUnavailable, LookupError, PermissionError, RuntimeError, ValueError):
            return None
    return decision_id


def _unavailable() -> web.Response:
    return error_response(
        status=409,
        message="Связь согласования с ожидающим Ask запуском не подтверждена.",
        error_type="invalid_request_error",
        code="approval_continuation_unavailable",
    )


def _replaced() -> web.Response:
    return error_response(
        status=409,
        message="Session was replaced by a newer incarnation.",
        error_type="invalid_request_error",
        code="session_replaced",
    )


async def reject_bound_ask(
    request: web.Request,
    *,
    hub: UIHub,
    scope: RunScope,
    incarnation: str,
    decision: dict[str, JSONValue],
) -> dict[str, JSONValue] | web.Response:
    """Claim the exact decision, settle its Run, then clear the live pause.

    Caller holds the scoped Agent lock. A retry can only acknowledge
    an immutable previous settlement for this decision/incarnation;
    it is never permission to abort a different or historical Run.
    """
    try:
        identity, run_id, decision_id = _binding_ids(decision, scope)
        current = await hub.get_session_decision(
            scope.session_id, principal_id=scope.principal_id, expected_incarnation=incarnation
        )
        if current != decision:
            return _unavailable()
        provider = _provider(request)
        agent = await provider.get_existing_for_current_task(
            AgentScope(scope.principal_id, scope.session_id)
        )
        store = cast(TaskRunStore, request.app["task_run_store"])
        ref = fingerprint_json_payload(
            {
                "decision": decision_id,
                "continuation": identity,
                "run": run_id,
                "principal": scope.principal_id,
                "session": scope.session_id,
                "incarnation": incarnation,
            }
        )
        status = decision.get("status")
        bound: TaskRun | None
        try:
            bound = _live_binding(agent, scope, incarnation, identity, run_id)
        except ChatApprovalUnavailable:
            bound = None
        if status == "pending":
            # Never claim a decision before proving the original live pause.
            if bound is None or store.get(scope, run_id) != bound:
                return _unavailable()
            rejected = _decision_with_status(decision, status="rejected", resolved=True)
            updated, latest = await hub.transition_session_decision(
                scope.session_id,
                expected_id=decision_id,
                expected_status="pending",
                next_decision=rejected,
                principal_id=scope.principal_id,
                expected_incarnation=incarnation,
            )
            if not updated or latest != rejected:
                return _unavailable()
        elif status == "rejected":
            rejected = decision
        else:
            return _unavailable()

        if rejected != await hub.get_session_decision(
            scope.session_id, principal_id=scope.principal_id, expected_incarnation=incarnation
        ):
            return _unavailable()

        def settle() -> None:
            # SQLite transition + cancellation outcome is one transaction.
            # With no live proof, the store can ONLY read an exact prior
            # terminal receipt, not initiate a cancellation.
            store.settle_live_ask_approval_rejection(
                scope,
                run_id,
                expected_version=bound.version if bound is not None else None,
                rejection_ref=ref,
            )
            if bound is not None and agent is not None:
                # The durable fence already prevents a retry/resume of
                # this Run even if local cleanup is interrupted.
                agent.cancel_chat_approval(identity)

        # The current incarnation cannot be replaced between its check
        # and the synchronous settlement/clearing of the scoped pause.
        await hub.run_if_incarnation_current(
            scope.session_id, scope.principal_id, incarnation, settle
        )
        context = rejected.get("context")
        assert isinstance(context, dict)
        if context.get("cancel_cleanup_completed") is True:
            return rejected
        marked = {**rejected, "context": {**context, "cancel_cleanup_completed": True}}
        updated, latest = await hub.transition_session_decision(
            scope.session_id,
            expected_id=decision_id,
            expected_status="rejected",
            next_decision=marked,
            principal_id=scope.principal_id,
            expected_incarnation=incarnation,
        )
        return marked if updated and latest == marked else _unavailable()
    except SessionReplacedError:
        return _replaced()
    except KeyError:
        return _session_not_found_response()
    except (
        ChatApprovalUnavailable,
        LookupError,
        PermissionError,
        RunConflictError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
    ):
        return _unavailable()
