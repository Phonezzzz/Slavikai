from __future__ import annotations

import asyncio
import sqlite3
from typing import cast
from uuid import UUID

from aiohttp import web

from core.managed_workspace import ManagedWorkspacePool
from core.run_outcome import Disposition, RunPhase, TerminalReason, VerificationOutcome
from core.run_state_projection import MAX_TRANSITIONS, InteractionProjection
from core.task_run_storage import TaskRunStore
from server.http.common.ask_approval_binding import live_ask_waiting_decision
from server.http.common.auth import (
    _ensure_session_owned,
    _request_principal_id,
    _session_not_found_response,
)
from server.http.common.idempotency import (
    MAX_IDEMPOTENCY_KEY_CHARS,
    duplicate_idempotency_key_refusal,
    durable_ui_request_key,
    read_idempotency_key_header,
)
from server.http.common.query_params import parse_int_query_param, single_query_value
from server.http.common.responses import error_response, json_response
from server.http.common.singleton_headers import AmbiguousHeaderError
from server.ui_hub import UIHub
from shared.models import JSONValue
from shared.task_run import (
    RunApprovalState,
    RunScope,
    RunState,
    RunStateCorruptError,
    TransitionAuthority,
)


async def handle_recovery_evidence(request: web.Request) -> web.Response:
    session_id = request.match_info["session_id"]
    denied = await _ensure_session_owned(request, cast(UIHub, request.app["ui_hub"]), session_id)
    if denied is not None:
        return denied
    principal = _request_principal_id(request)
    assert principal is not None  # The session ownership check requires a verified principal.
    hub = cast(UIHub, request.app["ui_hub"])
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal)
    if incarnation is None:
        return _session_not_found_response()

    run_id = request.match_info["run_id"]
    try:
        after = single_query_value(request.query, "after") or ""
    except ValueError:
        return error_response(
            status=400,
            message="Некорректный идентификатор запуска или курсор.",
            error_type="invalid_request_error",
            code="invalid_recovery_evidence_id",
        )
    try:
        if str(UUID(run_id)) != run_id or (after and str(UUID(after)) != after):
            raise ValueError("Non-canonical UUID")
    except ValueError:
        return error_response(
            status=400,
            message="Некорректный идентификатор запуска или курсор.",
            error_type="invalid_request_error",
            code="invalid_recovery_evidence_id",
        )
    store = cast(TaskRunStore, request.app["task_run_store"])
    pool = cast(ManagedWorkspacePool | None, request.app["managed_workspace_pool"])
    scope = RunScope(principal, session_id)

    def read_evidence() -> dict[str, JSONValue]:
        marker = pool.publication_marker(scope.principal_id) if pool is not None else None
        return store.recovery_evidence(scope, run_id, after=after, workspace_marker=marker)

    try:
        evidence = await asyncio.to_thread(read_evidence)
    except LookupError:
        return error_response(
            status=404,
            message="Свидетельства для сверки недоступны.",
            error_type="invalid_request_error",
            code="recovery_evidence_unavailable",
        )
    except RunStateCorruptError:
        return _run_projection_corrupt_response()
    if await hub.capture_owned_session_incarnation(session_id, principal) != incarnation:
        return _session_not_found_response()
    response = json_response(evidence)
    response.headers["Cache-Control"] = "no-store"
    return response


async def handle_recovery_runs(request: web.Request) -> web.Response:
    session_id = request.match_info["session_id"]
    denied = await _ensure_session_owned(request, cast(UIHub, request.app["ui_hub"]), session_id)
    if denied is not None:
        return denied
    principal = _request_principal_id(request)
    assert principal is not None
    hub = cast(UIHub, request.app["ui_hub"])
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal)
    if incarnation is None:
        return _session_not_found_response()
    include_pending = hub.connected_project_pin_now(principal, session_id) is not None
    try:
        after = single_query_value(request.query, "after") or ""
    except ValueError:
        return error_response(
            status=400,
            message="Некорректный курсор списка запусков.",
            error_type="invalid_request_error",
            code="invalid_recovery_cursor",
        )
    try:
        if after and str(UUID(after)) != after:
            raise ValueError("Non-canonical UUID")
    except ValueError:
        return error_response(
            status=400,
            message="Некорректный курсор списка запусков.",
            error_type="invalid_request_error",
            code="invalid_recovery_cursor",
        )
    store = cast(TaskRunStore, request.app["task_run_store"])
    try:
        evidence = await asyncio.to_thread(
            store.recovery_runs,
            RunScope(principal, session_id),
            after=after,
            include_pending=include_pending,
        )
    except (ValueError, RunStateCorruptError):
        return _run_projection_corrupt_response()
    if await hub.capture_owned_session_incarnation(session_id, principal) != incarnation:
        return _session_not_found_response()
    response = json_response(evidence)
    response.headers["Cache-Control"] = "no-store"
    return response


_WAITING_FOR = frozenset({"approval", "user_auth", "user_input"})


def _projection_payload(projection: InteractionProjection) -> dict[str, JSONValue]:
    """Stable wire shape of the K-7 Interaction projection.

    The projection is the consumer view for the session owner: refs
    are opaque and it carries no paths or secrets, but ``run.goal``
    is free-form private user content, not a log-safe label -- it is
    returned verbatim to the verified owner only, must never be
    logged or echoed in a refusal, and future UI/Android consumers
    must treat it as private content. This layer only refuses values
    outside the closed enum sets instead of inventing a state, and it
    never echoes the scope (principal/session) back to the caller.
    Unknown or unreadable facts raise ``ValueError`` and the handler
    maps them to the same typed refusal as a corrupt stored record.
    """
    run = projection.run
    if (
        not isinstance(run.state, RunState)
        or type(run.version) is not int
        or type(run.evidence_truncated) is not bool
        or not all(
            isinstance(value, str)
            for value in (run.task_run_id, run.attempt_id, run.goal, run.revision)
        )
        or (run.submission_id is not None and not isinstance(run.submission_id, str))
    ):
        raise ValueError("unreadable run snapshot")
    evidence: list[JSONValue] = []
    for ref in run.evidence:
        if not isinstance(ref.operation_id, str) or not isinstance(ref.tool_attempt_id, str):
            raise ValueError("unreadable evidence ref")
        if ref.result_id is not None and not isinstance(ref.result_id, str):
            raise ValueError("unreadable evidence ref")
        evidence.append(
            {
                "operation_id": ref.operation_id,
                "tool_attempt_id": ref.tool_attempt_id,
                "result_id": ref.result_id,
            }
        )
    if projection.waiting_for is not None and projection.waiting_for not in _WAITING_FOR:
        raise ValueError("unknown waiting_for")
    last_approval: dict[str, JSONValue] | None = None
    if projection.last_approval is not None:
        approval = projection.last_approval
        if approval.decision not in RunApprovalState.DECISIONS or not all(
            isinstance(value, str) for value in (approval.subject_ref, approval.recorded_at)
        ):
            raise ValueError("unreadable approval fact")
        last_approval = {
            "subject_ref": approval.subject_ref,
            "decision": approval.decision,
            "recorded_at": approval.recorded_at,
        }
    outcome: dict[str, JSONValue] | None = None
    if projection.outcome is not None:
        fact = projection.outcome
        if (
            not isinstance(fact.phase, RunPhase)
            or (
                fact.terminal_reason is not None
                and not isinstance(fact.terminal_reason, TerminalReason)
            )
            or not isinstance(fact.disposition, Disposition)
            or not isinstance(fact.verification, VerificationOutcome)
            or type(fact.state_changing) is not bool
        ):
            raise ValueError("unreadable outcome fact")
        outcome = {
            "phase": fact.phase.value,
            "terminal_reason": fact.terminal_reason.value if fact.terminal_reason else None,
            "disposition": fact.disposition.value,
            "verification": fact.verification.value,
            "state_changing": fact.state_changing,
        }
    processes: list[JSONValue] = []
    for process in projection.processes:
        # A stored ref proves registration, never liveness: the only
        # honest status is "unknown" (K-7), anything else is refused.
        if process.status != "unknown" or not isinstance(process.ref, str):
            raise ValueError("unreadable process status")
        processes.append({"ref": process.ref, "status": process.status})
    transitions: list[JSONValue] = []
    for event in projection.transitions:
        if (
            type(event.version) is not int
            or (event.prior_state is not None and not isinstance(event.prior_state, RunState))
            or not isinstance(event.state, RunState)
            or not isinstance(event.authority, TransitionAuthority)
            or not isinstance(event.reason_code, str)
            or not isinstance(event.occurred_at, str)
            or (event.submission_id is not None and not isinstance(event.submission_id, str))
        ):
            raise ValueError("unreadable transition")
        transitions.append(
            {
                "version": event.version,
                "prior_state": event.prior_state.value if event.prior_state else None,
                "state": event.state.value,
                "authority": event.authority.value,
                "reason_code": event.reason_code,
                "occurred_at": event.occurred_at,
                "submission_id": event.submission_id,
            }
        )
    if projection.next_cursor is not None and type(projection.next_cursor) is not int:
        raise ValueError("unreadable cursor")
    return {
        "run": {
            "task_run_id": run.task_run_id,
            "attempt_id": run.attempt_id,
            "state": run.state.value,
            "version": run.version,
            "goal": run.goal,
            "submission_id": run.submission_id,
            "evidence": evidence,
            "evidence_truncated": run.evidence_truncated,
            "revision": run.revision,
        },
        "waiting_for": projection.waiting_for,
        "last_approval": last_approval,
        "outcome": outcome,
        "processes": processes,
        "transitions": transitions,
        "next_cursor": projection.next_cursor,
    }


def _run_projection_corrupt_response() -> web.Response:
    # One stable typed refusal; the stored record's details and the
    # exception text are never echoed to the caller.
    return error_response(
        status=409,
        message="Состояние запуска повреждено и не может быть показано.",
        error_type="invalid_request_error",
        code="run_projection_corrupt",
    )


async def handle_run_by_request(request: web.Request) -> web.Response:
    """Resolve the actual durable chat admission by its exact request key.

    Never match a transient stream ID, legacy Auto ID, goal, time, or
    latest run. A missing record is intentionally unknown: the request
    may be in flight before admission, be an unsupported lane, or have
    failed. It is not proof of no effects and must not authorize retry.
    """
    session_id = request.match_info["session_id"]
    hub = cast(UIHub, request.app["ui_hub"])
    denied = await _ensure_session_owned(request, hub, session_id)
    if denied is not None:
        return denied
    principal = _request_principal_id(request)
    assert principal is not None
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal)
    if incarnation is None:
        return _session_not_found_response()
    try:
        key, legacy_key = read_idempotency_key_header(request)
    except AmbiguousHeaderError:
        status, code, message = duplicate_idempotency_key_refusal()
        return error_response(
            status=status,
            code=code,
            message=message,
            error_type="invalid_request_error",
        )
    # A legacy admission historically truncated long keys to 128
    # characters. Looking up one of these prefixes can return the
    # wrong run. Digest-encoded literals may also be ambiguous against
    # historical literal keys. Support the unambiguous short keys
    # minted by the UI/native client; never fall back to a legacy key.
    if key is None or legacy_key is not None or len(key) >= MAX_IDEMPOTENCY_KEY_CHARS:
        return error_response(
            status=400,
            message="Требуется непустой короткий Idempotency-Key исходной отправки.",
            error_type="invalid_request_error",
            code="invalid_run_request_key",
        )
    store = cast(TaskRunStore, request.app["task_run_store"])
    try:
        run = await asyncio.to_thread(
            store.find_by_request,
            RunScope(principal, session_id),
            durable_ui_request_key("ui.chat.send", session_id, key),
        )
        if run is not None and (
            str(UUID(run.task_run_id)) != run.task_run_id
            or not isinstance(run.state, RunState)
            or type(run.version) is not int
            or run.version < 0
        ):
            raise ValueError("unreadable run binding")
    except (RuntimeError, ValueError):
        return _run_projection_corrupt_response()
    except sqlite3.Error:
        return error_response(
            status=503,
            message="Состояние запуска временно недоступно.",
            error_type="configuration_error",
            code="run_correlation_unavailable",
        )
    # A concurrently replaced/deleted session does not get the
    # predecessor's lookup result. No session is created.
    current_incarnation = await hub.capture_owned_session_incarnation(session_id, principal)
    if current_incarnation != incarnation:
        return _session_not_found_response()

    payload: dict[str, JSONValue] = {
        "correlation": "correlated" if run is not None else "unknown",
        "task_run_id": run.task_run_id if run is not None else None,
        "state": run.state.value if run is not None else None,
        "version": run.version if run is not None else None,
    }
    response = json_response(payload)
    response.headers["Cache-Control"] = "no-store"
    return response


async def handle_run_projection(request: web.Request) -> web.Response:
    """First Interaction consumer of the K-7 RunState projection.

    Read-only pull: the scope is built only from the verified caller
    principal and the session named in the path after the same
    ownership check the recovery handlers use. A foreign session, a
    foreign run and a missing run are the same typed 404 (no oracle);
    reading creates neither a session nor a run and writes nothing.
    The payload contains the owner's private ``run.goal`` text, so
    the response is ``no-store`` and the goal is never logged here.
    """
    session_id = request.match_info["session_id"]
    hub = cast(UIHub, request.app["ui_hub"])
    denied = await _ensure_session_owned(request, hub, session_id)
    if denied is not None:
        return denied
    principal = _request_principal_id(request)
    assert principal is not None  # The session ownership check requires a verified principal.
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal)
    if incarnation is None:
        return _session_not_found_response()

    run_id = request.match_info["run_id"]
    try:
        after = parse_int_query_param(
            request.query, "after", default=-1, minimum=-1, maximum=2**63 - 1
        )
        limit = parse_int_query_param(
            request.query, "limit", default=MAX_TRANSITIONS, minimum=1, maximum=MAX_TRANSITIONS
        )
        if str(UUID(run_id)) != run_id:
            raise ValueError("Non-canonical UUID")
    except ValueError:
        return error_response(
            status=400,
            message="Некорректный идентификатор запуска или курсор.",
            error_type="invalid_request_error",
            code="invalid_run_projection_request",
        )
    assert after is not None and limit is not None
    store = cast(TaskRunStore, request.app["task_run_store"])
    try:
        projection = await asyncio.to_thread(
            store.interaction_projection,
            RunScope(principal, session_id),
            run_id,
            after_version=after,
            limit=limit,
        )
    except LookupError:
        return _session_not_found_response()
    except RunStateCorruptError:
        return _run_projection_corrupt_response()
    try:
        payload = _projection_payload(projection)
    except ValueError:
        return _run_projection_corrupt_response()
    if projection.waiting_for is None:
        waiting_decision = await live_ask_waiting_decision(
            request, hub, projection.run, incarnation
        )
        if waiting_decision is not None:
            payload["waiting_for"] = "approval"
            payload["waiting_for_source"] = "live_ask"
            payload["waiting_decision_id"] = waiting_decision
    if await hub.capture_owned_session_incarnation(session_id, principal) != incarnation:
        return _session_not_found_response()
    response = json_response(payload)
    response.headers["Cache-Control"] = "no-store"
    return response
