from __future__ import annotations

import logging
from typing import cast

from aiohttp import web

from core.approval_policy import ApprovalCategory
from server.agent_provider import AgentScope
from server.http.common.auth import (
    _automation_principal_id,
    _is_admin_bearer,
    _request_identity,
    _request_principal_id,
)
from server.http.common.json_body import json_object_or_error
from server.http.common.responses import error_response, json_response
from server.http.common.runtime_contract import ApprovalStoreCapacityError
from server.http_api import (
    _CATEGORY_MAP,
    TraceGroup,
    _agent_lock_for_request,
    _build_trace_groups,
    _filter_trace_events,
    _model_not_selected_response,
    _parse_trace_log,
    _require_admin_bearer,
    _resolve_agent_for_base_http,
    _serialize_trace_events,
    _tool_calls_for_trace_id,
    _trace_group_owner,
    _trace_log_path,
)
from server.metrics import increment_metric
from server.observability import correlation_fields, log_event
from server.ui_hub import UIHub
from shared.memory_companion_models import FeedbackLabel, FeedbackRating

logger = logging.getLogger("SlavikAI.HttpAPI")


async def handle_trace(request: web.Request) -> web.Response:
    trace_id = request.match_info.get("trace_id", "").strip()
    if not trace_id:
        return error_response(
            status=400,
            message="trace_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    _session_id, group, filter_principal, allowed = await _trace_access(request, trace_id)
    if group is None or not allowed:
        return _trace_not_found_response()
    events = _filter_trace_events(group.events, filter_principal)
    return json_response(
        {"trace_id": trace_id, "events": _serialize_trace_events(events)},
    )


async def handle_ui_trace(request: web.Request) -> web.Response:
    trace_id = request.match_info.get("trace_id", "").strip()
    ownership_error = await _require_owned_ui_trace(request, trace_id)
    if ownership_error is not None:
        return ownership_error
    # Ownership is proven by the persisted session message; the
    # diagnostics group lives in an ephemeral trace log that a
    # redeploy/rotation can drop. A missing group for an owned
    # trace is "no details", not an error -- foreign/absent traces
    # already refused 404 above, indistinguishably.
    _session_id, group, filter_principal, _allowed = await _trace_access(request, trace_id)
    if group is None:
        return json_response({"trace_id": trace_id, "events": []})
    events = _filter_trace_events(group.events, filter_principal)
    return json_response(
        {"trace_id": trace_id, "events": _serialize_trace_events(events)},
    )


async def handle_tool_calls(request: web.Request) -> web.Response:
    trace_id = request.match_info.get("trace_id", "").strip()
    if not trace_id:
        return error_response(
            status=400,
            message="trace_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    _session_id, group, filter_principal, allowed = await _trace_access(request, trace_id)
    if group is None or not allowed:
        return _trace_not_found_response()
    tool_calls = _tool_calls_for_trace_id(trace_id, principal_id=filter_principal)
    if tool_calls is None:
        return error_response(
            status=404,
            message="Trace not found.",
            error_type="invalid_request_error",
            code="trace_not_found",
        )
    return json_response({"trace_id": trace_id, "tool_calls": tool_calls})


async def handle_ui_tool_calls(request: web.Request) -> web.Response:
    trace_id = request.match_info.get("trace_id", "").strip()
    ownership_error = await _require_owned_ui_trace(request, trace_id)
    if ownership_error is not None:
        return ownership_error
    # Same owned-but-rotated rule as handle_ui_trace: no group in
    # the ephemeral log means an empty detail set, never a 404 for
    # a trace the caller provably owns.
    _session_id, group, filter_principal, _allowed = await _trace_access(request, trace_id)
    if group is None:
        return json_response({"trace_id": trace_id, "tool_calls": []})
    tool_calls = _tool_calls_for_trace_id(trace_id, principal_id=filter_principal)
    return json_response({"trace_id": trace_id, "tool_calls": tool_calls or []})


async def handle_feedback(request: web.Request) -> web.Response:
    return await _handle_feedback(request, require_ui_trace_owner=False)


async def handle_ui_feedback(request: web.Request) -> web.Response:
    return await _handle_feedback(request, require_ui_trace_owner=True)


async def _handle_feedback(
    request: web.Request,
    *,
    require_ui_trace_owner: bool,
) -> web.Response:
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None

    interaction_id = payload.get("interaction_id")
    rating_raw = payload.get("rating")
    labels_raw = payload.get("labels", [])
    free_text_raw = payload.get("free_text")

    if not isinstance(interaction_id, str) or not interaction_id.strip():
        return error_response(
            status=400,
            message="interaction_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    normalized_interaction_id = interaction_id.strip()
    if not isinstance(rating_raw, str):
        return error_response(
            status=400,
            message="rating должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        rating = FeedbackRating(rating_raw)
    except ValueError as exc:
        return error_response(
            status=400,
            message=f"Некорректный rating: {exc}",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(labels_raw, list):
        return error_response(
            status=400,
            message="labels должен быть списком.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    labels: list[FeedbackLabel] = []
    for label_raw in labels_raw:
        if not isinstance(label_raw, str):
            return error_response(
                status=400,
                message="labels содержит нестроковое значение.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        try:
            labels.append(FeedbackLabel(label_raw))
        except ValueError as exc:
            return error_response(
                status=400,
                message=f"Некорректный label: {exc}",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
    free_text = None
    if free_text_raw is not None:
        if not isinstance(free_text_raw, str):
            return error_response(
                status=400,
                message="free_text должен быть строкой или null.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        free_text = free_text_raw

    session_id: str | None = None
    if require_ui_trace_owner:
        session_id = await _owned_ui_trace_session(request, normalized_interaction_id)
        if session_id is None:
            return _trace_not_found_response()
    else:
        session_id, _group, _filter, allowed = await _trace_access(
            request, normalized_interaction_id
        )
        if not allowed:
            return _trace_not_found_response()
    agent = await _resolve_agent_for_base_http(request, session_id)
    if agent is None:
        return _model_not_selected_response()
    try:
        async with _agent_lock_for_request(request, session_id):
            agent.record_feedback_event(
                interaction_id=normalized_interaction_id,
                rating=rating,
                labels=labels,
                free_text=free_text,
            )
    except Exception as exc:  # noqa: BLE001
        return error_response(
            status=500,
            message=f"Feedback error: {exc}",
            error_type="internal_error",
            code="feedback_error",
        )

    return json_response({"ok": True})


async def _owned_ui_trace_session(request: web.Request, trace_id: str) -> str | None:
    principal_id = _request_principal_id(request)
    if principal_id is None or not trace_id:
        return None
    hub = cast(UIHub, request.app["ui_hub"])
    return await hub.find_owned_trace_session(trace_id, principal_id)


async def _trace_access(
    request: web.Request,
    trace_id: str,
) -> tuple[str | None, TraceGroup | None, str | None, bool]:
    """Resolve trace access: (session_id, group, filter_principal, allowed).

    Access is granted by any of: a session message carrying the
    trace_id owned by the caller, principal attribution (the trace
    group's ``interaction_logged`` stamp equals the caller's
    principal -- this is what makes /v1 automation traces readable
    by their own token, since /v1 never writes hub messages), or
    admin/local access. Foreign and legacy unstamped traces are
    indistinguishable from missing ones for non-admin callers.

    ``filter_principal`` is the stamp whose events/tool calls the
    reader may see: None for admin/local (everything), otherwise
    the caller's own principal -- intermixed foreign and legacy
    unstamped content is excluded even from a session-owned group.
    One narrow exception: the static/direct owner Agent stamps
    ``local`` (its fixed user_id) while the owner UI principal is
    the email/token-derived id, so an owner-role reader of a
    ``local``-attributed group filters by ``local``; the scoped
    factory stamps the exact request principal, and members and
    automation tokens never receive ``local`` content this way.
    """
    session_id = await _owned_ui_trace_session(request, trace_id)
    records = _parse_trace_log(_trace_log_path())
    group: TraceGroup | None = None
    for candidate in _build_trace_groups(records):
        if candidate.interaction_id == trace_id:
            group = candidate
            break
    admin = _trace_admin_access(request)
    caller = _request_principal_id(request)
    owner = _trace_group_owner(group) if group is not None else None
    allowed = (
        admin
        or session_id is not None
        or (owner is not None and caller is not None and owner == caller)
    )
    if admin:
        filter_principal: str | None = None
    elif owner == "local" and _is_owner_role(request):
        filter_principal = "local"
    else:
        filter_principal = caller or ""
    return session_id, group, filter_principal, allowed


def _is_owner_role(request: web.Request) -> bool:
    identity = _request_identity(request)
    return identity is not None and identity.role == "owner"


def _trace_admin_access(request: web.Request) -> bool:
    if _is_admin_bearer(request):
        return True
    identity = _request_identity(request)
    # Opt-in local bypass is a single-user owner lane.
    return identity is not None and identity.auth_method == "local"


async def _require_owned_ui_trace(
    request: web.Request,
    trace_id: str,
) -> web.Response | None:
    if not trace_id:
        return error_response(
            status=400,
            message="trace_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    if await _owned_ui_trace_session(request, trace_id) is None:
        return _trace_not_found_response()
    return None


def _trace_not_found_response() -> web.Response:
    return error_response(
        status=404,
        message="Trace not found.",
        error_type="invalid_request_error",
        code="trace_not_found",
    )


async def handle_approve_session(request: web.Request) -> web.Response:
    session_store = request.app["session_store"]
    admin_error = _require_admin_bearer(request)
    if admin_error is not None:
        return admin_error
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    session_id = payload.get("session_id")
    categories_raw = payload.get("categories", [])
    if not isinstance(session_id, str) or not session_id.strip():
        return error_response(
            status=400,
            message="session_id обязателен.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    categories: set[ApprovalCategory] = set()
    if categories_raw is None:
        categories_raw = []
    if not isinstance(categories_raw, list):
        return error_response(
            status=400,
            message="categories должен быть списком.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    for item in categories_raw:
        if not isinstance(item, str):
            return error_response(
                status=400,
                message="categories содержит нестроковое значение.",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        category = _CATEGORY_MAP.get(item)
        if category is None:
            return error_response(
                status=400,
                message=f"Неизвестная категория: {item}",
                error_type="invalid_request_error",
                code="invalid_request_error",
            )
        categories.add(category)

    approved_categories: set[ApprovalCategory] = set()
    if categories:
        auth_config = request.app["auth_config"]
        approval_scope = AgentScope(
            principal_id=_automation_principal_id(auth_config),
            session_id=session_id.strip(),
        )
        try:
            approved_categories = await session_store.approve(approval_scope, categories)
        except ApprovalStoreCapacityError:
            increment_metric("request_resource_denials_total", reason="approval_limit")
            return error_response(
                status=503,
                message="Approval capacity exceeded.",
                error_type="server_error",
                code="approval_capacity_exceeded",
            )
        # principal_id and the approved categories never enter the
        # log; the session correlation id is the only identifier.
        log_event(
            logger,
            logging.INFO,
            "automation.approval_granted",
            "Automation session approval granted",
            component="automation",
            state="granted",
            reason_code="approval_granted",
            **correlation_fields(session_id=approval_scope.session_id),
        )
    return json_response(
        {
            "session_id": session_id.strip(),
            "session_approved": bool(approved_categories),
            "approved_categories": sorted(approved_categories),
        },
    )
