from __future__ import annotations

import asyncio
from typing import cast

from aiohttp import web

from server.http.common.json_body import json_object_or_error
from server.http.common.json_numbers import is_json_int
from server.http.common.responses import error_response, json_response
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_header,
)
from server.http.common.sse import encode_sse_event
from server.http_api import (
    UI_SESSION_HEADER,
    _load_effective_session_security,
    _resolve_ui_session_id_for_principal,
    _session_not_found_response,
    _workspace_root_for_session,
)
from server.metrics import increment_metric
from server.ui_hub import UIHub
from shared.models import JSONValue
from shared.sandbox_execution import SandboxExecutionReason, SandboxExecutionUnavailable
from tools.terminal_tool import TerminalSubscriberCapacityError, TerminalTool


def _encode_sse_event(event: dict[str, JSONValue]) -> bytes:
    return encode_sse_event(event)


def _is_session_deleted_event(event: dict[str, JSONValue]) -> bool:
    payload = event.get("payload")
    return (
        event.get("type") == "terminal.closed"
        and isinstance(payload, dict)
        and payload.get("reason") == "session_deleted"
    )


async def _resolve_terminal_session_id(
    request: web.Request,
) -> tuple[str | None, web.Response | None]:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return None, session_error
    if session_id is None:
        return None, _session_not_found_response()
    return session_id, None


def _terminal_manager(request: web.Request) -> TerminalTool:
    return cast(TerminalTool, request.app["terminal_manager"])


async def _require_terminal_yolo(request: web.Request, session_id: str) -> web.Response | None:
    hub: UIHub = request.app["ui_hub"]
    _, effective_policy = await _load_effective_session_security(hub=hub, session_id=session_id)
    profile_raw = effective_policy.get("profile")
    profile = profile_raw.strip().lower() if isinstance(profile_raw, str) else "sandbox"
    if profile == "yolo":
        return None
    return error_response(
        status=403,
        message="Real terminal requires policy.profile == 'yolo'.",
        error_type="forbidden",
        code="terminal_yolo_required",
    )


def _terminal_absent_payload(*, session_id: str, workspace_root: str) -> dict[str, JSONValue]:
    return {
        "session_id": session_id,
        "terminal": {
            "terminal_id": None,
            "status": "not_started",
            "workspace_root": workspace_root,
            "spawn_cwd": None,
            "rows": None,
            "cols": None,
            "created_at": None,
            "updated_at": None,
            "closed_at": None,
            "exit_code": None,
            "output": "",
        },
    }


def _normalize_dimension(value: object, *, default: int) -> int:
    if not is_json_int(value):
        return default
    if value < 1:
        return default
    if value > 500:
        return 500
    return value


async def handle_ui_terminal_create(request: web.Request) -> web.Response:
    session_id, session_error = await _resolve_terminal_session_id(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    yolo_error = await _require_terminal_yolo(request, session_id)
    if yolo_error is not None:
        return yolo_error
    # Absent/empty/null body keeps the legacy default dimensions;
    # a present unreadable body (duplicate keys, NaN, malformed)
    # is a typed refusal, not a silent default.
    payload, payload_error = await json_object_or_error(request, allow_empty=True, allow_null=True)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    workspace_root = str(await _workspace_root_for_session(request.app["ui_hub"], session_id))
    rows = _normalize_dimension(payload.get("rows"), default=24)
    cols = _normalize_dimension(payload.get("cols"), default=80)
    try:
        snapshot = await _terminal_manager(request).create_or_get(
            session_id,
            workspace_root=workspace_root,
            rows=rows,
            cols=cols,
        )
    except SandboxExecutionUnavailable as exc:
        return error_response(
            status=503,
            message=str(exc),
            error_type="execution_unavailable",
            code=SandboxExecutionReason.UNAVAILABLE.value,
        )
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_get(request: web.Request) -> web.Response:
    session_id, session_error = await _resolve_terminal_session_id(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    workspace_root = str(await _workspace_root_for_session(request.app["ui_hub"], session_id))
    snapshot = await _terminal_manager(request).get_snapshot(session_id)
    payload: dict[str, JSONValue]
    if snapshot is not None:
        payload = {"session_id": session_id, "terminal": snapshot}
    else:
        payload = _terminal_absent_payload(session_id=session_id, workspace_root=workspace_root)
    response = json_response(payload)
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_input(request: web.Request) -> web.Response:
    session_id, session_error = await _resolve_terminal_session_id(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    yolo_error = await _require_terminal_yolo(request, session_id)
    if yolo_error is not None:
        return yolo_error
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    input_raw = payload.get("input")
    if not isinstance(input_raw, str):
        return error_response(
            status=400,
            message="input должен быть строкой.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    try:
        snapshot = await _terminal_manager(request).write_input(session_id, input_raw)
    except SandboxExecutionUnavailable as exc:
        return error_response(
            status=503,
            message=str(exc),
            error_type="execution_unavailable",
            code=SandboxExecutionReason.UNAVAILABLE.value,
        )
    except KeyError:
        return error_response(
            status=404,
            message="Terminal not started.",
            error_type="invalid_request_error",
            code="terminal_not_started",
        )
    except RuntimeError as exc:
        return error_response(
            status=409,
            message=str(exc),
            error_type="invalid_request_error",
            code="terminal_not_running",
        )
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_resize(request: web.Request) -> web.Response:
    session_id, session_error = await _resolve_terminal_session_id(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    yolo_error = await _require_terminal_yolo(request, session_id)
    if yolo_error is not None:
        return yolo_error
    payload, payload_error = await json_object_or_error(request)
    if payload_error is not None:
        return payload_error
    assert payload is not None
    rows_raw = payload.get("rows")
    cols_raw = payload.get("cols")
    if not is_json_int(rows_raw) or not is_json_int(cols_raw):
        return error_response(
            status=400,
            message="rows и cols должны быть int.",
            error_type="invalid_request_error",
            code="invalid_request_error",
        )
    rows = _normalize_dimension(rows_raw, default=24)
    cols = _normalize_dimension(cols_raw, default=80)
    try:
        snapshot = await _terminal_manager(request).resize(session_id, rows=rows, cols=cols)
    except SandboxExecutionUnavailable as exc:
        return error_response(
            status=503,
            message=str(exc),
            error_type="execution_unavailable",
            code=SandboxExecutionReason.UNAVAILABLE.value,
        )
    except KeyError:
        return error_response(
            status=404,
            message="Terminal not started.",
            error_type="invalid_request_error",
            code="terminal_not_started",
        )
    except RuntimeError as exc:
        return error_response(
            status=409,
            message=str(exc),
            error_type="invalid_request_error",
            code="terminal_not_running",
        )
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_close(request: web.Request) -> web.Response:
    session_id, session_error = await _resolve_terminal_session_id(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    workspace_root = str(await _workspace_root_for_session(request.app["ui_hub"], session_id))
    try:
        snapshot = await _terminal_manager(request).close(session_id)
    except KeyError:
        response = json_response(
            _terminal_absent_payload(session_id=session_id, workspace_root=workspace_root)
        )
        response.headers[UI_SESSION_HEADER] = session_id
        return response
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_stream(request: web.Request) -> web.StreamResponse:
    session_id, session_error = await _resolve_terminal_session_id(request)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    manager = _terminal_manager(request)
    snapshot = await manager.get_snapshot(session_id)
    if snapshot is None:
        return error_response(
            status=404,
            message="Terminal not started.",
            error_type="invalid_request_error",
            code="terminal_not_started",
        )
    try:
        last_event_id_raw = single_header(request, "Last-Event-ID")
        ambiguous_cursor = False
    except AmbiguousHeaderError:
        # A duplicated cursor names no replay position: resync
        # instead of replaying from whichever value came first.
        last_event_id_raw = None
        ambiguous_cursor = True
    last_event_id = (
        last_event_id_raw.strip()
        if isinstance(last_event_id_raw, str) and last_event_id_raw.strip()
        else None
    )
    try:
        queue = await manager.subscribe(session_id)
    except TerminalSubscriberCapacityError:
        # Refused before prepare, same typed shape as the chat
        # events stream; live subscribers keep their slots.
        increment_metric("request_resource_denials_total", reason="subscriber_limit")
        return error_response(
            status=503,
            message="Subscriber capacity exceeded.",
            error_type="configuration_error",
            code="subscriber_capacity_exceeded",
        )
    except KeyError:
        # Deleted between the snapshot check and subscribe: the same
        # typed refusal as a never-started terminal, not a 500.
        return error_response(
            status=404,
            message="Terminal not started.",
            error_type="invalid_request_error",
            code="terminal_not_started",
        )
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-store, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            UI_SESSION_HEADER: session_id,
        },
    )
    # Subscribe happens before the replay slice is read, so an event
    # published inside that window is in the live queue AND in the
    # replay: replayed ids are suppressed on the live side, exactly
    # like the chat events stream, so output is delivered once. The
    # subscription is released on every exit path, including a
    # disconnect during prepare/replay.
    try:
        await response.prepare(request)
        try:
            replay_events, stale_last_event_id = await manager.get_events_since(
                session_id,
                last_event_id=last_event_id,
                # A genuine cursorless connect replays the bounded
                # buffer; an ambiguous (duplicated) cursor names no
                # position and stays resync-only below.
                from_start=last_event_id is None and not ambiguous_cursor,
            )
        except KeyError:
            # Session deleted after subscribe: the state is gone and
            # delete_session force-queued the final
            # terminal.closed (reason=session_deleted) behind any
            # undelivered events. Drain what is already queued up
            # to that final fact, then end the stream -- returning
            # here without draining would drop the final fact, and
            # entering the live loop would hold an orphan stream
            # on keep-alives forever.
            while True:
                try:
                    queued = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                await response.write(_encode_sse_event(queued))
                if _is_session_deleted_event(queued):
                    break
            return response
        replayed_event_ids: set[str] = set()
        for replay_event in replay_events:
            replay_id = replay_event.get("id")
            if isinstance(replay_id, str) and replay_id:
                replayed_event_ids.add(replay_id)
            await response.write(_encode_sse_event(replay_event))
        if ambiguous_cursor or stale_last_event_id:
            # The cursor fell out of the bounded event buffer, or a
            # cursorless replay started after evicted events: output
            # before the replayed suffix is not replayable. Say so
            # explicitly instead of silently continuing. The signal
            # carries no id: it is not a replay position (the manager
            # only knows buffer ids, so a fabricated cursor would
            # resync-loop on reconnect). The client contract is to
            # close the stream, refetch the snapshot, and reopen with
            # the snapshot's last_event_id cursor (cursorless only
            # when it is null); live events after the signal carry
            # real buffer ids again.
            resync_event: dict[str, JSONValue] = {
                "type": "terminal.resync_required",
                "payload": {
                    "session_id": session_id,
                    "reason": (
                        "replay_truncated"
                        if stale_last_event_id and last_event_id is None and not ambiguous_cursor
                        else "last_event_id_stale"
                    ),
                    "resync_only": True,
                },
            }
            await response.write(_encode_sse_event(resync_event))
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=20)
                # Draining freed queue space: a resync that overflow
                # could not queue can be delivered now, exactly like
                # the chat events stream.
                await manager.flush_pending_resync(session_id, queue)
                event_id = event.get("id")
                if isinstance(event_id, str) and event_id in replayed_event_ids:
                    continue
                await response.write(_encode_sse_event(event))
                if _is_session_deleted_event(event):
                    # The session (this terminal incarnation) is
                    # gone; no event can ever follow. Close instead
                    # of holding an orphan stream on keep-alives --
                    # the client refetches (terminal_not_started)
                    # and stops, or reopens after recreating. An
                    # ordinary terminal.closed carries no such
                    # reason and does not end the stream: a
                    # successor terminal in the same session keeps
                    # publishing to it. The finally below releases
                    # the subscriber slot; the state (and its slot
                    # accounting) is already gone with the session.
                    return response
            except TimeoutError:
                await response.write(b": keep-alive\n\n")
    except (asyncio.CancelledError, ConnectionResetError):
        pass
    finally:
        await manager.unsubscribe(session_id, queue)
    return response
