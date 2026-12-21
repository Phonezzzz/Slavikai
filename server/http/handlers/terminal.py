from __future__ import annotations

import asyncio
from typing import cast

from aiohttp import web

from server.http.common.auth import _request_principal_id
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


class _IncarnationRefusal(Exception):
    """Typed refusal: the terminal session was replaced meanwhile.

    Raised at incarnation rechecks inside the terminal handlers,
    caught at their edge: a same-principal successor answers
    409 session_replaced, a foreign or absent one
    404 session_not_found (no existence oracle, no successor
    terminal state, output, workspace root or security profile in
    the answer), and nothing of the successor was closed,
    subscribed or served by the stale request.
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


class _TerminalBinding:
    """The session incarnation whose ownership resolve verified.

    A session id alone does not name an incarnation: import
    replace/merge-overwrite and delete+recreate install a
    successor under the same id without taking any handler lock,
    so every await after resolve (security load, request body,
    workspace-root read, snapshot, subscribe) is a window in
    which the successor -- including a foreign principal's --
    would otherwise receive the stale terminal operation.
    """

    def __init__(
        self,
        *,
        hub: UIHub,
        session_id: str,
        principal_id: str,
        incarnation: str,
    ) -> None:
        self._hub = hub
        self.session_id = session_id
        self._principal_id = principal_id
        self._incarnation = incarnation

    async def state(self) -> str:
        """``current``, ``own`` successor, or ``foreign``/absent."""
        current = await self._hub.capture_owned_session_incarnation(
            self.session_id,
            self._principal_id,
        )
        if current is None:
            return "foreign"
        if current != self._incarnation:
            return "own"
        return "current"

    async def recheck(self) -> None:
        """Refuse typed if the captured incarnation was replaced."""
        state = await self.state()
        if state == "own":
            raise _IncarnationRefusal(_session_replaced_response())
        if state == "foreign":
            raise _IncarnationRefusal(_session_not_found_response())

    async def recheck_committed(self) -> bool:
        """Final check after an effect committed on the captured
        incarnation. Returns True while current; an own successor
        is reported the committed result without successor state
        and without inviting a duplicate (False), a foreign or
        absent one answers 404 at the end."""
        state = await self.state()
        if state == "current":
            return True
        if state == "own":
            return False
        raise _IncarnationRefusal(_session_not_found_response())


async def _resolve_terminal_binding(
    request: web.Request,
) -> tuple[_TerminalBinding | None, web.Response | None]:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return None, session_error
    if session_id is None:
        return None, _session_not_found_response()
    # Bind to the incarnation resolve just verified, before any
    # further await. A session created by resolve for a
    # client-supplied id binds the incarnation creation
    # established; a foreign successor in this window captures
    # None and reads as absent.
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return None, _session_not_found_response()
    binding = _TerminalBinding(
        hub=hub,
        session_id=session_id,
        principal_id=principal_id,
        incarnation=incarnation,
    )
    return binding, None


def _terminal_manager(request: web.Request) -> TerminalTool:
    return cast(TerminalTool, request.app["terminal_manager"])


async def _require_terminal_yolo(
    request: web.Request,
    binding: _TerminalBinding,
) -> web.Response | None:
    hub: UIHub = request.app["ui_hub"]
    _, effective_policy = await _load_effective_session_security(
        hub=hub,
        session_id=binding.session_id,
    )
    # The loaded profile may already be a successor's: refuse
    # typed before it can answer the stale request (a yolo oracle
    # in either direction).
    await binding.recheck()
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
    binding, session_error = await _resolve_terminal_binding(request)
    if session_error is not None:
        return session_error
    assert binding is not None
    session_id = binding.session_id
    try:
        yolo_error = await _require_terminal_yolo(request, binding)
        if yolo_error is not None:
            return yolo_error
        # Absent/empty/null body keeps the legacy default dimensions;
        # a present unreadable body (duplicate keys, NaN, malformed)
        # is a typed refusal, not a silent default.
        payload, payload_error = await json_object_or_error(
            request,
            allow_empty=True,
            allow_null=True,
        )
        if payload_error is not None:
            return payload_error
        assert payload is not None
        await binding.recheck()
        workspace_root = str(await _workspace_root_for_session(request.app["ui_hub"], session_id))
        await binding.recheck()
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
            # No effect committed: a successor in the manager
            # window refuses typed instead of the fence answer.
            await binding.recheck()
            return error_response(
                status=503,
                message=str(exc),
                error_type="execution_unavailable",
                code=SandboxExecutionReason.UNAVAILABLE.value,
            )
        await binding.recheck_committed()
    except _IncarnationRefusal as refusal:
        return refusal.response
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_get(request: web.Request) -> web.Response:
    binding, session_error = await _resolve_terminal_binding(request)
    if session_error is not None:
        return session_error
    assert binding is not None
    session_id = binding.session_id
    try:
        workspace_root = str(await _workspace_root_for_session(request.app["ui_hub"], session_id))
        await binding.recheck()
        snapshot = await _terminal_manager(request).get_snapshot(session_id)
        # A snapshot read across a replacement is discarded, not
        # served: it may already be the successor's output.
        await binding.recheck()
    except _IncarnationRefusal as refusal:
        return refusal.response
    payload: dict[str, JSONValue]
    if snapshot is not None:
        payload = {"session_id": session_id, "terminal": snapshot}
    else:
        payload = _terminal_absent_payload(session_id=session_id, workspace_root=workspace_root)
    response = json_response(payload)
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_input(request: web.Request) -> web.Response:
    binding, session_error = await _resolve_terminal_binding(request)
    if session_error is not None:
        return session_error
    assert binding is not None
    session_id = binding.session_id
    try:
        yolo_error = await _require_terminal_yolo(request, binding)
        if yolo_error is not None:
            return yolo_error
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None
        await binding.recheck()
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
            await binding.recheck()
            return error_response(
                status=503,
                message=str(exc),
                error_type="execution_unavailable",
                code=SandboxExecutionReason.UNAVAILABLE.value,
            )
        except KeyError:
            await binding.recheck()
            return error_response(
                status=404,
                message="Terminal not started.",
                error_type="invalid_request_error",
                code="terminal_not_started",
            )
        except RuntimeError as exc:
            await binding.recheck()
            return error_response(
                status=409,
                message=str(exc),
                error_type="invalid_request_error",
                code="terminal_not_running",
            )
        await binding.recheck_committed()
    except _IncarnationRefusal as refusal:
        return refusal.response
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_resize(request: web.Request) -> web.Response:
    binding, session_error = await _resolve_terminal_binding(request)
    if session_error is not None:
        return session_error
    assert binding is not None
    session_id = binding.session_id
    try:
        yolo_error = await _require_terminal_yolo(request, binding)
        if yolo_error is not None:
            return yolo_error
        payload, payload_error = await json_object_or_error(request)
        if payload_error is not None:
            return payload_error
        assert payload is not None
        await binding.recheck()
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
            snapshot = await _terminal_manager(request).resize(
                session_id,
                rows=rows,
                cols=cols,
            )
        except SandboxExecutionUnavailable as exc:
            await binding.recheck()
            return error_response(
                status=503,
                message=str(exc),
                error_type="execution_unavailable",
                code=SandboxExecutionReason.UNAVAILABLE.value,
            )
        except KeyError:
            await binding.recheck()
            return error_response(
                status=404,
                message="Terminal not started.",
                error_type="invalid_request_error",
                code="terminal_not_started",
            )
        except RuntimeError as exc:
            await binding.recheck()
            return error_response(
                status=409,
                message=str(exc),
                error_type="invalid_request_error",
                code="terminal_not_running",
            )
        await binding.recheck_committed()
    except _IncarnationRefusal as refusal:
        return refusal.response
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_close(request: web.Request) -> web.Response:
    binding, session_error = await _resolve_terminal_binding(request)
    if session_error is not None:
        return session_error
    assert binding is not None
    session_id = binding.session_id
    manager = _terminal_manager(request)
    try:
        workspace_root = str(await _workspace_root_for_session(request.app["ui_hub"], session_id))
        await binding.recheck()
        predecessor = await manager.get_snapshot(session_id)
        await binding.recheck()
        try:
            snapshot = await manager.close(session_id)
        except KeyError:
            # Nothing was closed: a successor in the close window
            # refuses typed instead of the absent payload (which
            # would carry a root read for the predecessor).
            await binding.recheck()
            response = json_response(
                _terminal_absent_payload(
                    session_id=session_id,
                    workspace_root=workspace_root,
                )
            )
            response.headers[UI_SESSION_HEADER] = session_id
            return response
        state = await binding.state()
        if state == "foreign":
            raise _IncarnationRefusal(_session_not_found_response())
        if state == "own" and (
            predecessor is None or snapshot.get("terminal_id") != predecessor.get("terminal_id")
        ):
            # The returned snapshot is not provably the captured
            # incarnation's terminal: never serve a successor's.
            raise _IncarnationRefusal(_session_replaced_response())
    except _IncarnationRefusal as refusal:
        return refusal.response
    response = json_response({"session_id": session_id, "terminal": snapshot})
    response.headers[UI_SESSION_HEADER] = session_id
    return response


async def handle_ui_terminal_stream(request: web.Request) -> web.StreamResponse:
    binding, session_error = await _resolve_terminal_binding(request)
    if session_error is not None:
        return session_error
    assert binding is not None
    session_id = binding.session_id
    manager = _terminal_manager(request)
    try:
        snapshot = await manager.get_snapshot(session_id)
        await binding.recheck()
    except _IncarnationRefusal as refusal:
        return refusal.response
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
        # Subscribe and the replay slice are one locked section in
        # the manager, exactly like the chat events stream: the
        # queue and the replay belong to the same terminal
        # incarnation. Slicing the replay after subscribing let a
        # session delete + successor install land in between, so
        # the stream replayed the successor's buffer while its
        # live queue was the dropped incarnation's (final
        # session_deleted fact, then EOF; successor live events
        # never delivered). A genuine cursorless connect replays
        # the bounded buffer; an ambiguous (duplicated) cursor
        # names no position and stays resync-only below.
        queue, replay_events, stale_last_event_id = await manager.subscribe_with_replay(
            session_id,
            last_event_id=last_event_id,
            from_start=last_event_id is None and not ambiguous_cursor,
        )
    except TerminalSubscriberCapacityError:
        try:
            await binding.recheck()
        except _IncarnationRefusal as refusal:
            return refusal.response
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
        try:
            await binding.recheck()
        except _IncarnationRefusal as refusal:
            return refusal.response
        # Deleted between the snapshot check and subscribe: the same
        # typed refusal as a never-started terminal, not a 500.
        return error_response(
            status=404,
            message="Terminal not started.",
            error_type="invalid_request_error",
            code="terminal_not_started",
        )
    try:
        # A successor installed across the subscribe must not be
        # streamed to the predecessor's caller, and the replay
        # slice is discarded with the subscription. Cleanup
        # covers every exit from this check, including task
        # cancellation while it waits on the hub lock: the
        # subscription is already registered, and a leaked queue
        # would spend subscriber capacity until the state drops.
        await binding.recheck()
    except _IncarnationRefusal as refusal:
        await manager.unsubscribe(session_id, queue)
        return refusal.response
    except BaseException:
        await manager.unsubscribe(session_id, queue)
        raise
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
    # The subscription is released on every exit path, including a
    # disconnect during prepare/replay. Deletion after the atomic
    # subscribe+replay needs no special drain: delete_session
    # force-queues the final terminal.closed
    # (reason=session_deleted) behind any undelivered events of
    # this incarnation, the live loop writes it and ends the
    # stream -- even when a successor is already installed under
    # the same session id, whose events never enter this queue.
    try:
        await response.prepare(request)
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
                        if stale_last_event_id and last_event_id is None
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
