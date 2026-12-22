from __future__ import annotations

import asyncio
from collections.abc import Mapping

from aiohttp import web

from server.http.common.auth import _request_principal_id
from server.http.common.responses import error_response
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_header,
)
from server.http.common.sse import encode_sse_event
from server.http_api import (
    UI_SESSION_HEADER,
    _resolve_ui_session_id_for_principal,
    _session_not_found_response,
)
from server.metrics import increment_metric
from server.ui_hub import SessionReplacedError, SubscriberCapacityError, UIHub
from shared.models import JSONValue

EventLane = str | None


def _encode_sse_event(event: Mapping[str, JSONValue]) -> bytes:
    return encode_sse_event(event)


def _event_matches_lane(event: Mapping[str, JSONValue], lane: EventLane) -> bool:
    if lane is None:
        return True
    payload = event.get("payload")
    if not isinstance(payload, dict):
        return True
    event_lane = payload.get("lane")
    if not isinstance(event_lane, str) or event_lane not in {"chat", "workspace"}:
        return True
    return event_lane == lane


async def _handle_ui_events_stream(
    request: web.Request,
    *,
    lane: EventLane = None,
) -> web.StreamResponse:
    hub: UIHub = request.app["ui_hub"]
    session_id, session_error = await _resolve_ui_session_id_for_principal(request, hub)
    if session_error is not None:
        return session_error
    if session_id is None:
        return _session_not_found_response()
    # Bind to the incarnation resolve just verified, before any
    # further await. A session created by resolve for a
    # client-supplied id binds the incarnation creation
    # established; a foreign successor in this window captures
    # None and reads as absent. Subscribing by session id alone
    # would serve a successor installed before the subscribe lock
    # section -- including a foreign principal's -- its replay,
    # status/workflow snapshot and live events.
    principal_id = _request_principal_id(request) or ""
    incarnation = await hub.capture_owned_session_incarnation(session_id, principal_id)
    if incarnation is None:
        return _session_not_found_response()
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
        # Subscribe, replay slice and the initial status/workflow
        # snapshot (active_generation + run_stop included) are one
        # locked section in the hub: replayed events predate the
        # snapshot, live-queued events postdate it, and no event
        # can land in both or slip between snapshot and queue.
        (
            queue,
            replay_events,
            stale_last_event_id,
            initial_status_event,
            initial_workflow_event,
        ) = await hub.subscribe_with_initial_snapshot(
            session_id,
            last_event_id=last_event_id,
            # A genuine cursorless connect replays the bounded
            # buffer (symmetry with the terminal stream); an
            # ambiguous (duplicated) cursor names no position and
            # stays resync-only below.
            from_start=last_event_id is None and not ambiguous_cursor,
            principal_id=principal_id,
            expected_incarnation=incarnation,
        )
    except SessionReplacedError:
        return error_response(
            status=409,
            message="Session was replaced by a newer incarnation.",
            error_type="invalid_request_error",
            code="session_replaced",
        )
    except KeyError:
        return error_response(
            status=404,
            message="Session not found.",
            error_type="invalid_request_error",
            code="session_not_found",
        )
    except SubscriberCapacityError:
        # Refused before prepare: no stream headers, no half-open
        # subscription, live subscribers keep their slots.
        increment_metric("request_resource_denials_total", reason="subscriber_limit")
        return error_response(
            status=503,
            message="Subscriber capacity exceeded.",
            error_type="configuration_error",
            code="subscriber_capacity_exceeded",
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
    # The subscription is released on every exit path, including a
    # disconnect during prepare/replay: an early return here used to
    # leak the subscriber queue for the life of the session.
    try:
        await response.prepare(request)
        # Replay before the fresh snapshots: buffered events predate the
        # snapshot, so writing the snapshot first would let stale replayed
        # status/workflow overwrite it.
        replayed_event_ids: set[str] = set()
        for replay_event in replay_events:
            replay_id = replay_event.get("id")
            if isinstance(replay_id, str) and replay_id:
                replayed_event_ids.add(replay_id)
            if _event_matches_lane(replay_event, lane):
                await response.write(_encode_sse_event(replay_event))
        if ambiguous_cursor or stale_last_event_id:
            # The cursor fell out of the bounded event buffer, or a
            # cursorless replay started after evicted events: the
            # prefix before the replayed suffix is not replayable.
            # Say so explicitly instead of silently continuing --
            # the same reason dialect as the terminal stream. The
            # signal carries no id (not a replay position), and the
            # initial snapshot written right after re-anchors the
            # client cursor at the buffer tail; the client refetch
            # restores whatever the truncated prefix held.
            resync_event = hub.build_resync_required_event(
                session_id=session_id,
                reason=(
                    "replay_truncated"
                    if stale_last_event_id and last_event_id is None
                    else "last_event_id_stale"
                ),
                resync_only=True,
            )
            await response.write(_encode_sse_event(resync_event))
        if _event_matches_lane(initial_status_event, lane):
            await response.write(_encode_sse_event(initial_status_event))
        if _event_matches_lane(initial_workflow_event, lane):
            await response.write(_encode_sse_event(initial_workflow_event))

        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=20)
                # Draining freed queue space: a resync that overflow could
                # not queue behind terminal events can be delivered now.
                await hub.flush_pending_resync(session_id, queue)
                event_id = event.get("id")
                if isinstance(event_id, str) and event_id in replayed_event_ids:
                    continue
                if _event_matches_lane(event, lane):
                    await response.write(_encode_sse_event(event))
                payload = event.get("payload")
                if (
                    event.get("type") == "session.resync_required"
                    and isinstance(payload, dict)
                    and payload.get("reason") == "session_deleted"
                ):
                    # The session is gone; no event can ever follow.
                    # Close instead of holding an orphan stream on
                    # keep-alives -- the client refetches (404) and
                    # stops, or reopens cursorless for a recreated
                    # session.
                    return response
            except asyncio.TimeoutError:  # noqa: UP041
                await response.write(b": keep-alive\n\n")
    except (asyncio.CancelledError, ConnectionResetError):
        pass
    finally:
        await hub.unsubscribe(session_id, queue)
    return response


async def handle_ui_chat_events_stream(request: web.Request) -> web.StreamResponse:
    return await _handle_ui_events_stream(request, lane="chat")
