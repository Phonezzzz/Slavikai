"""Snapshot/signal event ids are real replay positions or absent.

Audit of the class after the successor-incarnation slice: terminal
unsubscribe/flush became identity-bound by queue, but the chat
initial status/workflow snapshot and the chat resync signal still
minted fresh uuid ids that were never appended to the replay
buffer. A client whose last seen event is the initial snapshot
(the normal EventSource ``Last-Event-ID`` right after connect)
reconnected stale and lost the replay of everything published
after the snapshot; a resync signal id read stale again instead of
continuing from the last real cursor. The terminal final
``terminal.closed`` (reason=session_deleted) minted the same
fabricated id, unlike its chat counterpart.

Contract now: an event delivered on either SSE surface either is
in the replay buffer (its id is a replay position) or carries no
id (the cursor does not advance). The initial snapshot is taken
at a known buffer position and carries the buffer tail id, so a
reconnect replays exactly what followed the snapshot.

Negative controls pin chat unsubscribe/flush identity: the
queue-keyed subscriber registry already binds them to the owning
incarnation, so a successor under the same session id neither
absorbs the old subscriber's unsubscribe nor its flush.
"""

from __future__ import annotations

import asyncio
from typing import Any

from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage
from tools.terminal_tool import TerminalTool, _TerminalState


def _hub() -> UIHub:
    return UIHub(storage=InMemoryUISessionStorage())


def _drain(queue: asyncio.Queue[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


async def _publish(hub: UIHub, session_id: str, marker: str) -> str:
    await hub.publish(
        session_id,
        {"type": "message.appended", "payload": {"session_id": session_id, "n": marker}},
    )
    return hub._sessions[session_id].event_buffer[-1].event_id


# --- initial snapshot id is the buffer tail position ---


def test_reconnect_from_initial_snapshot_cursor_replays_what_followed() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        a_id = await _publish(hub, session_id, "A")
        queue, replay, stale, status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=a_id
        )
        assert stale is False and replay == []
        # The snapshot anchors the cursor at the buffer tail, the
        # position it was taken at -- not a fabricated id.
        assert status["id"] == a_id
        assert workflow["id"] == a_id
        await hub.unsubscribe(session_id, queue)
        await _publish(hub, session_id, "B")
        # EventSource reconnect: Last-Event-ID is the workflow
        # snapshot id, the last event the client saw.
        _q2, replay2, stale2, _s2, workflow2 = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=str(workflow["id"])
        )
        assert stale2 is False
        assert [event["payload"]["n"] for event in replay2] == ["B"]
        assert workflow2["id"] == replay2[-1]["id"]

    asyncio.run(run())


def test_cursorless_connect_snapshot_anchors_cursor_at_tail() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        a_id = await _publish(hub, session_id, "A")
        queue, _replay, stale, _status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None
        )
        assert stale is False
        assert workflow["id"] == a_id
        await hub.unsubscribe(session_id, queue)
        await _publish(hub, session_id, "B")
        _q2, replay2, stale2, _s2, _w2 = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=str(workflow["id"])
        )
        assert stale2 is False
        assert [event["payload"]["n"] for event in replay2] == ["B"]

    asyncio.run(run())


def test_initial_snapshot_on_empty_buffer_carries_no_id() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        _queue, _replay, stale, status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None
        )
        assert stale is False
        assert "id" not in status
        assert "id" not in workflow

    asyncio.run(run())


def test_stale_reconnect_recovers_in_one_step() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        await _publish(hub, session_id, "A")
        # Stale cursor: the handler writes the resync signal (no
        # id, cursor unchanged), then the initial snapshot, whose
        # tail id re-anchors the cursor.
        resync = hub.build_resync_required_event(
            session_id=session_id, reason="last_event_id_stale", resync_only=True
        )
        assert "id" not in resync
        queue, _replay, stale, _status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id="not-a-buffer-id"
        )
        assert stale is True
        await hub.unsubscribe(session_id, queue)
        await _publish(hub, session_id, "B")
        _q2, replay2, stale2, _s2, _w2 = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=str(workflow["id"])
        )
        assert stale2 is False
        assert [event["payload"]["n"] for event in replay2] == ["B"]

    asyncio.run(run())


# --- resync signal carries no fabricated id ---


def test_flushed_pending_resync_carries_no_id() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        queue = await hub.subscribe(session_id)
        subscriber = hub._sessions[session_id].subscribers[queue]
        hub._mark_subscriber_out_of_sync(subscriber, reason="subscriber_overflow")
        await hub.flush_pending_resync(session_id, queue)
        events = _drain(queue)
        assert [event["type"] for event in events] == ["session.resync_required"]
        assert "id" not in events[0]

    asyncio.run(run())


def test_snapshot_getters_carry_no_fabricated_id() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        await _publish(hub, session_id, "A")
        status = await hub.get_session_status_event(session_id)
        workflow = await hub.get_session_workflow_event(session_id)
        assert "id" not in status
        assert "id" not in workflow

    asyncio.run(run())


# --- terminal final fact carries no fabricated id ---


def test_terminal_session_deleted_final_fact_carries_no_id() -> None:
    async def run() -> None:
        manager = TerminalTool()
        state = _TerminalState(
            terminal_id="t-s1",
            session_id="s1",
            workspace_root="/tmp",
            spawn_cwd="/tmp",
            rows=24,
            cols=80,
        )
        state.status = "closed"
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        await manager.delete_session("s1")
        events = _drain(queue)
        assert events[-1]["type"] == "terminal.closed"
        assert events[-1]["payload"]["reason"] == "session_deleted"
        assert "id" not in events[-1]

    asyncio.run(run())


# --- negative controls: chat unsubscribe/flush are identity-bound ---


def test_chat_unsubscribe_of_dropped_incarnation_keeps_successor() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        old_queue = await hub.subscribe(session_id)
        await hub.delete_session(session_id)
        _drain(old_queue)
        successor_id = await hub.get_or_create_session("s1", "owner")
        assert successor_id == session_id
        new_queue = await hub.subscribe(session_id)
        # The dropped incarnation's handler finally unsubscribes
        # under the same session id: it must not remove the
        # successor's subscriber.
        await hub.unsubscribe(session_id, old_queue)
        await _publish(hub, session_id, "B")
        assert [event["payload"]["n"] for event in _drain(new_queue)] == ["B"]

    asyncio.run(run())


def test_chat_flush_of_dropped_incarnation_keeps_successor_pending() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        old_queue = await hub.subscribe(session_id)
        await hub.delete_session(session_id)
        _drain(old_queue)
        await hub.get_or_create_session("s1", "owner")
        new_queue = await hub.subscribe(session_id)
        subscriber = hub._sessions[session_id].subscribers[new_queue]
        hub._mark_subscriber_out_of_sync(subscriber, reason="subscriber_overflow")
        # Flushing the dropped incarnation's queue under the same
        # session id must not deliver (or clear) the successor's
        # pending resync.
        await hub.flush_pending_resync(session_id, old_queue)
        assert _drain(new_queue) == []
        assert subscriber.pending_resync is True
        await hub.flush_pending_resync(session_id, new_queue)
        events = _drain(new_queue)
        assert [event["type"] for event in events] == ["session.resync_required"]
        assert "id" not in events[0]

    asyncio.run(run())
