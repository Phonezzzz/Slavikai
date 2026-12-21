"""Successor-incarnation cursor/stream semantics (Interaction delivery).

A session/terminal id can be reused by a successor incarnation
(delete + recreate, TTL/capacity prune, import replace/merge
overwrite). The audit of the class found one live defect and one
silent successor:

- Terminal subscribe and the replay slice were separate lock
  acquisitions (the chat stream is atomic). A delete + successor
  install between them made the stream replay the successor's
  buffer while its live queue was the dropped incarnation's:
  successor output, then the old final ``session_deleted`` fact
  and EOF, successor live events never delivered.
- Chat import merge-overwrite carried live subscribers into the
  successor incarnation silently: content replaced wholesale,
  replay buffer reset, no fact -- other tabs applied successor
  events on top of the previous incarnation until reconnect.

Negative controls pin what was already closed: a cursor minted by
a previous incarnation reads stale (typed resync) on both
surfaces, the snapshot ``last_event_id`` is incarnation-bound, and
a brand-new merge import notifies nobody.
"""

from __future__ import annotations

import asyncio
from typing import Any

from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tools.terminal_tool import TerminalTool, _TerminalState


def _terminal_state(terminal_id: str) -> _TerminalState:
    return _TerminalState(
        terminal_id=terminal_id,
        session_id="s1",
        workspace_root="/tmp",
        spawn_cwd="/tmp",
        rows=24,
        cols=80,
    )


def _drain(queue: asyncio.Queue[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


def _persisted(session_id: str) -> PersistedSession:
    return PersistedSession(
        session_id=session_id,
        created_at="2026-12-21T00:00:00+00:00",
        updated_at="2026-12-21T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[],
    )


# --- terminal: queue and replay are one incarnation ---


def test_terminal_subscribe_with_replay_binds_queue_and_slice() -> None:
    async def run() -> None:
        manager = TerminalTool()
        old = _terminal_state("t-old")
        manager._states["s1"] = old
        manager._append_event_locked(
            old,
            "terminal.output",
            {"session_id": "s1", "terminal_id": "t-old", "data": "old-0"},
        )
        queue, replay, stale = await manager.subscribe_with_replay(
            "s1", last_event_id=None, from_start=True
        )
        assert stale is False
        assert [event["payload"]["data"] for event in replay] == ["old-0"]
        # Delete + successor under the same session id after the
        # atomic subscribe: the successor's events never enter
        # this queue, and the old incarnation's final fact is
        # delivered exactly once.
        await manager.delete_session("s1")
        new = _terminal_state("t-new")
        manager._states["s1"] = new
        manager._append_event_locked(
            new,
            "terminal.output",
            {"session_id": "s1", "terminal_id": "t-new", "data": "new-0"},
        )
        manager._publish_to_subscribers_locked(new, new.event_buffer[-1].event)
        events = _drain(queue)
        assert [event["type"] for event in events] == ["terminal.closed"]
        assert events[0]["payload"]["reason"] == "session_deleted"
        assert events[0]["payload"]["terminal_id"] == "t-old"
        # The successor is untouched and keeps its own subscribers.
        assert manager._states["s1"] is new
        assert new.subscribers == {}

    asyncio.run(run())


def test_terminal_old_incarnation_cursor_is_stale_on_successor() -> None:
    async def run() -> None:
        manager = TerminalTool()
        old = _terminal_state("t-old")
        manager._states["s1"] = old
        manager._append_event_locked(
            old,
            "terminal.output",
            {"session_id": "s1", "terminal_id": "t-old", "data": "old-0"},
        )
        old_cursor = old.event_buffer[-1].event_id
        snapshot = await manager.get_snapshot("s1")
        assert snapshot is not None
        assert snapshot["last_event_id"] == old_cursor
        await manager.delete_session("s1")
        new = _terminal_state("t-new")
        manager._states["s1"] = new
        manager._append_event_locked(
            new,
            "terminal.output",
            {"session_id": "s1", "terminal_id": "t-new", "data": "new-0"},
        )
        # Snapshot cursor of the old incarnation names no position
        # in the successor: stale resync, no successor suffix
        # replayed as if the position were valid.
        _queue, replay, stale = await manager.subscribe_with_replay("s1", last_event_id=old_cursor)
        assert replay == []
        assert stale is True
        # Cursorless on the successor is coherent: its own buffer,
        # its own live queue.
        queue, replay, stale = await manager.subscribe_with_replay(
            "s1", last_event_id=None, from_start=True
        )
        assert stale is False
        assert [event["payload"]["data"] for event in replay] == ["new-0"]
        assert queue in new.subscribers

    asyncio.run(run())


def test_terminal_unsubscribe_and_flush_are_identity_bound() -> None:
    async def run() -> None:
        manager = TerminalTool()
        old = _terminal_state("t-old")
        manager._states["s1"] = old
        queue = await manager.subscribe("s1")
        # Successor replaces the state while the old subscriber is
        # still registered on the old incarnation (scheduled
        # cleanup has not run yet).
        new = _terminal_state("t-new")
        manager._states["s1"] = new
        new_queue = await manager.subscribe("s1")
        # Unsubscribe of the old queue must not touch the
        # successor's subscriber accounting.
        await manager.unsubscribe("s1", queue)
        assert queue not in old.subscribers
        assert new_queue in new.subscribers
        # Flush for a queue no incarnation owns is a no-op, not an
        # error and not a delivery into the successor.
        orphan: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        await manager.flush_pending_resync("s1", orphan)
        assert _drain(new_queue) == []

    asyncio.run(run())


# --- chat: successor semantics ---


def test_chat_old_incarnation_cursor_is_stale_on_successor() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.get_or_create_session("s1", "owner")
        await hub.publish("s1", {"type": "message.append", "payload": {"session_id": "s1"}})
        cursor = hub._sessions["s1"].event_buffer[-1].event_id
        await hub.delete_session("s1")
        await hub.get_or_create_session("s1", "owner")
        await hub.publish(
            "s1",
            {"type": "message.append", "payload": {"session_id": "s1", "data": "successor"}},
        )
        _queue, replay, stale, _status, _workflow = await hub.subscribe_with_initial_snapshot(
            "s1", last_event_id=cursor
        )
        assert replay == []
        assert stale is True

    asyncio.run(run())


def test_chat_merge_overwrite_notifies_carried_subscribers() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), subscriber_queue_maxsize=16)
        await hub.get_or_create_session("s1", "owner")
        queue = await hub.subscribe("s1")
        # Fill the queue with terminal events: the replaced fact
        # must still be force-delivered, superseding the oldest.
        for index in range(16):
            queue.put_nowait(
                {"id": f"ev-{index}", "type": "message.append", "payload": {"session_id": "s1"}}
            )
        imported = await hub.import_sessions([_persisted("s1")], principal_id="owner", mode="merge")
        assert imported == 1
        events = _drain(queue)
        signal = events[-1]
        assert signal["type"] == "session.resync_required"
        assert signal["payload"]["reason"] == "session_replaced"
        assert signal["payload"]["session_id"] == "s1"
        assert signal["payload"]["resync_only"] is True
        assert "id" not in signal  # not a replay position
        # The stream stays open on the successor: a later publish
        # still reaches the carried subscriber.
        await hub.publish(
            "s1",
            {"type": "message.append", "payload": {"session_id": "s1", "data": "successor"}},
        )
        events = _drain(queue)
        assert [event["payload"].get("data") for event in events] == ["successor"]

    asyncio.run(run())


def test_chat_merge_import_of_new_session_notifies_nobody() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.get_or_create_session("s1", "owner")
        queue = await hub.subscribe("s1")
        imported = await hub.import_sessions([_persisted("s2")], principal_id="owner", mode="merge")
        assert imported == 1
        assert _drain(queue) == []

    asyncio.run(run())
