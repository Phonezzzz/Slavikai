"""Terminal subscriber overflow contract (Interaction result delivery).

The chat events hub never loses a terminal event silently: progress is
evicted first, otherwise the subscriber is marked out of sync and an
explicit resync signal reloads persisted state. The terminal stream
used to discard an overflowed subscriber outright -- the handler kept
the connection alive with keep-alives, output (and the terminal
closed/exited fact) vanished, and the client had no signal to refetch
the snapshot. These tests pin the same contract on the terminal
surface: the subscriber stays registered, overflow becomes an
explicit ``terminal.resync_required`` (reason ``subscriber_overflow``,
no fabricated replay id), terminal facts are must-deliver, and
session deletion force-delivers its closed fact.
"""

from __future__ import annotations

import asyncio
from typing import Any

from tools.terminal_tool import TerminalTool, _TerminalState

QUEUE_SIZE = 16  # TerminalTool clamps subscriber_queue_maxsize to >= 16


def _state(session_id: str = "s1") -> _TerminalState:
    return _TerminalState(
        terminal_id=f"t-{session_id}",
        session_id=session_id,
        workspace_root="/tmp",
        spawn_cwd="/tmp",
        rows=24,
        cols=80,
    )


def _output(index: int) -> dict[str, Any]:
    return {
        "id": f"ev-{index}",
        "type": "terminal.output",
        "payload": {"session_id": "s1", "data": f"chunk-{index}"},
    }


def _drain(queue: asyncio.Queue[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


def _publish(manager: TerminalTool, state: _TerminalState, event: dict[str, Any]) -> None:
    manager._publish_to_subscribers_locked(state, event)


def test_overflow_marks_pending_resync_instead_of_discarding_subscriber() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        for index in range(QUEUE_SIZE):
            _publish(manager, state, _output(index))
        # One past the bound: dropped, but the subscriber is retained
        # and the loss is explicit, not a silent discard.
        _publish(manager, state, _output(QUEUE_SIZE))
        assert queue in state.subscribers
        assert state.subscribers[queue].pending_resync is True
        # Draining frees space; the handler flush delivers the signal.
        first = queue.get_nowait()
        assert first["id"] == "ev-0"
        await manager.flush_pending_resync("s1", queue)
        events = _drain(queue)
        resync = events[-1]
        assert resync["type"] == "terminal.resync_required"
        assert resync["payload"]["reason"] == "subscriber_overflow"
        assert resync["payload"]["session_id"] == "s1"
        assert resync["payload"]["resync_only"] is True
        # Not a replay position: no fabricated cursor id.
        assert "id" not in resync
        assert state.subscribers[queue].pending_resync is False
        # Live events flow again after the signal.
        _publish(manager, state, _output(999))
        assert queue.get_nowait()["id"] == "ev-999"

    asyncio.run(run())


def test_next_publish_flushes_resync_before_new_event() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        for index in range(QUEUE_SIZE + 1):
            _publish(manager, state, _output(index))
        assert state.subscribers[queue].pending_resync is True
        # No drain happened: the next publish evicts droppable output
        # to queue the resync ahead of itself.
        _publish(manager, state, _output(1000))
        events = _drain(queue)
        types = [event["type"] for event in events]
        # The resync was queued by evicting the oldest output; the
        # triggering event itself found a full queue again and is
        # covered by a fresh pending resync (snapshot refetch carries
        # its output), never by silence.
        assert types[-1] == "terminal.resync_required"
        assert "ev-1000" not in [event.get("id") for event in events]
        assert state.subscribers[queue].pending_resync is True

    asyncio.run(run())


def test_terminal_fact_evicts_output_and_still_signals_the_gap() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        for index in range(QUEUE_SIZE):
            _publish(manager, state, _output(index))
        exited = {
            "id": "ev-exited",
            "type": "terminal.exited",
            "payload": {"session_id": "s1", "status": "exited", "exit_code": 0},
        }
        _publish(manager, state, exited)
        events = _drain(queue)
        # The terminal fact is must-deliver: oldest output was evicted.
        assert events[-1]["type"] == "terminal.exited"
        assert "ev-0" not in [event.get("id") for event in events]
        # The evicted output is a gap, so a resync is still owed.
        assert state.subscribers[queue].pending_resync is True
        await manager.flush_pending_resync("s1", queue)
        assert queue.get_nowait()["type"] == "terminal.resync_required"

    asyncio.run(run())


def test_queue_full_of_terminal_facts_keeps_resync_pending_until_drain() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        for index in range(QUEUE_SIZE):
            queue.put_nowait(
                {
                    "id": f"fact-{index}",
                    "type": "terminal.closed",
                    "payload": {"session_id": "s1", "status": "closed"},
                }
            )
        _publish(manager, state, _output(1))
        assert state.subscribers[queue].pending_resync is True
        # Flush cannot evict terminal facts: still pending, queue intact.
        await manager.flush_pending_resync("s1", queue)
        assert state.subscribers[queue].pending_resync is True
        assert queue.qsize() == QUEUE_SIZE
        queue.get_nowait()
        await manager.flush_pending_resync("s1", queue)
        events = _drain(queue)
        assert events[-1]["type"] == "terminal.resync_required"
        assert state.subscribers[queue].pending_resync is False

    asyncio.run(run())


def test_delete_session_force_delivers_closed_over_full_queue() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        state.status = "closed"
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        for index in range(QUEUE_SIZE + 1):
            _publish(manager, state, _output(index))
        assert state.subscribers[queue].pending_resync is True
        await manager.delete_session("s1")
        events = _drain(queue)
        types = [event["type"] for event in events]
        # Pending resync first, then the closed fact: neither is
        # suppressed by the full queue, and the state is gone.
        assert types[-2:] == ["terminal.resync_required", "terminal.closed"]
        assert events[-1]["payload"]["status"] == "closed"
        assert events[-1]["payload"]["reason"] == "session_deleted"
        assert "s1" not in manager._states

    asyncio.run(run())


def test_overflow_of_one_subscriber_does_not_affect_another() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        manager._states["s1"] = state
        slow = await manager.subscribe("s1")
        fast = await manager.subscribe("s1")
        for index in range(QUEUE_SIZE + 5):
            _publish(manager, state, _output(index))
            fast.get_nowait()  # fast consumer keeps up
        assert state.subscribers[slow].pending_resync is True
        assert state.subscribers[fast].pending_resync is False
        assert slow in state.subscribers and fast in state.subscribers

    asyncio.run(run())


def test_flush_for_missing_session_or_subscriber_is_a_noop() -> None:
    async def run() -> None:
        manager = TerminalTool(subscriber_queue_maxsize=QUEUE_SIZE)
        state = _state()
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        await manager.flush_pending_resync("missing", queue)
        await manager.unsubscribe("s1", queue)
        await manager.flush_pending_resync("s1", queue)

    asyncio.run(run())
