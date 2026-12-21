"""Terminal SSE EOF on session deletion (Interaction result delivery).

The chat events stream ends when its session is dropped
(``session.resync_required`` reason ``session_deleted``); the
terminal stream kept holding the connection on keep-alives after
``terminal.closed`` forever, because the handler loop had no exit
for the session-deleted fact and the state (with its subscriber
accounting) was already gone. These tests pin the same contract on
the terminal surface: session deletion force-delivers a final
``terminal.closed`` with ``reason=session_deleted`` and the stream
ends (EOF); an ordinary terminal close carries no such reason and
does not end the stream.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from server.http.handlers import terminal as terminal_handler
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tools.terminal_tool import TerminalTool, _TerminalState


def _state(session_id: str = "s1", terminal_id: str = "t-s1") -> _TerminalState:
    return _TerminalState(
        terminal_id=terminal_id,
        session_id=session_id,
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


def _final(events: list[dict[str, Any]]) -> dict[str, Any]:
    assert events, "no events delivered"
    event = events[-1]
    assert event["type"] == "terminal.closed"
    assert event["payload"]["reason"] == "session_deleted"
    return event


# --- manager level: the final fact on every drop path ---


def test_delete_session_final_event_carries_session_deleted_reason() -> None:
    async def run() -> None:
        manager = TerminalTool()
        state = _state()
        state.status = "closed"
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        await manager.delete_session("s1")
        event = _final(_drain(queue))
        assert event["payload"]["session_id"] == "s1"
        assert event["payload"]["terminal_id"] == "t-s1"
        assert "s1" not in manager._states

    asyncio.run(run())


def test_concurrent_delete_paths_deliver_final_event_once() -> None:
    async def run() -> None:
        manager = TerminalTool()
        state = _state()
        state.status = "closed"
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")
        # Explicit delete racing the scheduled prune cleanup for the
        # same incarnation: one final fact, not two.
        await asyncio.gather(
            manager._delete_session_state("s1", state),
            manager._delete_session_state("s1", state),
        )
        events = _drain(queue)
        assert len(events) == 1
        _final(events)

    asyncio.run(run())


def test_scheduled_delete_notifies_old_incarnation_successor_survives() -> None:
    async def run() -> None:
        manager = TerminalTool()
        old = _state(terminal_id="t-old")
        old.status = "closed"
        manager._states["s1"] = old
        queue = await manager.subscribe("s1")
        manager.schedule_delete_session("s1")
        # Recreated under the same id before the cleanup runs: the
        # successor survives, but the old incarnation's subscribers
        # still get their final fact -- otherwise their stream is
        # an orphan on keep-alives.
        new = _state(terminal_id="t-new")
        manager._states["s1"] = new
        await asyncio.gather(*tuple(manager._cleanup_tasks))
        assert manager._states["s1"] is new
        event = _final(_drain(queue))
        assert event["payload"]["terminal_id"] == "t-old"

    asyncio.run(run())


def test_hub_drop_and_merge_overwrite_end_terminal_incarnation() -> None:
    """Prune/import funnel: the hub drop callback is the one point
    for explicit delete, TTL/capacity prune and import
    replace/merge-overwrite; each must end the terminal stream."""

    async def run() -> None:
        manager = TerminalTool()
        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            on_session_pruned=lambda _principal, session: manager.schedule_delete_session(session),
        )
        await hub.get_or_create_session("s1", "owner")
        state = _state()
        state.status = "closed"
        manager._states["s1"] = state
        queue = await manager.subscribe("s1")

        # Merge-overwrite: chat subscribers are carried over, but
        # the previous terminal incarnation ends.
        await hub.import_sessions(
            [
                PersistedSession(
                    session_id="s1",
                    created_at="2026-12-21T00:00:00+00:00",
                    updated_at="2026-12-21T00:00:00+00:00",
                    status="ok",
                    decision=None,
                    messages=[],
                )
            ],
            principal_id="owner",
            mode="merge",
        )
        await asyncio.gather(*tuple(manager._cleanup_tasks))
        _final(_drain(queue))
        assert "s1" not in manager._states

        # Explicit session delete through the hub drops the
        # recreated terminal the same way.
        state2 = _state(terminal_id="t-s1-2")
        state2.status = "closed"
        manager._states["s1"] = state2
        queue2 = await manager.subscribe("s1")
        assert await hub.delete_session("s1") is True
        await asyncio.gather(*tuple(manager._cleanup_tasks))
        _final(_drain(queue2))
        assert "s1" not in manager._states

    asyncio.run(run())


# --- handler level: EOF after the final fact, not keep-alive ---


class _FakeStreamResponse:
    instances: list[_FakeStreamResponse] = []

    def __init__(self, *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.headers = headers or {}
        self.writes: list[bytes] = []
        _FakeStreamResponse.instances.append(self)

    async def prepare(self, request: web.Request) -> None:
        return None

    async def write(self, data: bytes) -> None:
        self.writes.append(data)


class _FakeQueue:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)

    async def get(self) -> dict[str, Any]:
        if self._items:
            return self._items.pop(0)
        raise ConnectionResetError("client gone")

    def get_nowait(self) -> dict[str, Any]:
        if self._items:
            return self._items.pop(0)
        raise asyncio.QueueEmpty


class _FakeTerminalManager:
    def __init__(
        self,
        *,
        live: list[dict[str, Any]],
        replay: list[dict[str, Any]] | None = None,
    ) -> None:
        self._queue = _FakeQueue(live)
        self._replay = replay or []
        self.unsubscribed: list[Any] = []

    async def get_snapshot(self, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "status": "running"}

    async def subscribe_with_replay(
        self, session_id: str, *, last_event_id: str | None, from_start: bool = False
    ) -> tuple[_FakeQueue, list[dict[str, Any]], bool]:
        return self._queue, list(self._replay), False

    async def unsubscribe(self, session_id: str, queue: Any) -> None:
        self.unsubscribed.append(queue)

    async def flush_pending_resync(self, session_id: str, queue: Any) -> None:
        return None


@pytest.fixture()
def fake_stream(monkeypatch: pytest.MonkeyPatch) -> type[_FakeStreamResponse]:
    _FakeStreamResponse.instances = []
    monkeypatch.setattr(web, "StreamResponse", _FakeStreamResponse)
    return _FakeStreamResponse


def _request(monkeypatch: pytest.MonkeyPatch, manager: _FakeTerminalManager) -> web.Request:
    class _Binding:
        # Stream-mechanics double for the incarnation binding:
        # always current, like the resolve double it replaces.
        session_id = "session-1"

        async def recheck(self) -> None:
            return None

    async def _resolve(request: web.Request) -> tuple[Any, None]:
        return _Binding(), None

    monkeypatch.setattr(terminal_handler, "_resolve_terminal_binding", _resolve)
    request = make_mocked_request("GET", "/ui/api/terminal/stream", app=web.Application())
    request.app["terminal_manager"] = manager
    request.app["ui_hub"] = object()
    return request


def _written(response: _FakeStreamResponse) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for chunk in b"".join(response.writes).split(b"\n\n"):
        for line in chunk.split(b"\n"):
            if line.startswith(b"data: "):
                events.append(json.loads(line[len(b"data: ") :]))
    return events


def _output(event_id: str) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": "terminal.output",
        "payload": {"session_id": "session-1", "data": "x"},
    }


def _closed(*, session_deleted: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "session_id": "session-1",
        "terminal_id": "t-1",
        "status": "closed",
    }
    if session_deleted:
        payload["reason"] = "session_deleted"
    return {"id": "ev-closed", "type": "terminal.closed", "payload": payload}


def test_stream_ends_after_session_deleted_final_event(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    manager = _FakeTerminalManager(
        live=[_output("ev-1"), _closed(session_deleted=True), _output("ev-after")]
    )
    asyncio.run(terminal_handler.handle_ui_terminal_stream(_request(monkeypatch, manager)))
    written = _written(fake_stream.instances[0])
    # EOF right after the final fact: nothing after it is written,
    # and the subscriber slot is released.
    assert [event["id"] for event in written] == ["ev-1", "ev-closed"]
    assert written[-1]["payload"]["reason"] == "session_deleted"
    assert manager.unsubscribed == [manager._queue]


def test_ordinary_terminal_close_does_not_end_stream(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    manager = _FakeTerminalManager(live=[_closed(session_deleted=False), _output("ev-after")])
    asyncio.run(terminal_handler.handle_ui_terminal_stream(_request(monkeypatch, manager)))
    written = _written(fake_stream.instances[0])
    # Ordinary close semantics unchanged: the stream stays open and
    # a successor terminal's output still flows (the fake queue then
    # simulates the client disconnect).
    assert [event["id"] for event in written] == ["ev-closed", "ev-after"]


def test_delete_after_atomic_subscribe_replay_then_final_event_eof(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    # Subscribe+replay are one locked section: the replay slice
    # (ev-1) and the live queue belong to the same incarnation.
    # A delete after that point force-queues the final fact behind
    # the undelivered live copy of ev-1; the handler writes the
    # replay once, then the final fact, then EOF -- no drain
    # special case, nothing after the final fact.
    manager = _FakeTerminalManager(
        live=[_output("ev-1"), _closed(session_deleted=True), _output("ev-after")],
        replay=[_output("ev-1")],
    )
    asyncio.run(terminal_handler.handle_ui_terminal_stream(_request(monkeypatch, manager)))
    written = _written(fake_stream.instances[0])
    assert [event["id"] for event in written] == ["ev-1", "ev-closed"]
    assert manager.unsubscribed == [manager._queue]
