"""Cursorless terminal connect replay contract (Interaction delivery).

A cursorless terminal stream used to replay nothing: output and the
terminal exited/closed fact published before the first connect, or
between a snapshot fetch and subscribe, were silently lost and the
stream held keep-alives as if the terminal were still running. The
chat surface does not have this gap (atomic subscribe + replay +
initial snapshot); the terminal surface now replays its whole bounded
buffer on a genuine cursorless connect, signals a truncated prefix
when the buffer already evicted events, and the snapshot carries the
replay position (``last_event_id``) so a refetch reopens exactly
after the snapshot -- no gap, no duplicate output, no resync loop.
An ambiguous (duplicated) cursor still names no position and stays
resync-only.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from server.http.handlers import terminal as terminal_handler
from tools.terminal_tool import TerminalTool, _TerminalState

BUFFER_SIZE = 16  # TerminalTool clamps event_buffer_size to >= 16


def _manager_with_events(count: int) -> tuple[TerminalTool, _TerminalState]:
    manager = TerminalTool(event_buffer_size=BUFFER_SIZE)
    state = _TerminalState(
        terminal_id="t-s1",
        session_id="s1",
        workspace_root="/tmp",
        spawn_cwd="/tmp",
        rows=24,
        cols=80,
    )
    manager._states["s1"] = state
    for index in range(count):
        manager._append_event_locked(
            state,
            "terminal.output",
            {"session_id": "s1", "data": f"chunk-{index}"},
        )
    return manager, state


def test_cursorless_replay_delivers_buffered_output_and_terminal_fact() -> None:
    async def run() -> None:
        manager, state = _manager_with_events(3)
        manager._append_event_locked(
            state,
            "terminal.exited",
            {"session_id": "s1", "terminal_id": "t-s1", "status": "exited", "exit_code": 0},
        )
        events, truncated = await manager.get_events_since(
            "s1", last_event_id=None, from_start=True
        )
        assert truncated is False
        assert [event["type"] for event in events] == [
            "terminal.output",
            "terminal.output",
            "terminal.output",
            "terminal.exited",
        ]
        assert [event["payload"]["data"] for event in events[:3]] == [
            "chunk-0",
            "chunk-1",
            "chunk-2",
        ]

    asyncio.run(run())


def test_cursorless_replay_signals_truncated_prefix_after_eviction() -> None:
    async def run() -> None:
        manager, _state = _manager_with_events(BUFFER_SIZE + 2)
        events, truncated = await manager.get_events_since(
            "s1", last_event_id=None, from_start=True
        )
        assert truncated is True
        assert len(events) == BUFFER_SIZE
        # The replay is the surviving suffix, oldest first.
        assert events[0]["payload"]["data"] == "chunk-2"
        assert events[-1]["payload"]["data"] == f"chunk-{BUFFER_SIZE + 1}"

    asyncio.run(run())


def test_no_position_named_replays_nothing() -> None:
    async def run() -> None:
        manager, _state = _manager_with_events(2)
        # Ambiguous cursor path: caller signals resync, no replay.
        events, stale = await manager.get_events_since("s1", last_event_id=None)
        assert events == []
        assert stale is False

    asyncio.run(run())


def test_snapshot_last_event_id_is_exact_replay_position() -> None:
    async def run() -> None:
        manager, state = _manager_with_events(2)
        snapshot = await manager.get_snapshot("s1")
        assert snapshot is not None
        tail_id = state.event_buffer[-1].event_id
        assert snapshot["last_event_id"] == tail_id
        # Reopening with the snapshot cursor after one more event
        # delivers exactly that event: no gap, no duplicate.
        manager._append_event_locked(
            state, "terminal.output", {"session_id": "s1", "data": "chunk-2"}
        )
        events, stale = await manager.get_events_since("s1", last_event_id=tail_id)
        assert stale is False
        assert [event["payload"]["data"] for event in events] == ["chunk-2"]

    asyncio.run(run())


def test_snapshot_last_event_id_null_before_any_event() -> None:
    async def run() -> None:
        manager, _state = _manager_with_events(0)
        snapshot = await manager.get_snapshot("s1")
        assert snapshot is not None
        assert snapshot["last_event_id"] is None
        events, truncated = await manager.get_events_since(
            "s1", last_event_id=None, from_start=True
        )
        assert events == []
        assert truncated is False

    asyncio.run(run())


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


class _FakeTerminalManager:
    def __init__(
        self,
        *,
        replay: list[dict[str, Any]],
        stale: bool,
        live: list[dict[str, Any]] | None = None,
    ) -> None:
        self._replay = replay
        self._stale = stale
        self._queue = _FakeQueue(live or [])
        self.replay_calls: list[dict[str, Any]] = []
        self.unsubscribed: list[Any] = []

    async def get_snapshot(self, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "status": "running"}

    async def subscribe_with_replay(
        self, session_id: str, *, last_event_id: str | None, from_start: bool = False
    ) -> tuple[_FakeQueue, list[dict[str, Any]], bool]:
        self.replay_calls.append({"last_event_id": last_event_id, "from_start": from_start})
        return self._queue, list(self._replay), self._stale

    async def unsubscribe(self, session_id: str, queue: Any) -> None:
        self.unsubscribed.append(queue)

    async def flush_pending_resync(self, session_id: str, queue: Any) -> None:
        return None


def _written_events(response: _FakeStreamResponse) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for chunk in b"".join(response.writes).split(b"\n\n"):
        for line in chunk.split(b"\n"):
            if line.startswith(b"data: "):
                events.append(json.loads(line[len(b"data: ") :]))
    return events


def _run_stream(
    monkeypatch: pytest.MonkeyPatch,
    manager: _FakeTerminalManager,
    *,
    headers: dict[str, str] | None = None,
) -> _FakeStreamResponse:
    _FakeStreamResponse.instances = []
    monkeypatch.setattr(web, "StreamResponse", _FakeStreamResponse)

    class _Binding:
        # Stream-mechanics double for the incarnation binding:
        # always current, like the resolve double it replaces.
        session_id = "session-1"

        async def recheck(self) -> None:
            return None

    async def _resolve(request: web.Request) -> tuple[Any, None]:
        return _Binding(), None

    monkeypatch.setattr(terminal_handler, "_resolve_terminal_binding", _resolve)
    request = make_mocked_request(
        "GET", "/ui/api/terminal/stream", headers=headers or {}, app=web.Application()
    )
    request.app["terminal_manager"] = manager
    request.app["ui_hub"] = object()
    asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
    return _FakeStreamResponse.instances[-1]


def _output_event(event_id: str, data: str) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": "terminal.output",
        "payload": {"session_id": "session-1", "data": data},
    }


def test_handler_cursorless_connect_replays_from_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replay = [_output_event("ev-1", "hello")]
    manager = _FakeTerminalManager(
        replay=replay,
        stale=False,
        live=[dict(replay[0]), _output_event("ev-2", "world")],
    )
    response = _run_stream(monkeypatch, manager)
    assert manager.replay_calls == [{"last_event_id": None, "from_start": True}]
    events = _written_events(response)
    # Replay/live overlap delivered exactly once, no resync signal.
    assert [event.get("id") for event in events] == ["ev-1", "ev-2"]
    assert manager.unsubscribed


def test_handler_truncated_cursorless_replay_signals_replay_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _FakeTerminalManager(replay=[_output_event("ev-9", "suffix")], stale=True)
    response = _run_stream(monkeypatch, manager)
    events = _written_events(response)
    assert [event["type"] for event in events] == [
        "terminal.output",
        "terminal.resync_required",
    ]
    resync = events[-1]
    assert resync["payload"]["reason"] == "replay_truncated"
    assert resync["payload"]["resync_only"] is True
    assert "id" not in resync


def test_handler_ambiguous_cursor_stays_resync_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _ambiguous(request: web.Request, name: str) -> str:
        raise terminal_handler.AmbiguousHeaderError(name)

    monkeypatch.setattr(terminal_handler, "single_header", _ambiguous)
    manager = _FakeTerminalManager(replay=[], stale=False)
    response = _run_stream(monkeypatch, manager)
    assert manager.replay_calls == [{"last_event_id": None, "from_start": False}]
    events = _written_events(response)
    assert [event["type"] for event in events] == ["terminal.resync_required"]
    assert events[0]["payload"]["reason"] == "last_event_id_stale"


def test_handler_cursor_connect_does_not_replay_from_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _FakeTerminalManager(replay=[], stale=True)
    response = _run_stream(monkeypatch, manager, headers={"Last-Event-ID": "gone"})
    assert manager.replay_calls == [{"last_event_id": "gone", "from_start": False}]
    events = _written_events(response)
    assert [event["type"] for event in events] == ["terminal.resync_required"]
    assert events[0]["payload"]["reason"] == "last_event_id_stale"
