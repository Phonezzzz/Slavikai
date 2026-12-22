"""Cursorless chat connect replay contract (Interaction delivery).

A cursorless chat stream used to replay nothing: message events
published before the first connect, or between the client's REST
snapshot fetch and subscribe, were silently lost until a later
resync refetch. The terminal surface closed the same gap first
(cursorless replay of the whole bounded buffer, evicted prefix
signalled ``replay_truncated`` after the surviving suffix); the
chat surface now mirrors it. Subscribe, the replay slice and the
initial status/workflow snapshot stay one lock section, so replayed
events predate the snapshot and live-queued events postdate it, and
the snapshot still carries the buffer tail id as its cursor. An
ambiguous (duplicated) cursor names no position and stays
resync-only; a stale cursor is unchanged.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from server.http.handlers import events as events_handler
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

BUFFER_SIZE = 4


def _hub(**kwargs: Any) -> UIHub:
    return UIHub(storage=InMemoryUISessionStorage(), **kwargs)


async def _publish(hub: UIHub, session_id: str, marker: str) -> str:
    await hub.publish(
        session_id,
        {"type": "message.append", "payload": {"session_id": session_id, "n": marker}},
    )
    return hub._sessions[session_id].event_buffer[-1].event_id


def _markers(events: list[dict[str, Any]]) -> list[Any]:
    return [event["payload"].get("n") for event in events]


# --- hub: cursorless replay of the bounded buffer ---


def test_cursorless_connect_replays_events_published_before_connect() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        # Published between the REST snapshot fetch and connect.
        await _publish(hub, session_id, "A")
        b_id = await _publish(hub, session_id, "B")
        queue, replay, stale, status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None, from_start=True
        )
        assert stale is False
        assert _markers(replay) == ["A", "B"]
        # The initial snapshot still anchors the cursor at the
        # buffer tail (#592), which is the last replayed event.
        assert status["id"] == b_id
        assert workflow["id"] == b_id
        # Nothing is double-queued live.
        assert queue.empty()
        await hub.unsubscribe(session_id, queue)

    asyncio.run(run())


def test_cursorless_replay_signals_truncated_prefix_after_eviction() -> None:
    async def run() -> None:
        hub = _hub(event_buffer_size=BUFFER_SIZE)
        session_id = await hub.get_or_create_session("s1", "owner")
        for index in range(BUFFER_SIZE + 2):
            await _publish(hub, session_id, f"m-{index}")
        _queue, replay, stale, _status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None, from_start=True
        )
        # Surviving suffix only, and the evicted prefix is reported
        # instead of the suffix posing as the whole history.
        assert stale is True
        assert _markers(replay) == [f"m-{index}" for index in range(2, BUFFER_SIZE + 2)]
        assert workflow["id"] == replay[-1]["id"]

    asyncio.run(run())


def test_cursorless_replay_signals_truncated_prefix_after_ttl_eviction() -> None:
    async def run() -> None:
        hub = _hub(event_buffer_ttl_seconds=60)
        session_id = await hub.get_or_create_session("s1", "owner")
        await _publish(hub, session_id, "old")
        state = hub._sessions[session_id]
        state.event_buffer[0].recorded_at = datetime.now(timezone.utc) - timedelta(seconds=120)  # noqa: UP017
        _queue, replay, stale, _status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None, from_start=True
        )
        assert replay == []
        assert stale is True
        # Empty buffer: the snapshot carries no id, as before.
        assert "id" not in workflow

    asyncio.run(run())


def test_no_position_named_replays_nothing() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        await _publish(hub, session_id, "A")
        # Ambiguous cursor path: caller signals resync, no replay.
        _queue, replay, stale, _status, _workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None
        )
        assert replay == []
        assert stale is False
        events, stale_since = await hub.get_events_since(session_id, last_event_id=None)
        assert events == []
        assert stale_since is False

    asyncio.run(run())


def test_get_events_since_from_start_mirrors_terminal() -> None:
    async def run() -> None:
        hub = _hub(event_buffer_size=BUFFER_SIZE)
        session_id = await hub.get_or_create_session("s1", "owner")
        for index in range(BUFFER_SIZE + 1):
            await _publish(hub, session_id, f"m-{index}")
        events, truncated = await hub.get_events_since(
            session_id, last_event_id=None, from_start=True
        )
        assert truncated is True
        assert _markers(events) == [f"m-{index}" for index in range(1, BUFFER_SIZE + 1)]

    asyncio.run(run())


def test_cursor_connect_is_not_affected_by_evicted_prefix() -> None:
    async def run() -> None:
        hub = _hub(event_buffer_size=BUFFER_SIZE)
        session_id = await hub.get_or_create_session("s1", "owner")
        for index in range(BUFFER_SIZE + 2):
            await _publish(hub, session_id, f"m-{index}")
        tail_id = hub._sessions[session_id].event_buffer[-1].event_id
        _queue, replay, stale, _status, _workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=tail_id
        )
        # A valid cursor at the tail: nothing follows, no resync --
        # the evicted prefix predates the named position.
        assert replay == []
        assert stale is False
        # A stale cursor still replays nothing and signals stale.
        _q2, replay2, stale2, _s2, _w2 = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id="gone"
        )
        assert replay2 == []
        assert stale2 is True

    asyncio.run(run())


def test_live_events_after_cursorless_connect_are_not_replayed_twice() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        await _publish(hub, session_id, "A")
        queue, replay, stale, _status, _workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None, from_start=True
        )
        assert stale is False
        assert _markers(replay) == ["A"]
        await _publish(hub, session_id, "B")
        live = queue.get_nowait()
        assert live["payload"]["n"] == "B"
        assert live["id"] not in {event["id"] for event in replay}
        assert queue.empty()
        await hub.unsubscribe(session_id, queue)

    asyncio.run(run())


# --- successor incarnation negative controls ---


def test_cursorless_connect_on_successor_replays_only_successor_buffer() -> None:
    async def run() -> None:
        hub = _hub(event_buffer_size=BUFFER_SIZE)
        session_id = await hub.get_or_create_session("s1", "owner")
        for index in range(BUFFER_SIZE + 2):
            await _publish(hub, session_id, f"old-{index}")
        assert hub._sessions[session_id].events_evicted is True
        await hub.delete_session(session_id)
        await hub.get_or_create_session(session_id, "owner")
        await _publish(hub, session_id, "new-0")
        _queue, replay, stale, _status, _workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None, from_start=True
        )
        # The successor starts a fresh buffer and a fresh eviction
        # fact: no old-incarnation events, no truncated signal.
        assert _markers(replay) == ["new-0"]
        assert stale is False

    asyncio.run(run())


def test_merge_overwrite_successor_cursorless_replay_is_coherent() -> None:
    async def run() -> None:
        hub = _hub()
        session_id = await hub.get_or_create_session("s1", "owner")
        queue = await hub.subscribe(session_id)
        await _publish(hub, session_id, "old-0")
        imported = await hub.import_sessions(
            [
                PersistedSession(
                    session_id=session_id,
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
        assert imported == 1
        # Carried subscribers still get the session_replaced fact
        # (#591); a fresh cursorless connect replays only the
        # successor buffer, which starts empty.
        carried = []
        while not queue.empty():
            carried.append(queue.get_nowait())
        assert carried[-1]["type"] == "session.resync_required"
        assert carried[-1]["payload"]["reason"] == "session_replaced"
        _queue, replay, stale, _status, workflow = await hub.subscribe_with_initial_snapshot(
            session_id, last_event_id=None, from_start=True
        )
        assert replay == []
        assert stale is False
        assert "id" not in workflow

    asyncio.run(run())


# --- handler: wire order and reason dialect ---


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


class _FakeHub:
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
        self.subscribe_calls: list[dict[str, Any]] = []
        self.unsubscribed: list[Any] = []

    async def capture_owned_session_incarnation(self, session_id: str, principal_id: str) -> str:
        return "incarnation-1"

    async def subscribe_with_initial_snapshot(
        self,
        session_id: str,
        *,
        last_event_id: str | None,
        from_start: bool = False,
        principal_id: str | None = None,
        expected_incarnation: str | None = None,
    ) -> tuple[_FakeQueue, list[dict[str, Any]], bool, dict[str, Any], dict[str, Any]]:
        self.subscribe_calls.append(
            {
                "last_event_id": last_event_id,
                "from_start": from_start,
                "principal_id": principal_id,
                "expected_incarnation": expected_incarnation,
            }
        )
        tail = self._replay[-1]["id"] if self._replay else None
        status: dict[str, Any] = {"type": "status", "payload": {"session_id": session_id}}
        workflow: dict[str, Any] = {
            "type": "session.workflow",
            "payload": {"session_id": session_id},
        }
        if tail is not None:
            status["id"] = tail
            workflow["id"] = tail
        return self._queue, list(self._replay), self._stale, status, workflow

    def build_resync_required_event(
        self, *, session_id: str, reason: str, resync_only: bool
    ) -> dict[str, Any]:
        return {
            "type": "session.resync_required",
            "payload": {"session_id": session_id, "reason": reason, "resync_only": resync_only},
        }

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
    hub: _FakeHub,
    *,
    headers: dict[str, str] | None = None,
) -> _FakeStreamResponse:
    _FakeStreamResponse.instances = []
    monkeypatch.setattr(web, "StreamResponse", _FakeStreamResponse)

    async def _resolve(request: web.Request, hub_arg: Any) -> tuple[str, None]:
        return "session-1", None

    monkeypatch.setattr(events_handler, "_resolve_ui_session_id_for_principal", _resolve)
    request = make_mocked_request(
        "GET", "/ui/api/chat/events/session-1", headers=headers or {}, app=web.Application()
    )
    request.app["ui_hub"] = hub
    asyncio.run(events_handler.handle_ui_chat_events_stream(request))
    return _FakeStreamResponse.instances[-1]


def _message_event(event_id: str, marker: str) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": "message.append",
        "payload": {"session_id": "session-1", "lane": "chat", "n": marker},
    }


def test_handler_cursorless_connect_replays_from_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replay = [_message_event("ev-1", "A")]
    hub = _FakeHub(
        replay=replay,
        stale=False,
        live=[dict(replay[0]), _message_event("ev-2", "B")],
    )
    response = _run_stream(monkeypatch, hub)
    assert hub.subscribe_calls == [
        {
            "last_event_id": None,
            "from_start": True,
            "principal_id": "",
            "expected_incarnation": "incarnation-1",
        }
    ]
    events = _written_events(response)
    # Replay first, then the initial snapshot, then live; the
    # replay/live overlap is delivered exactly once, no resync.
    assert [event["type"] for event in events] == [
        "message.append",
        "status",
        "session.workflow",
        "message.append",
    ]
    assert [event.get("id") for event in events] == ["ev-1", "ev-1", "ev-1", "ev-2"]
    assert hub.unsubscribed


def test_handler_truncated_cursorless_replay_signals_replay_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = _FakeHub(replay=[_message_event("ev-9", "suffix")], stale=True)
    response = _run_stream(monkeypatch, hub)
    events = _written_events(response)
    # Surviving suffix, then the truncated signal, then the
    # initial snapshot re-anchors the cursor at the tail.
    assert [event["type"] for event in events] == [
        "message.append",
        "session.resync_required",
        "status",
        "session.workflow",
    ]
    resync = events[1]
    assert resync["payload"]["reason"] == "replay_truncated"
    assert resync["payload"]["resync_only"] is True
    assert "id" not in resync


def test_handler_ambiguous_cursor_stays_resync_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _ambiguous(request: web.Request, name: str) -> str:
        raise events_handler.AmbiguousHeaderError(name)

    monkeypatch.setattr(events_handler, "single_header", _ambiguous)
    hub = _FakeHub(replay=[], stale=False)
    response = _run_stream(monkeypatch, hub)
    assert hub.subscribe_calls == [
        {
            "last_event_id": None,
            "from_start": False,
            "principal_id": "",
            "expected_incarnation": "incarnation-1",
        }
    ]
    events = _written_events(response)
    assert [event["type"] for event in events] == [
        "session.resync_required",
        "status",
        "session.workflow",
    ]
    assert events[0]["payload"]["reason"] == "last_event_id_stale"


def test_handler_cursor_connect_does_not_replay_from_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = _FakeHub(replay=[], stale=True)
    response = _run_stream(monkeypatch, hub, headers={"Last-Event-ID": "gone"})
    assert hub.subscribe_calls == [
        {
            "last_event_id": "gone",
            "from_start": False,
            "principal_id": "",
            "expected_incarnation": "incarnation-1",
        }
    ]
    events = _written_events(response)
    assert events[0]["type"] == "session.resync_required"
    assert events[0]["payload"]["reason"] == "last_event_id_stale"
