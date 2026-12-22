"""SSE replay/live boundary contract (Interaction result delivery).

Both SSE surfaces (chat events, terminal stream) subscribe first and
replay second, so an event published inside that window exists in the
live queue AND in the replay slice: it must reach the client exactly
once. A stale ``Last-Event-ID`` cursor must produce an explicit resync
signal instead of a silent gap. A disconnect during prepare/replay
must still unsubscribe (no leaked subscriber queue). The wire ``id:``
line must never carry CR/LF field injection from an event id.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from server.http.handlers import events as events_handler
from server.http.handlers import terminal as terminal_handler


class _FakeStreamResponse:
    """Captures SSE writes; optionally fails at prepare (disconnect)."""

    instances: list[_FakeStreamResponse] = []
    prepare_error: BaseException | None = None

    def __init__(self, *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self.status = status
        self.headers = headers or {}
        self.writes: list[bytes] = []
        _FakeStreamResponse.instances.append(self)

    async def prepare(self, request: web.Request) -> None:
        if _FakeStreamResponse.prepare_error is not None:
            raise _FakeStreamResponse.prepare_error

    async def write(self, data: bytes) -> None:
        self.writes.append(data)


class _FakeQueue:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = list(items)

    async def get(self) -> dict[str, Any]:
        if self._items:
            return self._items.pop(0)
        raise ConnectionResetError("client gone")


def _written_events(response: _FakeStreamResponse) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for chunk in b"".join(response.writes).split(b"\n\n"):
        for line in chunk.split(b"\n"):
            if line.startswith(b"data: "):
                events.append(json.loads(line[len(b"data: ") :]))
    return events


@pytest.fixture()
def fake_stream(monkeypatch: pytest.MonkeyPatch) -> type[_FakeStreamResponse]:
    _FakeStreamResponse.instances = []
    _FakeStreamResponse.prepare_error = None
    monkeypatch.setattr(web, "StreamResponse", _FakeStreamResponse)
    return _FakeStreamResponse


class _FakeTerminalManager:
    def __init__(
        self,
        *,
        replay: list[dict[str, Any]],
        stale: bool,
        live: list[dict[str, Any]],
    ) -> None:
        self._replay = replay
        self._stale = stale
        self._queue = _FakeQueue(live)
        self.unsubscribed: list[Any] = []
        self.flush_calls: list[Any] = []

    async def get_snapshot(self, session_id: str) -> dict[str, Any]:
        return {"session_id": session_id, "status": "running"}

    async def subscribe_with_replay(
        self, session_id: str, *, last_event_id: str | None, from_start: bool = False
    ) -> tuple[_FakeQueue, list[dict[str, Any]], bool]:
        return self._queue, list(self._replay), self._stale

    async def unsubscribe(self, session_id: str, queue: Any) -> None:
        self.unsubscribed.append(queue)

    async def flush_pending_resync(self, session_id: str, queue: Any) -> None:
        self.flush_calls.append(queue)


def _terminal_request(
    monkeypatch: pytest.MonkeyPatch,
    manager: _FakeTerminalManager,
    *,
    last_event_id: str | None = "cursor-1",
) -> web.Request:
    class _Binding:
        # Stream-mechanics double for the incarnation binding:
        # always current, like the resolve double it replaces.
        session_id = "session-1"

        async def recheck(self) -> None:
            return None

    async def _resolve(request: web.Request) -> tuple[Any, None]:
        return _Binding(), None

    monkeypatch.setattr(terminal_handler, "_resolve_terminal_binding", _resolve)
    headers = {"Last-Event-ID": last_event_id} if last_event_id else {}
    request = make_mocked_request(
        "GET", "/ui/api/terminal/stream", headers=headers, app=web.Application()
    )
    request.app["terminal_manager"] = manager
    request.app["ui_hub"] = object()
    return request


def _output_event(event_id: str, data: str) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": "terminal.output",
        "payload": {"session_id": "session-1", "data": data},
    }


def test_terminal_replay_live_overlap_delivered_exactly_once(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    overlap = _output_event("ev-overlap", "hello")
    manager = _FakeTerminalManager(
        replay=[overlap],
        stale=False,
        live=[dict(overlap), _output_event("ev-live", "world")],
    )
    request = _terminal_request(monkeypatch, manager)
    asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
    written = _written_events(fake_stream.instances[0])
    assert [event["id"] for event in written] == ["ev-overlap", "ev-live"]
    assert manager.unsubscribed == [manager._queue]


def test_terminal_stale_cursor_emits_explicit_resync(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    manager = _FakeTerminalManager(
        replay=[],
        stale=True,
        live=[_output_event("ev-live", "world")],
    )
    request = _terminal_request(monkeypatch, manager, last_event_id="gone")
    asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
    written = _written_events(fake_stream.instances[0])
    assert written[0]["type"] == "terminal.resync_required"
    assert written[0]["payload"]["reason"] == "last_event_id_stale"
    assert written[0]["payload"]["session_id"] == "session-1"
    # The signal is not a replay position: no id, so the client cursor
    # is not advanced to a value the manager buffer never contained.
    assert "id" not in written[0]
    assert [event.get("id") for event in written[1:]] == ["ev-live"]


def test_terminal_stale_reconnect_without_output_resyncs_idempotently(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    # A reconnect that still presents the stale cursor (no new output
    # arrived, so no real buffer id was issued) gets the same explicit
    # signal again -- never a fabricated cursor, never a silent gap.
    for _ in range(2):
        manager = _FakeTerminalManager(replay=[], stale=True, live=[])
        request = _terminal_request(monkeypatch, manager, last_event_id="gone")
        asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
        written = _written_events(fake_stream.instances[-1])
        assert [event["type"] for event in written] == ["terminal.resync_required"]
        assert "id" not in written[0]


def test_terminal_stream_flushes_pending_resync_after_drain(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    # Overflow resync that could not queue behind a full subscriber
    # queue is flushed by the stream loop after draining an event,
    # exactly like the chat events stream.
    manager = _FakeTerminalManager(
        replay=[],
        stale=False,
        live=[_output_event("ev-live", "world")],
    )
    request = _terminal_request(monkeypatch, manager)
    asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
    assert manager.flush_calls == [manager._queue]


def test_terminal_prepare_disconnect_unsubscribes(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    manager = _FakeTerminalManager(replay=[], stale=False, live=[])
    request = _terminal_request(monkeypatch, manager)
    fake_stream.prepare_error = ConnectionResetError("client gone at prepare")
    asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
    assert manager.unsubscribed == [manager._queue]


class _FakeHub:
    def __init__(self) -> None:
        self.queue = _FakeQueue([])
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
    ) -> tuple[Any, list[dict[str, Any]], bool, dict[str, Any], dict[str, Any]]:
        return (
            self.queue,
            [{"id": "ev-replay", "type": "session.workflow", "payload": {}}],
            False,
            {"id": "ev-status", "type": "session.status", "payload": {}},
            {"id": "ev-workflow", "type": "session.workflow", "payload": {}},
        )

    async def unsubscribe(self, session_id: str, queue: Any) -> None:
        self.unsubscribed.append(queue)

    async def flush_pending_resync(self, session_id: str, queue: Any) -> None:
        return None


def test_chat_events_prepare_disconnect_unsubscribes(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    hub = _FakeHub()

    async def _resolve(request: web.Request, hub_arg: Any) -> tuple[str, None]:
        return "session-1", None

    monkeypatch.setattr(events_handler, "_resolve_ui_session_id_for_principal", _resolve)
    request = make_mocked_request("GET", "/ui/api/chat/events/session-1", app=web.Application())
    request.app["ui_hub"] = hub
    fake_stream.prepare_error = ConnectionResetError("client gone at prepare")
    asyncio.run(events_handler.handle_ui_chat_events_stream(request))
    assert hub.unsubscribed == [hub.queue]


@pytest.mark.parametrize(
    "encode",
    [terminal_handler._encode_sse_event, events_handler._encode_sse_event],
)
def test_sse_id_line_never_carries_field_injection(encode: Any) -> None:
    payload = encode(
        {"id": 'abc\ndata: {"type":"forged"}', "type": "terminal.output", "payload": {}}
    )
    lines = payload.decode().splitlines()
    data_lines = [line for line in lines if line.startswith("data:")]
    assert len(data_lines) == 1
    assert json.loads(data_lines[0][len("data: ") :])["type"] == "terminal.output"
    assert not any(line.startswith("id:") for line in lines)


@pytest.mark.parametrize(
    "encode",
    [terminal_handler._encode_sse_event, events_handler._encode_sse_event],
)
def test_sse_safe_id_still_emitted(encode: Any) -> None:
    payload = encode({"id": "0123456789abcdef", "type": "x", "payload": {}})
    assert payload.startswith(b"id: 0123456789abcdef\ndata: ")


def test_terminal_deleted_before_subscribe_is_typed_404(
    monkeypatch: pytest.MonkeyPatch, fake_stream: type[_FakeStreamResponse]
) -> None:
    class _GoneManager(_FakeTerminalManager):
        async def subscribe_with_replay(
            self, session_id: str, *, last_event_id: str | None, from_start: bool = False
        ) -> tuple[_FakeQueue, list[dict[str, Any]], bool]:
            raise KeyError("terminal not started")

    manager = _GoneManager(replay=[], stale=False, live=[])
    request = _terminal_request(monkeypatch, manager)
    response = asyncio.run(terminal_handler.handle_ui_terminal_stream(request))
    assert response.status == 404
    assert json.loads(response.body)["error"]["code"] == "terminal_not_started"
