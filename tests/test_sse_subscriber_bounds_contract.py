"""E08 slice 45: SSE subscriber bounds as a class.

Slice 44 bounded concurrent connections, and each subscriber queue
was already bounded (256 events), but the subscriber count itself
was bounded nowhere: UIHub.subscribe / subscribe_with_initial_snapshot
and TerminalTool.subscribe admitted without limit, so one session
could hold every connection slot plus 256 queued events per
subscriber while other surfaces starved.

The contract now mirrors the session/folder budgets in both hubs:
a per-session cap and an instance-wide cap, checked at one admission
point under the existing lock, refused with a typed 503 before the
stream is prepared, never evicting a live subscriber, and a
disconnect/unsubscribe frees the slot.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.metrics import metrics_snapshot
from server.ui_hub import (
    DEFAULT_MAX_SUBSCRIBERS_PER_SESSION,
    DEFAULT_MAX_TOTAL_SUBSCRIBERS,
    SubscriberCapacityError,
    UIHub,
)
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent
from tools.terminal_tool import (
    DEFAULT_MAX_TERMINAL_SUBSCRIBERS_PER_SESSION,
    DEFAULT_MAX_TOTAL_TERMINAL_SUBSCRIBERS,
    TerminalSubscriberCapacityError,
    TerminalTool,
    _TerminalState,
)


def _metric(reason: str) -> int:
    snapshot: dict[str, Any] = metrics_snapshot()  # type: ignore[assignment]
    for series in snapshot["metrics"]["request_resource_denials_total"]:
        if series["labels"] == {"reason": reason}:
            return int(series["value"])
    raise AssertionError(f"series missing for {reason}")


def test_subscriber_budgets_are_explicit_and_sane() -> None:
    # One chat stream per tab (plus reconnect overlap): the cap is
    # headroom for real tabs, not rationing.
    assert 4 <= DEFAULT_MAX_SUBSCRIBERS_PER_SESSION <= 128
    assert 4 <= DEFAULT_MAX_TERMINAL_SUBSCRIBERS_PER_SESSION <= 128
    # Instance-wide: bounded queue memory across all sessions, at or
    # below the slice-44 concurrent-connection bound's order.
    assert DEFAULT_MAX_SUBSCRIBERS_PER_SESSION <= DEFAULT_MAX_TOTAL_SUBSCRIBERS <= 4096
    assert (
        DEFAULT_MAX_TERMINAL_SUBSCRIBERS_PER_SESSION
        <= DEFAULT_MAX_TOTAL_TERMINAL_SUBSCRIBERS
        <= 4096
    )


def test_hub_per_session_cap_refuses_without_evicting() -> None:
    async def run() -> None:
        hub = UIHub(max_subscribers_per_session=2, max_total_subscribers=10)
        await hub.get_or_create_session("s1", "owner")
        first = await hub.subscribe("s1")
        second = await hub.subscribe("s1")
        with pytest.raises(SubscriberCapacityError):
            await hub.subscribe("s1")
        with pytest.raises(SubscriberCapacityError):
            await hub.subscribe_with_initial_snapshot("s1", last_event_id=None)
        # Live subscribers are untouched and still receive events.
        await hub.publish("s1", {"type": "status", "payload": {}})
        assert not first.empty() and not second.empty()
        # A freed slot admits again (concurrency bound, not a quota).
        await hub.unsubscribe("s1", first)
        third = await hub.subscribe("s1")
        assert third is not first

    asyncio.run(run())


def test_hub_total_cap_spans_sessions_and_principals() -> None:
    async def run() -> None:
        hub = UIHub(max_subscribers_per_session=10, max_total_subscribers=3)
        await hub.get_or_create_session("s1", "owner")
        await hub.get_or_create_session("s2", "member")
        await hub.subscribe("s1")
        await hub.subscribe("s1")
        held = await hub.subscribe("s2")
        # Neither session is at its own cap; the instance budget is.
        with pytest.raises(SubscriberCapacityError):
            await hub.subscribe("s2")
        with pytest.raises(SubscriberCapacityError):
            await hub.subscribe("s1")
        await hub.unsubscribe("s2", held)
        await hub.subscribe("s2")

    asyncio.run(run())


def test_hub_missing_session_still_keyerror_not_capacity() -> None:
    async def run() -> None:
        hub = UIHub(max_subscribers_per_session=1, max_total_subscribers=1)
        with pytest.raises(KeyError):
            await hub.subscribe("missing")
        with pytest.raises(KeyError):
            await hub.subscribe_with_initial_snapshot("missing", last_event_id=None)

    asyncio.run(run())


def _terminal_state(session_id: str) -> _TerminalState:
    return _TerminalState(
        terminal_id=f"t-{session_id}",
        session_id=session_id,
        workspace_root="/tmp",
        spawn_cwd="/tmp",
        rows=24,
        cols=80,
    )


def test_terminal_per_session_and_total_caps() -> None:
    async def run() -> None:
        manager = TerminalTool(max_subscribers_per_session=2, max_total_subscribers=3)
        manager._states["s1"] = _terminal_state("s1")
        manager._states["s2"] = _terminal_state("s2")
        first = await manager.subscribe("s1")
        await manager.subscribe("s1")
        with pytest.raises(TerminalSubscriberCapacityError):
            await manager.subscribe("s1")
        held = await manager.subscribe("s2")
        with pytest.raises(TerminalSubscriberCapacityError):
            await manager.subscribe("s2")
        await manager.unsubscribe("s1", first)
        await manager.subscribe("s1")
        await manager.unsubscribe("s2", held)
        with pytest.raises(KeyError):
            await manager.subscribe("missing")

    asyncio.run(run())


async def _client_with_small_caps() -> tuple[TestClient, UIHub, TerminalTool]:
    app = create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )
    hub = UIHub(max_subscribers_per_session=2, max_total_subscribers=2)
    manager = TerminalTool(max_subscribers_per_session=1, max_total_subscribers=1)
    app["ui_hub"] = hub
    app["terminal_manager"] = manager
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    return client, hub, manager


def test_events_stream_refused_typed_503_at_cap() -> None:
    async def run() -> None:
        client, hub, _manager = await _client_with_small_caps()
        try:
            status = await client.get("/ui/api/status")
            session_id = (await status.json())["session_id"]
            held = [await hub.subscribe(session_id) for _ in range(2)]
            before = _metric("subscriber_limit")
            refused = await client.get(f"/ui/api/chat/events/{session_id}")
            assert refused.status == 503
            payload = await refused.json()
            assert payload["error"]["code"] == "subscriber_capacity_exceeded"
            assert refused.headers.get("Content-Type", "").startswith("application/json")
            assert _metric("subscriber_limit") == before + 1
            # Freeing one slot admits the stream again.
            await hub.unsubscribe(session_id, held[0])
            stream = await client.get(f"/ui/api/chat/events/{session_id}")
            assert stream.status == 200
            stream.close()
        finally:
            await client.close()

    asyncio.run(run())


def test_terminal_stream_refused_typed_503_at_cap() -> None:
    async def run() -> None:
        client, _hub, manager = await _client_with_small_caps()
        try:
            status = await client.get("/ui/api/status")
            session_id = (await status.json())["session_id"]
            manager._states[session_id] = _terminal_state(session_id)
            held = await manager.subscribe(session_id)
            before = _metric("subscriber_limit")
            refused = await client.get(
                "/ui/api/terminal/stream",
                headers={"X-Slavik-Session": session_id},
            )
            assert refused.status == 503
            payload = await refused.json()
            assert payload["error"]["code"] == "subscriber_capacity_exceeded"
            assert _metric("subscriber_limit") == before + 1
            await manager.unsubscribe(session_id, held)
            stream = await client.get(
                "/ui/api/terminal/stream",
                headers={"X-Slavik-Session": session_id},
            )
            assert stream.status == 200
            stream.close()
        finally:
            await client.close()

    asyncio.run(run())
