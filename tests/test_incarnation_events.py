"""Incarnation-bound chat events stream subscribe (Interaction identity).

The events handler resolved the session for the caller principal,
then subscribed by session id alone. A successor incarnation
installed between resolve and the subscribe lock section received
the stale subscription: an own successor's replay/snapshot/live
events were served without a replaced/resync fact, and a foreign
principal's successor leaked its replay, status/workflow snapshot
and live events to the previous owner. Bound to the incarnation
resolve verified now: own successor 409 session_replaced,
foreign/absent 404 session_not_found, refusal registers no
subscriber and serves no successor event, absent is not recreated.
A stream already subscribed keeps the designed semantics: merge
overwrite carries the subscriber with a session_replaced resync,
delete delivers session_deleted and closes.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent

MARKER = "SUCCESSOR-MARKER"


async def _client_and_session() -> tuple[TestClient, UIHub, str, str]:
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
    hub = UIHub()
    app["ui_hub"] = hub
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    status = await client.get("/ui/api/status")
    session_id = (await status.json())["session_id"]
    principal = await hub.get_session_principal_id(session_id)
    assert principal is not None
    return client, hub, session_id, principal


async def _install_successor(hub: UIHub, session_id: str, principal: str, kind: str) -> None:
    if kind == "own":
        await hub.import_sessions(
            [
                PersistedSession(
                    session_id=session_id,
                    created_at="2026-12-22T00:00:00+00:00",
                    updated_at="2026-12-22T00:00:00+00:00",
                    status="ok",
                    decision=None,
                    messages=[],
                )
            ],
            principal_id=principal,
            mode="merge",
        )
    elif kind == "foreign":
        assert await hub.delete_session(session_id) is True
        await hub.get_or_create_session(session_id, "email:member@test.invalid")
    else:
        assert kind == "absent"
        assert await hub.delete_session(session_id) is True
        return
    await hub.publish(
        session_id,
        {
            "type": "message.append",
            "payload": {"session_id": session_id, "lane": "chat", "data": MARKER},
        },
    )


@pytest.mark.parametrize("kind", ["own", "foreign", "absent"])
def test_events_stream_refuses_successors_in_subscribe_window(kind: str) -> None:
    async def run() -> None:
        client, hub, session_id, principal = await _client_and_session()
        original = hub.subscribe_with_initial_snapshot

        async def subscribe_then_successor(*args: Any, _k: str = kind, **kwargs: Any) -> Any:
            await _install_successor(hub, session_id, principal, _k)
            return await original(*args, **kwargs)

        hub.subscribe_with_initial_snapshot = subscribe_then_successor  # type: ignore[method-assign]
        try:
            resp = await client.get(f"/ui/api/chat/events/{session_id}")
            body = await asyncio.wait_for(resp.content.readany(), timeout=5)
            resp.close()
            text = body.decode("utf-8", "replace")
            if kind == "own":
                assert resp.status == 409, text
                assert "session_replaced" in text
            else:
                assert resp.status == 404, text
                assert "session_not_found" in text
            assert MARKER not in text
            state = hub._sessions.get(session_id)
            if kind == "absent":
                assert state is None
            else:
                assert state is not None
                assert state.subscribers == {}
        finally:
            await client.close()

    asyncio.run(run())


def test_events_stream_current_incarnation_still_streams() -> None:
    async def run() -> None:
        client, _hub, session_id, _principal = await _client_and_session()
        try:
            resp = await client.get(f"/ui/api/chat/events/{session_id}")
            assert resp.status == 200
            body = await asyncio.wait_for(resp.content.readany(), timeout=5)
            assert b"status" in body
            resp.close()
        finally:
            await client.close()

    asyncio.run(run())


def test_hub_subscribe_binding_refuses_before_capacity() -> None:
    """Hub seam: both subscribe paths bind, refusal precedes capacity.

    A foreign successor at its subscriber cap must still read as
    missing (KeyError), not as a capacity refusal that oracles the
    successor's existence and load; an own successor raises
    SessionReplacedError; neither registers a subscriber.
    """
    from server.ui_hub import SessionReplacedError, SubscriberCapacityError

    async def run() -> None:
        hub = UIHub(max_subscribers_per_session=1, max_total_subscribers=10)
        await hub.get_or_create_session("s1", "owner")
        incarnation = await hub.capture_owned_session_incarnation("s1", "owner")
        assert incarnation is not None
        # Own successor via merge overwrite.
        await hub.import_sessions(
            [
                PersistedSession(
                    session_id="s1",
                    created_at="2026-12-22T00:00:00+00:00",
                    updated_at="2026-12-22T00:00:00+00:00",
                    status="ok",
                    decision=None,
                    messages=[],
                )
            ],
            principal_id="owner",
            mode="merge",
        )
        with pytest.raises(SessionReplacedError):
            await hub.subscribe("s1", principal_id="owner", expected_incarnation=incarnation)
        with pytest.raises(SessionReplacedError):
            await hub.subscribe_with_initial_snapshot(
                "s1",
                last_event_id=None,
                principal_id="owner",
                expected_incarnation=incarnation,
            )
        assert hub._sessions["s1"].subscribers == {}
        # Foreign successor at cap: missing, not capacity.
        assert await hub.delete_session("s1") is True
        await hub.get_or_create_session("s1", "member")
        held = await hub.subscribe("s1")
        with pytest.raises(KeyError):
            await hub.subscribe("s1", principal_id="owner", expected_incarnation=incarnation)
        with pytest.raises(KeyError):
            await hub.subscribe_with_initial_snapshot(
                "s1",
                last_event_id=None,
                principal_id="owner",
                expected_incarnation=incarnation,
            )
        assert list(hub._sessions["s1"].subscribers) == [held]
        # The current incarnation at cap still gets the capacity
        # refusal: binding did not swallow admission.
        current = await hub.capture_owned_session_incarnation("s1", "member")
        with pytest.raises(SubscriberCapacityError):
            await hub.subscribe("s1", principal_id="member", expected_incarnation=current)
        # Absent successor: missing, not recreated.
        assert await hub.delete_session("s1") is True
        with pytest.raises(KeyError):
            await hub.subscribe("s1", principal_id="owner", expected_incarnation=incarnation)
        assert "s1" not in hub._sessions

    asyncio.run(run())
