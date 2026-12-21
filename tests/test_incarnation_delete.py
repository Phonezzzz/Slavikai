"""Incarnation-bound explicit delete (Interaction identity).

The delete handler verifies ownership, then awaits terminal
cleanup before dropping the session. Import replace/merge-
overwrite does not take the agent lock, so a successor session
can be installed under the same id in that window; an id-only
delete then dropped the successor and reported success, and an
id-only terminal delete closed the successor terminal. The
delete is now bound to the incarnation whose ownership was
verified: a same-principal successor refuses typed
(409 session_replaced), a foreign or absent successor reads
404 session_not_found (no existence oracle), and only the
captured terminal state is closed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tools.terminal_tool import TerminalTool, _TerminalState


def _persisted(session_id: str, content: str = "imported") -> PersistedSession:
    return PersistedSession(
        session_id=session_id,
        created_at="2026-12-21T00:00:00+00:00",
        updated_at="2026-12-21T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[{"id": "m1", "role": "user", "content": content}],
    )


def _terminal_state(session_id: str, terminal_id: str) -> _TerminalState:
    return _TerminalState(
        terminal_id=terminal_id,
        session_id=session_id,
        workspace_root="/tmp",
        spawn_cwd="/tmp",
        rows=24,
        cols=80,
    )


async def _delete_with_window(
    scenario: Callable[[Any], Awaitable[None]],
) -> tuple[int, dict[str, Any], Any]:
    """Run DELETE /sessions/s1 with ``scenario(app)`` executed
    inside the handler terminal-cleanup await window."""
    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app

    app = create_app(
        agent=None,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", "local_unauth")
    terminal_manager = app["terminal_manager"]
    original = terminal_manager.delete_captured_session_state

    async def delete_with_scenario(session_id: str, state: object | None) -> None:
        await scenario(app)
        await original(session_id, state)

    terminal_manager.delete_captured_session_state = delete_with_scenario
    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.delete("/ui/api/sessions/s1")
        return response.status, await response.json(), app
    finally:
        await client.close()


def test_delete_refuses_merge_overwrite_successor() -> None:
    async def run() -> None:
        successor_terminal = _terminal_state("s1", "t-successor")

        async def scenario(app: Any) -> None:
            await app["ui_hub"].import_sessions(
                [_persisted("s1")],
                principal_id="local_unauth",
                mode="merge",
            )
            app["terminal_manager"]._states["s1"] = successor_terminal

        status, payload, app = await _delete_with_window(scenario)
        assert status == 409
        assert payload["error"]["code"] == "session_replaced"
        hub = app["ui_hub"]
        assert await hub.get_session_access("s1", "local_unauth") == "owned"
        messages = await hub.get_messages("s1")
        assert [m["content"] for m in messages] == ["imported"]
        # The successor terminal was not closed by the stale delete.
        assert app["terminal_manager"]._states["s1"] is successor_terminal
        assert successor_terminal.session_deleted_notified is False

    asyncio.run(run())


def test_delete_refuses_replace_and_recreate_successors() -> None:
    async def run() -> None:
        async def replace_scenario(app: Any) -> None:
            await app["ui_hub"].import_sessions(
                [_persisted("s1", "replaced")],
                principal_id="local_unauth",
                mode="replace",
            )

        status, payload, app = await _delete_with_window(replace_scenario)
        assert status == 409
        assert payload["error"]["code"] == "session_replaced"
        messages = await app["ui_hub"].get_messages("s1")
        assert [m["content"] for m in messages] == ["replaced"]

        async def recreate_scenario(app: Any) -> None:
            hub = app["ui_hub"]
            assert await hub.delete_session("s1") is True
            await hub.get_or_create_session("s1", "local_unauth")

        status, payload, app = await _delete_with_window(recreate_scenario)
        assert status == 409
        assert payload["error"]["code"] == "session_replaced"
        assert await app["ui_hub"].get_session_access("s1", "local_unauth") == "owned"

    asyncio.run(run())


def test_delete_foreign_successor_reads_missing_without_oracle() -> None:
    async def run() -> None:
        async def scenario(app: Any) -> None:
            hub = app["ui_hub"]
            assert await hub.delete_session("s1") is True
            await hub.get_or_create_session("s1", "other_principal")

        status, payload, app = await _delete_with_window(scenario)
        # Same refusal as an absent session: no existence oracle.
        assert status == 404
        assert payload["error"]["code"] == "session_not_found"
        assert await app["ui_hub"].get_session_access("s1", "other_principal") == "owned"

    asyncio.run(run())


def test_delete_current_incarnation_still_deletes() -> None:
    async def run() -> None:
        old_terminal = _terminal_state("s1", "t-old")

        async def scenario(app: Any) -> None:
            app["terminal_manager"]._states["s1"] = old_terminal

        # Terminal installed after capture is dropped by the hub
        # drop callback schedule; the session itself deletes.
        status, payload, app = await _delete_with_window(scenario)
        assert status == 200
        assert payload["deleted"] is True
        assert await app["ui_hub"].get_session_access("s1", "local_unauth") == "missing"
        await asyncio.sleep(0.05)
        assert "s1" not in app["terminal_manager"]._states

    asyncio.run(run())


def test_hub_delete_incarnation_outcomes_and_expiry() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        await hub.get_or_create_session("s1", "owner")
        incarnation = await hub.capture_owned_session_incarnation("s1", "owner")
        assert incarnation is not None
        # Foreign and missing captures are indistinguishable.
        assert await hub.capture_owned_session_incarnation("s1", "other") is None
        assert await hub.capture_owned_session_incarnation("absent", "owner") is None

        await hub.import_sessions([_persisted("s1")], principal_id="owner", mode="merge")
        hub._schedule_decision_expiry(
            "s1",
            {
                "id": "d1",
                "status": "pending",
                "expires_at": "2999-01-01T00:00:00+00:00",
            },
        )
        assert "s1" in hub._decision_expiry_tasks
        outcome = await hub.delete_owned_session_incarnation("s1", "owner", incarnation)
        assert outcome == "replaced"
        # Refusal clears nothing of the successor, expiry included.
        assert await hub.get_session_access("s1", "owner") == "owned"
        assert "s1" in hub._decision_expiry_tasks
        # A foreign caller reads missing against the same successor.
        outcome = await hub.delete_owned_session_incarnation("s1", "other", incarnation)
        assert outcome == "missing"
        assert await hub.get_session_access("s1", "owner") == "owned"

        current = await hub.capture_owned_session_incarnation("s1", "owner")
        assert current is not None and current is not incarnation
        outcome = await hub.delete_owned_session_incarnation("s1", "owner", current)
        assert outcome == "deleted"
        assert await hub.get_session_access("s1", "owner") == "missing"
        outcome = await hub.delete_owned_session_incarnation("s1", "owner", current)
        assert outcome == "missing"

    asyncio.run(run())


def test_terminal_captured_delete_only_closes_captured_state() -> None:
    async def run() -> None:
        manager = TerminalTool()
        old = _terminal_state("s1", "t-old")
        manager._states["s1"] = old
        queue = await manager.subscribe("s1")
        captured = manager.capture_session_state("s1")
        assert captured is old
        successor = _terminal_state("s1", "t-successor")
        manager._states["s1"] = successor

        await manager.delete_captured_session_state("s1", captured)
        assert manager._states["s1"] is successor
        assert successor.session_deleted_notified is False
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        assert events[-1]["payload"]["reason"] == "session_deleted"
        assert events[-1]["payload"]["terminal_id"] == "t-old"

        # Capturing an absent terminal deletes nothing.
        assert manager.capture_session_state("absent") is None
        await manager.delete_captured_session_state("s1", None)
        assert manager._states["s1"] is successor

    asyncio.run(run())
