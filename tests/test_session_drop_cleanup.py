"""Session-drop cleanup completeness (Interaction identity/delivery).

Explicit session delete always cleared the per-session in-memory
stores (approvals, model override, terminal). TTL/capacity prune and
import replace/merge-overwrite drop the session through the hub
without that cleanup, so a session recreated or imported under the
same id inherited the previous incarnation's approve_session
categories and desktop rules (bypassing import sanitization), its
runtime model override and its terminal state; SSE subscribers of a
dropped session held an orphan stream on keep-alives forever; and
the agent lock registries / model revisions grew without bound
under session churn. These tests pin one drop point that clears the
whole class.
"""

from __future__ import annotations

import asyncio
from typing import Any

from llm.types import ModelConfig
from server.agent_provider import AGENT_CREATION_LOCK_STRIPES, AgentScope, ScopedAgentProvider
from server.http.common.runtime_contract import SessionApprovalStore
from server.http.common.runtime_model_state import (
    MAX_SESSION_MODEL_REVISIONS,
    RuntimeModelStateStore,
)
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession
from tools.terminal_tool import TerminalTool, _TerminalState


def _persisted(session_id: str) -> PersistedSession:
    return PersistedSession(
        session_id=session_id,
        created_at="2026-12-21T00:00:00+00:00",
        updated_at="2026-12-21T00:00:00+00:00",
        status="ok",
        decision=None,
        messages=[],
    )


def _drain(queue: asyncio.Queue[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


def test_drop_notifies_subscribers_and_clears_hub_registries() -> None:
    async def run() -> None:
        dropped: list[tuple[str, str]] = []
        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            subscriber_queue_maxsize=16,
            on_session_pruned=lambda principal, session: dropped.append((principal, session)),
            active_generation_provider=lambda _session: None,
        )
        session_id = await hub.get_or_create_session("s1", "owner")
        queue = await hub.subscribe(session_id)
        # Fill the queue with terminal events: the drop signal must
        # still be force-delivered, superseding the oldest event.
        for index in range(16):
            queue.put_nowait(
                {"id": f"ev-{index}", "type": "message.append", "payload": {"session_id": "s1"}}
            )
        await hub.get_session(session_id)  # seeds generation snapshot cache
        assert "s1" in hub._generation_snapshot_by_session
        hub._schedule_decision_expiry(
            "s1",
            {
                "id": "d1",
                "status": "pending",
                "expires_at": "2999-01-01T00:00:00+00:00",
            },
        )
        assert "s1" in hub._decision_expiry_tasks

        assert await hub.delete_session("s1") is True

        events = _drain(queue)
        signal = events[-1]
        assert signal["type"] == "session.resync_required"
        assert signal["payload"]["reason"] == "session_deleted"
        assert signal["payload"]["session_id"] == "s1"
        assert signal["payload"]["resync_only"] is True
        assert "id" not in signal  # not a replay position
        assert dropped == [("owner", "s1")]
        assert "s1" not in hub._generation_snapshot_by_session
        assert "s1" not in hub._decision_expiry_tasks
        await asyncio.sleep(0)

    asyncio.run(run())


def test_prune_and_import_replace_notify_dropped_subscribers() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage(), max_sessions=1)
        await hub.get_or_create_session("old", "owner")
        queue = await hub.subscribe("old")
        # Capacity prune evicts "old" when "new" is created.
        await hub.get_or_create_session("new", "owner")
        events = _drain(queue)
        assert events[-1]["payload"]["reason"] == "session_deleted"

        # Import replace drops "new" (not in the import) and installs
        # "imported": the dropped subscriber is notified, the import
        # itself is not.
        queue_new = await hub.subscribe("new")
        imported = await hub.import_sessions(
            [_persisted("imported")], principal_id="owner", mode="replace"
        )
        assert imported == 1
        events = _drain(queue_new)
        assert events[-1]["payload"]["reason"] == "session_deleted"
        assert await hub.get_session_access("imported", "owner") == "owned"

    asyncio.run(run())


def test_import_merge_overwrite_cleans_previous_incarnation() -> None:
    async def run() -> None:
        dropped: list[tuple[str, str]] = []
        hub = UIHub(
            storage=InMemoryUISessionStorage(),
            on_session_pruned=lambda principal, session: dropped.append((principal, session)),
        )
        await hub.get_or_create_session("s1", "owner")
        queue = await hub.subscribe("s1")
        imported = await hub.import_sessions([_persisted("s1")], principal_id="owner", mode="merge")
        assert imported == 1
        # The previous incarnation is cleaned exactly like a drop...
        assert dropped == [("owner", "s1")]
        # ...and subscribers are carried over onto the successor,
        # with an explicit resync fact: the content they hold was
        # replaced wholesale, so silence would leave other tabs
        # applying successor events on the old incarnation.
        events = _drain(queue)
        assert len(events) == 1
        assert events[0]["type"] == "session.resync_required"
        assert events[0]["payload"]["reason"] == "session_replaced"
        assert events[0]["payload"]["resync_only"] is True
        assert "id" not in events[0]  # not a replay position
        # A merge import of a brand-new session cleans nothing.
        await hub.import_sessions([_persisted("s2")], principal_id="owner", mode="merge")
        assert dropped == [("owner", "s1")]

    asyncio.run(run())


def test_approval_store_sync_clear() -> None:
    async def run() -> None:
        store = SessionApprovalStore()
        scope = AgentScope(principal_id="owner", session_id="s1")
        await store.approve(scope, {"EXEC_ARBITRARY"})  # type: ignore[arg-type]
        assert await store.get_categories(scope) == {"EXEC_ARBITRARY"}
        store.clear_session_now(scope)
        assert await store.get_categories(scope) == set()
        assert await store.get_desktop_rules(scope) == []

    asyncio.run(run())


def test_model_state_drop_tombstone_and_bound() -> None:
    async def run() -> None:
        store = RuntimeModelStateStore()
        await store.set_session_override("s1", ModelConfig(provider="xai", model="m1"))
        revision_before = await store.get_session_revision("s1")
        store.drop_session_now("s1")
        assert await store.get_session_override("s1") is None
        # Revision tombstone: a captured revision cannot ABA-match a
        # recreated session.
        assert await store.get_session_revision("s1") > revision_before
        # Bounded under churn.
        for index in range(MAX_SESSION_MODEL_REVISIONS + 10):
            store.drop_session_now(f"churn-{index}")
        assert len(store._session_revisions) <= MAX_SESSION_MODEL_REVISIONS

    asyncio.run(run())


def _terminal_state(session_id: str, terminal_id: str) -> _TerminalState:
    return _TerminalState(
        terminal_id=terminal_id,
        session_id=session_id,
        workspace_root="/tmp",
        spawn_cwd="/tmp",
        rows=24,
        cols=80,
    )


def test_terminal_scheduled_delete_is_identity_bound() -> None:
    async def run() -> None:
        manager = TerminalTool()
        old = _terminal_state("s1", "t-old")
        manager._states["s1"] = old
        queue = await manager.subscribe("s1")
        manager.schedule_delete_session("s1")
        # Recreated under the same id before the cleanup runs: the
        # successor must survive, the old incarnation is dropped.
        new = _terminal_state("s1", "t-new")
        manager._states["s1"] = new
        await asyncio.gather(*tuple(manager._cleanup_tasks))
        assert manager._states["s1"] is new
        # The successor survives, but the old incarnation's
        # subscribers get their final fact (reason=session_deleted)
        # so their SSE stream ends instead of orphaning on
        # keep-alives.
        events = _drain(queue)
        assert len(events) == 1
        assert events[0]["type"] == "terminal.closed"
        assert events[0]["payload"]["reason"] == "session_deleted"
        assert events[0]["payload"]["terminal_id"] == "t-old"

        # Without a successor the scheduled cleanup drops the state
        # and force-delivers the closed fact.
        manager.schedule_delete_session("s1")
        await asyncio.gather(*tuple(manager._cleanup_tasks))
        assert "s1" not in manager._states

    asyncio.run(run())


def test_agent_creation_locks_bounded_under_churn() -> None:
    """Creation locks are a fixed stripe pool: no registry growth
    under churn and no entry removal racing waiters. Run locks are
    handed to callers that may await before acquiring, so their
    identity stays stable for reference holders."""
    provider: ScopedAgentProvider[object] = ScopedAgentProvider(
        factory=lambda _scope, _config: object()
    )
    held_scope = AgentScope(principal_id="owner", session_id="held")
    assert len(provider._creation_locks) == AGENT_CREATION_LOCK_STRIPES
    assert provider._creation_lock_for(held_scope) is provider._creation_lock_for(held_scope)

    async def run() -> None:
        run_lock = provider.lock_for(held_scope)
        for index in range(AGENT_CREATION_LOCK_STRIPES * 4):
            scope = AgentScope(principal_id="owner", session_id=f"churn-{index}")
            provider._creation_lock_for(scope)
            provider.lock_for(scope)
        assert len(provider._creation_locks) == AGENT_CREATION_LOCK_STRIPES
        assert provider.lock_for(held_scope) is run_lock

    asyncio.run(run())


def test_app_prune_callback_clears_approvals_model_and_terminal() -> None:
    """End-to-end wiring: the hub drop callback installed by
    create_app clears every per-session store, not only agent/plan."""
    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app
    from tests.ui_api.fakes import DummyAgent

    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )
        hub = app["ui_hub"]
        session_id = await hub.get_or_create_session("s1", "local_unauth")
        scope = AgentScope(principal_id="local_unauth", session_id=session_id)
        await app["session_store"].approve(scope, {"EXEC_ARBITRARY"})
        await app["runtime_model_state"].set_session_override(
            session_id, ModelConfig(provider="xai", model="m1")
        )
        app["terminal_manager"]._states[session_id] = _terminal_state(session_id, "t1")

        hub._drop_sessions_locked([session_id])
        await asyncio.sleep(0.05)

        assert await app["session_store"].get_categories(scope) == set()
        assert await app["runtime_model_state"].get_session_override(session_id) is None
        assert session_id not in app["terminal_manager"]._states

    asyncio.run(run())


def test_concurrent_terminal_close_waits_for_in_flight_kill() -> None:
    """Gemini finding on the first HEAD: a concurrent close/delete
    must not confirm the stop while another caller's kill is still
    in flight."""
    import threading

    class SlowProcess:
        def __init__(self) -> None:
            self.dead = threading.Event()
            self.terminated = False

        def poll(self) -> int | None:
            return 0 if self.dead.is_set() else None

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.dead.set()

        def wait(self) -> int:
            self.dead.wait(timeout=5)
            return 0

    async def run() -> None:
        manager = TerminalTool()
        state = _terminal_state("s1", "t1")
        process = SlowProcess()
        state.process = process  # type: ignore[assignment]
        manager._states["s1"] = state
        first = asyncio.create_task(manager._close_state(state))
        await asyncio.sleep(0.05)
        assert process.terminated
        second = asyncio.create_task(manager._close_state(state))
        await asyncio.sleep(0.05)
        # Neither caller has confirmed: the kill is still in flight.
        assert not first.done()
        assert not second.done()
        process.dead.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)

    asyncio.run(run())


def test_scheduled_agent_release_does_not_retire_successor() -> None:
    """Gemini finding on the second HEAD: a scheduled release from a
    dropped incarnation must not retire the agent a recreated
    session creates under the same scope."""
    created: list[object] = []

    def factory(_scope: AgentScope, _config: object) -> object:
        agent = object()
        created.append(agent)
        return agent

    async def run() -> None:
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(factory=factory)  # type: ignore[arg-type]
        scope = AgentScope(principal_id="owner", session_id="s1")
        first = await provider.get_for_current_task(scope, None)
        provider.schedule_release(scope)
        # Recreated before any scheduled work runs: a fresh agent.
        second = await provider.get_for_current_task(scope, None)
        assert second is not first
        await asyncio.sleep(0.05)
        # The successor is still the registered agent.
        assert await provider.get_existing_for_current_task(scope) is second
        await provider.close()

    asyncio.run(run())


def test_terminal_close_settles_wait_loop_status() -> None:
    """Gemini finding on the third HEAD: close must not return a
    stale "running" snapshot while the wait loop that owns the
    status transition has not run yet."""

    async def run() -> None:
        manager = TerminalTool()
        state = _terminal_state("s1", "t1")
        manager._states["s1"] = state

        async def wait_loop() -> None:
            await asyncio.sleep(0.05)
            state.status = "closed"

        state.wait_task = asyncio.create_task(wait_loop())
        snapshot = await manager.close("s1")
        assert snapshot["status"] == "closed"

    asyncio.run(run())


def test_explicit_delete_does_not_clear_successor_incarnation_state() -> None:
    """The drop callback clears the dropped incarnation synchronously;
    the delete handler must not repeat identity-less async clears
    after the drop, or a session recreated under the same id in that
    window loses its agent, approvals and model override to the stale
    delete of its predecessor."""
    from aiohttp.test_utils import TestClient, TestServer

    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app

    class _Agent:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    async def run() -> None:
        app = create_app(
            agent=None,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )
        hub = app["ui_hub"]
        provider = app["agent_provider"]
        created: list[_Agent] = []

        def factory(_scope: AgentScope, _config: object) -> _Agent:
            agent = _Agent()
            created.append(agent)
            return agent

        provider._factory = factory
        session_id = await hub.get_or_create_session("s1", "local_unauth")
        scope = AgentScope(principal_id="local_unauth", session_id=session_id)
        old_agent = await provider.get_for_current_task(scope, None)
        await app["session_store"].approve(scope, {"EXEC_ARBITRARY"})
        await app["runtime_model_state"].set_session_override(
            session_id, ModelConfig(provider="xai", model="old")
        )

        successor_ready = asyncio.Event()
        successor_hold = asyncio.Event()
        successor: dict[str, object] = {}
        successor_errors: list[Exception] = []

        async def successor_task() -> None:
            try:
                successor["agent"] = await provider.get_for_current_task(scope, None)
                await app["session_store"].approve(scope, {"NETWORK_RISK"})
                await app["runtime_model_state"].set_session_override(
                    session_id, ModelConfig(provider="xai", model="successor")
                )
            except Exception as exc:  # noqa: BLE001 - re-raised below
                successor_errors.append(exc)
            finally:
                successor_ready.set()
            await successor_hold.wait()

        original_delete = hub.delete_owned_session_incarnation

        async def delete_then_recreate(
            target: str,
            principal_id: str,
            incarnation: object,
        ) -> str:
            deleted = await original_delete(target, principal_id, incarnation)
            assert deleted == "deleted"
            # Negative control: the drop itself cleared the old state.
            assert await app["session_store"].get_categories(scope) == set()
            assert await app["runtime_model_state"].get_session_override(session_id) is None
            await hub.get_or_create_session(session_id, "local_unauth")
            successor["task"] = asyncio.create_task(successor_task())
            await asyncio.wait_for(successor_ready.wait(), timeout=10)
            if successor_errors:
                raise successor_errors[0]
            return deleted

        hub.delete_owned_session_incarnation = delete_then_recreate
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.delete(f"/ui/api/sessions/{session_id}")
            assert response.status == 200
            assert (await response.json()).get("deleted") is True
            await asyncio.sleep(0.05)

            successor_agent = successor["agent"]
            assert isinstance(successor_agent, _Agent)
            assert successor_agent is not old_agent
            assert successor_agent.closed is False
            assert await provider.get_existing_for_current_task(scope) is successor_agent
            assert await app["session_store"].get_categories(scope) == {"NETWORK_RISK"}
            override = await app["runtime_model_state"].get_session_override(session_id)
            assert override is not None and override.model == "successor"
        finally:
            successor_hold.set()
            task = successor.get("task")
            if isinstance(task, asyncio.Task):
                await task
            await client.close()

    asyncio.run(run())
