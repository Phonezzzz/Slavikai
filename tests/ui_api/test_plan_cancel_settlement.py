"""E06 plan-cancel settlement + active_generation snapshot.

Transition table under test (plan/task status x signal outcome):
terminal -> idempotent, fact untouched; draft/approved -> settled
workflow transition; running + delivered + terminal publication ->
settled; running + delivered + timeout -> unconfirmed, still
running; running + paused (waiting_approval) -> settled by
checkpoint discard; running + no execution / mismatch / finished
without terminal -> unconfirmed, decision/checkpoint preserved.
"""

from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio
from types import SimpleNamespace

import server.http.handlers.plan as plan_handler
from server.agent_provider import AgentScope
from server.http.common.workflow_runtime import get_plan_loop_checkpoints

from .fakes import *


def _plan(status: str, plan_id: str = "plan-1") -> dict[str, JSONValue]:
    return {
        "plan_id": plan_id,
        "plan_hash": "hash-1",
        "plan_revision": 1,
        "status": status,
        "goal": "Цель",
        "steps": [],
    }


def _task(
    status: str,
    task_id: str = "task-1",
    *,
    execution: dict[str, JSONValue] | None = None,
) -> dict[str, JSONValue]:
    task: dict[str, JSONValue] = {
        "task_id": task_id,
        "plan_id": "plan-1",
        "plan_hash": "hash-1",
        "status": status,
        "current_step_id": None,
    }
    if execution is not None:
        task["execution"] = execution
    return task


async def _session(client) -> tuple[str, object, AgentScope]:
    status_resp = await client.get("/ui/api/status")
    session_id = (await status_resp.json())["session_id"]
    assert isinstance(session_id, str)
    hub = client.server.app["ui_hub"]
    principal_id = await hub.get_session_principal_id(session_id)
    return session_id, hub, AgentScope(principal_id=principal_id, session_id=session_id)


async def _cancel(client, session_id: str) -> dict[str, JSONValue]:
    response = await client.post("/ui/api/plan/cancel", headers={"X-Slavik-Session": session_id})
    assert response.status == 200
    return await response.json()


def test_draft_and_approved_cancel_settles_without_execution() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            for status in ("draft", "approved"):
                await hub.set_session_workflow(
                    session_id, mode="plan", active_plan=_plan(status), active_task=None
                )
                payload = await _cancel(client, session_id)
                assert payload["cancelled"] is True
                assert payload["active_plan"]["status"] == "cancelled"
                assert payload["plan_cancel"] == {
                    "attempted": True,
                    "settled": True,
                    "unconfirmed": False,
                    "plan_id": "plan-1",
                    "task_id": None,
                    "reason_code": "not_running",
                }
        finally:
            await client.close()

    asyncio.run(run())


def test_terminal_cancel_is_idempotent_and_keeps_fact() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            fact = {
                "attempted": True,
                "settled": True,
                "unconfirmed": False,
                "plan_id": "plan-1",
                "task_id": "task-1",
                "reason_code": None,
            }
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("completed"),
                active_task=_task("completed"),
                plan_cancel=fact,
            )
            before = await hub.get_session_workflow(session_id)
            payload = await _cancel(client, session_id)
            assert payload["cancelled"] is False
            assert payload["active_plan"]["status"] == "completed"
            # The recorded fact is returned untouched, never rewritten
            # into an invented settlement for a terminal plan.
            assert payload["plan_cancel"] == fact
            assert await hub.get_session_workflow(session_id) == before
        finally:
            await client.close()

    asyncio.run(run())


def test_running_without_execution_is_unconfirmed_and_preserves_pause() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            decision = {
                "id": "decision-1",
                "status": "pending",
                "context": {"source_endpoint": "plan.execute_runner"},
            }
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task(
                    "running",
                    execution={"status": "running", "checkpoint_id": "cp-1"},
                ),
            )
            await hub.set_session_decision(session_id, decision)
            checkpoints = get_plan_loop_checkpoints(client.server.app)
            checkpoints._checkpoints["cp-1"] = SimpleNamespace(
                checkpoint_id="cp-1", session_id=session_id
            )

            payload = await _cancel(client, session_id)
            assert payload["cancelled"] is False
            assert payload["active_plan"]["status"] == "running"
            assert payload["active_task"]["status"] == "running"
            assert payload["plan_cancel"] == {
                "attempted": True,
                "settled": False,
                "unconfirmed": True,
                "plan_id": "plan-1",
                "task_id": "task-1",
                "reason_code": "execution_not_active",
            }
            # Decision/checkpoint survive an unconfirmed cancel.
            assert await hub.get_session_decision(session_id) == decision
            assert checkpoints.peek("cp-1") is not None

            # Resync snapshots carry the same fact.
            for path in ("/ui/api/state", "/ui/api/status"):
                resp = await client.get(path, headers={"X-Slavik-Session": session_id})
                assert (await resp.json())["plan_cancel"] == payload["plan_cancel"]

            # Repeat cancel of the same task is idempotent.
            again = await _cancel(client, session_id)
            assert again["cancelled"] is False
            assert again["plan_cancel"] == payload["plan_cancel"]
            assert again["active_plan"]["status"] == "running"
        finally:
            await client.close()

    asyncio.run(run())


def test_running_mismatch_does_not_signal_other_task() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task("running"),
            )
            registry = client.server.app["plan_cancellation_registry"]
            async with registry.running(scope, "task-other", None) as other_token:
                payload = await _cancel(client, session_id)
                assert payload["cancelled"] is False
                assert payload["plan_cancel"]["unconfirmed"] is True
                assert payload["plan_cancel"]["reason_code"] == "execution_mismatch"
                assert payload["active_plan"]["status"] == "running"
                assert not other_token.is_set()
        finally:
            await client.close()

    asyncio.run(run())


def test_running_delivered_and_terminal_publication_settles() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task("running"),
            )
            registry = client.server.app["plan_cancellation_registry"]

            async def runner() -> None:
                async with registry.running(scope, "task-1", None) as token:
                    await token.wait()
                    # The runner publishes its own terminal state.
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan=_plan("cancelled"),
                        active_task=_task("cancelled"),
                    )

            task = asyncio.create_task(runner())
            await asyncio.sleep(0.02)
            payload = await _cancel(client, session_id)
            await task
            assert payload["cancelled"] is True
            assert payload["active_plan"]["status"] == "cancelled"
            assert payload["plan_cancel"] == {
                "attempted": True,
                "settled": True,
                "unconfirmed": False,
                "plan_id": "plan-1",
                "task_id": "task-1",
                "reason_code": None,
            }
        finally:
            await client.close()

    asyncio.run(run())


def test_running_delivered_timeout_unconfirmed_then_late_terminal_settles(
    monkeypatch,
) -> None:
    monkeypatch.setattr(plan_handler, "PLAN_CANCEL_SETTLEMENT_TIMEOUT_SECONDS", 0.05)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task("running"),
            )
            registry = client.server.app["plan_cancellation_registry"]
            release = asyncio.Event()

            async def stubborn_runner() -> None:
                async with registry.running(scope, "task-1", None):
                    await release.wait()
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan=_plan("cancelled"),
                        active_task=_task("cancelled"),
                    )

            task = asyncio.create_task(stubborn_runner())
            await asyncio.sleep(0.02)
            payload = await _cancel(client, session_id)
            assert payload["cancelled"] is False
            assert payload["active_plan"]["status"] == "running"
            assert payload["active_task"]["status"] == "running"
            assert payload["plan_cancel"]["unconfirmed"] is True
            assert payload["plan_cancel"]["reason_code"] == "settlement_timeout"

            # Late terminal publication settles the recorded fact.
            release.set()
            await task
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["active_plan"]["status"] == "cancelled"
            assert workflow["plan_cancel"]["settled"] is True
            assert workflow["plan_cancel"]["unconfirmed"] is False
            assert workflow["plan_cancel"]["reason_code"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_running_finished_without_terminal_is_unconfirmed() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task("running"),
            )
            registry = client.server.app["plan_cancellation_registry"]

            async def silent_runner() -> None:
                async with registry.running(scope, "task-1", None) as token:
                    await token.wait()
                    # Finishes without publishing any terminal state.

            task = asyncio.create_task(silent_runner())
            await asyncio.sleep(0.02)
            payload = await _cancel(client, session_id)
            await task
            assert payload["cancelled"] is False
            assert payload["active_plan"]["status"] == "running"
            assert payload["plan_cancel"]["unconfirmed"] is True
            assert payload["plan_cancel"]["reason_code"] == "execution_finished_without_terminal"
        finally:
            await client.close()

    asyncio.run(run())


def test_paused_waiting_approval_cancel_settles_by_checkpoint_discard() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            decision = {
                "id": "decision-1",
                "status": "pending",
                "context": {"source_endpoint": "plan.execute_runner"},
            }
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task(
                    "running",
                    execution={
                        "status": "waiting_approval",
                        "checkpoint_id": "cp-1",
                    },
                ),
            )
            await hub.set_session_decision(session_id, decision)
            checkpoints = get_plan_loop_checkpoints(client.server.app)
            checkpoints._checkpoints["cp-1"] = SimpleNamespace(
                checkpoint_id="cp-1", session_id=session_id
            )

            payload = await _cancel(client, session_id)
            assert payload["cancelled"] is True
            assert payload["active_plan"]["status"] == "cancelled"
            assert payload["active_task"]["status"] == "cancelled"
            assert payload["plan_cancel"]["settled"] is True
            assert payload["plan_cancel"]["reason_code"] == "execution_paused"
            assert await hub.get_session_decision(session_id) is None
            assert checkpoints.peek("cp-1") is None
        finally:
            await client.close()

    asyncio.run(run())


def test_new_plan_clears_fact_and_late_record_is_refused() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running"),
                active_task=_task("running"),
            )
            payload = await _cancel(client, session_id)
            assert payload["plan_cancel"]["unconfirmed"] is True

            # A new plan supersedes the fact.
            await hub.set_session_workflow(
                session_id,
                mode="plan",
                active_plan=_plan("draft", plan_id="plan-2"),
                active_task=None,
            )
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["plan_cancel"] is None

            # A late settlement for the old task must not become the
            # new plan's fact.
            recorded = await hub.record_plan_cancel(
                session_id,
                plan_cancel={
                    "attempted": True,
                    "settled": True,
                    "unconfirmed": False,
                    "plan_id": "plan-1",
                    "task_id": "task-1",
                    "reason_code": None,
                },
            )
            assert recorded is False
            assert (await hub.get_session_workflow(session_id))["plan_cancel"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_active_generation_in_state_and_status() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, _hub, _scope = await _session(client)
            for path in ("/ui/api/state", "/ui/api/status"):
                resp = await client.get(path, headers={"X-Slavik-Session": session_id})
                payload = await resp.json()
                assert payload["active_generation"] is None
                assert payload["plan_cancel"] is None

            registry = client.server.app["chat_cancellation_registry"]
            generation = await registry.start(session_id=session_id, stream_id="s-1")
            resp = await client.get("/ui/api/state", headers={"X-Slavik-Session": session_id})
            assert (await resp.json())["active_generation"] == {
                "stream_id": "s-1",
                "cancelling": False,
            }
            await registry.request_cancel(session_id)
            resp = await client.get("/ui/api/status", headers={"X-Slavik-Session": session_id})
            assert (await resp.json())["active_generation"] == {
                "stream_id": "s-1",
                "cancelling": True,
            }
            await registry.finish(generation)
            resp = await client.get("/ui/api/state", headers={"X-Slavik-Session": session_id})
            assert (await resp.json())["active_generation"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_import_sanitization_clears_plan_cancel() -> None:
    from server.http.common.session_transfer import (
        _parse_imported_session,
        _serialize_persisted_session,
    )
    from server.ui_session_storage import PersistedSession

    fact = {
        "attempted": True,
        "settled": False,
        "unconfirmed": True,
        "plan_id": "plan-1",
        "task_id": "task-1",
        "reason_code": "settlement_timeout",
    }
    exported = _serialize_persisted_session(
        PersistedSession(
            session_id="s1",
            created_at="2026-12-14T00:00:00",
            updated_at="2026-12-14T00:00:00",
            status="ok",
            decision=None,
            messages=[],
            plan_cancel=fact,
        ),
        normalize_policy_profile_fn=lambda _v: "sandbox",
        normalize_mode_value_fn=lambda _v: "ask",
        normalize_plan_payload_fn=lambda _v: None,
        normalize_task_payload_fn=lambda _v: None,
        normalize_auto_state_fn=lambda _v: None,
    )
    assert exported["plan_cancel"] == fact

    report: dict[str, int] = {}
    imported = _parse_imported_session(
        exported,
        principal_id="owner",
        normalize_policy_profile_fn=lambda _v: "sandbox",
        normalize_tools_state_payload_fn=lambda _v: {},
        normalize_mode_value_fn=lambda _v: "ask",
        normalize_plan_payload_fn=lambda _v: None,
        normalize_task_payload_fn=lambda _v: None,
        normalize_auto_state_fn=lambda _v: None,
        sanitization_report=report,
    )
    assert imported is not None
    # Nothing executes for an imported session: the exporting host
    # settlement must not travel with it.
    assert imported.plan_cancel is None
    assert report.get("plan_cancels_cleared") == 1
