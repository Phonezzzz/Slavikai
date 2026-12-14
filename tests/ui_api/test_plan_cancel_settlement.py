"""E06 plan-cancel settlement + active_generation snapshot.

Transition table under test (plan/task status x signal outcome):
terminal -> idempotent, fact untouched; draft/approved -> settled
workflow transition; running + delivered + terminal publication ->
settled; running + delivered + timeout -> unconfirmed, still
running; running + paused (waiting_approval) -> settled by
checkpoint discard; running + no execution / mismatch / finished
without terminal -> unconfirmed, decision/checkpoint preserved.
Expected-id rows: the shown plan/task replaced before the handler
snapshot -> typed ``plan_mismatch`` with the current workflow,
nothing signalled/recorded/cleaned; match settles as before; no id
keeps the legacy cancel; an unreadable id is a 400.
Race rows: execute starting after a not-running cancel snapshot ->
unconfirmed ``execution_started_during_cancel`` naming the appeared
task (never cancelled/settled ``not_running`` over the live
execution); plan identity changing without an execution -> 409
``plan_state_conflict``. The same CAS identity guards the
neighbouring draft/mode/execute/decision transitions.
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
    plan_id: str = "plan-1",
    execution: dict[str, JSONValue] | None = None,
) -> dict[str, JSONValue]:
    task: dict[str, JSONValue] = {
        "task_id": task_id,
        "plan_id": plan_id,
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


async def _cancel(
    client, session_id: str, body: dict[str, JSONValue] | None = None
) -> dict[str, JSONValue]:
    kwargs: dict[str, object] = {"headers": {"X-Slavik-Session": session_id}}
    if body is not None:
        kwargs["json"] = body
    response = await client.post("/ui/api/plan/cancel", **kwargs)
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


def test_cancel_race_execute_starts_after_snapshot_is_unconfirmed(monkeypatch) -> None:
    """Buffy P2: cancel snapshots approved/no-task, execute starts a
    running task before the cancel settles. The cancel must not write
    cancelled/settled ``not_running`` over the live execution without
    signalling it: the fact is unconfirmed, naming the appeared task,
    and a repeat cancel signals that task and settles."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("approved"), active_task=None
            )
            decision = {
                "id": "decision-1",
                "status": "pending",
                "context": {"source_endpoint": "plan.execute_runner"},
            }
            registry = client.server.app["plan_cancellation_registry"]
            tokens: list[asyncio.Event] = []

            async def runner() -> None:
                async with registry.running(scope, "task-1", None) as token:
                    tokens.append(token)
                    await token.wait()
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan={**_plan("cancelled"), "plan_revision": 3},
                        active_task=_task("cancelled"),
                    )

            runner_task = asyncio.create_task(runner())
            await asyncio.sleep(0.02)

            real_lock = asyncio.Lock()
            fired = False

            class ExecuteStartsLock:
                async def acquire(self) -> bool:
                    nonlocal fired
                    if not fired:
                        fired = True
                        # /plan/execute commits its start CAS (running
                        # plan + running task) after the cancel
                        # snapshot, before the cancel settles.
                        await hub.set_session_workflow(
                            session_id,
                            mode="act",
                            active_plan={**_plan("running"), "plan_revision": 2},
                            active_task=_task("running"),
                        )
                        await hub.set_session_decision(session_id, decision)
                    return await real_lock.acquire()

                def release(self) -> None:
                    real_lock.release()

            monkeypatch.setattr(
                plan_handler,
                "_agent_lock_for_request",
                lambda _request, _session_id: ExecuteStartsLock(),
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
                "reason_code": "execution_started_during_cancel",
            }
            # No signal was delivered by the raced cancel, and the
            # execution decision/checkpoint state is untouched.
            assert tokens and not tokens[0].is_set()
            assert await hub.get_session_decision(session_id) == decision

            # Repeat cancel sees the running task, signals it, settles.
            again = await _cancel(client, session_id)
            await runner_task
            assert again["cancelled"] is True
            assert again["active_plan"]["status"] == "cancelled"
            assert again["plan_cancel"]["settled"] is True
            assert again["plan_cancel"]["task_id"] == "task-1"
        finally:
            await client.close()

    asyncio.run(run())


class _MutatingLock:
    """Agent-lock stand-in: runs ``mutate`` once on first acquire,
    simulating a concurrent transition (execute start, edit) that
    commits between the handler snapshot and its write."""

    def __init__(self, mutate) -> None:
        self._real = asyncio.Lock()
        self._mutate = mutate
        self._fired = False

    async def acquire(self) -> bool:
        if not self._fired:
            self._fired = True
            await self._mutate()
        return await self._real.acquire()

    def release(self) -> None:
        self._real.release()

    async def __aenter__(self) -> _MutatingLock:
        await self.acquire()
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.release()


def test_cancel_revision_change_after_snapshot_is_409_then_repeat_settles(
    monkeypatch,
) -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("draft"), active_task=None
            )

            async def edit_plan() -> None:
                await hub.set_session_workflow(
                    session_id,
                    mode="plan",
                    active_plan={**_plan("draft"), "plan_revision": 2},
                    active_task=None,
                )

            monkeypatch.setattr(
                plan_handler,
                "_agent_lock_for_request",
                lambda _request, _session_id: _MutatingLock(edit_plan),
            )
            response = await client.post(
                "/ui/api/plan/cancel", headers={"X-Slavik-Session": session_id}
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "plan_state_conflict"
            workflow = payload["error"]["details"]["workflow"]
            assert workflow["active_plan"]["plan_revision"] == 2
            assert workflow["active_plan"]["status"] == "draft"
            # Nothing was cancelled or settled over the new revision.
            current = await hub.get_session_workflow(session_id)
            assert current["active_plan"]["status"] == "draft"
            assert current["plan_cancel"] is None

            # Repeat against the seen revision settles.
            again = await _cancel(client, session_id)
            assert again["cancelled"] is True
            assert again["plan_cancel"]["reason_code"] == "not_running"
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_cas_gap_execute_commits_between_reread_and_write(monkeypatch) -> None:
    """Execute commits after the cancel re-read but before its
    settled write: the hub CAS refuses the cancelled transition and
    the handler answers with the unconfirmed fact for the appeared
    task instead of overwriting the live execution."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("approved"), active_task=None
            )
            original = hub.set_session_workflow_and_decision
            fired = False

            async def execute_first(*args, **kwargs):
                nonlocal fired
                if not fired:
                    fired = True
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan={**_plan("running"), "plan_revision": 2},
                        active_task=_task("running"),
                    )
                return await original(*args, **kwargs)

            monkeypatch.setattr(hub, "set_session_workflow_and_decision", execute_first)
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
                "reason_code": "execution_started_during_cancel",
            }
        finally:
            await client.close()

    asyncio.run(run())


def test_hub_workflow_identity_cas_refuses_changed_plan_task() -> None:
    from server.ui_hub import workflow_identity_fields

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("draft"), active_task=None
            )
            identity = workflow_identity_fields("plan", _plan("draft"), None)

            # Revision moved: refusal writes and publishes nothing.
            await hub.set_session_workflow(
                session_id,
                mode="plan",
                active_plan={**_plan("draft"), "plan_revision": 2},
                active_task=None,
            )
            applied, current = await hub.set_session_workflow_if_current(
                session_id, expected_workflow=identity, mode="ask", active_task=None
            )
            assert applied is False
            assert current["mode"] == "plan"
            assert (await hub.get_session_workflow(session_id))["mode"] == "plan"

            # Task appeared: refusal even though mode/plan id match.
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan={**_plan("running"), "plan_revision": 2},
                active_task=_task("running"),
            )
            applied, _current = await hub.set_session_workflow_if_current(
                session_id, expected_workflow=identity, mode="ask", active_task=None
            )
            assert applied is False
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["mode"] == "act"
            assert workflow["active_task"]["status"] == "running"

            # Matching identity applies.
            running_identity = workflow_identity_fields(
                "act", {**_plan("running"), "plan_revision": 2}, _task("running")
            )
            applied, current = await hub.set_session_workflow_if_current(
                session_id,
                expected_workflow=running_identity,
                mode="ask",
                active_task=None,
            )
            assert applied is True
            assert current["mode"] == "ask"
            assert current["active_task"] is None

            # Workflow+decision CAS: wrong identity refuses both.
            decision = {"id": "decision-1", "status": "pending"}
            await hub.set_session_decision(session_id, decision)
            committed = await hub.set_session_workflow_and_decision(
                session_id,
                mode="ask",
                active_plan=_plan("cancelled"),
                active_task=None,
                decision=None,
                expected_decision_id="decision-1",
                expected_decision_status="pending",
                expected_workflow=identity,
            )
            assert committed is False
            assert await hub.get_session_decision(session_id) == decision
            assert (await hub.get_session_workflow(session_id))["active_plan"][
                "status"
            ] == "running"

            # Conditional decision clear: only the expected decision.
            assert (
                await hub.clear_session_decision_if_current(
                    session_id, expected_id="other", expected_status="pending"
                )
                is False
            )
            assert await hub.get_session_decision(session_id) == decision
            assert (
                await hub.clear_session_decision_if_current(
                    session_id, expected_id="decision-1", expected_status="pending"
                )
                is True
            )
            assert await hub.get_session_decision(session_id) is None
            assert (
                await hub.clear_session_decision_if_current(
                    session_id, expected_id=None, expected_status=None
                )
                is True
            )
        finally:
            await client.close()

    asyncio.run(run())


def test_mode_switch_race_execute_starts_after_snapshot_is_409(monkeypatch) -> None:
    import server.http.handlers.workflow as workflow_handler

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="act", active_plan=_plan("approved"), active_task=None
            )

            async def execute_starts() -> None:
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan={**_plan("running"), "plan_revision": 2},
                    active_task=_task("running"),
                )

            monkeypatch.setattr(
                workflow_handler,
                "_agent_lock_for_request",
                lambda _request, _session_id: _MutatingLock(execute_starts),
            )
            response = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "ask"},
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "plan_state_conflict"
            # The appeared running task was not cleared by the switch.
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["mode"] == "act"
            assert workflow["active_task"]["status"] == "running"

            # Repeat against the seen running task is the deliberate
            # switch and applies.
            again = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "ask"},
            )
            assert again.status == 200
            assert (await again.json())["mode"] == "ask"
        finally:
            await client.close()

    asyncio.run(run())


def test_draft_race_execute_starts_during_compile_is_409(monkeypatch) -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("approved"), active_task=None
            )

            async def execute_starts() -> None:
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan={**_plan("running"), "plan_revision": 2},
                    active_task=_task("running"),
                )

            monkeypatch.setattr(
                plan_handler,
                "_agent_lock_for_request",
                lambda _request, _session_id: _MutatingLock(execute_starts),
            )
            response = await client.post(
                "/ui/api/plan/draft",
                headers={"X-Slavik-Session": session_id},
                json={"goal": "Новая цель"},
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "plan_state_conflict"
            # The live execution was not replaced by the draft.
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["mode"] == "act"
            assert workflow["active_plan"]["status"] == "running"
            assert workflow["active_task"]["status"] == "running"
        finally:
            await client.close()

    asyncio.run(run())


def test_execute_start_does_not_clear_decision_that_appeared(monkeypatch) -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            headers = {"X-Slavik-Session": session_id}
            mode_resp = await client.post("/ui/api/mode", headers=headers, json={"mode": "plan"})
            assert mode_resp.status == 200
            draft_resp = await client.post(
                "/ui/api/plan/draft", headers=headers, json={"goal": "Цель"}
            )
            assert draft_resp.status == 200
            draft_plan = (await draft_resp.json())["active_plan"]
            approve_resp = await client.post(
                "/ui/api/plan/approve",
                headers=headers,
                json={
                    "plan_id": draft_plan["plan_id"],
                    "plan_hash": draft_plan["plan_hash"],
                    "plan_revision": draft_plan["plan_revision"],
                },
            )
            assert approve_resp.status == 200
            approved_plan = (await approve_resp.json())["active_plan"]
            act_resp = await client.post(
                "/ui/api/mode",
                headers=headers,
                json={"mode": "act", "confirm": True},
            )
            assert act_resp.status == 200

            appeared = {
                "id": "decision-waiting",
                "status": "pending",
                "context": {"source_endpoint": "plan.execute_runner"},
            }
            original_start = hub.start_plan_task_if_possible

            async def start_then_decision(*args, **kwargs):
                result = await original_start(*args, **kwargs)
                if result[0]:
                    await hub.set_session_decision(session_id, appeared)
                return result

            monkeypatch.setattr(hub, "start_plan_task_if_possible", start_then_decision)
            execute_resp = await client.post(
                "/ui/api/plan/execute",
                headers={**headers, "Idempotency-Key": "cas-decision-k1"},
                json={
                    "plan_id": approved_plan["plan_id"],
                    "plan_hash": approved_plan["plan_hash"],
                    "plan_revision": approved_plan["plan_revision"],
                },
            )
            assert execute_resp.status == 200
            # The decision that appeared after the execute snapshot
            # survives the start cleanup.
            assert await hub.get_session_decision(session_id) == appeared
        finally:
            await client.close()

    asyncio.run(run())


def test_execute_confirmation_decision_race_started_execution_is_409(
    monkeypatch,
) -> None:
    """Plan-mode execute publishes a confirmation decision from its
    snapshot; if the execution already started meanwhile, the stale
    confirmation must not land on the running plan/task."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("approved"), active_task=None
            )
            original = plan_handler._set_model_bound_decision

            async def execute_starts_first(*args, **kwargs):
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan={**_plan("running"), "plan_revision": 2},
                    active_task=_task("running"),
                )
                return await original(*args, **kwargs)

            monkeypatch.setattr(plan_handler, "_set_model_bound_decision", execute_starts_first)
            state_resp = await client.get("/ui/api/state", headers={"X-Slavik-Session": session_id})
            shown_plan = (await state_resp.json())["active_plan"]
            response = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "cas-confirm-k1",
                },
                json={
                    "plan_id": shown_plan["plan_id"],
                    "plan_hash": shown_plan["plan_hash"],
                    "plan_revision": shown_plan["plan_revision"],
                },
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "plan_state_conflict"
            assert await hub.get_session_decision(session_id) is None
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["active_plan"]["status"] == "running"
            assert workflow["active_task"]["status"] == "running"
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_changed_running_task_after_snapshot_is_unconfirmed(monkeypatch) -> None:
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

            async def new_task_starts() -> None:
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan={**_plan("running"), "plan_revision": 2},
                    active_task=_task("running", task_id="task-2"),
                )

            monkeypatch.setattr(
                plan_handler,
                "_agent_lock_for_request",
                lambda _request, _session_id: _MutatingLock(new_task_starts),
            )
            payload = await _cancel(client, session_id)
            assert payload["cancelled"] is False
            assert payload["active_task"]["task_id"] == "task-2"
            assert payload["active_task"]["status"] == "running"
            assert payload["plan_cancel"] == {
                "attempted": True,
                "settled": False,
                "unconfirmed": True,
                "plan_id": "plan-1",
                "task_id": "task-2",
                "reason_code": "execution_started_during_cancel",
            }
        finally:
            await client.close()

    asyncio.run(run())


def _step(status: str) -> dict[str, JSONValue]:
    return {
        "step_id": "step-1",
        "title": "Проверить workspace",
        "description": "Получить список файлов через runtime tool.",
        "allowed_tool_kinds": ["workspace_list"],
        "inputs": {"operation": "workspace_list", "tool_args": {"path": "."}},
        "expected_outputs": ["Список файлов получен"],
        "acceptance_checks": ["Tool call завершился успешно"],
        "status": status,
        "evidence": None,
    }


def test_decision_reject_cas_refusal_keeps_checkpoint_and_decision(monkeypatch) -> None:
    """CAS-false in the plan.execute_runner reject path: the workflow
    identity changes between the reject re-read and the atomic
    workflow+decision write, so the write is refused. The checkpoint
    must stay resumable, the decision must stay pending (not lost,
    not rejected), and the answer is the 409 mismatch -- never a
    success over unsaved state. A repeat reject then settles."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            plan = {**_plan("running"), "steps": [_step("waiting_approval")]}
            task = _task(
                "running",
                execution={"status": "waiting_approval", "checkpoint_id": "cp-1"},
            )
            task["current_step_id"] = "step-1"
            await hub.set_session_workflow(
                session_id, mode="act", active_plan=plan, active_task=task
            )
            decision = {
                "id": "decision-1",
                "kind": "approval",
                "decision_type": "tool_approval",
                "status": "pending",
                "blocking": True,
                "context": {
                    "source_endpoint": "plan.execute_runner",
                    "resume_payload": {
                        "checkpoint_id": "cp-1",
                        "blocked_step_id": "step-1",
                    },
                },
            }
            await hub.set_session_decision(session_id, decision)
            checkpoints = get_plan_loop_checkpoints(client.server.app)
            checkpoints._checkpoints["cp-1"] = SimpleNamespace(
                checkpoint_id="cp-1", session_id=session_id
            )

            original = hub.set_session_workflow_and_decision
            fired = False

            async def identity_moves_first(*args, **kwargs):
                nonlocal fired
                if not fired:
                    fired = True
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan={**plan, "plan_revision": 2},
                        active_task=task,
                    )
                return await original(*args, **kwargs)

            monkeypatch.setattr(hub, "set_session_workflow_and_decision", identity_moves_first)
            response = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session_id},
                json={"session_id": session_id, "decision_id": "decision-1", "choice": "reject"},
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "decision_id_mismatch"
            # Nothing was cleaned up over the refused write.
            assert checkpoints.peek("cp-1") is not None
            current_decision = await hub.get_session_decision(session_id)
            assert current_decision is not None
            assert current_decision["id"] == "decision-1"
            assert current_decision["status"] == "pending"
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["active_plan"]["status"] == "running"
            assert workflow["active_task"]["status"] == "running"

            # The decision was not lost: a repeat reject settles it.
            monkeypatch.setattr(hub, "set_session_workflow_and_decision", original)
            response = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session_id},
                json={"session_id": session_id, "decision_id": "decision-1", "choice": "reject"},
            )
            assert response.status == 200
            assert (await hub.get_session_decision(session_id))["status"] == "rejected"
            assert checkpoints.peek("cp-1") is None
            assert (await hub.get_session_workflow(session_id))["active_task"]["status"] == "failed"
        finally:
            await client.close()

    asyncio.run(run())


def test_execute_confirmation_cas_gap_leaves_no_step_mark(monkeypatch) -> None:
    """Execute starts in the CAS gap of the confirmation-decision
    publication: the decision CAS refuses (409), and the
    waiting_approval step projection must not land on the execution
    that replaced the snapshot."""

    async def run() -> None:
        import server.http.common.runtime_contract as runtime_contract

        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            approved = {**_plan("approved"), "steps": [_step("todo")]}
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=approved, active_task=None
            )
            fired = False

            async def start_execution() -> None:
                nonlocal fired
                if fired:
                    return
                fired = True
                running_task = _task("running")
                running_task["current_step_id"] = "step-1"
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan={
                        **_plan("running"),
                        "plan_revision": 2,
                        "steps": [_step("doing")],
                    },
                    active_task=running_task,
                )

            original_step_status = runtime_contract._set_current_plan_step_status

            async def step_status_after_start(*args, **kwargs):
                await start_execution()
                return await original_step_status(*args, **kwargs)

            original_publish = hub.set_session_decision_if_workflow_current

            async def publish_after_start(*args, **kwargs):
                await start_execution()
                return await original_publish(*args, **kwargs)

            monkeypatch.setattr(
                runtime_contract, "_set_current_plan_step_status", step_status_after_start
            )
            monkeypatch.setattr(
                hub, "set_session_decision_if_workflow_current", publish_after_start
            )
            state_resp = await client.get("/ui/api/state", headers={"X-Slavik-Session": session_id})
            shown_plan = (await state_resp.json())["active_plan"]
            response = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "cas-confirm-gap-k1",
                },
                json={
                    "plan_id": shown_plan["plan_id"],
                    "plan_hash": shown_plan["plan_hash"],
                    "plan_revision": shown_plan["plan_revision"],
                },
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "plan_state_conflict"
            assert await hub.get_session_decision(session_id) is None
            workflow = await hub.get_session_workflow(session_id)
            assert workflow["active_plan"]["status"] == "running"
            assert workflow["active_task"]["status"] == "running"
            # The refused publication left no waiting_approval mark
            # on the appeared execution's step.
            assert workflow["active_plan"]["steps"][0]["status"] == "doing"
        finally:
            await client.close()

    asyncio.run(run())


def test_terminal_cancel_fact_refusal_answers_superseded_workflow(monkeypatch) -> None:
    """The runner's terminal (cancelled) state settles the cancel,
    but a new plan supersedes it before the settled fact is
    recorded: the fact write is refused and the answer is the
    current workflow with cancelled=False, never the old plan's
    cancellation claimed over the new plan."""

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

            async def runner_publishes_cancelled() -> None:
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan=_plan("cancelled"),
                    active_task=_task("cancelled"),
                )

            monkeypatch.setattr(
                plan_handler,
                "_agent_lock_for_request",
                lambda _request, _session_id: _MutatingLock(runner_publishes_cancelled),
            )
            original_record = hub.record_plan_cancel

            async def new_plan_first(*args, **kwargs):
                await hub.set_session_workflow(
                    session_id,
                    mode="plan",
                    active_plan=_plan("draft", plan_id="plan-2"),
                    active_task=None,
                )
                return await original_record(*args, **kwargs)

            monkeypatch.setattr(hub, "record_plan_cancel", new_plan_first)
            payload = await _cancel(client, session_id)
            assert payload["cancelled"] is False
            assert payload["active_plan"]["plan_id"] == "plan-2"
            assert payload["active_plan"]["status"] == "draft"
            assert payload["plan_cancel"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_decision_rollback_refusal_answers_mismatch_not_retry(monkeypatch) -> None:
    """Validation failure rolls executing back to pending; if that
    CAS is refused because the decision moved on meanwhile, the
    answer is the 409 mismatch with the current decision, not a
    retryable validation error over a decision that is not
    pending again."""

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, _scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("approved"), active_task=None
            )
            decision = {
                "id": "decision-1",
                "kind": "decision",
                "decision_type": "plan_execute",
                "status": "pending",
                "blocking": True,
                "context": {
                    "source_endpoint": "plan.execute",
                    "resume_payload": {
                        "plan_id": "plan-1",
                        "plan_hash": "hash-1",
                        "plan_revision": 1,
                    },
                },
            }
            await hub.set_session_decision(session_id, decision)
            original_transition = hub.transition_session_decision

            async def resolve_before_rollback(*args, **kwargs):
                next_decision = kwargs.get("next_decision") or {}
                if kwargs.get("expected_status") == "executing" and (
                    next_decision.get("status") == "pending"
                ):
                    await hub.set_session_decision(session_id, {**decision, "status": "resolved"})
                return await original_transition(*args, **kwargs)

            monkeypatch.setattr(hub, "transition_session_decision", resolve_before_rollback)
            response = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session_id},
                json={
                    "session_id": session_id,
                    "decision_id": "decision-1",
                    "choice": "edit_plan",
                    "edited_plan": {"plan_revision": 99, "operation": {}},
                },
            )
            assert response.status == 409
            payload = await response.json()
            assert payload["error"]["code"] == "decision_id_mismatch"
            current_decision = await hub.get_session_decision(session_id)
            assert current_decision is not None
            assert current_decision["status"] == "resolved"
        finally:
            await client.close()

    asyncio.run(run())


def test_expected_id_mismatch_before_snapshot_cancels_nothing() -> None:
    # The shown plan/task was replaced before the handler snapshot:
    # the typed mismatch answers the current workflow and touches
    # nothing -- no signal to the live execution, no recorded or
    # overwritten fact, no decision/checkpoint cleanup. A repeat
    # cancel naming the plan now shown targets that plan.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)

            # No current plan at all: still a mismatch, not a
            # legacy cancel of whatever appears next.
            payload = await _cancel(
                client, session_id, {"expected_plan_id": "plan-1", "expected_task_id": "task-1"}
            )
            assert payload["cancelled"] is False
            assert payload["reason_code"] == "plan_mismatch"
            assert payload["expected_plan_id"] == "plan-1"
            assert payload["expected_task_id"] == "task-1"
            assert payload["active_plan"] is None
            assert payload["active_task"] is None
            assert payload["plan_cancel"] is None

            # Terminal current plan: mismatch precedes the
            # idempotent terminal answer and keeps its fact.
            settled_fact = {
                "attempted": True,
                "settled": True,
                "unconfirmed": False,
                "plan_id": "plan-2",
                "task_id": "task-2",
                "reason_code": None,
            }
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("cancelled", plan_id="plan-2"),
                active_task=_task("cancelled", task_id="task-2", plan_id="plan-2"),
                plan_cancel=settled_fact,
            )
            before = await hub.get_session_workflow(session_id)
            payload = await _cancel(client, session_id, {"expected_plan_id": "plan-1"})
            assert payload["cancelled"] is False
            assert payload["reason_code"] == "plan_mismatch"
            assert payload["active_plan"]["plan_id"] == "plan-2"
            assert payload["plan_cancel"] == settled_fact
            assert await hub.get_session_workflow(session_id) == before

            # Running replacement plan: plan mismatch, task-only
            # mismatch and same-plan/different-task mismatch all
            # refuse before any action.
            unconfirmed_fact = {
                "attempted": True,
                "settled": False,
                "unconfirmed": True,
                "plan_id": "plan-2",
                "task_id": "task-2",
                "reason_code": "settlement_timeout",
            }
            decision = {
                "id": "decision-2",
                "status": "pending",
                "context": {"source_endpoint": "plan.execute_runner"},
            }
            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running", plan_id="plan-2"),
                active_task=_task(
                    "running",
                    task_id="task-2",
                    plan_id="plan-2",
                    execution={"status": "waiting_approval", "checkpoint_id": "cp-2"},
                ),
                plan_cancel=unconfirmed_fact,
            )
            await hub.set_session_decision(session_id, decision)
            checkpoints = get_plan_loop_checkpoints(client.server.app)
            checkpoints._checkpoints["cp-2"] = SimpleNamespace(
                checkpoint_id="cp-2", session_id=session_id
            )
            before = await hub.get_session_workflow(session_id)
            registry = client.server.app["plan_cancellation_registry"]
            async with registry.running(scope, "task-2", None) as token:
                for body in (
                    {"expected_plan_id": "plan-1", "expected_task_id": "task-1"},
                    {"expected_task_id": "task-1"},
                    {"expected_plan_id": "plan-2", "expected_task_id": "task-1"},
                ):
                    payload = await _cancel(client, session_id, body)
                    assert payload["cancelled"] is False
                    assert payload["reason_code"] == "plan_mismatch"
                    assert payload["expected_plan_id"] == body.get("expected_plan_id")
                    assert payload["expected_task_id"] == body.get("expected_task_id")
                    # The answer is the current workflow group,
                    # fact included, exactly as recorded.
                    assert payload["mode"] == "act"
                    assert payload["active_plan"]["plan_id"] == "plan-2"
                    assert payload["active_plan"]["status"] == "running"
                    assert payload["active_task"]["task_id"] == "task-2"
                    assert payload["active_task"]["status"] == "running"
                    assert payload["plan_cancel"] == unconfirmed_fact
                    assert "mode_transitions" in payload
                    # Nothing was signalled, recorded or cleaned.
                    assert not token.is_set()
                    assert await hub.get_session_workflow(session_id) == before
                    assert await hub.get_session_decision(session_id) == decision
                    assert checkpoints.peek("cp-2") is not None

            # Repeat against the plan now shown really targets
            # it: the paused execution settles by checkpoint
            # discard, naming plan-2 / task-2.
            payload = await _cancel(
                client, session_id, {"expected_plan_id": "plan-2", "expected_task_id": "task-2"}
            )
            assert payload["cancelled"] is True
            assert "reason_code" not in payload
            assert payload["active_plan"]["plan_id"] == "plan-2"
            assert payload["active_plan"]["status"] == "cancelled"
            assert payload["plan_cancel"]["plan_id"] == "plan-2"
            assert payload["plan_cancel"]["task_id"] == "task-2"
            assert payload["plan_cancel"]["reason_code"] == "execution_paused"
            assert await hub.get_session_decision(session_id) is None
            assert checkpoints.peek("cp-2") is None
        finally:
            await client.close()

    asyncio.run(run())


def test_expected_id_match_settles_as_before() -> None:
    # Match rows of the binding: draft with only the plan named,
    # and running with plan+task named and a delivered signal --
    # the settlement table is unchanged under the binding.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            await hub.set_session_workflow(
                session_id, mode="plan", active_plan=_plan("draft"), active_task=None
            )
            payload = await _cancel(client, session_id, {"expected_plan_id": "plan-1"})
            assert payload["cancelled"] is True
            assert "reason_code" not in payload
            assert payload["active_plan"]["status"] == "cancelled"
            assert payload["plan_cancel"]["reason_code"] == "not_running"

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
                    await hub.set_session_workflow(
                        session_id,
                        mode="act",
                        active_plan=_plan("cancelled"),
                        active_task=_task("cancelled"),
                    )

            task = asyncio.create_task(runner())
            await asyncio.sleep(0.02)
            payload = await _cancel(
                client, session_id, {"expected_plan_id": "plan-1", "expected_task_id": "task-1"}
            )
            await task
            assert payload["cancelled"] is True
            assert payload["plan_cancel"] == {
                "attempted": True,
                "settled": True,
                "unconfirmed": False,
                "plan_id": "plan-1",
                "task_id": "task-1",
                "reason_code": None,
            }

            # Idempotent repeat naming the same plan/task.
            payload = await _cancel(
                client, session_id, {"expected_plan_id": "plan-1", "expected_task_id": "task-1"}
            )
            assert payload["cancelled"] is True
            assert payload["active_plan"]["status"] == "cancelled"
        finally:
            await client.close()

    asyncio.run(run())


def test_plan_cancel_legacy_without_ids_and_unreadable_id_refuses() -> None:
    # No id (absent body or empty object) keeps the legacy
    # unconditional cancel; a present but unreadable id is a 400
    # and never degrades into that unconditional cancel.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            session_id, hub, scope = await _session(client)
            headers = {"X-Slavik-Session": session_id}
            for body in (None, {}):
                await hub.set_session_workflow(
                    session_id, mode="plan", active_plan=_plan("draft"), active_task=None
                )
                payload = await _cancel(client, session_id, body)
                assert payload["cancelled"] is True
                assert payload["active_plan"]["status"] == "cancelled"

            await hub.set_session_workflow(
                session_id,
                mode="act",
                active_plan=_plan("running", plan_id="plan-2"),
                active_task=_task("running", task_id="task-2", plan_id="plan-2"),
            )
            before = await hub.get_session_workflow(session_id)
            registry = client.server.app["plan_cancellation_registry"]
            async with registry.running(scope, "task-2", None) as token:
                for kwargs in (
                    {"json": {"expected_plan_id": 42}},
                    {"json": {"expected_plan_id": "  "}},
                    {"json": {"expected_plan_id": None}},
                    {"json": {"expected_task_id": 42}},
                    {"json": {"expected_plan_id": "plan-2", "expected_task_id": None}},
                    {"json": ["plan-2"]},
                    {
                        "data": "not-json",
                        "headers": {**headers, "Content-Type": "application/json"},
                    },
                ):
                    kwargs.setdefault("headers", headers)
                    response = await client.post("/ui/api/plan/cancel", **kwargs)
                    assert response.status == 400
                    assert not token.is_set()
                    assert await hub.get_session_workflow(session_id) == before
        finally:
            await client.close()

    asyncio.run(run())


def _settled_fact(
    task_id: str | None = "task-1", *, unconfirmed: bool = False
) -> dict[str, JSONValue]:
    return {
        "attempted": True,
        "settled": not unconfirmed,
        "unconfirmed": unconfirmed,
        "plan_id": "plan-1",
        "task_id": task_id,
        "reason_code": "settlement_timeout" if unconfirmed else None,
    }


# (previous plan, previous task, fact, next plan, next task, expected fact)
# One reset principle for every workflow write: a plan change and a
# task start (different task, or any task appearing where none was)
# supersede the fact; same-task progress and clearing the task keep
# it; a terminal publication of the same execution settles it.
_PLAN_CANCEL_TRANSITIONS = [
    # None -> task: a task starting from no task is a new execution,
    # whether it reuses the fact's task id or the fact named no task.
    (_plan("cancelled"), None, _settled_fact(), _plan("running"), _task("running", "task-2"), None),
    (_plan("cancelled"), None, _settled_fact(), _plan("running"), _task("running"), None),
    (
        _plan("cancelled"),
        None,
        _settled_fact(None),
        _plan("running"),
        _task("running"),
        None,
    ),
    # task -> different task for the same plan.
    (
        _plan("running"),
        _task("running"),
        _settled_fact(),
        _plan("running"),
        _task("running", "task-2"),
        None,
    ),
    # task -> None: clearing without a new execution keeps the fact.
    (_plan("running"), _task("running"), _settled_fact(), _plan("running"), None, _settled_fact()),
    # Plan change, plan cleared, plan first appearing.
    (
        _plan("running"),
        _task("running"),
        _settled_fact(),
        _plan("draft", plan_id="plan-2"),
        None,
        None,
    ),
    (_plan("running"), _task("running"), _settled_fact(), None, None, None),
    (None, None, _settled_fact(None), _plan("draft"), None, None),
    # Same task progress keeps the fact.
    (
        _plan("running"),
        _task("running"),
        _settled_fact(),
        _plan("running"),
        {**_task("running"), "current_step_id": "step-1"},
        _settled_fact(),
    ),
    # Terminal publication of the same execution settles it.
    (
        _plan("running"),
        _task("running"),
        _settled_fact(unconfirmed=True),
        _plan("cancelled"),
        _task("cancelled"),
        _settled_fact(),
    ),
    # A stale fact that does not name the current task heals away on
    # the next write instead of riding the other execution.
    (
        _plan("running"),
        _task("running", "task-2"),
        _settled_fact(),
        _plan("running"),
        {**_task("running", "task-2"), "current_step_id": "step-1"},
        None,
    ),
]


def test_plan_cancel_reset_transition_table_all_write_paths() -> None:
    """Gemini medium x2: None->task and same-plan task change reset.

    The same previous/current table runs through set_session_workflow,
    set_session_workflow_if_current and
    set_session_workflow_and_decision: no path may keep the previous
    execution's fact for a new plan/task.
    """
    from server.ui_hub import UIHub, workflow_identity_fields

    async def run() -> None:
        for index, (prev_plan, prev_task, fact, next_plan, next_task, expected) in enumerate(
            _PLAN_CANCEL_TRANSITIONS
        ):
            for path in ("set", "if_current", "and_decision"):
                hub = UIHub()
                session_id = f"s-{index}-{path}"
                await hub.set_session_workflow(
                    session_id,
                    mode="act",
                    active_plan=prev_plan,
                    active_task=prev_task,
                    plan_cancel=fact,
                )
                if path == "set":
                    await hub.set_session_workflow(
                        session_id, mode="act", active_plan=next_plan, active_task=next_task
                    )
                elif path == "if_current":
                    applied, _current = await hub.set_session_workflow_if_current(
                        session_id,
                        expected_workflow=workflow_identity_fields("act", prev_plan, prev_task),
                        mode="act",
                        active_plan=next_plan,
                        active_task=next_task,
                    )
                    assert applied is True, (index, path)
                else:
                    committed = await hub.set_session_workflow_and_decision(
                        session_id,
                        mode="act",
                        active_plan=next_plan,
                        active_task=next_task,
                        decision=None,
                    )
                    assert committed is True, (index, path)
                workflow = await hub.get_session_workflow(session_id)
                assert workflow["plan_cancel"] == expected, (index, path, workflow)

    asyncio.run(run())


def test_plan_cancel_reset_start_approve_edit_and_auto_progress() -> None:
    from server.ui_hub import UIHub

    async def run() -> None:
        hub = UIHub()

        # start_plan_task: a new execution clears the fact even when
        # it reuses the previous task id.
        approved = _plan("approved")
        await hub.set_session_workflow(
            "start",
            mode="plan",
            active_plan=approved,
            active_task=_task("completed"),
            plan_cancel=_settled_fact(),
        )
        started, payload, reason = await hub.start_plan_task_if_possible(
            "start",
            expected_mode="plan",
            expected_plan_id="plan-1",
            expected_plan_hash="hash-1",
            expected_plan_revision=1,
            running_plan=_plan("running"),
            task_payload=_task("running"),
        )
        assert (started, reason) == (True, None)
        assert payload["plan_cancel"] is None

        # approve/edit keep the same plan and start no execution:
        # the fact survives (edit clears the task without a new one).
        draft = _plan("draft")
        await hub.set_session_workflow(
            "approve",
            mode="plan",
            active_plan=draft,
            active_task=None,
            plan_cancel=_settled_fact(None),
        )
        approved_payload = await hub.approve_plan_if_current(
            "approve", expected_plan=draft, approved_plan=_plan("approved")
        )
        assert approved_payload is not None
        assert approved_payload["plan_cancel"] == _settled_fact(None)

        await hub.set_session_workflow(
            "edit",
            mode="plan",
            active_plan=draft,
            active_task=_task("completed"),
            plan_cancel=_settled_fact(),
        )
        edited_payload, edit_reason = await hub.edit_plan_if_current(
            "edit", expected_plan=draft, updated_plan={**draft, "plan_revision": 2}
        )
        assert edit_reason is None
        assert edited_payload is not None
        assert edited_payload["active_task"] is None
        assert edited_payload["plan_cancel"] == _settled_fact()

        # Auto progress (publish and set_session_workflow auto_state)
        # does not touch the plan/task identity: the fact survives.
        await hub.set_session_workflow(
            "auto",
            mode="act",
            active_plan=_plan("running"),
            active_task=_task("running"),
            plan_cancel=_settled_fact(),
        )
        auto_state = {
            "run_id": "run-1",
            "status": "running",
            "goal": "goal",
            "started_at": "",
            "updated_at": "",
        }
        await hub.publish(
            "auto",
            {
                "type": "auto.progress",
                "payload": {"session_id": "auto", "auto_state": auto_state},
            },
        )
        assert (await hub.get_session_workflow("auto"))["plan_cancel"] == _settled_fact()
        await hub.set_session_workflow("auto", auto_state={**auto_state, "status": "completed"})
        assert (await hub.get_session_workflow("auto"))["plan_cancel"] == _settled_fact()

    asyncio.run(run())


def test_plan_cancel_snapshot_install_import_and_restore() -> None:
    """Restore/import install fact+workflow as one snapshot: the fact
    survives only when it names that workflow's own execution."""
    from server.ui_hub import UIHub
    from server.ui_session_storage import InMemoryUISessionStorage, PersistedSession

    rows = [
        # (plan, task, fact, expected)
        (_plan("running"), _task("running"), _settled_fact(), _settled_fact()),
        (_plan("cancelled"), None, _settled_fact(), _settled_fact()),
        (_plan("cancelled"), None, _settled_fact(None), _settled_fact(None)),
        (_plan("running"), _task("running", "task-2"), _settled_fact(), None),
        (_plan("running"), _task("running"), _settled_fact(None), None),
        (_plan("draft", plan_id="plan-2"), None, _settled_fact(), None),
    ]

    def persisted(session_id: str, plan, task, fact) -> PersistedSession:
        return PersistedSession(
            session_id=session_id,
            created_at="2026-12-14T00:00:00",
            updated_at="2026-12-14T00:00:00",
            status="idle",
            decision=None,
            messages=[],
            principal_id="owner",
            mode="act",
            active_plan=plan,
            active_task=task,
            plan_cancel=fact,
        )

    async def run() -> None:
        hub = UIHub()
        imported = await hub.import_sessions(
            [
                persisted(f"import-{index}", plan, task, fact)
                for index, (plan, task, fact, _expected) in enumerate(rows)
            ],
            principal_id="owner",
            mode="merge",
        )
        assert imported == len(rows)
        for index, (_plan_row, _task_row, _fact, expected) in enumerate(rows):
            workflow = await hub.get_session_workflow(f"import-{index}")
            assert workflow["plan_cancel"] == expected, ("import", index, workflow)

        storage = InMemoryUISessionStorage()
        for index, (plan, task, fact, _expected) in enumerate(rows):
            storage.save_session(persisted(f"restore-{index}", plan, task, fact))
        restored_hub = UIHub(storage=storage)
        for index, (_plan_row, _task_row, _fact, expected) in enumerate(rows):
            workflow = await restored_hub.get_session_workflow(f"restore-{index}")
            assert workflow["plan_cancel"] == expected, ("restore", index, workflow)

    asyncio.run(run())
