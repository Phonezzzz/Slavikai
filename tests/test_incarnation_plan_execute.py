"""Incarnation-bound plan execute admission.

The execute handler verified ownership at resolve, awaited the
snapshot/body/idempotency windows, and then admitted by session id
alone: the task-start CAS compared only plan id/hash/revision and
the plan-mode decision publication only workflow identity. A
successor installed in that window (import replace/merge-overwrite
takes no agent lock) carrying an identical approved plan copy
therefore had its plan executed by the stale request -- including
a foreign principal's successor -- or its decision replaced by the
stale execute confirmation, and an idempotency replay answered the
predecessor's result under the successor's id.

The handler now captures the owned incarnation after resolve,
before snapshot reads; admission rechecks it around the
idempotency begin (a refusal aborts a just-created entry and
answers no replay/conflict signal), the decision publication and
the task start verify principal+incarnation atomically under the
hub lock, and the snapshot-decision cleanup and runner launch
after a committed start are incarnation-bound so a successor
installed since keeps its decision and is never run. A
same-principal successor refuses 409 session_replaced, a foreign
or absent one 404 session_not_found (no existence oracle, no
successor workflow in the answer), and a refusal starts and
mutates nothing of the successor.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from tests.test_incarnation_workflow import (
    HEADERS,
    PRINCIPAL,
    SCENARIOS,
    SUCCESSOR_DECISION,
    _absent,
    _draft_plan,
    _install_after_workflow_snapshot,
    _make_app,
)


async def _execute(
    app: Any, plan: dict[str, Any], key: str = "execute-k1"
) -> tuple[int, dict[str, Any]]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.post(
            "/ui/api/plan/execute",
            json={name: plan[name] for name in ("plan_id", "plan_hash", "plan_revision")},
            headers={**HEADERS, "Idempotency-Key": key},
        )
        return response.status, await response.json()
    finally:
        await client.close()


async def _approved_plan_app(mode: str) -> tuple[Any, dict[str, Any]]:
    app = _make_app()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    plan = _draft_plan()
    plan["status"] = "approved"
    await hub.set_session_workflow("s1", mode=mode, active_plan=deepcopy(plan))
    return app, plan


def _assert_successor_untouched(app: Any, scenario: Any, mode: str, plan: dict[str, Any]) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        assert state is None
        return
    assert state is not None
    assert state.mode == mode
    assert state.active_plan == plan
    assert state.active_task is None
    assert state.decision_packet == SUCCESSOR_DECISION


def _install_before(
    app: Any,
    method: str,
    scenario: Callable[..., Awaitable[None]],
    **overrides: Any,
) -> None:
    """Install the successor just before a hub commit point."""
    hub = app["ui_hub"]
    original = getattr(hub, method)
    done = [False]

    async def scenario_then_original(*args: Any, **kwargs: Any) -> Any:
        if not done[0]:
            done[0] = True
            await scenario(app, **overrides)
        return await original(*args, **kwargs)

    setattr(hub, method, scenario_then_original)


def test_plan_execute_act_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("act")
            _install_after_workflow_snapshot(app, scenario, mode="act", active_plan=deepcopy(plan))
            status, payload = await _execute(app, plan)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert "active_plan" not in payload
            assert "workflow" not in payload["error"].get("details", {})
            _assert_successor_untouched(app, scenario, "act", plan)

    asyncio.run(run())


def test_plan_execute_plan_mode_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("plan")
            _install_after_workflow_snapshot(app, scenario, mode="plan", active_plan=deepcopy(plan))
            status, payload = await _execute(app, plan)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # No execute decision was published on the successor.
            _assert_successor_untouched(app, scenario, "plan", plan)

    asyncio.run(run())


def test_plan_execute_running_task_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("act")
            plan["status"] = "running"
            task = {
                "task_id": "task-1",
                "plan_id": plan["plan_id"],
                "plan_hash": plan["plan_hash"],
                "status": "running",
            }
            await app["ui_hub"].set_session_workflow(
                "s1", mode="act", active_plan=deepcopy(plan), active_task=deepcopy(task)
            )
            _install_after_workflow_snapshot(
                app,
                scenario,
                mode="act",
                active_plan=deepcopy(plan),
                active_task=deepcopy(task),
            )
            status, payload = await _execute(app, plan)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = app["ui_hub"]._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.active_task == task
                assert state.decision_packet == SUCCESSOR_DECISION

    asyncio.run(run())


def test_plan_execute_start_commit_refuses_successor_and_aborts_key() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("act")
            _install_before(
                app,
                "start_plan_task_if_possible",
                scenario,
                mode="act",
                active_plan=deepcopy(plan),
            )
            status, payload = await _execute(app, plan)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario, "act", plan)
            if scenario is not _absent and expected_status == 409:
                # The refusal aborted the idempotency entry: a
                # fresh request against the now-current successor
                # with the same key is a genuine admission, not an
                # in-progress/conflict signal from the stale one.
                status, payload = await _execute(app, plan)
                assert status == 200, payload

    asyncio.run(run())


def test_plan_execute_decision_publish_refuses_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("plan")
            _install_before(
                app,
                "set_session_decision_if_workflow_current",
                scenario,
                mode="plan",
                active_plan=deepcopy(plan),
            )
            status, payload = await _execute(app, plan)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario, "plan", plan)

    asyncio.run(run())


def test_plan_execute_replay_refuses_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("plan")
            status, payload = await _execute(app, plan)
            assert status == 409, payload
            assert payload["error"]["code"] == "switch_to_act_required"
            # Successor lands inside the retry request, after its
            # capture: same key and binding, but the stored
            # predecessor result must not replay to the stale
            # request under the successor's id.
            _install_after_workflow_snapshot(app, scenario, mode="plan", active_plan=deepcopy(plan))
            status, payload = await _execute(app, plan)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_successor_untouched(app, scenario, "plan", plan)

    asyncio.run(run())


def test_plan_execute_cleanup_preserves_successor_decision() -> None:
    async def run() -> None:
        for scenario, _expected_status, _expected_code in SCENARIOS:
            app, plan = await _approved_plan_app("act")
            hub = app["ui_hub"]
            await hub.set_session_decision(
                "s1", {"id": "d-old", "status": "pending", "title": "old"}
            )
            _install_before(
                app,
                "clear_session_decision_if_current",
                scenario,
                mode="act",
                active_plan=deepcopy(plan),
            )
            status, payload = await _execute(app, plan)
            # The start committed on the captured incarnation;
            # the successor keeps its decision and is not run.
            assert status == 200, payload
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.decision_packet == SUCCESSOR_DECISION
                assert state.active_plan == plan
                assert state.active_task is None

    asyncio.run(run())


def test_plan_execute_current_incarnation_still_admits() -> None:
    async def run() -> None:
        app, plan = await _approved_plan_app("plan")
        status, payload = await _execute(app, plan)
        assert status == 409, payload
        assert payload["error"]["code"] == "switch_to_act_required"
        assert payload["decision"]["id"] != SUCCESSOR_DECISION["id"]
        # Idempotent retry on the same incarnation still replays
        # the stored confirmation, decision id included.
        status, replay = await _execute(app, plan)
        assert status == 409, replay
        assert replay["decision"]["id"] == payload["decision"]["id"]

        app, plan = await _approved_plan_app("act")
        status, payload = await _execute(app, plan)
        assert status == 200, payload
        assert payload["active_task"]["status"] == "running"

    asyncio.run(run())
