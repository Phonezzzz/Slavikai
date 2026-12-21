"""Incarnation-bound decision-answer admission.

The decision handler verified ownership by session id, snapshotted
the decision, and then transitioned/executed by id alone: every CAS
compared only decision id/status or plan identity, which an imported
successor copy passes. A successor installed after the snapshot
(import replace/merge-overwrite takes no agent lock) therefore had
its identical decision answered by the stale request -- including a
foreign principal's successor, whose approved plan was started --
and an absent id answered a decision mismatch instead of typed
session_not_found.

The handler now captures the owned incarnation right after
ownership, verifies principal+incarnation atomically under the hub
lock at every hub mutation (decision transitions, workflow+decision
CAS, plan edit/task start, workflow/root/message/publish writes),
and rechecks it before external effects and resume delegates. A
same-principal successor refuses 409 session_replaced, a foreign or
absent one 404 session_not_found (no existence oracle, no successor
decision/workflow in the answer), and a refusal mutates and starts
nothing of the successor. An effect already committed on the
captured incarnation is reported without lending the successor
state, instead of inviting a duplicate answer to its copy.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

import pytest

from tests.test_incarnation_workflow import (
    HEADERS,
    PRINCIPAL,
    SCENARIOS,
    _absent,
    _draft_plan,
    _make_app,
)


async def _respond(
    app: Any, decision_id: str, choice: str, **extra: Any
) -> tuple[int, dict[str, Any]]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        response = await client.post(
            "/ui/api/decision/respond",
            json={"session_id": "s1", "decision_id": decision_id, "choice": choice, **extra},
            headers=HEADERS,
        )
        return response.status, await response.json()
    finally:
        await client.close()


def _install_after_decision_snapshot(
    app: Any, scenario: Callable[..., Awaitable[None]], **overrides: Any
) -> None:
    """Install the successor after the handler's decision snapshot,
    the window the probe reproduced on main."""
    hub = app["ui_hub"]
    original = hub.get_session_decision
    done = [False]

    async def snapshot_then_scenario(session_id: str) -> Any:
        value = await original(session_id)
        if not done[0]:
            done[0] = True
            await scenario(app, **overrides)
        return value

    hub.get_session_decision = snapshot_then_scenario


def _install_before(
    app: Any,
    method: str,
    scenario: Callable[..., Awaitable[None]],
    *,
    call: int = 1,
    **overrides: Any,
) -> None:
    """Install the successor just before the nth hub commit point."""
    hub = app["ui_hub"]
    original = getattr(hub, method)
    seen = [0]

    async def scenario_then_original(*args: Any, **kwargs: Any) -> Any:
        seen[0] += 1
        if seen[0] == call:
            await scenario(app, **overrides)
        return await original(*args, **kwargs)

    setattr(hub, method, scenario_then_original)


async def _plan_execute_app() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    from server.http_api import _build_plan_execute_decision

    app = _make_app()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    plan = _draft_plan()
    plan["status"] = "approved"
    await hub.set_session_workflow("s1", mode="plan", active_plan=deepcopy(plan))
    decision = _build_plan_execute_decision(
        session_id="s1", plan=plan, mode="plan", active_task=None
    )
    await hub.set_session_decision("s1", deepcopy(decision))
    return app, plan, decision


def _assert_plan_successor_untouched(
    app: Any, scenario: Any, plan: dict[str, Any], decision: dict[str, Any]
) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        assert state is None
        return
    assert state is not None
    assert state.mode == "plan"
    assert state.active_plan == plan
    assert state.active_task is None
    assert state.decision_packet == decision


def test_plan_execute_answer_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan, decision = await _plan_execute_app()
            _install_after_decision_snapshot(
                app, scenario, mode="plan", active_plan=deepcopy(plan), decision=deepcopy(decision)
            )
            status, payload = await _respond(app, decision["id"], "approve_once")
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert "active_plan" not in payload
            assert "decision" not in payload["error"].get("details", {})
            _assert_plan_successor_untouched(app, scenario, plan, decision)

    asyncio.run(run())


def test_plan_execute_start_commit_refuses_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan, decision = await _plan_execute_app()
            # Successor lands after the executing transition, just
            # before the task start: the start CAS alone would pass
            # the identical approved plan copy.
            _install_before(
                app,
                "start_plan_task_if_possible",
                scenario,
                mode="plan",
                active_plan=deepcopy(plan),
                decision=deepcopy(decision),
            )
            status, payload = await _respond(app, decision["id"], "approve_once")
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_plan_successor_untouched(app, scenario, plan, decision)

    asyncio.run(run())


def test_plan_execute_edit_commit_refuses_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan, decision = await _plan_execute_app()
            _install_before(
                app,
                "edit_plan_if_current",
                scenario,
                mode="plan",
                active_plan=deepcopy(plan),
                decision=deepcopy(decision),
            )
            status, payload = await _respond(
                app,
                decision["id"],
                "edit_plan",
                edited_plan={
                    "plan_revision": plan["plan_revision"],
                    "operation": {
                        "op": "update_step",
                        "step_id": "step-1",
                        "changes": {"title": "Stale edit"},
                    },
                },
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            _assert_plan_successor_untouched(app, scenario, plan, decision)

    asyncio.run(run())


def _agent_decision() -> dict[str, Any]:
    return {
        "id": "d-agent",
        "kind": "decision",
        "decision_type": "agent_decision",
        "status": "pending",
        "blocking": True,
        "summary": "choose",
        "options": [],
    }


def test_agent_decision_answer_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            decision = _agent_decision()
            await hub.set_session_decision("s1", deepcopy(decision))
            _install_after_decision_snapshot(app, scenario, decision=deepcopy(decision))
            status, payload = await _respond(app, decision["id"], "abort")
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.decision_packet == decision

    asyncio.run(run())


def test_tool_reject_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            decision = {
                "id": "d-tool",
                "kind": "approval",
                "decision_type": "tool_approval",
                "status": "pending",
                "blocking": True,
                "summary": "approve",
                "options": [],
                "context": {"source_endpoint": "chat.tool_continue", "resume_payload": {}},
                "proposed_action": {"categories": ["shell"]},
            }
            await hub.set_session_decision("s1", deepcopy(decision))
            _install_after_decision_snapshot(app, scenario, decision=deepcopy(decision))
            status, payload = await _respond(app, decision["id"], "reject")
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.decision_packet == decision

    asyncio.run(run())


def test_expired_decision_transition_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            decision = _agent_decision()
            decision["expires_at"] = "2020-01-01T00:00:00+00:00"
            # Direct state write: set_session_decision would schedule
            # the hub expiry task, which would expire the predecessor
            # before the request and consume the successor window.
            hub._sessions["s1"].decision_packet = deepcopy(decision)
            _install_after_decision_snapshot(app, scenario, decision=deepcopy(decision))
            status, payload = await _respond(app, decision["id"], "abort")
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                # The stale answer refused typed; the successor copy
                # may only expire through its own hub expiry task,
                # never resolve through the stale answer.
                assert state.decision_packet is not None
                assert state.decision_packet["id"] == decision["id"]
                assert state.decision_packet["status"] in {"pending", "expired"}

    asyncio.run(run())


def test_final_write_successor_keeps_committed_result_without_leak() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            decision = _agent_decision()
            await hub.set_session_decision("s1", deepcopy(decision))
            # Successor lands at the final resolved write, after the
            # resume effect committed on the captured incarnation:
            # the answer reports the committed result, lends no
            # successor state, and does not invite a duplicate
            # answer to the successor copy.
            _install_before(
                app,
                "transition_session_decision",
                scenario,
                call=2,
                decision=deepcopy(decision),
            )
            status, payload = await _respond(app, decision["id"], "abort")
            if expected_status == 404:
                # Foreign/absent successor: typed not-found, no
                # successor signal; the requester cannot re-answer
                # a foreign copy, so no duplicate is invited.
                assert status == 404, payload
                assert payload["error"]["code"] == expected_code
            else:
                assert status == 200, payload
                assert payload["status"] == "resolved"
                assert payload["messages"] == []
                assert payload["active_plan"] is None
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.decision_packet == decision

    asyncio.run(run())


def test_bound_hub_writes_refuse_successor() -> None:
    async def run() -> None:
        from server.ui_hub import SessionReplacedError

        for scenario, _expected_status, _expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            incarnation = await hub.capture_owned_session_incarnation("s1", PRINCIPAL)
            assert incarnation is not None
            await scenario(app)
            writes = [
                hub.set_workspace_root(
                    "s1", "/tmp/stale", principal_id=PRINCIPAL, expected_incarnation=incarnation
                ),
                hub.append_message(
                    "s1",
                    hub.create_message(role="assistant", content="stale"),
                    lane="workspace",
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.publish(
                    "s1",
                    {"type": "auto.progress", "payload": {"session_id": "s1", "auto_state": None}},
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
            ]
            for write in writes:
                with pytest.raises((SessionReplacedError, KeyError)):
                    await write
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.workspace_root is None
                assert state.messages == []

    asyncio.run(run())


def test_current_incarnation_answers_still_apply() -> None:
    async def run() -> None:
        app, _plan, decision = await _plan_execute_app()
        status, payload = await _respond(app, decision["id"], "approve_once")
        assert status == 200, payload
        assert payload["status"] == "resolved"
        assert payload["active_task"]["status"] == "running"

        app = _make_app()
        hub = app["ui_hub"]
        await hub.get_or_create_session("s1", PRINCIPAL)
        decision = _agent_decision()
        await hub.set_session_decision("s1", deepcopy(decision))
        status, payload = await _respond(app, decision["id"], "abort")
        assert status == 200, payload
        assert payload["status"] == "resolved"

        app = _make_app()
        hub = app["ui_hub"]
        await hub.get_or_create_session("s1", PRINCIPAL)
        decision = {
            "id": "d-tool",
            "kind": "approval",
            "decision_type": "tool_approval",
            "status": "pending",
            "blocking": True,
            "summary": "approve",
            "options": [],
            "context": {"source_endpoint": "chat.tool_continue", "resume_payload": {}},
            "proposed_action": {"categories": ["shell"]},
        }
        await hub.set_session_decision("s1", deepcopy(decision))
        status, payload = await _respond(app, decision["id"], "reject")
        assert status == 200, payload
        assert payload["status"] == "rejected"

    asyncio.run(run())
