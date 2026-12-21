"""Incarnation-bound run cancellation (chat cancel + plan cancel).

Both cancel handlers verified ownership at resolve, awaited the
request body, and then addressed the run by session id alone: the
chat generation registry is keyed by session id, and the plan
cancel snapshot/CAS compared only plan/task identity. A successor
installed in that window (import replace/merge-overwrite takes no
agent lock) therefore had its generation stopped / its approved
plan cancelled by the stale request -- including a foreign
principal's successor, and an absent session's retained
generation.

Both handlers now capture the owned incarnation after resolve,
before the body await; the cancel signal commits atomically with
the principal+incarnation check under the hub lock (the chat
registry shares that lock; the plan registry signal is
synchronous), and every settlement write (plan_cancel fact,
workflow+decision CAS, decision transition, run_stop fact) is
incarnation-bound. A same-principal successor refuses 409
session_replaced, a foreign or absent one 404 session_not_found
(no existence oracle, no successor workflow in the answer), and a
refusal signals and mutates nothing of the successor.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from tests.test_incarnation_workflow import (
    PRINCIPAL,
    SCENARIOS,
    _absent,
    _draft_plan,
    _make_app,
    _request,
)


def _install_before_signal(
    app: Any, scenario: Callable[..., Awaitable[None]], **overrides: Any
) -> None:
    """Install the successor in the window between admission
    capture and the atomic cancel signal."""
    hub = app["ui_hub"]
    original = hub.run_if_incarnation_current
    done = [False]

    async def scenario_then_signal(*args: Any, **kwargs: Any) -> Any:
        if not done[0]:
            done[0] = True
            await scenario(app, **overrides)
        return await original(*args, **kwargs)

    hub.run_if_incarnation_current = scenario_then_signal


def _install_at_workflow_snapshot(
    app: Any, scenario: Callable[..., Awaitable[None]], **overrides: Any
) -> None:
    """Install the successor during the plan-cancel snapshot read,
    so the snapshot itself is already the successor's workflow."""
    hub = app["ui_hub"]
    original = hub.get_session_workflow
    done = [False]

    async def scenario_then_snapshot(session_id: str) -> Any:
        if not done[0]:
            done[0] = True
            await scenario(app, **overrides)
        return await original(session_id)

    hub.get_session_workflow = scenario_then_snapshot


async def _approved_plan_app() -> tuple[Any, dict[str, Any]]:
    app = _make_app()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    plan = _draft_plan()
    plan["status"] = "approved"
    await hub.set_session_workflow("s1", mode="plan", active_plan=deepcopy(plan))
    return app, plan


def test_plan_cancel_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app()
            _install_at_workflow_snapshot(app, scenario, mode="plan", active_plan=deepcopy(plan))
            status, payload = await _request(app, "post", "/ui/api/plan/cancel", {})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # No successor workflow leaks in the refusal.
            assert "workflow" not in payload
            assert "active_plan" not in payload
            state = app["ui_hub"]._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.active_plan == plan
                assert state.plan_cancel is None

    asyncio.run(run())


def test_plan_cancel_current_incarnation_still_cancels() -> None:
    async def run() -> None:
        app, _plan = await _approved_plan_app()
        status, payload = await _request(app, "post", "/ui/api/plan/cancel", {})
        assert status == 200, payload
        assert payload["cancelled"] is True
        state = app["ui_hub"]._sessions["s1"]
        assert state.active_plan["status"] == "cancelled"

    asyncio.run(run())


def test_plan_cancel_signal_refuses_successor_execution() -> None:
    async def run() -> None:
        from server.agent_provider import AgentScope
        from server.http.common.plan_cancellation import PlanExecution

        for scenario, expected_status, expected_code in SCENARIOS:
            app, plan = await _approved_plan_app()
            hub = app["ui_hub"]
            plan["status"] = "running"
            task = {
                "task_id": "task-1",
                "plan_id": plan["plan_id"],
                "plan_hash": plan["plan_hash"],
                "status": "running",
            }
            await hub.set_session_workflow(
                "s1", mode="act", active_plan=deepcopy(plan), active_task=deepcopy(task)
            )
            execution = PlanExecution("task-1", asyncio.Event(), asyncio.Event())
            registry = app["plan_cancellation_registry"]
            registry._active[AgentScope(PRINCIPAL, "s1")] = execution
            signal_calls: list[str] = []
            original_signal = registry.request_cancel

            def counting_signal(
                scope: Any,
                task_id: str,
                _calls: Any = signal_calls,
                _original: Any = original_signal,
            ) -> bool:
                _calls.append(task_id)
                return _original(scope, task_id)

            registry.request_cancel = counting_signal
            _install_before_signal(
                app,
                scenario,
                mode="act",
                active_plan=deepcopy(plan),
                active_task=deepcopy(task),
            )
            status, payload = await _request(app, "post", "/ui/api/plan/cancel", {})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # The successor's execution was never signalled (the
            # token itself is set by app shutdown on client close,
            # so the signal call count is the observable fact).
            assert signal_calls == []
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                assert state.active_plan == plan
                assert state.plan_cancel is None

    asyncio.run(run())


def test_chat_cancel_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            generation = await app["chat_cancellation_registry"].start(
                session_id="s1", stream_id="stream-succ"
            )
            _install_before_signal(app, scenario)
            status, payload = await _request(app, "post", "/ui/api/chat/cancel", {})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # No retained cancel was recorded for the successor's
            # generation (app cleanup sets the token on close, so
            # the retained entry is the observable fact).
            assert generation.stream_id == "stream-succ"
            assert "s1" not in app["chat_cancellation_registry"]._cancelled

    asyncio.run(run())


def test_chat_cancel_current_incarnation_still_cancels() -> None:
    async def run() -> None:
        app = _make_app()
        hub = app["ui_hub"]
        await hub.get_or_create_session("s1", PRINCIPAL)
        generation = await app["chat_cancellation_registry"].start(
            session_id="s1", stream_id="stream-1"
        )
        asyncio.get_event_loop().call_later(0.2, generation.finished.set)
        status, payload = await _request(app, "post", "/ui/api/chat/cancel", {})
        assert status == 200, payload
        assert payload["cancelled"] is True
        assert payload["stream_id"] == "stream-1"
        assert generation.token.is_set()

    asyncio.run(run())


def test_chat_cancel_decision_branch_refuses_successor() -> None:
    async def run() -> None:
        decision = {
            "id": "d-tool",
            "status": "pending",
            "title": "tool approval",
            "context": {
                "source_endpoint": "chat.tool_continue",
                "resume_payload": {"continuation_id": "cont-1"},
            },
        }
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            await hub.set_session_decision("s1", deepcopy(decision))
            original = hub.get_session_decision
            done = [False]

            async def scenario_then_decision(
                session_id: str,
                _scenario: Any = scenario,
                _original: Any = original,
                _done: Any = done,
                _app: Any = app,
            ) -> Any:
                if not _done[0]:
                    _done[0] = True
                    await _scenario(_app, decision=deepcopy(decision))
                return await _original(session_id)

            hub.get_session_decision = scenario_then_decision
            status, payload = await _request(app, "post", "/ui/api/chat/cancel", {})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                # The successor's identical pending decision was
                # not rejected by the stale cancel.
                assert state.decision_packet == decision

    asyncio.run(run())


def test_chat_cancel_cleanup_refusal_is_typed_not_generation_not_active() -> None:
    """Successor installed during the decision-cancel cleanup: the
    refusal answers typed session_replaced/session_not_found, not
    the generic chat_generation_not_active 409."""

    async def run() -> None:
        decision = {
            "id": "d-tool",
            "status": "rejected",
            "title": "tool approval",
            "context": {
                "source_endpoint": "chat.tool_continue",
                "resume_payload": {"continuation_id": "cont-1"},
            },
        }
        for scenario, expected_status, expected_code in SCENARIOS:
            app = _make_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            await hub.set_session_decision("s1", deepcopy(decision))
            original = hub.transition_session_decision
            done = [False]

            async def scenario_then_transition(
                *args: Any,
                _scenario: Any = scenario,
                _original: Any = original,
                _done: Any = done,
                _app: Any = app,
                **kwargs: Any,
            ) -> Any:
                if not _done[0]:
                    _done[0] = True
                    await _scenario(_app, decision=deepcopy(decision))
                return await _original(*args, **kwargs)

            hub.transition_session_decision = scenario_then_transition
            status, payload = await _request(app, "post", "/ui/api/chat/cancel", {})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            state = hub._sessions.get("s1")
            if scenario is _absent:
                assert state is None
            else:
                assert state is not None
                # No cleanup marker landed on the successor decision.
                assert state.decision_packet == decision

    asyncio.run(run())
