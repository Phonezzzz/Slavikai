"""Incarnation-bound /v1 chat completions admission.

The /v1 handler bound only the first-model persistence to the
session incarnation; the rest of admission ran by session id
alone: approval categories, model resolution, the security and
workspace-root snapshots, durable run admission, agent
configuration and the respond itself. The context checks compare
model/security/root/categories, which an imported successor
carrying an identical copy passes, so a successor installed in
any await window (import replace/merge-overwrite takes no agent
lock) was dispatched to by the stale request -- including a
foreign principal's successor, whose security profile and
workspace root were applied to the caller's agent and whose
scope received the durable run -- and an absent id kept the
stale admission alive on default snapshots.

Admission now captures the owned incarnation before the
preflight reads and rechecks principal+incarnation around every
snapshot read and before every external effect (run admission,
agent configuration, respond). A same-principal successor
refuses 409 session_replaced, a foreign or absent one 404
session_not_found (no existence oracle, no successor state in
the answer), and a pre-dispatch refusal admits no run, starts
no agent and recreates no absent id; a run admitted on the
captured incarnation and refused before dispatch settles
aborted. An effect already committed on the captured
incarnation (agent answer) is reported to an own successor
without inviting a duplicate request; a foreign/absent
successor at the final write answers 404; the run admitted on
the captured incarnation keeps its committed lifecycle and is
not re-admitted for the successor.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable, Callable
from copy import deepcopy
from typing import Any

from tests.test_incarnation_chat_send import (
    MODEL_COPY,
    _install_after,
    _make_send_app,
)
from tests.test_incarnation_workflow import (
    HEADERS,
    PRINCIPAL,
    SCENARIOS,
    SUCCESSOR_DECISION,
    _absent,
)


def _make_v1_app() -> tuple[Any, Any]:
    app, agent = _make_send_app()
    agent.last_chat_interaction_id = "trace-0"
    agent.last_decision_packet = None
    agent.last_approval_request = None
    agent.last_approval_source_endpoint = None
    original_respond = agent.respond

    def respond(messages: Any, **kwargs: Any) -> Any:
        result = original_respond(messages, **kwargs)
        agent.last_chat_interaction_id = "trace-1"
        return result

    agent.respond = respond
    return app, agent


async def _complete(
    app: Any,
    content: str = "hello stale",
    arm: Callable[[], Awaitable[None] | None] | None = None,
    select_model: bool = True,
    **headers: str,
) -> tuple[int, dict[str, Any]]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
        if select_model:
            selected = await client.post(
                "/ui/api/session-model",
                headers=HEADERS,
                json={"provider": "local", "model": "local-default"},
            )
            assert selected.status == 200, await selected.text()
        if arm is not None:
            armed = arm()
            if armed is not None:
                await armed
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "slavik", "messages": [{"role": "user", "content": content}]},
            headers={**HEADERS, **headers},
        )
        return response.status, await response.json()
    finally:
        await client.close()


def _run_states(app: Any) -> list[str]:
    store = app["task_run_store"]
    with sqlite3.connect(store.path) as conn:
        return [row[0] for row in conn.execute("SELECT state FROM task_runs ORDER BY rowid")]


def _assert_successor_untouched(app: Any, scenario: Any) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        # The stale admission does not recreate the absent id.
        assert state is None
        return
    assert state is not None
    assert state.status_state == "error"
    assert state.messages == []
    assert state.decision_packet == SUCCESSOR_DECISION


def test_v1_after_incarnation_capture_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            status, payload = await _complete(
                app,
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "capture_owned_session_incarnation",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            assert _run_states(app) == []
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_v1_after_model_snapshot_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            status, payload = await _complete(
                app,
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "get_session_model",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            assert _run_states(app) == []
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_v1_before_first_model_persistence_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            # No model selected on the captured incarnation; the
            # successor carries the identical copy. The stale
            # request must not persist the model on, admit a run
            # for, or dispatch to the successor.
            status, payload = await _complete(
                app,
                select_model=False,
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "capture_owned_session_incarnation",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            assert _run_states(app) == []
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_v1_command_lane_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            status, payload = await _complete(
                app,
                content="/status",
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "capture_owned_session_incarnation",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            assert _run_states(app) == []
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_v1_idempotency_replay_refuses_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            status, payload = await _complete(app, **{"Idempotency-Key": "v1-key-1"})
            assert status == 200, payload
            assert agent.respond_calls == 1
            runs_before = _run_states(app)
            status, payload = await _complete(
                app,
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "capture_owned_session_incarnation",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
                **{"Idempotency-Key": "v1-key-1"},
            )
            # Typed incarnation refusal, not the predecessor's
            # idempotency conflict/replay signal.
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 1
            assert _run_states(app) == runs_before
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_v1_final_write_successor_keeps_committed_result() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            hub = app["ui_hub"]
            original_respond = agent.respond

            def respond_then_replace(
                messages: Any,
                _original: Any = original_respond,
                _scenario: Any = scenario,
                _hub: Any = hub,
                _expected_status: int = expected_status,
                **kwargs: Any,
            ) -> Any:
                result = _original(messages, **kwargs)
                # Successor lands while the agent effect commits on
                # the captured incarnation.
                state = _hub._sessions.get("s1")
                if _scenario is _absent:
                    _hub._sessions.pop("s1", None)
                else:
                    assert state is not None
                    state.incarnation_id = "successor-incarnation"
                    state.status_state = "error"
                    state.decision_packet = deepcopy(SUCCESSOR_DECISION)
                    if _expected_status == 404:
                        state.principal_id = "other_principal"
                return result

            agent.respond = respond_then_replace
            status, payload = await _complete(app)
            assert agent.respond_calls == 1
            # The run admitted on the captured incarnation keeps
            # its committed lifecycle in every scenario (the dummy
            # agent produces no runtime result to submit): it is
            # neither aborted nor re-admitted for the successor.
            assert _run_states(app) == ["running"], _run_states(app)
            if expected_status == 404:
                assert status == 404, payload
                assert payload["error"]["code"] == expected_code
            else:
                # Own successor: committed answer reported without
                # successor state and without inviting a duplicate.
                assert status == 200, payload
                assert payload["choices"][0]["message"]["content"] == "ok"
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_v1_current_incarnation_applies() -> None:
    async def run() -> None:
        app, agent = _make_v1_app()
        status, payload = await _complete(app)
        assert status == 200, payload
        assert payload["choices"][0]["message"]["content"] == "ok"
        assert agent.respond_calls == 1
        assert _run_states(app) == ["running"], _run_states(app)
        state = app["ui_hub"]._sessions.get("s1")
        assert state is not None
        assert state.principal_id == PRINCIPAL

    asyncio.run(run())


def test_v1_successor_after_run_admission_settles_aborted() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_v1_app()
            store = app["session_store"]
            original = store.get_categories
            seen = [0]

            async def categories_then_scenario(
                scope: Any,
                _original: Any = original,
                _scenario: Any = scenario,
                _app: Any = app,
                _seen: list[int] = seen,
            ) -> Any:
                value = await _original(scope)
                _seen[0] += 1
                # Third read is the pre-respond context check,
                # after the durable run was admitted and claimed
                # RUNNING on the captured incarnation.
                if _seen[0] == 3:
                    await _scenario(
                        _app,
                        decision=deepcopy(SUCCESSOR_DECISION),
                        **MODEL_COPY,
                    )
                return value

            store.get_categories = categories_then_scenario
            status, payload = await _complete(app)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            # Admitted but never dispatched: settled terminally,
            # not left RUNNING for restart recovery.
            assert _run_states(app) == ["aborted"], _run_states(app)
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())
