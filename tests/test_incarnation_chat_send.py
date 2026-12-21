"""Incarnation-bound chat send admission.

The chat send handler resolved the session by id and then ran the
whole admission by id alone: idempotency, end-session/decision/
model/workflow reads, generation registration, run-stop claim,
status, user-message append, durable run admission, the agent
respond itself, stream publication and every final write. The
context checks compare mode/model/root/security, which an imported
successor carrying an identical copy passes, so a successor
installed in any await window (import replace/merge-overwrite
takes no agent lock) was sent to by the stale request -- including
a foreign principal's successor, whose session received the user
and assistant messages -- and an absent id was recreated as a
legacy session that received the stale status/message.

Admission now captures the owned incarnation before the body
await (decision send-resume delegates receive the incarnation the
decision handler captured at ownership), rechecks it around the
idempotency begin, verifies principal+incarnation atomically
under the hub lock at every hub mutation/publication and at
generation registration under the shared hub/registry lock, and
rechecks it before external effects (end-session, root-gate
decision, run admission, agent respond). A same-principal
successor refuses 409 session_replaced, a foreign or absent one
404 session_not_found (no existence oracle, no successor state in
the answer), and a pre-commit refusal starts, mutates and
publishes nothing of the successor and recreates no absent id.
An effect already committed on the captured incarnation is
reported to an own successor without successor state and without
inviting a duplicate send; a foreign/absent successor at the
final writes answers 404.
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
)

MODEL_COPY = {"model_provider": "local", "model_id": "local-default"}


def _make_send_app() -> tuple[Any, Any]:
    from config.http_server_config import HttpAuthConfig
    from server.http_api import create_app
    from server.ui_session_storage import InMemoryUISessionStorage
    from tests.ui_api.fakes import DummyAgent

    agent = DummyAgent()
    agent.respond_calls = 0
    original_respond = agent.respond

    def respond(messages: Any, **kwargs: Any) -> Any:
        agent.respond_calls += 1
        return original_respond(messages, **kwargs)

    agent.respond = respond
    agent.session_context_busy = lambda: False
    app = create_app(
        agent=agent,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )
    return app, agent


async def _send(
    app: Any,
    content: str = "hello stale",
    arm: Callable[[], None] | None = None,
    **headers: str,
) -> tuple[int, dict[str, Any]]:
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(app))
    await client.start_server()
    try:
        await app["ui_hub"].get_or_create_session("s1", PRINCIPAL)
        selected = await client.post(
            "/ui/api/session-model",
            headers=HEADERS,
            json={"provider": "local", "model": "local-default"},
        )
        assert selected.status == 200, await selected.text()
        if arm is not None:
            arm()
        response = await client.post(
            "/ui/api/chat/send",
            json={"content": content},
            headers={**HEADERS, **headers},
        )
        return response.status, await response.json()
    finally:
        await client.close()


def _install_before(
    app: Any,
    method: str,
    scenario: Callable[..., Awaitable[None]],
    *,
    call: int = 1,
    **overrides: Any,
) -> None:
    hub = app["ui_hub"]
    original = getattr(hub, method)
    seen = [0]

    async def scenario_then_original(*args: Any, **kwargs: Any) -> Any:
        seen[0] += 1
        if seen[0] == call:
            await scenario(app, **overrides)
        return await original(*args, **kwargs)

    setattr(hub, method, scenario_then_original)


def _install_after(
    app: Any,
    method: str,
    scenario: Callable[..., Awaitable[None]],
    **overrides: Any,
) -> None:
    hub = app["ui_hub"]
    original = getattr(hub, method)
    done = [False]

    async def original_then_scenario(*args: Any, **kwargs: Any) -> Any:
        value = await original(*args, **kwargs)
        if not done[0]:
            done[0] = True
            await scenario(app, **overrides)
        return value

    setattr(hub, method, original_then_scenario)


def _assert_successor_untouched(app: Any, scenario: Any) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        # The stale send does not recreate the absent id.
        assert state is None
        return
    assert state is not None
    assert state.status_state == "error"
    assert state.messages == []
    assert state.decision_packet == SUCCESSOR_DECISION
    assert state.output_text is None


def test_send_after_workflow_snapshot_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            status, payload = await _send(
                app,
                arm=lambda app=app, scenario=scenario: _install_after(
                    app,
                    "get_session_workflow",
                    scenario,
                    decision=deepcopy(SUCCESSOR_DECISION),
                    **MODEL_COPY,
                ),
            )
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_send_before_user_append_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _install_before(
                app,
                "append_message_with_history",
                scenario,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _send(app)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)
            # The durable run admitted on the captured incarnation
            # is settled terminally, not left RUNNING for restart
            # recovery: the agent never dispatched.
            import sqlite3

            store = app["task_run_store"]
            with sqlite3.connect(store.path) as conn:
                states = [row[0] for row in conn.execute("SELECT state FROM task_runs")]
            assert states == ["aborted"], states

    asyncio.run(run())


def test_send_before_run_stop_claim_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _install_before(
                app,
                "claim_run_stop_generation",
                scenario,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _send(app)
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            # The stale generation is finished, not left registered
            # under the successor id.
            assert "s1" not in app["chat_cancellation_registry"]._active
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_send_idempotency_replay_refuses_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            status, payload = await _send(app, **{"Idempotency-Key": "send-key-1"})
            assert status == 200, payload
            assert agent.respond_calls == 1
            store = app["idempotency_store"]
            original_begin = store.begin

            async def begin_then_scenario(
                _begin: Any = original_begin,
                _scenario: Any = scenario,
                _app: Any = app,
                **kwargs: Any,
            ) -> Any:
                value = await _begin(**kwargs)
                await _scenario(_app, decision=deepcopy(SUCCESSOR_DECISION), **MODEL_COPY)
                return value

            store.begin = begin_then_scenario
            status, payload = await _send(app, **{"Idempotency-Key": "send-key-1"})
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            # No replay, no second agent run.
            assert agent.respond_calls == 1
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_end_session_command_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _install_before(
                app,
                "transition_session_decision",
                scenario,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _send(app, content="/end-session")
            assert status == expected_status, payload
            assert payload["error"]["code"] == expected_code
            assert agent.respond_calls == 0
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_final_write_successor_keeps_committed_result_without_leak() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            # Successor lands at the assistant append, after the
            # agent effect committed on the captured incarnation.
            _install_before(
                app,
                "append_message",
                scenario,
                decision=deepcopy(SUCCESSOR_DECISION),
                **MODEL_COPY,
            )
            status, payload = await _send(app)
            assert agent.respond_calls == 1
            if expected_status == 404:
                assert status == 404, payload
                assert payload["error"]["code"] == expected_code
            else:
                # Own successor: committed result reported from
                # predecessor snapshots, no successor state, and
                # the answer does not invite a duplicate send.
                assert status == 200, payload
                assert [m["content"] for m in payload["messages"]] == ["hello stale", "ok"]
                assert payload["decision"] is None
            _assert_successor_untouched(app, scenario)

    asyncio.run(run())


def test_decision_send_resume_delegate_refuses_successor_inside() -> None:
    async def run() -> None:
        from aiohttp.test_utils import TestClient, TestServer

        from server.http.handlers import decision as decision_handlers

        for scenario, expected_status, _expected_code in SCENARIOS:
            app, agent = _make_send_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            decision = {
                "id": "d-resume",
                "kind": "approval",
                "decision_type": "agent_decision",
                "status": "pending",
                "blocking": True,
                "summary": "approve",
                "options": [
                    {"id": "proceed_safe", "action": "proceed_safe"},
                    {"id": "abort", "action": "abort"},
                ],
                "context": {
                    "source_endpoint": "chat.agent_decision",
                    "resume_payload": {
                        "source_request": {
                            "content": "hello stale",
                            "lane": "chat",
                            "attachments": [],
                        }
                    },
                },
                "proposed_action": {"categories": ["shell"]},
            }
            original_resume = decision_handlers.handle_ui_send_resume

            async def resume_after_scenario(
                *args: Any,
                _scenario: Any = scenario,
                _app: Any = app,
                _resume: Any = original_resume,
                **kwargs: Any,
            ) -> Any:
                # Successor installed inside the delegate, after the
                # decision handler rechecked at admission.
                await _scenario(_app, decision=deepcopy(SUCCESSOR_DECISION), **MODEL_COPY)
                return await _resume(*args, **kwargs)

            decision_handlers.handle_ui_send_resume = resume_after_scenario
            try:
                client = TestClient(TestServer(app))
                await client.start_server()
                try:
                    selected = await client.post(
                        "/ui/api/session-model",
                        headers=HEADERS,
                        json={"provider": "local", "model": "local-default"},
                    )
                    assert selected.status == 200, await selected.text()
                    await hub.set_session_decision("s1", deepcopy(decision))
                    response = await client.post(
                        "/ui/api/decision/respond",
                        json={
                            "session_id": "s1",
                            "decision_id": "d-resume",
                            "choice": "proceed_safe",
                        },
                        headers=HEADERS,
                    )
                    status, payload = response.status, await response.json()
                finally:
                    await client.close()
            finally:
                decision_handlers.handle_ui_send_resume = original_resume
            assert agent.respond_calls == 0, payload
            _assert_successor_untouched(app, scenario)
            assert status in {expected_status, 200}, payload
            if status == 200:
                # The decision layer may wrap the delegate refusal;
                # it must not report a started resume.
                assert payload.get("resume_started") is not True, payload

    asyncio.run(run())


def test_bound_hub_writes_refuse_successor() -> None:
    async def run() -> None:
        import pytest

        from server.ui_hub import SessionReplacedError

        for scenario, _expected_status, _expected_code in SCENARIOS:
            app, _agent = _make_send_app()
            hub = app["ui_hub"]
            await hub.get_or_create_session("s1", PRINCIPAL)
            incarnation = await hub.capture_owned_session_incarnation("s1", PRINCIPAL)
            assert incarnation is not None
            await scenario(app, decision=deepcopy(SUCCESSOR_DECISION), **MODEL_COPY)
            writes = [
                hub.set_session_output(
                    "s1",
                    "stale",
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.merge_session_files(
                    "s1",
                    ["stale.py"],
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.append_session_artifact(
                    "s1",
                    {"id": "a1", "kind": "output", "content": "stale"},
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.append_computer_events(
                    "s1",
                    [{"type": "stale"}],
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.claim_run_stop_generation(
                    "s1",
                    "stream-stale",
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.append_message_with_history(
                    "s1",
                    hub.create_message(role="user", content="stale"),
                    lane="chat",
                    expected_history=[],
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
                hub.publish_generation_snapshot(
                    "s1",
                    principal_id=PRINCIPAL,
                    expected_incarnation=incarnation,
                ),
            ]
            for write in writes:
                with pytest.raises((SessionReplacedError, KeyError)):
                    await write
            _assert_successor_untouched(app, scenario)
            state = hub._sessions.get("s1")
            if state is not None:
                assert state.files == []
                assert state.artifacts == []
                assert state.computer_events == []

    asyncio.run(run())


def test_current_incarnation_send_still_applies() -> None:
    async def run() -> None:
        app, agent = _make_send_app()
        status, payload = await _send(app)
        assert status == 200, payload
        assert agent.respond_calls == 1
        assert [m["content"] for m in payload["messages"]] == ["hello stale", "ok"]
        state = app["ui_hub"]._sessions["s1"]
        assert [m["content"] for m in state.messages] == ["hello stale", "ok"]
        assert state.status_state == "ok"

        app, agent = _make_send_app()
        status, payload = await _send(app, content="/end-session")
        assert status == 200, payload
        assert payload["decision"]["status"] == "pending"

    asyncio.run(run())


def test_plan_send_applies_fresh_security_snapshot() -> None:
    # Modes without durable admission (plan/act) have no
    # admission_context_current fence: a security change landing
    # after execution_security was read must win over the stale
    # snapshot at dispatch, as the pre-binding fresh load did.
    async def run() -> None:
        from aiohttp.test_utils import TestClient, TestServer

        from server.http.handlers import ui_chat

        app, agent = _make_send_app()
        hub = app["ui_hub"]
        captured: dict[str, Any] = {}
        original_apply = ui_chat._apply_agent_runtime_state
        original_activity = ui_chat._publish_agent_activity

        async def capture_apply(**kwargs: Any) -> Any:
            captured.update(kwargs)
            return await original_apply(**kwargs)

        async def disable_web(hub_arg: Any, *, session_id: str, phase: str, **kwargs: Any) -> None:
            if phase == "context.prepared":
                await hub.set_session_tools_state(session_id, tools_state={"web": False})
            await original_activity(hub_arg, session_id=session_id, phase=phase, **kwargs)

        ui_chat._apply_agent_runtime_state = capture_apply
        ui_chat._publish_agent_activity = disable_web
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            await hub.get_or_create_session("s1", PRINCIPAL)
            selected = await client.post(
                "/ui/api/session-model",
                headers=HEADERS,
                json={"provider": "local", "model": "local-default"},
            )
            assert selected.status == 200, await selected.text()
            await hub.set_session_workflow("s1", mode="plan")
            response = await client.post(
                "/ui/api/chat/send", json={"content": "plan please"}, headers=HEADERS
            )
            assert response.status == 200, await response.text()
        finally:
            ui_chat._apply_agent_runtime_state = original_apply
            ui_chat._publish_agent_activity = original_activity
            await client.close()
        assert captured["security_snapshot"][0]["web"] is False

    asyncio.run(run())
