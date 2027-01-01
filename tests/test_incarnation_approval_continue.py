"""Incarnation-bound approval-continue delegate admission.

The decision handler rechecked the captured incarnation before
calling ``handle_ui_approval_continue``, but the delegate itself
received no incarnation and ran by session id alone: snapshot
reads, agent lookup/creation, generation registration, run-stop
claim, session grants and desktop rules, the agent resume
itself, stream publication and every final write. The context
checks compare mode/model/messages/root, which an imported
successor carrying an identical copy passes, so a successor
installed in any await window inside the delegate (import
replace/merge-overwrite takes no agent lock) was continued by
the stale answer -- an own successor received the assistant
message and output while its decision copy stayed pending,
inviting a duplicate answer; a foreign successor installed
after the in-lock snapshot checks was resumed and mutated
before the final decision transition answered 404; and an
absent id was recreated by the run-stop claim and by the final
append/output writes.

The delegate now receives principal+incarnation explicitly from
decision ownership, sandwich-checks snapshot reads, verifies
principal+incarnation atomically under the hub lock at every
hub mutation/publication and at generation registration under
the shared hub/registry lock, commits synchronous rule grants
inside that lock section, and rechecks before external effects
(agent creation, session grants, the resume). A same-principal
successor refuses 409 session_replaced, a foreign or absent one
404 session_not_found (no existence oracle, no successor state
in the answer), and a pre-commit refusal starts, mutates and
publishes nothing of the successor and recreates no absent id.
An effect already committed on the captured incarnation is
reported to an own successor without successor state and
without inviting a duplicate answer; a foreign/absent
successor at the final writes answers 404.

Desktop fixtures carry a synthetic canonical pause, not a bare
armed fake: a durable desktop Run admitted and claimed for the
captured session incarnation, its local-settlement decision
bound to the continuation identity, and the run/attempt ids in
the resume payload -- the same receipts a real desktop pause
publishes. Without them the canonical path honestly refuses
``approval_continuation_unavailable`` before any race window,
which would mask the incarnation assertions below.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

from tests.test_incarnation_chat_send import MODEL_COPY, _make_send_app
from tests.test_incarnation_workflow import HEADERS, PRINCIPAL, SCENARIOS, _absent

PARENT_MESSAGE = {"message_id": "m-user", "role": "user", "content": "do it", "lane": "chat"}
DESKTOP_SCOPE = {
    "tool": "desktop_files",
    "action": "read",
    "target_pattern": "/tmp/x",
    "execution_target": "desktop",
}


def _arm_agent(agent: Any) -> None:
    from core.agent_response import AgentResponse

    agent.resume_calls = 0
    agent.user_auth_calls = 0
    agent.rules_added: list[str] = []
    agent.last_approval_request = None
    agent.last_approval_resume_payload = None
    agent.last_user_auth_request = None
    agent.validate_chat_approval = lambda identity: None
    agent.validate_chat_approval_model = lambda *args, **kwargs: None
    agent.validate_chat_approval_security = lambda *args, **kwargs: None
    agent.chat_approval_run = lambda identity, **kwargs: None
    agent.chat_user_auth_request = lambda identity: None

    def resume(identity: str, *, cancellation_token: Any = None) -> Any:
        agent.resume_calls += 1
        agent.last_approval_request = None
        return AgentResponse("continued-output")

    def resume_user_auth(identity: str, choice: str, *, cancellation_token: Any = None) -> Any:
        agent.user_auth_calls += 1
        return AgentResponse("continued-output")

    agent.resume_chat_approval = resume
    agent.resume_chat_user_auth = resume_user_auth
    agent.add_chat_approval_rule = lambda identity, rule: agent.rules_added.append(rule.rule_id)
    agent.set_desktop_policy_context = lambda rules, principal_id: None
    agent.drain_consumed_desktop_rule_ids = lambda: set()
    agent.session_context_busy = lambda: False


def _decision(root: Any, *, mode: str = "desktop", decision_type: str = "tool_approval") -> dict:
    return {
        "id": "d-tool",
        "kind": "approval",
        "decision_type": decision_type,
        "status": "pending",
        "blocking": True,
        "summary": "approve",
        "options": [],
        "context": {
            "source_endpoint": "chat.tool_continue",
            "resume_payload": {
                "continuation_id": "cont-1",
                "user_message_id": "m-user",
                "execution_mode": mode,
                "selected_model_snapshot": {"provider": "local", "model": "local-default"},
                "workspace_root_snapshot": str(root),
            },
        },
        "proposed_action": {"categories": [], "scope": dict(DESKTOP_SCOPE)},
    }


async def _bind_canonical_desktop_pause(app: Any, agent: Any, decision: dict[str, Any]) -> None:
    """Publish the synthetic canonical Desktop pause receipts.

    Mirrors the real admission/pause path: admit a durable
    desktop Run for the principal+session, claim it for the
    captured incarnation (pending local settlement), bind the
    settlement decision to the continuation identity, name the
    run/attempt in the resume payload, and bind the agent's
    approval lookup to that exact run, identity and incarnation.
    A successor carrying an identical decision copy therefore
    names a real run -- only the incarnation checks refuse it.
    """
    from core.agent_tools import ChatApprovalUnavailable
    from shared.task_run import RunScope, RunState

    hub = app["ui_hub"]
    incarnation = await hub.capture_owned_session_incarnation("s1", PRINCIPAL)
    assert incarnation is not None
    run_store = app["task_run_store"]
    admitted = run_store.admit(
        RunScope(PRINCIPAL, "s1"),
        request_key="approval-continue-desktop",
        goal="continue the paused desktop run",
        mode="desktop",
        request_fingerprint="b" * 64,
    )
    claimed = run_store.claim_desktop_run(admitted, session_incarnation=incarnation)
    fact = run_store.bind_desktop_decision(
        claimed,
        session_incarnation=incarnation,
        identity="cont-1",
        expected_previous=None,
        expected_version=0,
    )
    assert claimed.state == RunState.RUNNING
    assert fact.state == "pending"
    assert fact.decision_identity == "cont-1" and fact.decision_version == 1
    assert run_store.desktop_live_run_ready(claimed, session_incarnation=incarnation)
    assert not run_store.run_stop_requested(PRINCIPAL, claimed.task_run_id)
    resume_payload = decision["context"]["resume_payload"]
    resume_payload["desktop_run_id"] = claimed.task_run_id
    resume_payload["desktop_attempt_id"] = claimed.attempt_id

    def chat_approval_run(identity: str, *, expected_incarnation: str | None = None) -> Any:
        if identity != "cont-1" or expected_incarnation != incarnation:
            raise ChatApprovalUnavailable("approval_continuation_unavailable")
        return claimed

    agent.chat_approval_run = chat_approval_run
    agent._active_desktop_run_id = claimed.task_run_id


async def _setup(
    app: Any, agent: Any, *, mode: str = "desktop", decision_type: str = "tool_approval"
) -> tuple[Any, dict[str, Any], Any]:
    from aiohttp.test_utils import TestClient, TestServer

    from server.http_api import _workspace_root_for_session

    client = TestClient(TestServer(app))
    await client.start_server()
    hub = app["ui_hub"]
    await hub.get_or_create_session("s1", PRINCIPAL)
    selected = await client.post(
        "/ui/api/session-model",
        headers=HEADERS,
        json={"provider": "local", "model": "local-default"},
    )
    assert selected.status == 200, await selected.text()
    await hub.set_session_workflow("s1", mode=mode)
    await hub.append_message(
        "s1",
        hub.create_message(role="user", content="do it", lane="chat", message_id="m-user"),
        lane="chat",
    )
    root = await _workspace_root_for_session(hub, "s1")
    decision = _decision(root, mode=mode, decision_type=decision_type)
    if mode == "desktop":
        await _bind_canonical_desktop_pause(app, agent, decision)
    await hub.set_session_decision("s1", deepcopy(decision))
    return client, decision, root


def _successor_overrides(decision: dict[str, Any], root: Any, *, mode: str = "desktop") -> dict:
    return {
        "mode": mode,
        "decision": deepcopy(decision),
        "messages": [deepcopy(PARENT_MESSAGE)],
        "workspace_root": str(root),
        **MODEL_COPY,
    }


def _install(
    app: Any,
    method: str,
    scenario: Callable[..., Awaitable[None]],
    overrides: dict[str, Any],
    *,
    when: str = "before",
    call: int = 1,
) -> None:
    hub = app["ui_hub"]
    original = getattr(hub, method)
    seen = [0]

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        seen[0] += 1
        if seen[0] == call and when == "before":
            await scenario(app, **overrides)
        value = await original(*args, **kwargs)
        if seen[0] == call and when == "after":
            await scenario(app, **overrides)
        return value

    setattr(hub, method, wrapper)


async def _respond(client: Any, choice: str = "approve_once") -> tuple[int, dict[str, Any]]:
    response = await client.post(
        "/ui/api/decision/respond",
        headers=HEADERS,
        json={"session_id": "s1", "decision_id": "d-tool", "choice": choice},
    )
    return response.status, await response.json()


def _assert_successor_untouched(app: Any, scenario: Any, decision: dict[str, Any]) -> None:
    state = app["ui_hub"]._sessions.get("s1")
    if scenario is _absent:
        # The stale continue does not recreate the absent id.
        assert state is None
        return
    assert state is not None
    assert [message.get("role") for message in state.messages] == ["user"]
    assert state.decision_packet == decision
    assert state.output_text is None


def test_continue_after_workflow_snapshot_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _arm_agent(agent)
            client, decision, root = await _setup(app, agent)
            try:
                _install(
                    app,
                    "get_session_workflow",
                    scenario,
                    _successor_overrides(decision, root),
                    when="after",
                )
                status, payload = await _respond(client)
                assert status == expected_status, payload
                assert payload["error"]["code"] == expected_code
                assert agent.resume_calls == 0
                assert agent.rules_added == []
                _assert_successor_untouched(app, scenario, decision)
            finally:
                await client.close()

    asyncio.run(run())


def test_continue_before_run_stop_claim_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _arm_agent(agent)
            client, decision, root = await _setup(app, agent)
            try:
                _install(
                    app,
                    "claim_run_stop_generation",
                    scenario,
                    _successor_overrides(decision, root),
                )
                status, payload = await _respond(client)
                assert status == expected_status, payload
                assert payload["error"]["code"] == expected_code
                assert agent.resume_calls == 0
                assert agent.rules_added == []
                _assert_successor_untouched(app, scenario, decision)
            finally:
                await client.close()

    asyncio.run(run())


def test_continue_after_in_lock_snapshot_refuses_successors() -> None:
    async def run() -> None:
        # The window the probe reproduced for a foreign successor:
        # installed after the delegate's in-lock snapshot checks,
        # it used to be resumed and mutated before the final 404.
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _arm_agent(agent)
            client, decision, root = await _setup(app, agent)
            try:
                _install(
                    app,
                    "get_messages",
                    scenario,
                    _successor_overrides(decision, root),
                    when="after",
                    call=2,
                )
                status, payload = await _respond(client)
                assert status == expected_status, payload
                assert payload["error"]["code"] == expected_code
                assert agent.resume_calls == 0
                assert agent.rules_added == []
                _assert_successor_untouched(app, scenario, decision)
            finally:
                await client.close()

    asyncio.run(run())


def test_continue_committed_effect_final_writes_refuse_successor() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _arm_agent(agent)
            client, decision, root = await _setup(app, agent)
            try:
                # Successor lands at the final append, after the
                # resume committed on the captured incarnation.
                _install(
                    app,
                    "append_message",
                    scenario,
                    _successor_overrides(decision, root),
                )
                status, payload = await _respond(client)
                assert agent.resume_calls == 1
                if expected_status == 404:
                    assert status == 404, payload
                    assert payload["error"]["code"] == expected_code
                else:
                    # Own successor: committed result reported
                    # without successor state, no duplicate invited.
                    assert status == 200, payload
                    assert payload["status"] == "resolved"
                    assert payload["messages"] == []
                _assert_successor_untouched(app, scenario, decision)
            finally:
                await client.close()

    asyncio.run(run())


def test_user_auth_continue_refuses_successors() -> None:
    async def run() -> None:
        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _arm_agent(agent)
            agent.chat_user_auth_request = lambda identity: object()
            client, decision, root = await _setup(app, agent, decision_type="user_auth")
            try:
                _install(
                    app,
                    "get_session_workflow",
                    scenario,
                    _successor_overrides(decision, root),
                    when="after",
                )
                status, payload = await _respond(client, choice="confirm")
                assert status == expected_status, payload
                assert payload["error"]["code"] == expected_code
                assert agent.user_auth_calls == 0
                _assert_successor_untouched(app, scenario, decision)
            finally:
                await client.close()

    asyncio.run(run())


def test_ask_session_grant_refuses_successors() -> None:
    async def run() -> None:
        from server.agent_provider import AgentScope
        from shared.task_run import RunScope, RunState, TransitionAuthority

        for scenario, expected_status, expected_code in SCENARIOS:
            app, agent = _make_send_app()
            _arm_agent(agent)
            client, decision, root = await _setup(app, agent, mode="ask")
            try:
                admitted = app["task_run_store"].admit(
                    RunScope(PRINCIPAL, "s1"),
                    request_key="approval-continue-ask",
                    goal="continue the paused run",
                    mode="ask",
                    request_fingerprint="a" * 64,
                )
                run_row = app["task_run_store"].transition(
                    RunScope(PRINCIPAL, "s1"),
                    admitted.task_run_id,
                    expected_version=admitted.version,
                    state=RunState.RUNNING,
                    authority=TransitionAuthority.RUNTIME,
                    reason_code="started",
                )
                agent.chat_approval_run = lambda identity, run_row=run_row, **kwargs: run_row
                agent.last_approval_request = SimpleNamespace(
                    required_categories=["EXEC_ARBITRARY"]
                )
                _install(
                    app,
                    "get_messages",
                    scenario,
                    _successor_overrides(decision, root, mode="ask"),
                    when="after",
                    call=2,
                )
                status, payload = await _respond(client, choice="approve_session")
                assert status == expected_status, payload
                assert payload["error"]["code"] == expected_code
                assert agent.resume_calls == 0
                categories = await app["session_store"].get_categories(AgentScope(PRINCIPAL, "s1"))
                assert categories == set()
                _assert_successor_untouched(app, scenario, decision)
            finally:
                await client.close()

    asyncio.run(run())


def test_current_incarnation_continue_still_applies() -> None:
    async def run() -> None:
        app, agent = _make_send_app()
        _arm_agent(agent)
        client, _decision_packet, _root = await _setup(app, agent)
        try:
            status, payload = await _respond(client)
            assert status == 200, payload
            assert payload["status"] == "resolved"
            assert agent.resume_calls == 1
            assert len(agent.rules_added) == 1
            state = app["ui_hub"]._sessions["s1"]
            assert [message.get("role") for message in state.messages] == ["user", "assistant"]
            assert state.output_text == "continued-output"
        finally:
            await client.close()

        # User-auth continue on the current incarnation.
        app, agent = _make_send_app()
        _arm_agent(agent)
        agent.chat_user_auth_request = lambda identity: object()
        client, _decision_packet, _root = await _setup(app, agent, decision_type="user_auth")
        try:
            status, payload = await _respond(client, choice="confirm")
            assert status == 200, payload
            assert payload["status"] == "resolved"
            assert agent.user_auth_calls == 1
        finally:
            await client.close()

        # Ask approve_session on the current incarnation grants
        # the category and resumes.
        from server.agent_provider import AgentScope
        from shared.task_run import RunScope, RunState, TransitionAuthority

        app, agent = _make_send_app()
        _arm_agent(agent)
        client, _decision_packet, _root = await _setup(app, agent, mode="ask")
        try:
            admitted = app["task_run_store"].admit(
                RunScope(PRINCIPAL, "s1"),
                request_key="approval-continue-ask-current",
                goal="continue the paused run",
                mode="ask",
                request_fingerprint="a" * 64,
            )
            run_row = app["task_run_store"].transition(
                RunScope(PRINCIPAL, "s1"),
                admitted.task_run_id,
                expected_version=admitted.version,
                state=RunState.RUNNING,
                authority=TransitionAuthority.RUNTIME,
                reason_code="started",
            )
            agent.chat_approval_run = lambda identity, run_row=run_row, **kwargs: run_row
            agent.last_approval_request = SimpleNamespace(required_categories=["EXEC_ARBITRARY"])
            status, payload = await _respond(client, choice="approve_session")
            assert status == 200, payload
            assert agent.resume_calls == 1
            categories = await app["session_store"].get_categories(AgentScope(PRINCIPAL, "s1"))
            assert categories == {"EXEC_ARBITRARY"}
        finally:
            await client.close()

    asyncio.run(run())
