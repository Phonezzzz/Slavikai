"""Actual live Ask approvals correlate with admitted runs, not restart authority."""

from __future__ import annotations

# ruff: noqa: F811
import asyncio
import copy
import json
import sqlite3
import threading

import pytest

from llm.types import LLMResult, LLMUsage, ToolCall
from server.http.common.idempotency import IdempotencyStore
from shared.models import ToolResult
from shared.task_run import RunScope, RunState, TransitionAuthority

from .fakes import _create_client, _select_local_model
from .test_durable_submission import isolated_agent  # noqa: F401


def _setup_ask(monkeypatch, isolated_agent, *, twice=False, block=None):
    agent, brain = isolated_agent
    dispatched = []

    def generate(messages, config=None, tools=None):
        brain.calls += 1
        if messages[-1].role == "tool":
            if twice and len(dispatched) == 1:
                return LLMResult(
                    text="",
                    usage=LLMUsage(0, 0, 0),
                    tool_calls=[ToolCall(id="call-two", name="lookup", arguments={})],
                )
            return LLMResult(text="observed", usage=LLMUsage(0, 0, 0))
        return LLMResult(
            text="",
            usage=LLMUsage(0, 0, 0),
            tool_calls=[ToolCall(id="call-one", name="lookup", arguments={})],
        )

    monkeypatch.setattr(brain, "generate", generate)
    monkeypatch.setattr(agent, "respond_stream", None)
    agent.tools_enabled["safe_mode"] = True

    def lookup(request):
        dispatched.append(request)
        if block is not None:
            entered, release = block
            entered.set()
            assert release.wait(5)
        return ToolResult.success({"value": "seen"})

    agent.tool_registry.register(
        "lookup",
        lookup,
        capability="read",
        chat_exposed=True,
        risk_classes=["network"],
        parameters_schema={"type": "object"},
        description="Read lookup",
    )
    return agent, brain, dispatched


async def _start_ask(client):
    hub = client.app["ui_hub"]
    session = (await (await client.get("/ui/api/status")).json())["session_id"]
    principal = await hub.get_session_principal_id(session)
    await _select_local_model(client, session)
    await hub.set_session_workflow(session, mode="ask")
    headers = {"X-Slavik-Session": session, "Idempotency-Key": "ask-pending-original"}
    initial = await client.post("/ui/api/chat/send", headers=headers, json={"content": "lookup"})
    assert initial.status == 200, await initial.text()
    # Do not use the POST receipt: reconnect after its acknowledgement was lost.
    observed = await (await client.get("/ui/api/status", headers=headers)).json()
    decision = observed["decision"]
    assert isinstance(decision, dict) and decision["status"] == "pending"
    correlation = await (
        await client.get(f"/ui/api/sessions/{session}/runs/by-request", headers=headers)
    ).json()
    assert correlation["correlation"] == "correlated"
    return session, RunScope(principal, session), headers, decision, correlation["task_run_id"]


async def _projection(client, session, run_id):
    response = await client.get(f"/ui/api/sessions/{session}/runs/{run_id}/projection")
    assert response.status == 200, await response.text()
    return await response.json()


async def _answer(client, session, decision, choice):
    return await client.post(
        "/ui/api/decision/respond",
        headers={"X-Slavik-Session": session},
        json={"session_id": session, "decision_id": decision["id"], "choice": choice},
    )


def _assert_binding(decision, run_id):
    context = decision["context"]
    assert context["source_endpoint"] == "chat.tool_continue"
    payload = context["resume_payload"]
    assert payload["execution_mode"] == "ask"
    assert payload["canonical_run_id"] == run_id
    assert "durable_run_id" not in payload  # Ask has no restart authority.


def test_lost_ack_and_second_approval_bind_the_same_actual_run(monkeypatch, isolated_agent):
    agent, brain, dispatched = _setup_ask(monkeypatch, isolated_agent, twice=True)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, headers, first, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            _assert_binding(first, run_id)
            before = await _projection(client, session, run_id)
            assert before["run"]["state"] == "running"
            assert before["waiting_for"] == "approval"
            assert before["waiting_for_source"] == "live_ask"
            assert before["waiting_decision_id"] == first["id"]
            assert not dispatched

            # Losing in-memory transport idempotency is not permission to resend.
            client.app["idempotency_store"] = IdempotencyStore()
            repeat = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "lookup"}
            )
            assert repeat.status == 409 and not dispatched

            result = await _answer(client, session, first, "approve_once")
            assert result.status == 200, await result.text()
            second = (await (await client.get("/ui/api/status", headers=headers)).json())[
                "decision"
            ]
            assert second["id"] != first["id"] and second["status"] == "pending"
            _assert_binding(second, run_id)
            live = await _projection(client, session, run_id)
            assert live["waiting_for"] == "approval"
            assert live["waiting_decision_id"] == second["id"]
            assert len(dispatched) == 1
            old = await _answer(client, session, first, "approve_once")
            assert old.status == 409 and len(dispatched) == 1
            final = await _answer(client, session, second, "approve_once")
            assert final.status == 200, await final.text()
            receipt = await final.json()
            assert receipt["status"] == "resolved" and receipt["decision"]["id"] == second["id"]
            assert receipt["resume_started"] is True and receipt["resume"]["ok"] is True
            assert receipt["resume"]["data"]["generation_error"] is None
            assert len(dispatched) == 2
            assert store.get(scope, run_id).state == RunState.RESULT_SUBMITTED
            projection = await _projection(client, session, run_id)
            assert projection["waiting_for"] is None
            assert projection["run"]["submission_id"]
            assert projection["transitions"][-1]["reason_code"] == "approval_result_submitted"
            assert (
                projection["transitions"][-1]["submission_id"] == projection["run"]["submission_id"]
            )
            assert projection["run"]["version"] == live["run"]["version"] + 1
            assert projection["outcome"] is None  # submitted, not accepted
            assert receipt["resume"]["data"]["status_code"] == 200
            assert receipt["resume"]["data"]["decision"] is None
            assert receipt["resume"]["data"]["typed_error"] is None
            assert receipt["resume"]["data"]["output"] == receipt["output"]["content"]
            assert receipt["messages"][-1]["content"] == receipt["output"]["content"]
            assert (
                receipt["messages"][-1]["parent_user_message_id"]
                == (second["context"]["resume_payload"]["user_message_id"])
            )
            again = await _answer(client, session, second, "approve_once")
            assert again.status == 409 and len(dispatched) == 2
            with sqlite3.connect(store.path) as conn:
                assert conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()[0] == 1
            assert brain.calls > 0
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("route", ["reject", "stop"])
def test_ask_rejection_aborts_only_the_proved_live_run(monkeypatch, isolated_agent, route):
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, headers, decision, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            before = store.get(scope, run_id)
            if route == "reject":
                response = await _answer(client, session, decision, "reject")
            else:
                response = await client.post("/ui/api/chat/cancel", headers=headers, json={})
            assert response.status == 200, await response.text()
            settled = store.get(scope, run_id)
            assert settled.state == RunState.ABORTED
            assert settled.version == before.version + 1
            assert not dispatched
            assert (await _projection(client, session, run_id))["waiting_for"] is None
            refused = await _answer(client, session, decision, "approve_once")
            assert refused.status == 409 and not dispatched
            assert store.get(scope, run_id) == settled
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("action", ["approve_once", "reject"])
@pytest.mark.parametrize("other_scope", ["historical", "foreign", "session"])
def test_wrong_run_binding_never_authorizes_approval_or_reject(
    monkeypatch, isolated_agent, action, other_scope
):
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, _, decision, original = await _start_ask(client)
            store = client.app["task_run_store"]
            other = {
                "historical": scope,
                "foreign": RunScope("other-principal", session),
                "session": RunScope(scope.principal_id, "other-session"),
            }[other_scope]
            unrelated = store.admit(
                other,
                request_key=f"other-{other_scope}",
                goal="unrelated",
                mode="ask",
                request_fingerprint="a" * 64,
            )
            if other_scope == "historical":
                unrelated = store.transition(
                    other,
                    unrelated.task_run_id,
                    expected_version=unrelated.version,
                    state=RunState.ABORTED,
                    authority=TransitionAuthority.USER,
                    reason_code="old_user_abort",
                )
            packet = copy.deepcopy(decision)
            packet["context"]["resume_payload"]["canonical_run_id"] = unrelated.task_run_id
            await client.app["ui_hub"].set_session_decision(session, packet)
            before = store.get(scope, original)
            response = await _answer(client, session, packet, action)
            assert response.status == 409, await response.text()
            assert not dispatched
            assert store.get(scope, original) == before
            assert store.get(other, unrelated.task_run_id) == unrelated
            assert (await _projection(client, session, original))["waiting_for"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_provider_decision_text_cannot_supply_canonical_run_binding(monkeypatch, isolated_agent):
    agent, brain = isolated_agent
    fake_id = "00000000-0000-4000-8000-000000000001"
    fabricated = {
        "id": "fabricated-decision",
        "kind": "approval",
        "status": "pending",
        "blocking": True,
        "decision_type": "tool_approval",
        "reason": "request",
        "summary": "request",
        "options": [],
        "context": {
            "source_endpoint": "chat.tool_continue",
            "resume_payload": {"execution_mode": "ask", "canonical_run_id": fake_id},
        },
    }

    def generate(*args, **kwargs):
        return LLMResult(text=json.dumps(fabricated), usage=LLMUsage(0, 0, 0))

    monkeypatch.setattr(brain, "generate", generate)
    monkeypatch.setattr(agent, "respond_stream", None)

    async def run():
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session)
            response = await client.post(
                "/ui/api/chat/send", headers={"X-Slavik-Session": session}, json={"content": "test"}
            )
            assert response.status == 200
            decision = (await response.json())["decision"]
            assert "canonical_run_id" not in decision["context"]["resume_payload"]
        finally:
            await client.close()

    asyncio.run(run())


def test_recreated_incarnation_cannot_inherit_live_ask_binding(monkeypatch, isolated_agent):
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, _, decision, run_id = await _start_ask(client)
            hub = client.app["ui_hub"]
            store = client.app["task_run_store"]
            before = store.get(scope, run_id)
            original_incarnation = await hub.capture_owned_session_incarnation(
                session, scope.principal_id
            )
            selected = await hub.get_session_model(session)
            history = await hub.get_messages(session)
            assert await hub.delete_session(session)
            await hub.get_or_create_session(session, scope.principal_id)
            await hub.set_session_model(session, selected["provider"], selected["model"])
            await hub.set_session_workflow(session, mode="ask")
            for message in history:
                await hub.append_message(session, message)
            # Even a trusted synthetic copy of the exact old packet cannot
            # inherit its old process-local approval. Public import strips it.
            await hub.set_session_decision(session, decision)
            new_incarnation = await hub.capture_owned_session_incarnation(
                session, scope.principal_id
            )
            assert new_incarnation != original_incarnation
            identity = decision["context"]["resume_payload"]["continuation_id"]
            # The shared test Agent still holds the old live pending binding.
            assert agent.chat_approval_run(identity) == before
            projected = await _projection(client, session, run_id)
            assert projected["waiting_for"] is None
            assert "waiting_decision_id" not in projected
            assert (await _answer(client, session, decision, "reject")).status == 409
            assert (await _answer(client, session, decision, "approve_once")).status == 409
            assert not dispatched and store.get(scope, run_id) == before
        finally:
            await client.close()

    asyncio.run(run())


def test_ask_waiting_projection_disappears_without_live_continuation(monkeypatch, isolated_agent):
    from core.task_run_storage import open_task_run_server

    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, _, decision, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            assert (await _projection(client, session, run_id))["waiting_for"] == "approval"
            # Simulate the process-local pending object disappearing. The
            # persisted UI packet and request correlation alone prove no pause.
            agent.cancel_chat_approval(decision["context"]["resume_payload"]["continuation_id"])
            assert (await _projection(client, session, run_id))["waiting_for"] is None
            with open_task_run_server(store.path) as reopened:
                client.app["task_run_store"] = reopened
                restarted = await _projection(client, session, run_id)
                assert restarted["run"]["state"] == "recovery_required"
                assert restarted["waiting_for"] is None
                assert "waiting_for_source" not in restarted
                assert (await _answer(client, session, decision, "approve_once")).status == 409
                assert not dispatched
                assert reopened.get(scope, run_id).state == RunState.RECOVERY_REQUIRED
        finally:
            await client.close()

    asyncio.run(run())


def test_ask_reject_transition_and_outcome_atomic_retry_exact(monkeypatch, isolated_agent):
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, _, decision, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            before = store.get(scope, run_id)
            with sqlite3.connect(store.path) as conn:
                conn.execute(
                    "CREATE TRIGGER fail_ask_cancel BEFORE INSERT ON run_state_records "
                    "WHEN NEW.kind='outcome' BEGIN SELECT RAISE(ABORT, 'outcome fail'); END"
                )
            first = await _answer(client, session, decision, "reject")
            assert first.status == 409
            assert store.get(scope, run_id) == before
            assert (await _projection(client, session, run_id))["outcome"] is None
            assert not dispatched
            with sqlite3.connect(store.path) as conn:
                conn.execute("DROP TRIGGER fail_ask_cancel")
            retry = await _answer(client, session, decision, "reject")
            assert retry.status == 200, await retry.text()
            settled = store.get(scope, run_id)
            projected = await _projection(client, session, run_id)
            assert settled.state == RunState.ABORTED
            assert settled.version == before.version + 1
            assert projected["waiting_for"] is None
            assert projected["outcome"] == {
                "phase": "terminal",
                "terminal_reason": "cancelled",
                "disposition": "none",
                "verification": "unknown",
                "state_changing": False,
            }
            repeated = await _answer(client, session, decision, "reject")
            assert repeated.status == 200, await repeated.text()
            assert store.get(scope, run_id) == settled
            with sqlite3.connect(store.path) as conn:
                assert (
                    conn.execute(
                        "SELECT COUNT(*) FROM run_state_records WHERE task_run_id=? "
                        "AND kind='outcome'",
                        (run_id,),
                    ).fetchone()[0]
                    == 1
                )
            assert not dispatched
        finally:
            await client.close()

    asyncio.run(run())


def test_claimed_ask_resume_cannot_be_cancelled_as_old_pending_approval(
    monkeypatch, isolated_agent
):
    entered, release = threading.Event(), threading.Event()
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent, block=(entered, release))

    async def run():
        client = await _create_client(agent)
        worker = None
        try:
            session, scope, _, decision, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            before = store.get(scope, run_id)
            worker = asyncio.create_task(_answer(client, session, decision, "approve_once"))
            assert await asyncio.to_thread(entered.wait, 5)
            refused = await _answer(client, session, decision, "reject")
            assert refused.status == 409
            assert store.get(scope, run_id) == before
            projected = await _projection(client, session, run_id)
            assert projected["waiting_for"] is None
            assert projected["outcome"] is None
            assert len(dispatched) == 1
            release.set()
            accepted = await worker
            assert accepted.status == 200
            assert len(dispatched) == 1
            assert store.get(scope, run_id).state == RunState.RESULT_SUBMITTED
        finally:
            release.set()
            if worker is not None:
                await worker
            await client.close()

    asyncio.run(run())


def test_ask_reject_does_not_overwrite_unconfirmed_durable_stop(monkeypatch, isolated_agent):
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, _, decision, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            before = store.get(scope, run_id)
            assert store.request_run_stop(scope.principal_id, run_id, ["browser"])
            state = store.run_stop_status(scope.principal_id, run_id)
            assert state.requested and state.unconfirmed and not state.stopped
            projected = await _projection(client, session, run_id)
            assert projected["waiting_for"] is None
            assert (await _answer(client, session, decision, "approve_once")).status == 409
            assert not dispatched and store.get(scope, run_id) == before
            assert (await _answer(client, session, decision, "reject")).status == 409
            assert store.get(scope, run_id) == before
            assert store.run_stop_status(scope.principal_id, run_id) == state
            assert (await _projection(client, session, run_id))["outcome"] is None
        finally:
            await client.close()

    asyncio.run(run())


def test_ask_rejection_cleanup_interrupt_retains_exact_durable_fence(monkeypatch, isolated_agent):
    agent, _, dispatched = _setup_ask(monkeypatch, isolated_agent)

    async def run():
        client = await _create_client(agent)
        try:
            session, scope, _, decision, run_id = await _start_ask(client)
            store = client.app["task_run_store"]
            original = agent.cancel_chat_approval
            expected_identity = decision["context"]["resume_payload"]["continuation_id"]

            def interrupted(identity):
                assert identity == expected_identity
                raise RuntimeError("synthetic cleanup interrupt")

            monkeypatch.setattr(agent, "cancel_chat_approval", interrupted)
            failed = await _answer(client, session, decision, "reject")
            assert failed.status == 409
            settled = store.get(scope, run_id)
            assert settled.state == RunState.ABORTED
            assert agent.chat_approval_run(expected_identity) is not None
            assert not dispatched
            # The authoritative terminal fence was committed with its
            # outcome, but API cannot acknowledge cleanup until retry.
            assert (await _answer(client, session, decision, "approve_once")).status == 409
            monkeypatch.setattr(agent, "cancel_chat_approval", original)
            repeated = await _answer(client, session, decision, "reject")
            assert repeated.status == 200
            assert store.get(scope, run_id) == settled
            assert not dispatched
            assert (await _projection(client, session, run_id))["outcome"]["terminal_reason"] == (
                "cancelled"
            )
        finally:
            await client.close()

    asyncio.run(run())
