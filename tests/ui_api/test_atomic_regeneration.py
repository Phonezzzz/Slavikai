"""Regeneration never deletes history before a proven replacement is durable."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging

import pytest

from core.agent_response import AgentResponse, ResponseFailure, ResponseProduced
from llm.stream_model import Done, TextDelta
from llm.types import LLMResult
from server.http.common.idempotency import IdempotencyStore
from shared.task_run import RunScope

from .fakes import DummyAgent, _create_client, _select_local_model
from .test_durable_submission import isolated_agent  # noqa: F401 - shared isolated fixture


class RegenerationAgent(DummyAgent):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.fail = False

    def respond(self, messages, *, auto_capture=None):
        self.calls.append(messages)
        if self.fail:
            return AgentResponse(
                "provider failed", failure=ResponseFailure("provider_error", "failed")
            )
        return AgentResponse(
            "replacement", runtime_result=LLMResult(text="replacement"), ordinary_ask=True
        )


async def _fixture(agent=None):
    agent = agent or RegenerationAgent()
    client = await _create_client(agent)
    hub = client.app["ui_hub"]
    session = (await (await client.get("/ui/api/status")).json())["session_id"]
    await _select_local_model(client, session)
    user = hub.create_message(role="user", content="original question")
    answer = hub.create_message(
        role="assistant", content="original answer", parent_user_message_id=user["message_id"]
    )
    await hub.append_message(session, user)
    await hub.append_message(session, answer)
    await hub.set_session_output(session, "original answer")
    history = await (await client.get(f"/ui/api/sessions/{session}/history")).json()
    payload = {
        "content": "original question",
        "regenerate": {
            "assistant_message_id": answer["message_id"],
            "parent_user_message_id": user["message_id"],
            "history_revision": history.get("history_revision", "0" * 32),
        },
    }
    headers = {"X-Slavik-Session": session, "Idempotency-Key": "regen-attempt"}
    return agent, client, hub, session, user, answer, payload, headers


def test_success_replaces_only_the_named_assistant_and_replay_does_not_dispatch(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, payload, headers = await _fixture()
        try:
            first = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            result = await first.json()
            assert first.status == 200, result
            assert result["regeneration"]["status"] == "replaced"
            assert len(agent.calls) == 1
            assert [message.content for message in agent.calls[0]] == ["original question"]
            replaced = await hub.get_messages(session)
            assert len(replaced) == 2 and replaced[0] == user
            assert replaced[1]["message_id"] != answer["message_id"]
            assert replaced[1]["parent_user_message_id"] == user["message_id"]
            assert replaced[1]["content"] == "replacement"
            assert (await hub.get_session_output(session))["content"] == "replacement"
            replay = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert replay.status == 200
            assert (await replay.json())["regeneration"] == result["regeneration"]
            assert await hub.get_messages(session) == replaced
            # Lose transient idempotency state: durable admission still forbids dispatch.
            client.app["idempotency_store"] = IdempotencyStore()
            retry = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert retry.status == 409
            assert await hub.get_messages(session) == replaced
            assert len(agent.calls) == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_uncertain_run_acceptance_logs_without_exception_payload(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    secret = "SYNTHETIC-PRIVATE-ACCEPTANCE-ERROR-9f27"

    async def run():
        _, client, hub, session, user, answer, payload, headers = await _fixture()
        store = client.app["task_run_store"]

        def fail_acceptance(*args, **kwargs):
            raise RuntimeError(secret)

        monkeypatch.setattr(type(store), "accept_ordinary_ask", fail_acceptance)
        try:
            with caplog.at_level(logging.WARNING, logger="SlavikAI.HttpAPI"):
                response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
                result = await response.json()
            assert response.status == 200, result
            assert result["regeneration"]["status"] == "replaced"
            assert result["regeneration"]["run_completion_confirmed"] is False
            messages = await hub.get_messages(session)
            assert len(messages) == 2 and messages[0] == user
            assert messages[1]["message_id"] != answer["message_id"]
            assert messages[1]["content"] == "replacement"
            records = [
                record
                for record in caplog.records
                if record.name == "SlavikAI.HttpAPI"
                and "Run acceptance unconfirmed" in record.getMessage()
            ]
            assert len(records) == 1
            assert records[0].exc_info is None
            assert secret not in repr(vars(records[0]))
            assert records[0].event == "chat.regeneration_acceptance_unconfirmed"
            assert records[0].state == "unconfirmed"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("fault", ["provider", "stale", "parent", "content", "key", "mode"])
def test_regeneration_rejects_without_losing_history(tmp_path, monkeypatch, fault):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, payload, headers = await _fixture()
        try:
            expected_calls = 0
            if fault == "provider":
                agent.fail = True
                expected_calls = 1
            elif fault == "stale":
                await hub.append_message(session, hub.create_message(role="user", content="newer"))
            elif fault == "parent":
                payload["regenerate"]["parent_user_message_id"] = "wrong-parent"
            elif fault == "content":
                payload["content"] = "different question"
            elif fault == "key":
                headers.pop("Idempotency-Key")
            elif fault == "mode":
                await hub.set_session_workflow(session, mode="auto")
            before = await hub.get_messages(session)
            response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert response.status >= 400, await response.text()
            assert len(agent.calls) == expected_calls
            assert await hub.get_messages(session) == before
            assert (await hub.get_session_output(session))["content"] == "original answer"
        finally:
            await client.close()

    asyncio.run(run())


def test_regeneration_replay_retains_newer_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, _, _, payload, headers = await _fixture()
        try:
            first = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            result = await first.json()
            assert first.status == 200, result
            newer = hub.create_message(role="user", content="newer")
            await hub.append_message(session, newer)
            await hub.set_session_output(session, "newer output")
            replay = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            received = await replay.json()
            assert replay.status == 200, received
            assert received["messages"][-1] == newer
            assert received["output"]["content"] == "newer output"
            assert received["regeneration"] == result["regeneration"]
            assert len(agent.calls) == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_regeneration_final_cas_refuses_concurrent_history_edit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, payload, headers = await _fixture()
        original_replace = hub.replace_regenerated_response
        entered = asyncio.Event()
        proceed = asyncio.Event()

        async def hold(*args, **kwargs):
            entered.set()
            await proceed.wait()
            return await original_replace(*args, **kwargs)

        monkeypatch.setattr(hub, "replace_regenerated_response", hold)
        try:
            task = asyncio.create_task(
                client.post("/ui/api/chat/send", headers=headers, json=payload)
            )
            await asyncio.wait_for(entered.wait(), 2)
            assert await hub.get_messages(session) == [user, answer]
            new_user = hub.create_message(role="user", content="concurrent edit")
            await hub.append_message(session, new_user)
            proceed.set()
            response = await asyncio.wait_for(task, 2)
            assert response.status == 409, await response.text()
            assert await hub.get_messages(session) == [user, answer, new_user]
            assert (await hub.get_session_output(session))["content"] == "original answer"
            # Even a new model mode cannot make the admitted request dispatch twice.
            client.app["idempotency_store"] = IdempotencyStore()
            retry = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert retry.status == 409
            assert len(agent.calls) == 1
        finally:
            proceed.set()
            await client.close()

    asyncio.run(run())


def test_regeneration_stop_before_compare_and_swap_preserves_original(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, payload, headers = await _fixture()
        original_replace = hub.replace_regenerated_response
        entered = asyncio.Event()
        proceed = asyncio.Event()

        async def hold(*args, **kwargs):
            entered.set()
            await proceed.wait()
            return await original_replace(*args, **kwargs)

        monkeypatch.setattr(hub, "replace_regenerated_response", hold)
        try:
            task = asyncio.create_task(
                client.post("/ui/api/chat/send", headers=headers, json=payload)
            )
            await asyncio.wait_for(entered.wait(), 2)
            active = (await (await client.get("/ui/api/state", headers=headers)).json())[
                "active_generation"
            ]
            stop_task = asyncio.create_task(
                client.post(
                    "/ui/api/chat/cancel",
                    headers=headers,
                    json={"expected_stream_id": active["stream_id"]},
                )
            )

            # The cancel request synchronously owns the generation token
            # under the same hub lock as replacement. Observe that fact
            # before releasing the replacement barrier.
            async def cancelling():
                while True:
                    state = await (await client.get("/ui/api/state", headers=headers)).json()
                    if state["active_generation"]["cancelling"]:
                        return
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(cancelling(), 2)
            proceed.set()
            response = await asyncio.wait_for(task, 2)
            assert response.status == 200, await response.text()
            assert (await response.json())["cancelled"] is True
            stopped = await asyncio.wait_for(stop_task, 2)
            assert (await stopped.json())["cancelled"] is True
            assert await hub.get_messages(session) == [user, answer]
            assert (await hub.get_session_output(session))["content"] == "original answer"
            assert len(agent.calls) == 1
        finally:
            proceed.set()
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("foreign", [True, False])
def test_regeneration_cannot_create_or_mutate_a_non_owned_session(tmp_path, monkeypatch, foreign):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, payload, headers = await _fixture()
        try:
            target = "foreign-or-missing"
            if foreign:
                await hub.get_or_create_session(target, principal_id="foreign")
                await hub.append_message(target, user)
                await hub.append_message(target, answer)
            headers["X-Slavik-Session"] = target
            response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert response.status == 404
            assert not agent.calls
            if foreign:
                assert await hub.get_messages(target) == [user, answer]
            else:
                assert await hub.get_session(target) is None
            assert await hub.get_messages(session) == [user, answer]
        finally:
            await client.close()

    asyncio.run(run())


def test_atomic_replacement_sqlite_rolls_back_old_answer_and_output(tmp_path):
    import sqlite3

    from server.ui_hub import UIHub
    from server.ui_session_storage import SQLiteUISessionStorage

    async def run():
        path = tmp_path / "sessions.db"
        hub = UIHub(storage=SQLiteUISessionStorage(path))
        session = await hub.get_or_create_session("session", principal_id="owner")
        incarnation = await hub.capture_owned_session_incarnation(session, "owner")
        user = hub.create_message(role="user", content="original question")
        answer = hub.create_message(
            role="assistant", content="original answer", parent_user_message_id=user["message_id"]
        )
        await hub.append_message(session, user)
        await hub.append_message(session, answer)
        await hub.set_session_output(session, "original answer")
        original = await hub.get_session_history(session)
        kwargs = dict(
            principal_id="owner",
            expected_incarnation=incarnation,
            expected_revision=original.revision,
            assistant_message_id=answer["message_id"],
            parent_user_message_id=user["message_id"],
            cancellation_token=asyncio.Event(),
        )
        replacement = hub.create_message(
            role="assistant", content="replacement", parent_user_message_id=user["message_id"]
        )
        queue = await hub.subscribe(session)
        with sqlite3.connect(path) as conn:
            conn.execute(
                "CREATE TRIGGER reject_replace BEFORE INSERT ON chat_messages "
                "BEGIN SELECT RAISE(ABORT, 'replacement fault'); END"
            )
        with pytest.raises(sqlite3.IntegrityError):
            await hub.replace_regenerated_response(session, replacement, **kwargs)
        assert queue.empty()
        assert await hub.get_messages(session) == original
        assert (await hub.get_session_output(session))["content"] == "original answer"
        reopened = UIHub(storage=SQLiteUISessionStorage(path))
        assert await reopened.get_messages(session) == original
        assert (await reopened.get_session_output(session))["content"] == "original answer"
        with sqlite3.connect(path) as conn:
            conn.execute("DROP TRIGGER reject_replace")
        result = await hub.replace_regenerated_response(session, replacement, **kwargs)
        assert result == [user, replacement]
        assert result.revision != original.revision
        assert (await queue.get())["type"] == "message.append"
        assert (await queue.get())["type"] == "messages.removed"
        reopened = UIHub(storage=SQLiteUISessionStorage(path))
        assert await reopened.get_messages(session) == [user, replacement]
        assert (await reopened.get_session_output(session))["content"] == "replacement"
        assert (await reopened.get_session_history(session)).revision != result.revision

    asyncio.run(run())


@pytest.mark.parametrize("terminal", ["missing", "error", "duplicate", "trailing"])
def test_streamed_partial_or_missing_done_never_replaces_original(tmp_path, monkeypatch, terminal):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent = RegenerationAgent()

        def incomplete(messages, cancellation_token=None):
            agent.calls.append(messages)
            yield TextDelta(text="partial candidate")
            yield ResponseProduced(
                AgentResponse(
                    "partial candidate",
                    runtime_result=LLMResult(text="partial candidate"),
                    ordinary_ask=True,
                )
            )
            # Missing/failed/repeated/contradicted Done never proves a final.
            if terminal == "error":
                yield Done(finish_reason="error")
            elif terminal == "duplicate":
                yield Done()
                yield Done()
            elif terminal == "trailing":
                yield Done()
                yield TextDelta(text="post-terminal contradiction")

        agent.respond_stream = incomplete
        agent, client, hub, session, user, answer, payload, headers = await _fixture(agent)
        try:
            response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert response.status == 409, await response.text()
            assert await hub.get_messages(session) == [user, answer]
            assert (await hub.get_session_output(session))["content"] == "original answer"
            assert len(agent.calls) == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_complete_typed_stream_replaces_original_without_partial_chat_events(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent = RegenerationAgent()

        def complete(messages, cancellation_token=None):
            agent.calls.append(messages)
            yield TextDelta(text="replacement")
            yield ResponseProduced(
                AgentResponse(
                    "replacement", runtime_result=LLMResult(text="replacement"), ordinary_ask=True
                )
            )
            yield Done()

        agent.respond_stream = complete
        agent, client, hub, session, user, answer, payload, headers = await _fixture(agent)
        try:
            queue = await hub.subscribe(session)
            response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert response.status == 200, await response.text()
            assert (await response.json())["regeneration"]["status"] == "replaced"
            events = []
            while not queue.empty():
                events.append(queue.get_nowait())
            types = [e["type"] for e in events]
            assert "chat.stream.delta" not in types and "chat.stream.start" not in types
            assert [
                e["type"] for e in events if e["type"] in {"message.append", "messages.removed"}
            ] == ["message.append", "messages.removed"]
            assert len(await hub.get_messages(session)) == 2
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("projection_fault", [True, False])
def test_unexpected_ask_continuation_is_not_published_or_left_pending(
    tmp_path, monkeypatch, projection_fault
):
    from core.agent_response import LocalResponseOutcome
    from server.http.handlers import ui_chat

    monkeypatch.chdir(tmp_path)

    async def run():
        agent = RegenerationAgent()
        cancelled = []

        def pause(messages, *, auto_capture=None):
            agent.calls.append(messages)
            agent.last_approval_resume_payload = {"continuation_id": "new-ask-pause"}
            return AgentResponse(
                "approval paused", runtime_result=LocalResponseOutcome("decision_required")
            )

        def cancel(identity):
            cancelled.append(identity)
            agent.last_approval_resume_payload = None

        agent.respond = pause
        agent.cancel_chat_approval = cancel
        agent, client, hub, session, user, answer, payload, headers = await _fixture(agent)
        if projection_fault:

            def project_fail(_):
                raise RuntimeError("after producer submission")

            monkeypatch.setattr(ui_chat, "_project_agent_response", project_fail)
        try:
            response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert response.status == (500 if projection_fault else 409), await response.text()
            assert cancelled == ["new-ask-pause"]
            assert await hub.get_session_decision(session) is None
            assert await hub.get_messages(session) == [user, answer]
            assert (await hub.get_session_output(session))["content"] == "original answer"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("stream,provider_stop", [(True, True), (True, False), (False, False)])
def test_actual_agent_regeneration_with_synthetic_brain(
    isolated_agent,  # noqa: F811 - pytest injects imported fixture
    monkeypatch,
    stream,
    provider_stop,
):
    agent, brain = isolated_agent
    if not stream:
        monkeypatch.setattr(agent, "respond_stream", None)
    elif provider_stop:

        def proven_stream(messages, config=None, tools=None, cancellation_token=None):
            result = brain.generate(messages, config=config, tools=tools)
            yield TextDelta(text=result.text)
            yield Done(finish_reason="stop")

        monkeypatch.setattr(brain, "generate_stream_events", proven_stream)

    async def run():
        _, client, hub, session, user, answer, payload, headers = await _fixture(agent)
        try:
            response = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            result = await response.json()
            messages = await hub.get_messages(session)
            assert brain.calls > 0
            # Brain's generic fallback Done does not establish provider stop
            # evidence in actual streaming Agent; refuse rather than infer.
            if stream and not provider_stop:
                assert response.status == 409, result
                assert messages == [user, answer]
            else:
                assert response.status == 200, result
                assert result["regeneration"]["status"] == "replaced"
                assert result["regeneration"]["run_completion_confirmed"] is True
                assert len(messages) == 2 and messages[0] == user
                assert messages[1]["message_id"] != answer["message_id"]
                assert "report-r2a" in messages[1]["content"]
        finally:
            await client.close()

    asyncio.run(run())


def test_ordinary_plan_key_cannot_regenerate_after_mode_switch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, _, _, _, headers = await _fixture()
        try:
            await hub.set_session_workflow(session, mode="plan")
            plan = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "plan question"}
            )
            assert plan.status == 200, await plan.text()
            assert len(agent.calls) == 1
            scope = RunScope(await hub.get_session_principal_id(session), session)
            request_key = hashlib.sha256(
                json.dumps(["ui.chat.send", session, headers["Idempotency-Key"]]).encode()
            ).hexdigest()
            store = client.app["task_run_store"]
            assert store.find_by_request(scope, request_key) is None
            await hub.set_session_workflow(session, mode="ask")
            history = await (await client.get(f"/ui/api/sessions/{session}/history")).json()
            parent, answer = history["messages"][-2:]
            payload = {
                "content": parent["content"],
                "regenerate": {
                    "assistant_message_id": answer["message_id"],
                    "parent_user_message_id": parent["message_id"],
                    "history_revision": history["history_revision"],
                },
            }
            regen = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            result = await regen.json()
            assert regen.status == 409, result
            assert result["error"]["code"] == "idempotency_key_reused"
            assert len(agent.calls) == 1
            assert await hub.get_messages(session) == history["messages"]
            assert store.find_by_request(scope, request_key) is None
        finally:
            await client.close()

    asyncio.run(run())


def test_regeneration_key_cannot_be_reused_by_ordinary_plan_send(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, _, _, payload, headers = await _fixture()
        try:
            first = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert first.status == 200, await first.text()
            assert len(agent.calls) == 1
            history = await hub.get_messages(session)
            await hub.set_session_workflow(session, mode="plan")
            ordinary = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": payload["content"]}
            )
            result = await ordinary.json()
            assert ordinary.status == 409, result
            assert result["error"]["code"] == "idempotency_key_reused"
            assert len(agent.calls) == 1
            assert await hub.get_messages(session) == history
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("regeneration_first", [True, False])
def test_ordinary_and_regeneration_share_one_inflight_key_claim(
    tmp_path, monkeypatch, regeneration_first
):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, regen, headers = await _fixture()
        cache = client.app["idempotency_store"]
        begin = cache.begin
        first_claimed, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def hold_first_claim(**kwargs):
            nonlocal calls
            calls += 1
            first = calls == 1
            outcome = await begin(**kwargs)
            if first:
                assert outcome[0] == "execute"
                first_claimed.set()
                await release.wait()
            return outcome

        monkeypatch.setattr(cache, "begin", hold_first_claim)
        ordinary = {"content": "ordinary question"}
        winner, loser = (regen, ordinary) if regeneration_first else (ordinary, regen)
        first_send = None
        try:
            first_send = asyncio.create_task(
                client.post("/ui/api/chat/send", headers=headers, json=winner)
            )
            await asyncio.wait_for(first_claimed.wait(), 2)
            # Both requests are valid and no generation/TaskRun has started.
            # Only the single shared idempotency claim can reject the loser.
            assert await hub.get_messages(session) == [user, answer]
            second = await asyncio.wait_for(
                client.post("/ui/api/chat/send", headers=headers, json=loser), 2
            )
            result = await second.json()
            assert second.status == 409, result
            assert result["error"]["code"] == "idempotency_key_reused"
            assert not agent.calls
            release.set()
            first = await asyncio.wait_for(first_send, 2)
            assert first.status == 200, await first.text()
            assert len(agent.calls) == 1
        finally:
            release.set()
            if first_send is not None:
                await first_send
            await client.close()

    asyncio.run(run())


def test_regeneration_cache_cannot_replay_receipt_to_recreated_incarnation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def run():
        agent, client, hub, session, user, answer, payload, headers = await _fixture()
        try:
            first = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            assert first.status == 200, await first.text()
            receipt = (await first.json())["regeneration"]
            principal = await hub.get_session_principal_id(session)
            assert await hub.delete_session(session)
            await hub.get_or_create_session(session, principal)
            await hub.append_message(session, user)
            await hub.append_message(session, answer)
            retry = await client.post("/ui/api/chat/send", headers=headers, json=payload)
            body = await retry.json()
            assert retry.status == 409, body
            assert "regeneration" not in body
            assert receipt["assistant_message_id"] not in str(body)
            assert await hub.get_messages(session) == [user, answer]
            assert len(agent.calls) == 1
        finally:
            await client.close()

    asyncio.run(run())
