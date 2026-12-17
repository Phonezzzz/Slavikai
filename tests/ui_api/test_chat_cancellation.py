from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio
import threading
import time

import pytest

from core.agent import Agent
from core.agent_response import AgentResponse, ResponseProduced
from llm.brain_base import Brain
from llm.cancellation import bind_cancellation_resource
from llm.local_http_brain import LocalHttpBrain
from llm.stream_model import Done, Error, TextDelta, ToolCallCompleted
from llm.types import ModelConfig, ToolCall
from server.agent_provider import AgentScope
from server.http.common.chat_cancellation import (
    ChatCancellationMismatch,
    ChatCancellationRegistry,
    ChatCancellationResult,
)
from shared.models import ToolResult

from .fakes import *


class _FakeProviderResponse:
    def __init__(self) -> None:
        self.closed = threading.Event()
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        self.closed.set()


class _CancellableStreamingAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.cleaned_up = threading.Event()
        self.provider_response = _FakeProviderResponse()
        self.yield_count = 0
        self.last_stream_response_raw: str | None = None

    def respond_stream(self, messages, cancellation_token=None):  # noqa: ANN001
        del messages
        assert cancellation_token is not None
        try:
            with bind_cancellation_resource(cancellation_token, self.provider_response):
                self.started.set()
                while not cancellation_token.is_set():
                    time.sleep(0.01)
                    if cancellation_token.is_set():
                        break
                    self.yield_count += 1
                    yield TextDelta(text=f"partial-{self.yield_count} ")
                yield Done(finish_reason="cancelled")
        finally:
            self.cleaned_up.set()


async def _start_cancellable_send(
    client: TestClient,
    agent: _CancellableStreamingAgent | _TerminalEvidenceBrain,
) -> tuple[str, asyncio.Task]:
    status_response = await client.get("/ui/api/status")
    status_payload = await status_response.json()
    session_id = status_payload.get("session_id")
    assert isinstance(session_id, str) and session_id
    await _select_local_model(client, session_id)
    send_task = asyncio.create_task(
        client.post(
            "/ui/api/chat/send",
            json={"content": "write a deliberately long response"},
            headers={"X-Slavik-Session": session_id},
        )
    )
    started = await asyncio.to_thread(agent.started.wait, 2)
    assert started is True
    return session_id, send_task


async def _cancel_generation(client: TestClient, session_id: str):  # noqa: ANN202
    return await client.post(
        "/ui/api/chat/cancel",
        headers={"X-Slavik-Session": session_id},
    )


def test_chat_cancel_stops_generation() -> None:
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, agent)
            cancel_response = await _cancel_generation(client, session_id)
            assert cancel_response.status == 200
            cancel_payload = await cancel_response.json()
            assert cancel_payload["cancelled"] is True

            chunks_at_confirmation = agent.yield_count
            await asyncio.sleep(0.05)
            assert agent.yield_count == chunks_at_confirmation

            send_response = await asyncio.wait_for(send_task, timeout=2)
            assert send_response.status == 200
            assert (await send_response.json())["cancelled"] is True
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_is_idempotent_after_settlement() -> None:
    # Slice S: a repeat cancel after the generation settled answers
    # the same cancelled result (same stream_id) instead of 409.
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, agent)
            cancel_response = await _cancel_generation(client, session_id)
            assert cancel_response.status == 200
            cancel_payload = await cancel_response.json()
            send_response = await asyncio.wait_for(send_task, timeout=2)
            assert send_response.status == 200
            repeat_response = await _cancel_generation(client, session_id)
            assert repeat_response.status == 200
            repeat_payload = await repeat_response.json()
            assert repeat_payload["cancelled"] is True
            assert repeat_payload["stream_id"] == cancel_payload["stream_id"]
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_cleans_up_resources() -> None:
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, agent)
            cancel_response = await _cancel_generation(client, session_id)
            assert cancel_response.status == 200
            send_response = await asyncio.wait_for(send_task, timeout=2)
            assert send_response.status == 200

            assert agent.provider_response.closed.is_set()
            assert agent.provider_response.close_calls >= 1
            assert agent.cleaned_up.is_set()
            provider = client.server.app["agent_provider"]
            agent_lock = provider.lock_for(
                AgentScope(principal_id="test-static-agent", session_id=session_id)
            )
            await asyncio.wait_for(agent_lock.acquire(), timeout=1)
            agent_lock.release()
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_partial_response_not_saved() -> None:
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, agent)
            cancel_response = await _cancel_generation(client, session_id)
            assert cancel_response.status == 200
            send_response = await asyncio.wait_for(send_task, timeout=2)
            send_payload = await send_response.json()

            messages = send_payload["messages"]
            assert [message["role"] for message in messages] == ["user"]
            assert messages[0]["content"] == "write a deliberately long response"
            assert all("partial-" not in message["content"] for message in messages)

            history_response = await client.get(
                f"/ui/api/sessions/{session_id}/history",
                headers={"X-Slavik-Session": session_id},
            )
            assert history_response.status == 200
            history_payload = await history_response.json()
            history_messages = history_payload["messages"]
            assert [message["role"] for message in history_messages] == ["user"]
        finally:
            await client.close()

    asyncio.run(run())


class _DynamicBrainAgent(DummyAgent):
    def __init__(self, brain: LocalHttpBrain) -> None:
        super().__init__()
        self._brain = brain
        self.worker_finished = threading.Event()
        self.last_stream_response_raw = None

    def respond_stream(self, messages, cancellation_token=None):
        self.worker_finished.clear()
        try:
            text = ""
            finished = False
            for event in self._brain.generate_stream_events(
                messages, cancellation_token=cancellation_token
            ):
                if isinstance(event, TextDelta):
                    text = event.text if event.mode == "replace" else text + event.text
                if isinstance(event, Done):
                    finished = event.finish_reason not in {"cancelled", "error"}
                yield event
            if finished:
                yield ResponseProduced(AgentResponse(text))
        finally:
            self.worker_finished.set()


@pytest.mark.parametrize("stage", ["dns", "connect", "tls", "headers", "body"])
def test_custom_provider_cancel_releases_worker_and_reuses_session(monkeypatch, stage):
    from tests.fake_provider_http import HoldingProvider

    upstream = HoldingProvider(monkeypatch, stage)
    # Запрещаем старый blocking transport: regression не должна обращаться к сети.
    monkeypatch.setattr(
        "requests.Session.post",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("blocking provider transport")
        ),
    )

    async def run():
        scheme = "https" if stage == "tls" else "http"
        brain = LocalHttpBrain(
            ModelConfig(
                provider="custom-" + "0" * 32,
                model="m",
                base_url=f"{scheme}://provider.test/v1/chat/completions",
            ),
            native_tools=False,
        )
        agent = _DynamicBrainAgent(brain)
        client = await _create_client(agent)
        try:
            status = await client.get("/ui/api/status")
            session_id = (await status.json())["session_id"]
            await _select_local_model(client, session_id)
            headers = {"X-Slavik-Session": session_id}
            send = asyncio.create_task(
                client.post("/ui/api/chat/send", json={"content": "first"}, headers=headers)
            )
            assert await asyncio.to_thread(upstream.started.wait, 2)
            cancel = await asyncio.wait_for(client.post("/ui/api/chat/cancel", headers=headers), 2)
            assert cancel.status == 200, await cancel.text()
            assert (await cancel.json())["cancelled"] is True
            response = await asyncio.wait_for(send, 2)
            assert (await response.json())["cancelled"] is True
            assert agent.worker_finished.is_set()
            assert upstream.cleaned.is_set()
            assert upstream.active == 0
            assert upstream.calls == 1
            assert all(resolver.closed for resolver in upstream.resolvers)
            second = await asyncio.wait_for(
                client.post("/ui/api/chat/send", json={"content": "second"}, headers=headers), 2
            )
            assert second.status == 200, await second.text()
            payload = await second.json()
            assert payload.get("cancelled") is not True
            assert payload["session_id"] == session_id
            assert any(
                item["role"] == "assistant" and item["content"] == "ok"
                for item in payload["messages"]
            )
            assert upstream.calls == 2
            assert agent._brain is brain
            assert agent.worker_finished.is_set()
            assert upstream.active == 0
            assert all(resolver.closed for resolver in upstream.resolvers)
            assert all(response.closed for response in upstream.responses)
        finally:
            await client.close()

    asyncio.run(run())


def test_registry_cancel_cas_on_expected_stream_id() -> None:
    # DOT P2 (#375): Stop from a restored tab must name the
    # generation it showed; a changed generation is never the one
    # stopped. Table: live mismatch / live match / retained repeat
    # match / retained mismatch / no-id legacy.
    async def run() -> None:
        registry = ChatCancellationRegistry()
        first = await registry.start(session_id="s", stream_id="stream-1")
        await registry.finish(first)
        second = await registry.start(session_id="s", stream_id="stream-2")

        # Live mismatch: nothing cancelled, snapshot names stream-2.
        mismatch = await registry.request_cancel("s", expected_stream_id="stream-1")
        assert isinstance(mismatch, ChatCancellationMismatch)
        assert mismatch.active_generation == {
            "stream_id": "stream-2",
            "cancelling": False,
        }
        assert not second.token.is_set()

        # Live match cancels exactly that generation.
        matched = await registry.request_cancel("s", expected_stream_id="stream-2")
        assert isinstance(matched, ChatCancellationResult)
        assert matched.generation is second
        assert second.token.is_set()
        await registry.finish(second)

        # Retained repeat with the same id is the idempotent answer.
        repeat = await registry.request_cancel("s", expected_stream_id="stream-2")
        assert isinstance(repeat, ChatCancellationResult)
        assert repeat.generation is second

        # Mismatch against the retained generation replays nothing.
        stale = await registry.request_cancel("s", expected_stream_id="stream-1")
        assert isinstance(stale, ChatCancellationMismatch)
        assert stale.active_generation is None

        # No id keeps the legacy unconditional/retained behaviour.
        legacy = await registry.request_cancel("s")
        assert isinstance(legacy, ChatCancellationResult)
        assert legacy.generation is second

        # Named generation with nothing live or retained: mismatch,
        # not None -- the handler must not fall into the decision
        # branch and cancel something else.
        empty = ChatCancellationRegistry()
        named = await empty.request_cancel("s", expected_stream_id="stream-1")
        assert isinstance(named, ChatCancellationMismatch)
        assert named.active_generation is None
        assert await empty.request_cancel("s") is None

    asyncio.run(run())


def test_chat_cancel_expected_stream_id_binds_the_stop() -> None:
    # Handler contract: mismatch is a typed 200 (cancelled:false +
    # reason_code + active_generation snapshot), the live
    # generation keeps running, no run_stop fact is recorded;
    # match cancels; retained repeat match is idempotent;
    # retained mismatch records/overwrites nothing; no-id repeat
    # keeps the legacy retained answer.
    async def run() -> None:
        agent = _CancellableStreamingAgent()
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, agent)
            headers = {"X-Slavik-Session": session_id}
            state = await client.get("/ui/api/state", headers=headers)
            active = (await state.json())["active_generation"]
            stream_id = active["stream_id"]
            hub = client.server.app["ui_hub"]

            mismatch_response = await client.post(
                "/ui/api/chat/cancel",
                headers=headers,
                json={"expected_stream_id": "stale-stream"},
            )
            assert mismatch_response.status == 200
            mismatch = await mismatch_response.json()
            assert mismatch["cancelled"] is False
            assert mismatch["reason_code"] == "generation_mismatch"
            assert mismatch["expected_stream_id"] == "stale-stream"
            assert mismatch["stream_id"] is None
            assert mismatch["active_generation"] == {
                "stream_id": stream_id,
                "cancelling": False,
            }
            assert "run_stop" not in mismatch
            # The live generation was not stopped and no fact landed.
            assert not send_task.done()
            state = await client.get("/ui/api/state", headers=headers)
            state_payload = await state.json()
            assert state_payload["active_generation"]["cancelling"] is False
            assert state_payload["run_stop"] is None

            match_response = await client.post(
                "/ui/api/chat/cancel",
                headers=headers,
                json={"expected_stream_id": stream_id},
            )
            assert match_response.status == 200
            match = await match_response.json()
            assert match["cancelled"] is True
            assert match["stream_id"] == stream_id
            send_response = await asyncio.wait_for(send_task, timeout=2)
            assert send_response.status == 200
            run_stop_before = (await hub.get_session_workflow(session_id))["run_stop"]

            repeat_response = await client.post(
                "/ui/api/chat/cancel",
                headers=headers,
                json={"expected_stream_id": stream_id},
            )
            assert repeat_response.status == 200
            repeat = await repeat_response.json()
            assert repeat["cancelled"] is True
            assert repeat["stream_id"] == stream_id

            stale_response = await client.post(
                "/ui/api/chat/cancel",
                headers=headers,
                json={"expected_stream_id": "stale-stream"},
            )
            assert stale_response.status == 200
            stale = await stale_response.json()
            assert stale["cancelled"] is False
            assert stale["reason_code"] == "generation_mismatch"
            assert stale["active_generation"] is None
            assert "run_stop" not in stale
            # The retained settlement fact is untouched.
            assert (await hub.get_session_workflow(session_id))["run_stop"] == run_stop_before

            legacy_response = await _cancel_generation(client, session_id)
            assert legacy_response.status == 200
            assert (await legacy_response.json())["cancelled"] is True
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_mismatch_never_reaches_decision_branch() -> None:
    # A named-but-gone generation must not reject a pending
    # decision the user never saw; the unnamed legacy cancel keeps
    # the decision branch exactly as before.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status = await client.get("/ui/api/status")
            session_id = (await status.json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            hub = client.server.app["ui_hub"]
            await hub.set_session_decision(
                session_id,
                {
                    "id": "pending",
                    "status": "pending",
                    "blocking": True,
                    "context": {
                        "source_endpoint": "chat.tool_continue",
                        "resume_payload": {"continuation_id": "test"},
                    },
                },
            )
            mismatch_response = await client.post(
                "/ui/api/chat/cancel",
                headers=headers,
                json={"expected_stream_id": "stale-stream"},
            )
            assert mismatch_response.status == 200
            mismatch = await mismatch_response.json()
            assert mismatch["cancelled"] is False
            assert mismatch["reason_code"] == "generation_mismatch"
            assert mismatch["active_generation"] is None
            decision = await hub.get_session_decision(session_id)
            assert decision is not None and decision["status"] == "pending"

            legacy_response = await client.post("/ui/api/chat/cancel", headers=headers)
            assert legacy_response.status == 200
            assert (await legacy_response.json())["cancelled"] is True
            decision = await hub.get_session_decision(session_id)
            assert decision is not None and decision["status"] == "rejected"
        finally:
            await client.close()

    asyncio.run(run())


class _CountingApprovalAgent(DummyAgent):
    """Counts decision-branch side effects: approval cancel + auto drain."""

    def __init__(self) -> None:
        super().__init__()
        self.cancel_approval_calls: list[str] = []
        self.drain_calls = 0
        self.last_auto_state = None

    def cancel_chat_approval(self, identity):  # noqa: ANN001, ANN202
        self.cancel_approval_calls.append(identity)

    def drain_auto_progress_events(self):  # noqa: ANN202
        self.drain_calls += 1
        return []


async def _seed_tool_continue_decision(client, *, status: str, execution_mode: str = "ask"):  # noqa: ANN001, ANN202
    status_response = await client.get("/ui/api/status")
    session_id = (await status_response.json())["session_id"]
    hub = client.server.app["ui_hub"]
    await hub.set_session_decision(
        session_id,
        {
            "id": "decision-1",
            "status": status,
            "blocking": status == "pending",
            "context": {
                "source_endpoint": "chat.tool_continue",
                "resume_payload": {
                    "continuation_id": "continuation-1",
                    "execution_mode": execution_mode,
                },
            },
        },
    )
    return session_id, {"X-Slavik-Session": session_id}, hub


def test_chat_cancel_decision_branch_repeat_is_idempotent() -> None:
    # Remainder S (seam item 5): the first unnamed cancel rejects a
    # pending tool-approval decision; a repeat while that rejected
    # decision is still current answers the same idempotent 200
    # (like the retained generation settlement and terminal plan
    # cancel) instead of 409, without repeating side effects --
    # including the auto-mode drain.
    async def run() -> None:
        agent = _CountingApprovalAgent()
        client = await _create_client(agent)
        try:
            session_id, headers, hub = await _seed_tool_continue_decision(
                client, status="pending", execution_mode="auto"
            )
            first = await client.post("/ui/api/chat/cancel", headers=headers)
            assert first.status == 200
            first_payload = await first.json()
            assert first_payload["cancelled"] is True
            assert first_payload["stream_id"] is None
            assert first_payload["run_stop"]["attempted"] is False
            assert first_payload["run_stop"]["reason"] == "no_bound_run"
            assert first_payload["run_stop"]["stream_id"] is None

            repeat = await client.post("/ui/api/chat/cancel", headers=headers)
            assert repeat.status == 200
            repeat_payload = await repeat.json()
            assert repeat_payload == first_payload

            decision = await hub.get_session_decision(session_id)
            assert decision is not None and decision["status"] == "rejected"
            assert agent.cancel_approval_calls == ["continuation-1"]
            assert agent.drain_calls == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_decision_branch_concurrent_double_cancel() -> None:
    # Two simultaneous unnamed cancels: the loser of the decision
    # transition (or the one reading the already-rejected decision)
    # gets the same idempotent 200, not 409; side effects run once.
    async def run() -> None:
        agent = _CountingApprovalAgent()
        client = await _create_client(agent)
        try:
            session_id, headers, hub = await _seed_tool_continue_decision(client, status="pending")
            responses = await asyncio.gather(
                client.post("/ui/api/chat/cancel", headers=headers),
                client.post("/ui/api/chat/cancel", headers=headers),
            )
            assert [response.status for response in responses] == [200, 200]
            payloads = [await response.json() for response in responses]
            assert all(payload["cancelled"] is True for payload in payloads)
            assert all(payload["stream_id"] is None for payload in payloads)
            decision = await hub.get_session_decision(session_id)
            assert decision is not None and decision["status"] == "rejected"
            assert agent.cancel_approval_calls == ["continuation-1"]
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_decision_branch_repeat_completes_failed_cleanup() -> None:
    # Codex P2 (#439): the decision transition lands in memory
    # before persistence and is not rolled back on a persist
    # failure, so a first cancel can leave a rejected decision
    # whose approval cleanup never ran. The repeat must complete
    # the cleanup before confirming cancelled -- rejected alone
    # is not proof -- and only then become side-effect-free.
    async def run() -> None:
        agent = _CountingApprovalAgent()
        client = await _create_client(agent)
        try:
            session_id, headers, hub = await _seed_tool_continue_decision(
                client, status="pending", execution_mode="auto"
            )
            real_transition = hub.transition_session_decision
            failed = False

            async def failing_transition(session, **kwargs):  # noqa: ANN001, ANN202
                nonlocal failed
                if not failed and kwargs.get("expected_status") == "pending":
                    failed = True
                    # In-memory state moved, persistence raised:
                    # exactly the UIHub no-rollback failure mode.
                    await hub.set_session_decision(session, kwargs["next_decision"])
                    raise RuntimeError("persist failed")
                return await real_transition(session, **kwargs)

            hub.transition_session_decision = failing_transition  # type: ignore[method-assign]
            first = await client.post("/ui/api/chat/cancel", headers=headers)
            assert first.status == 500
            decision = await hub.get_session_decision(session_id)
            assert decision is not None and decision["status"] == "rejected"
            assert agent.cancel_approval_calls == []
            assert agent.drain_calls == 0

            repeat = await client.post("/ui/api/chat/cancel", headers=headers)
            assert repeat.status == 200
            assert (await repeat.json())["cancelled"] is True
            assert agent.cancel_approval_calls == ["continuation-1"]
            assert agent.drain_calls == 1

            third = await client.post("/ui/api/chat/cancel", headers=headers)
            assert third.status == 200
            assert agent.cancel_approval_calls == ["continuation-1"]
            assert agent.drain_calls == 1
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("status", ["resolved", "expired"])
def test_chat_cancel_decision_branch_terminal_non_rejected_stays_409(status: str) -> None:
    # Only a rejected tool-approval decision is the idempotent
    # terminal state of a cancel; resolved/expired decisions were
    # never cancelled by this path and keep the 409.
    async def run() -> None:
        agent = _CountingApprovalAgent()
        client = await _create_client(agent)
        try:
            _session_id, headers, _hub = await _seed_tool_continue_decision(client, status=status)
            response = await client.post("/ui/api/chat/cancel", headers=headers)
            assert response.status == 409
            assert (await response.json())["error"]["code"] == "chat_generation_not_active"
            assert agent.cancel_approval_calls == []
            assert agent.drain_calls == 0
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_cancel_unreadable_expected_stream_id_refuses() -> None:
    # Fail-closed body parsing: a present but unreadable binding
    # never degrades to an unconditional cancel of the live
    # generation.
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status = await client.get("/ui/api/status")
            session_id = (await status.json())["session_id"]
            headers = {"X-Slavik-Session": session_id}
            registry = client.server.app["chat_cancellation_registry"]
            generation = await registry.start(session_id=session_id, stream_id="stream-live")
            for kwargs in (
                {"json": {"expected_stream_id": 42}},
                {"json": {"expected_stream_id": "  "}},
                {"json": {"expected_stream_id": None}},
                {"data": "not-json", "headers": {**headers, "Content-Type": "application/json"}},
            ):
                kwargs.setdefault("headers", headers)
                response = await client.post("/ui/api/chat/cancel", **kwargs)
                assert response.status == 400
                assert not generation.token.is_set()
            await registry.finish(generation)
        finally:
            await client.close()

    asyncio.run(run())


class _TerminalEvidenceBrain(Brain):
    supports_native_tools = True
    supports_streaming_tools = True

    def __init__(self, terminal: str) -> None:
        self.terminal = terminal
        self.started = threading.Event()
        self.provider_response = _FakeProviderResponse()
        self.calls = 0

    def generate(self, messages, config=None, tools=None):
        raise AssertionError("unexpected synchronous generation")

    def generate_stream_events(self, messages, config=None, tools=None, cancellation_token=None):
        self.calls += 1
        assert cancellation_token is not None
        with bind_cancellation_resource(cancellation_token, self.provider_response):
            if self.terminal == "pending":
                assert any(tool.name == "lookup" for tool in tools)
                yield ToolCallCompleted(call=ToolCall(id="pending", name="lookup", arguments={}))
            else:
                yield TextDelta(text="known completion")
            self.started.set()
            assert self.provider_response.closed.wait(timeout=5)
            assert cancellation_token.is_set()
            if self.terminal == "error":
                yield Error(message="provider failed", code="provider_network_error")
                yield Done(finish_reason="error")
            else:
                yield Done(finish_reason="stop")


class _TerminalEvidenceAgent(Agent):
    pass


@pytest.mark.parametrize("terminal", ["done", "error", "pending"])
def test_chat_cancel_preserves_terminal_evidence(tmp_path, monkeypatch, terminal: str) -> None:
    monkeypatch.chdir(tmp_path)
    brain = _TerminalEvidenceBrain(terminal)
    agent = _TerminalEvidenceAgent(
        brain=brain,
        main_config=ModelConfig(provider="local", model="local"),
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    executions = []
    agent.tool_registry.register(
        "lookup",
        lambda request: executions.append(request) or ToolResult.success({}),
        capability="read",
        description="Read lookup",
        parameters_schema={"type": "object"},
        chat_exposed=True,
    )

    async def run() -> None:
        client = await _create_client(agent)
        try:
            session_id, send_task = await _start_cancellable_send(client, brain)
            cancel_response = await asyncio.wait_for(_cancel_generation(client, session_id), 5)
            assert cancel_response.status == 200
            assert (await cancel_response.json())["cancelled"] is True
            send_response = await asyncio.wait_for(send_task, timeout=5)
            assert send_response.status == 200
            payload = await send_response.json()
            assert brain.calls == 1
            assert executions == []
            assert bool(payload.get("cancelled")) is (terminal == "pending")
            if terminal == "pending":
                assert payload.get("generation_error") is None
            elif terminal == "done":
                assert payload["generation_error"] is None
                assert payload["messages"][-1]["role"] == "assistant"
                assert payload["messages"][-1]["content"] == "known completion"
            else:
                assert payload["generation_error"]["code"] == "provider_network_error"
                assert "provider failed" in payload["messages"][-1]["content"]
        finally:
            await client.close()

    try:
        asyncio.run(run())
    finally:
        agent.close()
