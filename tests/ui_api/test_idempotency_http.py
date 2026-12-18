from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio

from core.agent_response import AgentResponse, ResponseProduced
from llm.stream_model import Done, TextDelta
from server.http.common.idempotency import IdempotencyStore

from .fakes import *


class _CountingAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def respond_stream(self, messages, cancellation_token=None, **kwargs):
        del messages, cancellation_token, kwargs
        self.calls += 1
        text = f"response-{self.calls}"
        yield TextDelta(text=text)
        yield ResponseProduced(AgentResponse(text))
        yield Done()


def test_chat_send_capacity_refusal_does_not_execute() -> None:
    async def run() -> None:
        agent = _CountingAgent()
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session_id)
            store = IdempotencyStore(max_entries=1)
            state, _ = await store.begin(
                endpoint="ui.chat.send",
                session_id="other-session",
                key="occupying-key",
                fingerprint="f",
            )
            assert state == "execute"
            client.app["idempotency_store"] = store
            response = await client.post(
                "/ui/api/chat/send",
                json={"content": "must not run"},
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "new-attempt",
                },
            )
            assert response.status == 503
            payload = await response.json()
            assert payload["error"]["code"] == "idempotency_capacity_exceeded"
            assert agent.calls == 0
            assert await client.app["ui_hub"].get_messages(session_id, lane="chat") == []
        finally:
            await client.close()

    asyncio.run(run())


def test_chat_send_long_keys_are_distinct_attempts() -> None:
    async def run() -> None:
        agent = _CountingAgent()
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session_id)
            prefix = "k" * 128
            headers = {"X-Slavik-Session": session_id}
            first = await client.post(
                "/ui/api/chat/send",
                json={"content": "same content"},
                headers={**headers, "Idempotency-Key": prefix + "-first"},
            )
            assert first.status == 200, await first.text()
            # Same content, different long key sharing the 128-char
            # prefix: a new attempt that executes, not a replay.
            second = await client.post(
                "/ui/api/chat/send",
                json={"content": "same content"},
                headers={**headers, "Idempotency-Key": prefix + "-second"},
            )
            assert second.status == 200, await second.text()
            assert agent.calls == 2
            # The exact same long key replays without executing again.
            replay = await client.post(
                "/ui/api/chat/send",
                json={"content": "same content"},
                headers={**headers, "Idempotency-Key": prefix + "-first"},
            )
            assert replay.status == 200, await replay.text()
            assert agent.calls == 2
        finally:
            await client.close()

    asyncio.run(run())
