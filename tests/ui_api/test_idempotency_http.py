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


def _admit_legacy_run(client, session_id: str, principal: str, endpoint: str, legacy_key: str):
    import hashlib
    import json

    from shared.task_run import RunScope

    durable = hashlib.sha256(json.dumps([endpoint, session_id, legacy_key]).encode()).hexdigest()
    client.app["task_run_store"].admit(
        RunScope(principal, session_id),
        request_key=durable,
        goal="pre-upgrade attempt",
        mode="ask",
        request_fingerprint="a" * 64,
        require_new=True,
    )


def test_ui_send_refuses_against_pre_upgrade_legacy_run() -> None:
    async def run() -> None:
        agent = _CountingAgent()
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session_id)
            principal = await client.app["ui_hub"].get_session_principal_id(session_id)
            prefix = "k" * 128
            _admit_legacy_run(client, session_id, principal, "ui.chat.send", prefix)
            response = await client.post(
                "/ui/api/chat/send",
                json={"content": "retry after upgrade"},
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": prefix + "-attempt",
                },
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "idempotency_key_reused"
            assert agent.calls == 0
        finally:
            await client.close()

    asyncio.run(run())


def test_v1_chat_refuses_against_pre_upgrade_legacy_run() -> None:
    async def run() -> None:
        agent = _CountingAgent()
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session_id)
            principal = await client.app["ui_hub"].get_session_principal_id(session_id)
            prefix = "k" * 128
            _admit_legacy_run(client, session_id, principal, "/v1/chat/completions", prefix)
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slavik",
                    "messages": [{"role": "user", "content": "retry after upgrade"}],
                    "slavik_meta": {"runtime_mode": "ask"},
                },
                headers={
                    "X-Slavik-Session": session_id,
                    "Authorization": f"Bearer {TEST_API_TOKEN}",
                    "Idempotency-Key": prefix + "-attempt",
                },
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "idempotency_key_reused"
            assert agent.calls == 0
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_send_refuses_against_pre_upgrade_literal_hashed_format_run() -> None:
    async def run() -> None:
        agent = _CountingAgent()
        client = await _create_client(agent)
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session_id)
            principal = await client.app["ui_hub"].get_session_principal_id(session_id)
            # A short literal key in the reserved hashed form also
            # changed identity at the upgrade; its pre-upgrade run
            # carries the literal form as the legacy identity.
            literal_key = "sha256:" + "b" * 64
            _admit_legacy_run(client, session_id, principal, "ui.chat.send", literal_key)
            response = await client.post(
                "/ui/api/chat/send",
                json={"content": "retry after upgrade"},
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": literal_key,
                },
            )
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "idempotency_key_reused"
            assert agent.calls == 0
        finally:
            await client.close()

    asyncio.run(run())
