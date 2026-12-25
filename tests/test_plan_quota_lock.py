"""Plan quota lock + owned-empty trace details (batch: avatar/plan/details).

Quota proof is producer-typed only: documented usage-limit code ->
quota_exhausted + principal-scoped lock; bare 429 admission and
usage_unavailable never lock; outcome_unknown never switches.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent_response import AgentResponse, LocalResponseOutcome, ResponseFailure
from core.tool_loop import AgentToolLoopResult
from llm.chatgpt_plan import ChatGPTPlan, ChatGPTPlanError
from llm.chatgpt_plan_brain import ChatGPTPlanBrain
from llm.stream_model import Error
from llm.types import LLMResult, ModelConfig
from server.http.app import create_app
from server.http.common.plan_quota import (
    bounded_typed_error_payload,
    is_plan_quota_proof,
    proven_provider_success,
    record_plan_quota_outcome,
)
from server.http.common.request_identity import VerifiedAccessClaims
from server.http.handlers.ui_chat import handle_ui_approval_continue
from server.ui_hub import UIHub
from server.ui_session_storage import InMemoryUISessionStorage, SQLiteUISessionStorage
from shared.identity import principal_id_for_email
from shared.models import LLMMessage
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.test_chatgpt_plan_route import Plan

PROVIDER = "chatgpt-plan-" + "a" * 32
OWNER_PID = principal_id_for_email("owner@example.com")
MEMBER_PID = principal_id_for_email("member@example.com")
OWNER = {"Cf-Access-Jwt-Assertion": "owner"}
MEMBER = {"Cf-Access-Jwt-Assertion": "member"}


class _RaisingPlan:
    def __init__(self, exc: ChatGPTPlanError) -> None:
        self._exc = exc

    def access(self, principal, provider):
        raise self._exc

    def validate_grant(self, principal, provider):
        raise self._exc


@pytest.mark.parametrize(
    ("code", "status", "typed"),
    [
        ("subscription_sharing_usage_limit_exceeded", 429, "quota_exhausted"),
        ("chatgpt_plan_admission", 429, "rate_limited"),
        ("subscription_sharing_usage_unavailable", 503, "provider_unavailable"),
        ("chatgpt_plan_protocol", None, "outcome_unknown"),
    ],
)
def test_plan_brain_stream_error_is_producer_typed(code, status, typed) -> None:
    config = ModelConfig(provider=PROVIDER, model="synthetic-gpt")
    brain = ChatGPTPlanBrain(
        cast(ChatGPTPlan, _RaisingPlan(ChatGPTPlanError(code, "x", status=status))),
        "email:owner@example.com",
        config,
    )
    events = list(brain.generate_stream_events([LLMMessage("user", "Ping")], config=config))
    errors = [event for event in events if isinstance(event, Error)]
    assert len(errors) == 1
    assert errors[0].code == code  # raw code preserved
    assert errors[0].typed_error is not None
    assert errors[0].typed_error["code"] == typed


def test_quota_lock_storage_principal_isolation_and_persistence(tmp_path: Path) -> None:
    memory = InMemoryUISessionStorage()
    memory.set_plan_quota_lock(OWNER_PID, PROVIDER, "2026-12-25T00:00:00+00:00")
    assert memory.get_plan_quota_lock(OWNER_PID, PROVIDER) is not None
    assert memory.get_plan_quota_lock(MEMBER_PID, PROVIDER) is None
    assert memory.get_plan_quota_lock(OWNER_PID, "chatgpt-plan-" + "b" * 32) is None
    memory.clear_plan_quota_lock(MEMBER_PID, PROVIDER)
    assert memory.get_plan_quota_lock(OWNER_PID, PROVIDER) is not None

    db = tmp_path / "ui_sessions.db"
    sqlite = SQLiteUISessionStorage(db)
    sqlite.set_plan_quota_lock(OWNER_PID, PROVIDER, "2026-12-25T00:00:00+00:00")
    # Reload (restart): the lock survives, still principal-scoped.
    reloaded = SQLiteUISessionStorage(db)
    assert reloaded.get_plan_quota_lock(OWNER_PID, PROVIDER) is not None
    assert reloaded.get_plan_quota_lock(MEMBER_PID, PROVIDER) is None
    reloaded.clear_plan_quota_lock(OWNER_PID, PROVIDER)
    assert SQLiteUISessionStorage(db).get_plan_quota_lock(OWNER_PID, PROVIDER) is None


def test_quota_lock_blocks_set_model_and_owned_empty_trace_is_neutral(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http_api.TRACE_LOG", tmp_path / "trace.log")
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tmp_path / "tool_calls.log")
    monkeypatch.setenv("SLAVIK_CHATGPT_PLAN_LOCAL", "true")
    monkeypatch.setattr("server.http.app.ChatGPTPlan", lambda _directory: Plan())
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)

    async def run() -> None:
        app = create_app(
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="test-token",
                browser_auth_mode="cloudflare",
                cloudflare_access_issuer="https://example.cloudflareaccess.com",
                cloudflare_access_aud="test",
                owner_email="owner@example.com",
            ),
            cloudflare_access_verifier=StubAccessVerifier(
                {
                    who: VerifiedAccessClaims(email=who + "@example.com")
                    for who in ["owner", "member"]
                }
            ),
        )
        async with TestClient(TestServer(app)) as client:
            hub = app["ui_hub"]
            origin = str(client.make_url("/").origin())
            session = await client.post("/ui/api/sessions", headers=OWNER)
            session_id = (await session.json())["session"]["session_id"]
            headers = {**OWNER, "X-Slavik-Session": session_id, "Origin": origin}

            # Owned trace whose diagnostics rotated away: 200 empty,
            # foreign reader still 404 (no oracle).
            await hub.append_message(
                session_id,
                hub.create_message(role="assistant", content="hi", trace_id="rotated-trace"),
            )
            for path, key in (
                ("/ui/api/trace/rotated-trace", "events"),
                ("/ui/api/tool-calls/rotated-trace", "tool_calls"),
            ):
                own = await client.get(path, headers=OWNER)
                assert own.status == 200, path
                assert (await own.json())[key] == []
                foreign = await client.get(path, headers=MEMBER)
                assert foreign.status == 404, path

            # Lock set for owner only: set-model bypassing the
            # picker is refused typed; member unaffected at storage
            # level (member has no plan access at all here).
            await hub.set_plan_quota_lock(OWNER_PID, PROVIDER)
            assert await hub.get_plan_quota_lock(MEMBER_PID, PROVIDER) is None
            models = await client.get(f"/ui/api/models?provider={PROVIDER}", headers=OWNER)
            assert (await models.json())["providers"][0]["quota_locked"] is True
            refused = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": PROVIDER, "model": "gpt-accessible"},
            )
            assert refused.status == 409
            body = await refused.json()
            assert body["error"]["code"] == "chatgpt_plan_quota_locked"
            assert body["error"]["details"]["typed_error"]["code"] == "quota_exhausted"

            # Manual unlock (user decision after Usage check), then
            # explicit selection works again. No auto-switch happened.
            cleared = await client.post(
                "/ui/api/plan-quota-lock/clear",
                headers={**OWNER, "Origin": origin},
                json={"provider": PROVIDER},
            )
            assert cleared.status == 200
            assert (await cleared.json())["quota_locked"] is False
            select = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": PROVIDER, "model": "gpt-accessible"},
            )
            assert select.status == 200

    asyncio.run(run())


# --- Fix batch: preflight, proof bounds, proven-success clear ------


QUOTA_PROOF = {
    "code": "quota_exhausted",
    "provider": "chatgpt-plan",
    "retryable": False,
    "dispatch_state": "responded",
    "outcome_unknown": False,
    "status_code": 429,
    "provider_error_code": "subscription_sharing_usage_limit_exceeded",
}


def test_typed_error_payload_is_bounded() -> None:
    payload = bounded_typed_error_payload(
        {
            **QUOTA_PROOF,
            "unknown_key": "dropped",
            "provider": "x" * 300,
            "retry_after_seconds": math.inf,
            "status_code": 10**30,
        }
    )
    assert payload is not None
    assert "unknown_key" not in payload
    assert "provider" not in payload  # overlong dropped, never truncated
    assert "retry_after_seconds" not in payload  # non-finite dropped
    assert "status_code" not in payload  # unbounded int dropped
    assert bounded_typed_error_payload(
        {"code": "quota_exhausted", "retry_after_seconds": math.nan}
    ) == {"code": "quota_exhausted"}
    assert bounded_typed_error_payload({"code": "x" * 100}) is None
    assert bounded_typed_error_payload({"code": "Quota Exhausted!"}) is None
    assert bounded_typed_error_payload({"code": "quota_éxhausted"}) is None
    assert bounded_typed_error_payload({"code": 429}) is None
    assert bounded_typed_error_payload("quota_exhausted") is None
    # bool is not int: retryable stays bool, status_code bool is kept
    # only as the bool it is (exact-type filter).
    bounded = bounded_typed_error_payload({"code": "rate_limited", "retryable": True})
    assert bounded == {"code": "rate_limited", "retryable": True}


@pytest.mark.parametrize(
    "typed",
    [
        {**QUOTA_PROOF, "code": "rate_limited"},
        {**QUOTA_PROOF, "provider_error_code": "subscription_sharing_usage_unavailable"},
        {**QUOTA_PROOF, "provider_error_code": None},
        {**QUOTA_PROOF, "outcome_unknown": True},
        {**QUOTA_PROOF, "dispatch_state": "unknown_sent"},
        {**QUOTA_PROOF, "retryable": True},
        {**QUOTA_PROOF, "provider": "openrouter"},  # fallback proof
        {"code": "quota_exhausted", "provider": PROVIDER},  # bare claim
        None,
        "quota_exhausted",
    ],
)
def test_only_producer_proven_quota_sets_lock(typed) -> None:
    assert is_plan_quota_proof(typed, PROVIDER) is False


def test_quota_proof_accepts_generic_and_exact_provider() -> None:
    assert is_plan_quota_proof(QUOTA_PROOF, PROVIDER) is True
    assert is_plan_quota_proof({**QUOTA_PROOF, "provider": PROVIDER}, PROVIDER) is True
    assert is_plan_quota_proof(QUOTA_PROOF, "openrouter") is False


def test_proven_provider_success_excludes_local_cancel_and_failure() -> None:
    assert proven_provider_success(AgentResponse("ok", runtime_result=LLMResult("ok")))
    clean_loop = AgentToolLoopResult(text="ok", messages=[], iterations=1)
    assert proven_provider_success(AgentResponse("ok", runtime_result=clean_loop))
    assert not proven_provider_success(
        AgentResponse("ok", runtime_result=LLMResult("ok")), cancelled=True
    )
    assert not proven_provider_success(
        AgentResponse("local", runtime_result=LocalResponseOutcome("memory"))
    )
    assert not proven_provider_success(AgentResponse("none"))
    assert not proven_provider_success(
        AgentResponse(
            "err",
            runtime_result=LLMResult("err"),
            failure=ResponseFailure("provider_model_error", "err"),
        )
    )
    cancelled_loop = AgentToolLoopResult(text="", messages=[], iterations=1, cancelled=True)
    assert not proven_provider_success(AgentResponse("", runtime_result=cancelled_loop))
    error_loop = AgentToolLoopResult(text="", messages=[], iterations=1, error="boom")
    assert not proven_provider_success(AgentResponse("", runtime_result=error_loop))
    typed_loop = AgentToolLoopResult(
        text="", messages=[], iterations=1, typed_error={"code": "quota_exhausted"}
    )
    assert not proven_provider_success(AgentResponse("", runtime_result=typed_loop))


def test_record_outcome_set_clear_and_noop() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        # Fallback-attributed proof and unproven success touch nothing.
        assert (
            await record_plan_quota_outcome(
                hub,
                OWNER_PID,
                PROVIDER,
                typed_error={**QUOTA_PROOF, "provider": "openrouter"},
            )
            is None
        )
        assert await hub.get_plan_quota_lock(OWNER_PID, PROVIDER) is None
        assert await record_plan_quota_outcome(hub, OWNER_PID, PROVIDER) is None
        # Proof sets for this principal only.
        assert (
            await record_plan_quota_outcome(hub, OWNER_PID, PROVIDER, typed_error=QUOTA_PROOF)
            == "locked"
        )
        assert await hub.get_plan_quota_lock(OWNER_PID, PROVIDER) is not None
        assert await hub.get_plan_quota_lock(MEMBER_PID, PROVIDER) is None
        # Proven success clears the same principal+provider only.
        await hub.set_plan_quota_lock(MEMBER_PID, PROVIDER)
        assert (
            await record_plan_quota_outcome(hub, OWNER_PID, PROVIDER, proven_success=True)
            == "cleared"
        )
        assert await hub.get_plan_quota_lock(OWNER_PID, PROVIDER) is None
        assert await hub.get_plan_quota_lock(MEMBER_PID, PROVIDER) is not None

    asyncio.run(run())


def test_read_only_hub_never_mutates_quota_lock() -> None:
    async def run() -> None:
        storage = InMemoryUISessionStorage()
        storage.set_plan_quota_lock(OWNER_PID, PROVIDER, "2026-12-25T00:00:00+00:00")
        read_only = UIHub(storage=storage, read_only=True)
        await read_only.clear_plan_quota_lock(OWNER_PID, PROVIDER)
        assert await read_only.get_plan_quota_lock(OWNER_PID, PROVIDER) is not None
        other = "chatgpt-plan-" + "b" * 32
        await read_only.set_plan_quota_lock(OWNER_PID, other)
        assert await read_only.get_plan_quota_lock(OWNER_PID, other) is None

    asyncio.run(run())


def test_approval_continue_preflight_refuses_locked_plan() -> None:
    async def run() -> None:
        hub = UIHub(storage=InMemoryUISessionStorage())
        session_id = await hub.create_session(OWNER_PID)
        await hub.set_session_model(session_id, PROVIDER, "gpt-accessible", principal_id=OWNER_PID)
        message = hub.create_message(role="user", content="do it")
        await hub.append_message(session_id, message, principal_id=OWNER_PID)
        await hub.set_plan_quota_lock(OWNER_PID, PROVIDER)
        request = SimpleNamespace(app={"ui_hub": hub}, get=lambda key, default=None: default)
        result = await handle_ui_approval_continue(
            cast(object, request),  # type: ignore[arg-type]
            session_id=session_id,
            resume_payload={
                "continuation_id": "cont-1",
                "user_message_id": message["message_id"],
                "execution_mode": "ask",
                "selected_model_snapshot": {"provider": PROVIDER, "model": "gpt-accessible"},
            },
            principal_id=OWNER_PID,
        )
        assert result["ok"] is False
        assert result["error"] == "chatgpt_plan_quota_locked"
        assert result["resume_started"] is False
        details = cast(dict, result["details"])
        assert details["typed_error"]["code"] == "quota_exhausted"
        assert details["provider"] == PROVIDER

    asyncio.run(run())


def test_send_preflight_set_and_success_clear(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http_api.TRACE_LOG", tmp_path / "trace.log")
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tmp_path / "tool_calls.log")
    monkeypatch.setenv("SLAVIK_CHATGPT_PLAN_LOCAL", "true")
    monkeypatch.setattr("server.http.app.ChatGPTPlan", lambda _directory: Plan())
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    storage = InMemoryUISessionStorage()
    calls: list[str] = []
    mode = {"kind": "quota"}

    def stream(**kwargs: object):
        calls.append(mode["kind"])
        if mode["kind"] == "quota":
            raise ChatGPTPlanError("subscription_sharing_usage_limit_exceeded", "limit", status=429)
            yield  # pragma: no cover - generator marker
        # A concurrent generation set the lock while this one ran;
        # its proven success must clear the same principal+provider.
        storage.set_plan_quota_lock(OWNER_PID, PROVIDER, "2026-12-26T00:00:00+00:00")
        event = {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong"}],
                    }
                ],
            },
        }
        yield "data: " + json.dumps(event)
        yield ""

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", stream)

    async def run() -> None:
        app = create_app(
            ui_storage=storage,
            auth_config=HttpAuthConfig(
                api_token="test-token",
                browser_auth_mode="cloudflare",
                cloudflare_access_issuer="https://example.cloudflareaccess.com",
                cloudflare_access_aud="test",
                owner_email="owner@example.com",
            ),
            cloudflare_access_verifier=StubAccessVerifier(
                {
                    who: VerifiedAccessClaims(email=who + "@example.com")
                    for who in ["owner", "member"]
                }
            ),
        )
        async with TestClient(TestServer(app)) as client:
            hub = app["ui_hub"]
            origin = str(client.make_url("/").origin())
            session = await client.post("/ui/api/sessions", headers=OWNER)
            session_id = (await session.json())["session"]["session_id"]
            headers = {**OWNER, "X-Slavik-Session": session_id, "Origin": origin}
            select = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": PROVIDER, "model": "gpt-accessible"},
            )
            assert select.status == 200

            # Quota proof on the send path sets the lock.
            sent = await client.post("/ui/api/chat/send", headers=headers, json={"content": "Ping"})
            assert sent.status == 200
            assert calls == ["quota"]
            assert await hub.get_plan_quota_lock(OWNER_PID, PROVIDER) is not None

            # Preflight: locked plan refuses typed, provider not
            # dispatched again.
            locked_headers = {**headers, "Idempotency-Key": "quota-preflight-1"}
            refused = await client.post(
                "/ui/api/chat/send", headers=locked_headers, json={"content": "Again"}
            )
            assert refused.status == 409
            body = await refused.json()
            assert body["error"]["code"] == "chatgpt_plan_quota_locked"
            assert body["error"]["details"]["typed_error"]["code"] == "quota_exhausted"
            assert calls == ["quota"]

            # Project generation shares the preflight;
            # github_import never dispatches the plan
            # provider and is not quota-blocked.
            project = await client.post(
                "/ui/api/tools/project",
                headers=headers,
                json={"command": "find", "args": "x"},
            )
            assert project.status == 409
            assert (await project.json())["error"]["code"] == "chatgpt_plan_quota_locked"
            github = await client.post(
                "/ui/api/tools/project",
                headers=headers,
                json={"command": "github_import", "args": "not a url"},
            )
            assert github.status != 409 or (
                (await github.json())["error"]["code"] != "chatgpt_plan_quota_locked"
            )
            assert calls == ["quota"]

            # Manual unlock, then the same idempotency key executes
            # (preflight aborted it) and proven success clears a lock
            # set concurrently during the generation.
            await hub.clear_plan_quota_lock(OWNER_PID, PROVIDER)
            mode["kind"] = "success"
            retried = await client.post(
                "/ui/api/chat/send", headers=locked_headers, json={"content": "Again"}
            )
            assert retried.status == 200
            assert calls == ["quota", "success"]
            assert await hub.get_plan_quota_lock(OWNER_PID, PROVIDER) is None

    asyncio.run(run())
