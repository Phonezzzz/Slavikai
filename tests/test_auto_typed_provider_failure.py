from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.auto_preset import AutoPresetRunner
from core.run_outcome import TerminalReason
from llm.chatgpt_plan import ChatGPTPlanError
from llm.chatgpt_plan_brain import ChatGPTPlanBrain
from llm.types import ModelConfig
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
from server.ui_session_storage import InMemoryUISessionStorage
from shared.auto_models import AutoRunStatus
from shared.identity import principal_id_for_email
from tests.test_auto_preset import _PresetAgent
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.test_chatgpt_plan_route import Plan

PROVIDER = "chatgpt-plan-" + "a" * 32
OTHER_PROVIDER = "chatgpt-plan-" + "b" * 32
OWNER = principal_id_for_email("owner@example.com")
MEMBER = principal_id_for_email("member@example.com")
SECRET_DIAGNOSTIC = "private upstream error should not be echoed"


@pytest.mark.parametrize(
    ("code", "status", "typed_code", "lock", "stop"),
    [
        ("subscription_sharing_usage_limit_exceeded", 429, "quota_exhausted", True, False),
        ("subscription_sharing_usage_limit_exceeded", 401, None, False, False),
        ("subscription_sharing_usage_limit_exceeded", 429, "quota_exhausted", False, True),
        ("chatgpt_plan_admission", 429, "rate_limited", False, False),
        ("subscription_sharing_usage_unavailable", 503, "provider_unavailable", False, False),
        ("chatgpt_plan_interrupted", 502, "outcome_unknown", False, False),
        ("chatgpt_plan_interrupted", 502, "outcome_unknown", False, True),
    ],
)
def test_auto_http_projects_actual_loop_provider_failure(
    tmp_path: Path, monkeypatch, code, status, typed_code, lock, stop
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http_api.TRACE_LOG", tmp_path / "trace.log")
    monkeypatch.setattr("server.http_api.TOOL_CALLS_LOG", tmp_path / "tool_calls.log")
    monkeypatch.setenv("SLAVIK_CHATGPT_PLAN_LOCAL", "true")
    monkeypatch.setattr("server.http.app.ChatGPTPlan", lambda _directory: Plan())
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    calls = []

    def stream(**kwargs):
        calls.append(kwargs["payload"]["model"])
        if stop:
            assert kwargs["cancellation_token"] is not None
            kwargs["cancellation_token"].set()
        raise ChatGPTPlanError(code, SECRET_DIAGNOSTIC, status=status)
        yield  # pragma: no cover

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", stream)

    async def run():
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
                    "owner": VerifiedAccessClaims(email="owner@example.com"),
                    "member": VerifiedAccessClaims(email="member@example.com"),
                }
            ),
        )
        async with TestClient(TestServer(app)) as client:
            hub = app["ui_hub"]
            owner_headers = {"Cf-Access-Jwt-Assertion": "owner"}
            session = await client.post("/ui/api/sessions", headers=owner_headers)
            session_id = (await session.json())["session"]["session_id"]
            headers = dict(
                owner_headers,
                **{
                    "X-Slavik-Session": session_id,
                    "Origin": str(client.make_url("/").origin()),
                },
            )
            selected = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": PROVIDER, "model": "gpt-accessible"},
            )
            assert selected.status == 200
            workspace = app["managed_workspace_pool"].for_principal(OWNER).root
            await hub.set_workspace_root(session_id, str(workspace))
            mode = await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
            assert mode.status == 200, await mode.json()
            sent = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "Describe workspace"}
            )
            body = await sent.json()
            assert sent.status == 200, body
            assert calls == ["gpt-accessible"], body
            failure = body["generation_error"]
            assert failure is not None, body
            if typed_code is None:
                assert "typed_error" not in failure
            else:
                assert failure["typed_error"]["code"] == typed_code
                assert failure["typed_error"]["provider"] == PROVIDER
            assert SECRET_DIAGNOSTIC not in repr(body)
            assert (await hub.get_plan_quota_lock(OWNER, PROVIDER) is not None) == lock
            assert await hub.get_plan_quota_lock(OWNER, OTHER_PROVIDER) is None
            assert await hub.get_plan_quota_lock(MEMBER, PROVIDER) is None
            state = (await hub.get_session_workflow(session_id))["auto_state"]
            assert state["status"] == "failed_internal"
            if lock:
                blocked = await client.post(
                    "/ui/api/chat/send", headers=headers, json={"content": "Again"}
                )
                assert blocked.status == 409
                assert (await blocked.json())["error"]["code"] == "chatgpt_plan_quota_locked"
                assert calls == ["gpt-accessible"]

    asyncio.run(run())


def test_auto_unknown_sent_is_terminal_no_blind_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def stream(**kwargs):
        raise ChatGPTPlanError("chatgpt_plan_interrupted", SECRET_DIAGNOSTIC, status=502)
        yield  # pragma: no cover

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", stream)
    agent = _PresetAgent()
    agent.user_id = OWNER
    agent.main_config = ModelConfig(provider=PROVIDER, model="gpt-accessible")
    agent._brain = ChatGPTPlanBrain(Plan(), OWNER, agent.main_config)
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run("read only")
    assert outcome.status is AutoRunStatus.FAILED_INTERNAL
    assert outcome.canonical_outcome is not None
    assert outcome.canonical_outcome.terminal_reason is TerminalReason.FAILED
    assert outcome.provider_failure is not None
    assert outcome.provider_failure.outcome_unknown
    assert not outcome.provider_failure.retryable
    assert outcome.provider_failure.provider == PROVIDER
    assert any("Не повтор" in step for step in outcome.next_steps)
    assert SECRET_DIAGNOSTIC not in repr(outcome)
