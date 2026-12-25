"""Plan quota lock + owned-empty trace details (batch: avatar/plan/details).

Quota proof is producer-typed only: documented usage-limit code ->
quota_exhausted + principal-scoped lock; bare 429 admission and
usage_unavailable never lock; outcome_unknown never switches.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from llm.chatgpt_plan import ChatGPTPlan, ChatGPTPlanError
from llm.chatgpt_plan_brain import ChatGPTPlanBrain
from llm.stream_model import Error
from llm.types import ModelConfig
from server.http.app import create_app
from server.http.common.request_identity import VerifiedAccessClaims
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
