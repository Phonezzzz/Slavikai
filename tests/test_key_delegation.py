"""ADR-0007 provider key delegation gates.

The owner's provider key (env, saved, or embedded in the persisted
model config) is usable by the owner principal only. Member and
automation principals need an explicit bounded grant (principal +
provider + purpose + expiry); without one the refusal is explicit
(403 ``provider_key_delegation_required``), happens before Run
admission, and never carries the secret or a key-presence signal.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent_response import AgentResponse
from core.agent_tools import AgentToolsMixin, credential_fingerprint
from core.decision.memory_save import build_memory_save_packet
from llm.deepseek_brain import DeepSeekBrain
from llm.types import LLMMessage, ModelConfig
from memory.vector_index import VectorIndex
from server.agent_provider import ScopedAgentProvider
from server.http.app import create_app
from server.http.common import ui_settings
from server.http.common.key_delegation import (
    KeyAccessContext,
    ProviderKeyDelegation,
    ProviderKeyDelegationRequired,
)
from server.http.common.request_identity import VerifiedAccessClaims
from server.ui_session_storage import InMemoryUISessionStorage
from shared.identity import principal_id_for_email
from shared.models import ToolResult
from tests.test_cloudflare_access import StubAccessVerifier
from tests.ui_api.fakes import DummyAgent

OWNER = {"Cf-Access-Jwt-Assertion": "owner"}
MEMBER = {"Cf-Access-Jwt-Assertion": "member"}
API_BEARER = {"Authorization": "Bearer api-test-token"}
OWNER_PRINCIPAL = principal_id_for_email("owner@example.com")
MEMBER_PRINCIPAL = principal_id_for_email("member@example.com")
FIXTURE_KEY = "owner-fixture-key-not-a-real-secret"


def _grant(**overrides: object) -> ProviderKeyDelegation:
    values: dict[str, object] = {
        "delegation_id": "grant-1",
        "owner_principal_id": OWNER_PRINCIPAL,
        "principal_id": MEMBER_PRINCIPAL,
        "provider": "deepseek",
        "purpose": "chat",
        "expires_at": datetime.now(UTC) + timedelta(hours=1),
    }
    values.update(overrides)
    return ProviderKeyDelegation(**values)  # type: ignore[arg-type]


def _access(principal_id: str, grants: tuple[ProviderKeyDelegation, ...] = ()) -> KeyAccessContext:
    return KeyAccessContext(
        principal_id=principal_id,
        owner_principal_id=OWNER_PRINCIPAL,
        delegations=grants,
    )


def test_resolver_owner_only_without_delegation(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    empty_keys = tmp_path / "api_keys.json"

    assert (
        ui_settings._resolve_provider_api_key(
            "deepseek", access=_access(OWNER_PRINCIPAL), api_keys_path=empty_keys
        )
        == FIXTURE_KEY
    )
    for principal in (MEMBER_PRINCIPAL, "principal_automation"):
        with pytest.raises(ProviderKeyDelegationRequired) as excinfo:
            ui_settings._resolve_provider_api_key(
                "deepseek", access=_access(principal), api_keys_path=empty_keys
            )
        assert excinfo.value.code == "provider_key_delegation_required"
        assert FIXTURE_KEY not in str(excinfo.value)
        assert principal not in str(excinfo.value)


def test_resolver_refusal_does_not_oracle_key_presence(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    empty_keys = tmp_path / "api_keys.json"

    # No key configured at all: the member refusal is identical, the
    # owner simply resolves to no key.
    with pytest.raises(ProviderKeyDelegationRequired):
        ui_settings._resolve_provider_api_key(
            "deepseek", access=_access(MEMBER_PRINCIPAL), api_keys_path=empty_keys
        )
    assert (
        ui_settings._resolve_provider_api_key(
            "deepseek", access=_access(OWNER_PRINCIPAL), api_keys_path=empty_keys
        )
        is None
    )


def test_delegation_is_bounded_by_principal_provider_purpose_and_expiry(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    empty_keys = tmp_path / "api_keys.json"

    assert (
        ui_settings._resolve_provider_api_key(
            "deepseek",
            access=_access(MEMBER_PRINCIPAL, (_grant(),)),
            api_keys_path=empty_keys,
        )
        == FIXTURE_KEY
    )
    denied_grants = [
        _grant(principal_id="principal_someone_else"),
        _grant(provider="openrouter"),
        _grant(purpose="catalog"),
        _grant(expires_at=datetime.now(UTC) - timedelta(minutes=1)),
        _grant(revoked=True),
        _grant(owner_principal_id="principal_other_owner"),
    ]
    for grant in denied_grants:
        with pytest.raises(ProviderKeyDelegationRequired):
            ui_settings._resolve_provider_api_key(
                "deepseek",
                access=_access(MEMBER_PRINCIPAL, (grant,)),
                api_keys_path=empty_keys,
            )
    # A chat grant does not authorize catalog use of the same key.
    with pytest.raises(ProviderKeyDelegationRequired):
        ui_settings._resolve_provider_api_key(
            "deepseek",
            access=_access(MEMBER_PRINCIPAL, (_grant(),)),
            purpose="catalog",
            api_keys_path=empty_keys,
        )


def test_local_and_embedded_keys(monkeypatch, tmp_path: Path) -> None:
    empty_keys = tmp_path / "api_keys.json"
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    # No local credential exists: nothing to delegate.
    assert (
        ui_settings._resolve_provider_api_key(
            "local", access=_access(MEMBER_PRINCIPAL), api_keys_path=empty_keys
        )
        is None
    )
    # A configured local key is an owner credential like any other.
    monkeypatch.setenv("LOCAL_LLM_API_KEY", FIXTURE_KEY)
    with pytest.raises(ProviderKeyDelegationRequired):
        ui_settings._resolve_provider_api_key(
            "local", access=_access(MEMBER_PRINCIPAL), api_keys_path=empty_keys
        )
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    # A key embedded in the persisted model config cannot bypass the
    # resolver through the brain's config fallback.
    with pytest.raises(ProviderKeyDelegationRequired):
        ui_settings._resolve_provider_api_key(
            "ollama",
            access=_access(MEMBER_PRINCIPAL),
            embedded_api_key=FIXTURE_KEY,
            api_keys_path=empty_keys,
        )
    assert (
        ui_settings._resolve_provider_api_key(
            "ollama",
            access=_access(OWNER_PRINCIPAL),
            embedded_api_key=FIXTURE_KEY,
            api_keys_path=empty_keys,
        )
        == FIXTURE_KEY
    )


def test_grant_with_unenforceable_request_limit_is_rejected() -> None:
    # DOT P2: a limit the seam cannot count must not be accepted as
    # if it bounded the grant.
    with pytest.raises(ValueError, match="max_requests"):
        _grant(max_requests=10)


def test_grant_requires_timezone_aware_expiry() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        _grant(expires_at=datetime.now())  # noqa: DTZ005 - naive on purpose


def test_catalog_fetch_without_delegation_never_uses_key(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    calls: list[object] = []

    def _unexpected_get(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        raise AssertionError("catalog egress must not happen without delegation")

    monkeypatch.setattr(ui_settings.requests, "get", _unexpected_get)
    models, error = ui_settings._fetch_provider_models(
        "deepseek",
        access=_access(MEMBER_PRINCIPAL),
        api_keys_path=tmp_path / "api_keys.json",
    )
    assert models == []
    assert error is not None and "делегирования" in error
    assert FIXTURE_KEY not in error
    assert calls == []


class _RecordingAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.configured_keys: list[str | None] = []
        self.configured_raw_keys: list[str | None] = []

    def reconfigure_models(
        self, main_config, main_api_key=None, *, persist=True, main_api_key_provider=None
    ):
        del main_config, persist
        self.configured_raw_keys.append(main_api_key)
        # The long-lived Agent holds a bounded handle, not the raw
        # key; resolving it here proves the grant at configure time.
        self.configured_keys.append(
            main_api_key_provider() if main_api_key_provider is not None else main_api_key
        )


async def _start(
    monkeypatch,
    tmp_path: Path,
    agent: _RecordingAgent,
    *,
    delegations: tuple[ProviderKeyDelegation, ...] = (),
) -> tuple[TestClient, list[object]]:
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    monkeypatch.setenv("SLAVIK_ADMIN_TOKEN", "admin-test-token")
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    app = create_app(
        agent=DummyAgent(),
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token="api-test-token",
            browser_auth_mode="cloudflare",
            cloudflare_access_issuer="https://example.cloudflareaccess.com",
            cloudflare_access_aud="test",
            owner_email="owner@example.com",
        ),
        cloudflare_access_verifier=StubAccessVerifier(
            {who: VerifiedAccessClaims(email=who + "@example.com") for who in ["owner", "member"]}
        ),
        provider_key_delegations=delegations,
    )
    factory_scopes: list[object] = []

    def _factory(scope, _config):
        factory_scopes.append(scope)
        return agent

    app["agent_provider"] = ScopedAgentProvider(factory=_factory)
    await app["runtime_model_state"].set_global_main(
        ModelConfig(provider="deepseek", model="deepseek-chat")
    )
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, factory_scopes


def test_member_and_automation_chat_refused_without_delegation(monkeypatch, tmp_path) -> None:
    agent = _RecordingAgent()

    async def run() -> None:
        client, factory_scopes = await _start(monkeypatch, tmp_path, agent)
        try:
            hub = client.app["ui_hub"]
            member_session = await hub.create_session(MEMBER_PRINCIPAL)
            member = await client.post(
                "/ui/api/chat/send",
                headers={**MEMBER, "X-Slavik-Session": member_session},
                json={"content": "hi"},
            )
            assert member.status == 403
            member_payload = await member.json()
            assert member_payload["error"]["code"] == "provider_key_delegation_required"
            assert FIXTURE_KEY not in json.dumps(member_payload)
            # Refused before the scoped agent was even constructed.
            assert factory_scopes == []
            assert agent.configured_keys == []

            automation = await client.post(
                "/v1/chat/completions",
                headers=API_BEARER,
                json={"model": "slavik", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert automation.status == 403
            automation_payload = await automation.json()
            assert automation_payload["error"]["code"] == "provider_key_delegation_required"
            assert FIXTURE_KEY not in json.dumps(automation_payload)
            # No Run was admitted for the refused automation call.
            run_db = client.app["task_run_store"].path
            with sqlite3.connect(run_db) as conn:
                (run_count,) = conn.execute("SELECT COUNT(*) FROM task_runs").fetchone()
            assert run_count == 0

            # A foreign session keeps its anti-oracle 404, not a
            # delegation answer that would confirm the session/model.
            owner_session = await hub.create_session(OWNER_PRINCIPAL)
            foreign = await client.post(
                "/v1/chat/completions",
                headers={**API_BEARER, "X-Slavik-Session": owner_session},
                json={"model": "slavik", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert foreign.status == 404
            assert (await foreign.json())["error"]["code"] == "session_not_found"

            # Catalog use is gated too, with a sanitized row error.
            catalog = await client.get("/ui/api/models?provider=deepseek&strict=1", headers=MEMBER)
            assert catalog.status == 200
            rows = (await catalog.json())["providers"]
            assert rows[0]["models"] == []
            assert rows[0]["error"] == "Каталог провайдера недоступен."
            assert FIXTURE_KEY not in json.dumps(rows)

            # The owner path is unchanged.
            owner = await client.post(
                "/ui/api/chat/send",
                headers={**OWNER, "X-Slavik-Session": owner_session},
                json={"content": "hi"},
            )
            assert owner.status == 200
            assert FIXTURE_KEY in agent.configured_keys
            assert FIXTURE_KEY not in agent.configured_raw_keys
            assert FIXTURE_KEY not in json.dumps(await owner.json())
        finally:
            await client.close()

    asyncio.run(run())


def test_delegated_member_chat_works_within_grant_scope(monkeypatch, tmp_path) -> None:
    agent = _RecordingAgent()

    async def run() -> None:
        client, _scopes = await _start(monkeypatch, tmp_path, agent, delegations=(_grant(),))
        try:
            hub = client.app["ui_hub"]
            member_session = await hub.create_session(MEMBER_PRINCIPAL)
            member = await client.post(
                "/ui/api/chat/send",
                headers={**MEMBER, "X-Slavik-Session": member_session},
                json={"content": "hi"},
            )
            assert member.status == 200
            assert FIXTURE_KEY in agent.configured_keys
            assert FIXTURE_KEY not in agent.configured_raw_keys
            assert FIXTURE_KEY not in json.dumps(await member.json())

            # The chat grant does not widen to catalog or to the
            # automation principal.
            catalog = await client.get("/ui/api/models?provider=deepseek&strict=1", headers=MEMBER)
            rows = (await catalog.json())["providers"]
            assert rows[0]["models"] == []
            assert rows[0]["error"] == "Каталог провайдера недоступен."

            automation = await client.post(
                "/v1/chat/completions",
                headers=API_BEARER,
                json={"model": "slavik", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert automation.status == 403
            assert (await automation.json())["error"]["code"] == (
                "provider_key_delegation_required"
            )
        finally:
            await client.close()

    asyncio.run(run())


def test_bounded_handle_stops_brain_and_embeddings_after_revocation(
    monkeypatch, tmp_path: Path
) -> None:
    """P1 class: an existing Agent must not keep spending a grant.

    The brain and the embeddings index hold a handle that re-gates
    on every provider request; revoking (or expiring) the grant
    stops the next request, with no egress and no env refill.
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    grants: list[ProviderKeyDelegation] = [
        _grant(),
        _grant(delegation_id="grant-emb", provider="openai", purpose="embeddings"),
    ]
    access = KeyAccessContext(
        principal_id=MEMBER_PRINCIPAL,
        owner_principal_id=OWNER_PRINCIPAL,
        delegations=lambda: tuple(grants),
    )
    brain = DeepSeekBrain(
        api_key=None,
        default_config=ModelConfig(provider="deepseek", model="deepseek-chat"),
        api_key_provider=ui_settings._provider_key_handle(
            "deepseek", access=access, purpose="chat"
        ),
    )
    assert brain.api_key is None  # raw key never stored, env not refilled
    assert brain._build_headers()["Authorization"] == (f"Bearer {FIXTURE_KEY}")

    posts: list[object] = []

    class _Response:
        status_code = 200

        def json(self):
            return {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}

        def close(self):
            pass

    def _post(url, **kwargs):
        posts.append(kwargs)
        return _Response()

    monkeypatch.setattr("memory.vector_index.requests.post", _post)
    index = VectorIndex(
        str(tmp_path / "vectors.db"),
        provider="openai",
        openai_api_key=ui_settings._provider_key_handle(
            "openai", access=access, purpose="embeddings"
        ),
    )
    try:
        assert index.is_runtime_ready()
        index._encode_openai(["hello"])
        assert len(posts) == 1

        grants.clear()  # revocation: authority replaces the grant set
        with pytest.raises(ProviderKeyDelegationRequired):
            brain._build_headers()
        assert not index.is_runtime_ready()
        with pytest.raises(ProviderKeyDelegationRequired):
            index._encode_openai(["hello"])
        assert len(posts) == 1  # no egress after revocation

        grants.append(_grant(expires_at=datetime.now(UTC) - timedelta(minutes=1)))
        with pytest.raises(ProviderKeyDelegationRequired):
            brain._build_headers()
    finally:
        index.close()


class _MemorySaveAgent(_RecordingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.applied: list[dict] = []

    @staticmethod
    def _preview(text: str) -> dict:
        return {
            "text": text,
            "claims": [
                {
                    "claim_type": "fact",
                    "stable_key": "fact:confirmed",
                    "value_json": {"text": text},
                    "confidence": 0.9,
                    "summary_text": text,
                }
            ],
        }

    def respond(self, messages) -> AgentResponse:
        text = messages[-1].content if messages else ""
        return AgentResponse(build_memory_save_packet(self._preview(text)).to_json())

    def build_memory_save_preview(
        self, text, *, source_kind, source_id=None, lang_hint=None, deterministic_only=False
    ):
        del source_kind, source_id, lang_hint, deterministic_only
        return self._preview(text)

    def apply_confirmed_memory_save(self, proposed_action, *, source_kind, source_id=None):
        del source_kind, source_id
        self.applied.append(dict(proposed_action))
        return ToolResult.success({"claims": [], "index_status": "complete"})


def test_memory_decision_restored_pending_when_delegation_revoked(monkeypatch, tmp_path) -> None:
    """P2 class: key-gate refusal must not strand a decision.

    Confirming after revocation answers the explicit delegation
    refusal and leaves the decision pending; restoring the grant
    lets the same confirmation succeed exactly once.
    """
    agent = _MemorySaveAgent()

    async def run() -> None:
        client, _scopes = await _start(monkeypatch, tmp_path, agent, delegations=(_grant(),))
        try:
            hub = client.app["ui_hub"]
            session_id = await hub.create_session(MEMBER_PRINCIPAL)
            preview = await client.post(
                "/ui/api/chat/send",
                headers={**MEMBER, "X-Slavik-Session": session_id},
                json={"content": "remember this"},
            )
            assert preview.status == 200
            decision = (await preview.json())["decision"]
            assert decision["decision_type"] == "memory_save"
            assert decision["status"] == "pending"

            client.app["provider_key_delegations"] = ()
            refused = await client.post(
                "/ui/api/decision/respond",
                headers={**MEMBER, "X-Slavik-Session": session_id},
                json={
                    "session_id": session_id,
                    "decision_id": decision["id"],
                    "choice": "confirm",
                },
            )
            assert refused.status == 403
            refused_payload = await refused.json()
            assert refused_payload["error"]["code"] == ("provider_key_delegation_required")
            assert FIXTURE_KEY not in json.dumps(refused_payload)
            assert agent.applied == []
            current = await hub.get_session_decision(session_id)
            assert current["status"] == "pending"

            client.app["provider_key_delegations"] = (_grant(),)
            confirmed = await client.post(
                "/ui/api/decision/respond",
                headers={**MEMBER, "X-Slavik-Session": session_id},
                json={
                    "session_id": session_id,
                    "decision_id": decision["id"],
                    "choice": "confirm",
                },
            )
            assert confirmed.status == 200
            assert len(agent.applied) == 1
        finally:
            await client.close()

    asyncio.run(run())


def test_approval_validation_uses_current_handle_value(monkeypatch) -> None:
    """P1 class: approval binding compares via the handle, not raw.

    Unchanged credential validates; revocation refuses instead of
    comparing against a stored raw key (which no longer exists).
    """
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    grants: list[ProviderKeyDelegation] = [_grant()]
    access = KeyAccessContext(
        principal_id=MEMBER_PRINCIPAL,
        owner_principal_id=OWNER_PRINCIPAL,
        delegations=lambda: tuple(grants),
    )
    agent = object.__new__(AgentToolsMixin)
    agent.validate_chat_approval = lambda identity: None  # type: ignore[method-assign]
    config = ModelConfig(provider="deepseek", model="deepseek-chat")
    agent.main_config = config
    agent.main_api_key = None
    agent._main_api_key_provider = ui_settings._provider_key_handle(
        "deepseek", access=access, purpose="chat"
    )
    agent._main_api_key_fingerprint = credential_fingerprint(FIXTURE_KEY)
    agent.validate_chat_approval_model("approval-1", config, FIXTURE_KEY)

    # Credential rotated while paused: both sides resolve the new
    # key, but the configure-time fingerprint refuses continuation.
    monkeypatch.setenv("DEEPSEEK_API_KEY", "rotated-fixture-key")
    with pytest.raises(Exception, match="approval_continuation_unavailable"):
        agent.validate_chat_approval_model("approval-1", config, "rotated-fixture-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)

    grants.clear()
    with pytest.raises(ProviderKeyDelegationRequired):
        agent.validate_chat_approval_model("approval-1", config, FIXTURE_KEY)


def test_retry_attempt_regates_delegation(monkeypatch) -> None:
    """P2 class: headers are built inside each HTTP attempt.

    Revoking after a transient failure stops the retry before any
    second egress with the captured key.
    """
    import requests as requests_lib

    monkeypatch.setenv("DEEPSEEK_API_KEY", FIXTURE_KEY)
    grants: list[ProviderKeyDelegation] = [_grant()]
    access = KeyAccessContext(
        principal_id=MEMBER_PRINCIPAL,
        owner_principal_id=OWNER_PRINCIPAL,
        delegations=lambda: tuple(grants),
    )
    brain = DeepSeekBrain(
        api_key=None,
        default_config=ModelConfig(provider="deepseek", model="deepseek-chat"),
        api_key_provider=ui_settings._provider_key_handle(
            "deepseek", access=access, purpose="chat"
        ),
    )
    posts: list[object] = []

    def _post(url, **kwargs):
        posts.append(kwargs)
        grants.clear()  # revoked while the first attempt fails
        # Connect-phase failure: not_sent, so a retry is attempted and must re-gate.
        raise requests_lib.ConnectTimeout("transient")

    monkeypatch.setattr("llm.deepseek_brain.requests.post", _post)
    with pytest.raises(ProviderKeyDelegationRequired):
        brain.generate([LLMMessage(role="user", content="hi")])
    assert len(posts) == 1
