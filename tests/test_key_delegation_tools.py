"""ADR-0007 route audit: agent-internal tools are principal-bound.

TTS/STT/image/web-search/project-embeddings used to resolve owner
provider keys themselves (env, saved settings, legacy files), so a
member/automation Agent spent the owner's key with no delegation.
Now a scoped Agent hands each tool a bounded credential handle from
the application resolver: without an explicit grant the tool refuses
with a typed ``provider_key_delegation_required`` failure before any
egress, the owner keeps working, and expiry/revocation stops the
next provider request (per TTS chunk, per web-search retry attempt).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from config.stt_config import SttConfig
from config.tts_config import TtsConfig
from config.ui_embeddings_settings import UIEmbeddingsSettings
from config.web_search_config import WebSearchConfig
from server.http.common import ui_settings
from server.http.common.key_delegation import (
    KeyAccessContext,
    KeyPurpose,
    ProviderKeyDelegation,
    ProviderKeyDelegationRequired,
)
from shared.models import ToolRequest
from tools import project_tool
from tools.http_client import HttpResult
from tools.image_generate_tool import ImageGenerateTool
from tools.project_tool import handle_project_request
from tools.stt_tool import SttTool
from tools.tts_tool import TtsTool
from tools.web_search_tool import WebSearchTool

OWNER = "owner-principal"
MEMBER = "member-principal"
FIXTURE_KEY = "owner-fixture-key-not-a-real-secret"


def _grant(provider: str, purpose: KeyPurpose, **overrides: object) -> ProviderKeyDelegation:
    values: dict[str, object] = {
        "delegation_id": "grant-1",
        "owner_principal_id": OWNER,
        "principal_id": MEMBER,
        "provider": provider,
        "purpose": purpose,
        "expires_at": datetime.now(UTC) + timedelta(hours=1),
    }
    values.update(overrides)
    return ProviderKeyDelegation(**values)  # type: ignore[arg-type]


def _handle(
    tmp_path: Path,
    provider: str,
    purpose: KeyPurpose,
    *,
    principal: str = MEMBER,
    grants: object = (),
):
    access = KeyAccessContext(
        principal_id=principal,
        owner_principal_id=OWNER,
        delegations=grants,  # type: ignore[arg-type]
    )
    return ui_settings._provider_key_handle(
        provider,
        access=access,
        purpose=purpose,
        api_keys_path=tmp_path / "api_keys.json",
    )


class _Http:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.fail_first = fail_first
        self.on_call = None

    def _record(self, url: str, kwargs: dict[str, object]) -> bool:
        self.calls.append((url, kwargs))
        if self.on_call is not None:
            self.on_call()
        return self.fail_first and len(self.calls) == 1

    def post_bytes(self, url: str, **kwargs: object) -> HttpResult:
        self._record(url, kwargs)
        return HttpResult(ok=True, data=b"audio", status_code=200, error=None, headers={}, meta={})

    def post_json(self, url: str, **kwargs: object) -> HttpResult:
        failed = self._record(url, kwargs)
        if failed:
            return HttpResult(
                ok=False, data=None, status_code=500, error="boom", headers={}, meta={}
            )
        if "images" in url:
            data: dict[str, object] = {"data": [{"b64_json": "aW1n"}]}
        else:
            data = {"organic": [{"title": "T", "link": "https://example.com", "snippet": "S"}]}
        return HttpResult(ok=True, data=data, status_code=200, error=None, headers={}, meta={})

    def get_text(self, url: str, **kwargs: object) -> HttpResult:
        self._record(url, kwargs)
        return HttpResult(
            ok=True,
            data='{"organic_results": [{"title": "T", "link": "https://example.com",'
            ' "snippet": "S"}]}',
            status_code=200,
            error=None,
            headers={},
            meta={},
        )

    def _request(self, method: str, url: str, **kwargs: object) -> HttpResult:
        self._record(url, kwargs)
        return HttpResult(
            ok=True, data={"text": "привет"}, status_code=200, error=None, headers={}, meta={}
        )


def _assert_refusal(result, provider: str, purpose: str) -> None:
    assert not result.ok
    assert result.meta is not None
    assert result.meta.get("code") == "provider_key_delegation_required"
    assert result.meta.get("provider") == provider
    assert result.meta.get("purpose") == purpose
    assert FIXTURE_KEY not in (result.error or "")
    assert MEMBER not in (result.error or "")


# ---- TTS ----


def test_tts_member_without_grant_refused_before_egress(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    http = _Http()
    # Even a constructor-embedded key must not refill a gated tool.
    tool = TtsTool(
        http,
        TtsConfig(api_key=FIXTURE_KEY),
        api_key_provider=_handle(tmp_path, "openai", "tts"),
    )
    result = tool.handle(ToolRequest(name="tts", args={"text": "hello"}))
    _assert_refusal(result, "openai", "tts")
    assert http.calls == []


def test_tts_owner_and_delegated_member_work(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    for principal, grants in (
        (OWNER, ()),
        (MEMBER, (_grant("openai", "tts"),)),
    ):
        http = _Http()
        tool = TtsTool(
            http,
            TtsConfig(format="mp3"),
            api_key_provider=_handle(tmp_path, "openai", "tts", principal=principal, grants=grants),
        )
        result = tool.handle(ToolRequest(name="tts", args={"text": "hello"}))
        assert result.ok, result.error
        headers = http.calls[0][1]["headers"]
        assert isinstance(headers, dict)
        assert headers["Authorization"] == f"Bearer {FIXTURE_KEY}"


def test_tts_wrong_purpose_grant_and_revocation_between_chunks(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    http = _Http()
    tool = TtsTool(
        http,
        TtsConfig(format="mp3"),
        api_key_provider=_handle(tmp_path, "openai", "tts", grants=(_grant("openai", "stt"),)),
    )
    _assert_refusal(tool.handle(ToolRequest(name="tts", args={"text": "hello"})), "openai", "tts")
    assert http.calls == []

    grants: list[ProviderKeyDelegation] = [_grant("openai", "tts")]
    http = _Http()
    http.on_call = grants.clear  # revoked after the first chunk egress
    tool = TtsTool(
        http,
        TtsConfig(format="mp3", max_input_chars=1000, max_request_chars=10),
        api_key_provider=_handle(tmp_path, "openai", "tts", grants=lambda: tuple(grants)),
    )
    result = tool.handle(ToolRequest(name="tts", args={"text": " ".join(["word"] * 20)}))
    _assert_refusal(result, "openai", "tts")
    assert len(http.calls) == 1


# ---- STT ----


def test_stt_member_without_grant_refused_before_egress(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    monkeypatch.setenv("STT_API_KEY", FIXTURE_KEY)
    audio = Path("sandbox/audio")
    audio.mkdir(parents=True, exist_ok=True)
    (audio / "delegation-test.wav").write_bytes(b"wav")
    http = _Http()
    tool = SttTool(http, SttConfig(), api_key_provider=_handle(tmp_path, "openai", "stt"))
    result = tool.handle(ToolRequest(name="stt", args={"file_path": "delegation-test.wav"}))
    _assert_refusal(result, "openai", "stt")
    assert http.calls == []


def test_stt_owner_legacy_env_key_still_works_via_resolver(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("STT_API_KEY", FIXTURE_KEY)
    audio = Path("sandbox/audio")
    audio.mkdir(parents=True, exist_ok=True)
    (audio / "delegation-test.wav").write_bytes(b"wav")
    http = _Http()
    tool = SttTool(
        http,
        SttConfig(),
        api_key_provider=_handle(tmp_path, "openai", "stt", principal=OWNER),
    )
    result = tool.handle(ToolRequest(name="stt", args={"file_path": "delegation-test.wav"}))
    assert result.ok, result.error
    headers = http.calls[0][1]["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == f"Bearer {FIXTURE_KEY}"
    # The legacy STT alias is purpose-scoped: it is not a TTS credential.
    assert _handle(tmp_path, "openai", "tts", principal=OWNER)() is None


# ---- Image ----


def test_image_member_without_grant_refused_before_egress(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", FIXTURE_KEY)
    http = _Http()
    tool = ImageGenerateTool(
        http_client=http,  # type: ignore[arg-type]
        api_key=FIXTURE_KEY,
        api_key_provider=_handle(tmp_path, "xai", "image"),
    )
    result = tool.handle(ToolRequest(name="image_generate", args={"prompt": "cat"}))
    _assert_refusal(result, "xai", "image")
    assert http.calls == []


def test_image_owner_and_chat_grant_scope(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", FIXTURE_KEY)
    http = _Http()
    tool = ImageGenerateTool(
        http_client=http,  # type: ignore[arg-type]
        api_key_provider=_handle(tmp_path, "xai", "image", principal=OWNER),
    )
    assert tool.handle(ToolRequest(name="image_generate", args={"prompt": "cat"})).ok
    # A chat grant on the same provider does not authorize image spend.
    http = _Http()
    tool = ImageGenerateTool(
        http_client=http,  # type: ignore[arg-type]
        api_key_provider=_handle(tmp_path, "xai", "image", grants=(_grant("xai", "chat"),)),
    )
    _assert_refusal(
        tool.handle(ToolRequest(name="image_generate", args={"prompt": "cat"})), "xai", "image"
    )
    assert http.calls == []


# ---- Web search ----


def _web_tool(tmp_path, http, *, principal=MEMBER, grants=(), provider="serper"):
    return WebSearchTool(
        config=WebSearchConfig(provider=provider, api_key=FIXTURE_KEY),  # type: ignore[arg-type]
        http_client=http,  # type: ignore[arg-type]
        api_key_provider_factory=lambda p: _handle(
            tmp_path, p, "web_search", principal=principal, grants=grants
        ),
    )


def test_web_search_member_without_grant_refused_before_egress(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SERPER_API_KEY", FIXTURE_KEY)
    http = _Http()
    result = _web_tool(tmp_path, http).handle(ToolRequest(name="web", args={"query": "hello"}))
    _assert_refusal(result, "serper", "web_search")
    assert http.calls == []


def test_web_search_owner_grant_and_provider_binding(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SERPER_API_KEY", FIXTURE_KEY)
    monkeypatch.setenv("SERPAPI_API_KEY", FIXTURE_KEY)
    http = _Http()
    result = _web_tool(tmp_path, http, principal=OWNER).handle(
        ToolRequest(name="web", args={"query": "hello"})
    )
    assert result.ok, result.error
    headers = http.calls[0][1]["headers"]
    assert isinstance(headers, dict)
    assert headers["X-API-KEY"] == FIXTURE_KEY

    # A serper grant does not authorize the serpapi provider.
    http = _Http()
    result = _web_tool(
        tmp_path, http, grants=(_grant("serper", "web_search"),), provider="serpapi"
    ).handle(ToolRequest(name="web", args={"query": "hello"}))
    _assert_refusal(result, "serpapi", "web_search")
    assert http.calls == []


def test_web_search_retry_regates_after_revocation(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SERPER_API_KEY", FIXTURE_KEY)
    monkeypatch.setattr("tools.web_search_tool.time.sleep", lambda _s: None)
    grants: list[ProviderKeyDelegation] = [_grant("serper", "web_search")]
    http = _Http(fail_first=True)
    http.on_call = grants.clear
    result = _web_tool(tmp_path, http, grants=lambda: tuple(grants)).handle(
        ToolRequest(name="web", args={"query": "hello"})
    )
    _assert_refusal(result, "serper", "web_search")
    assert len(http.calls) == 1


def test_web_search_legacy_file_key_is_owner_credential(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    legacy = tmp_path / "web_search_api_key.txt"
    legacy.write_text(FIXTURE_KEY, encoding="utf-8")
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", legacy)
    http = _Http()
    result = _web_tool(tmp_path, http).handle(ToolRequest(name="web", args={"query": "hello"}))
    _assert_refusal(result, "serper", "web_search")
    assert http.calls == []
    http = _Http()
    result = _web_tool(tmp_path, http, principal=OWNER).handle(
        ToolRequest(name="web", args={"query": "hello"})
    )
    assert result.ok, result.error


def test_resolver_refusal_does_not_oracle_tool_key_presence(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", tmp_path / "missing.txt")
    with pytest.raises(ProviderKeyDelegationRequired):
        _handle(tmp_path, "serper", "web_search")()
    with pytest.raises(ProviderKeyDelegationRequired):
        _handle(tmp_path, "xai", "image")()


# ---- Project embeddings ----


class _FakeIndex:
    instances: list[_FakeIndex] = []

    def __init__(self, db_path: str, **kwargs: object) -> None:
        self.kwargs = kwargs
        _FakeIndex.instances.append(self)

    def close(self) -> None:
        pass

    def ensure_runtime_ready(self) -> None:
        pass

    def search(self, query: str, *, namespace: str) -> list[object]:
        return []


def test_project_embeddings_member_without_grant_refused(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    monkeypatch.setattr(
        project_tool, "load_ui_embeddings_settings", lambda: UIEmbeddingsSettings(provider="openai")
    )
    _FakeIndex.instances = []
    monkeypatch.setattr(project_tool, "VectorIndex", _FakeIndex)
    result = handle_project_request(
        ToolRequest(name="project", args={"cmd": "find", "args": ["hello"]}),
        workspace_root=tmp_path,
        vectors_db_path=tmp_path / "vectors.db",
        embeddings_api_key_provider=_handle(tmp_path, "openai", "embeddings"),
    )
    _assert_refusal(result, "openai", "embeddings")
    assert _FakeIndex.instances == []


def test_project_embeddings_owner_gets_handle_local_gets_no_key(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FIXTURE_KEY)
    _FakeIndex.instances = []
    monkeypatch.setattr(project_tool, "VectorIndex", _FakeIndex)
    monkeypatch.setattr(
        project_tool, "load_ui_embeddings_settings", lambda: UIEmbeddingsSettings(provider="openai")
    )
    result = handle_project_request(
        ToolRequest(name="project", args={"cmd": "find", "args": ["hello"]}),
        workspace_root=tmp_path,
        vectors_db_path=tmp_path / "vectors.db",
        embeddings_api_key_provider=_handle(tmp_path, "openai", "embeddings", principal=OWNER),
    )
    assert result.ok, result.error
    # The index holds the bounded handle, never the raw key.
    assert callable(_FakeIndex.instances[0].kwargs["openai_api_key"])

    monkeypatch.setattr(
        project_tool, "load_ui_embeddings_settings", lambda: UIEmbeddingsSettings(provider="local")
    )
    result = handle_project_request(
        ToolRequest(name="project", args={"cmd": "find", "args": ["hello"]}),
        workspace_root=tmp_path,
        vectors_db_path=tmp_path / "vectors.db",
        embeddings_api_key_provider=_handle(tmp_path, "openai", "embeddings"),
    )
    assert result.ok, result.error
    assert _FakeIndex.instances[1].kwargs["openai_api_key"] is None


def test_github_import_indexing_preserves_delegation_code(tmp_path, monkeypatch) -> None:
    from server.http.common import github_import
    from shared.models import ToolResult

    monkeypatch.setattr(
        github_import,
        "handle_project_request",
        lambda request, **kwargs: ToolResult.failure(
            "refused", {"code": "provider_key_delegation_required"}
        ),
    )
    indexed, _message, code = github_import.index_imported_project(
        "github/example/repo",
        workspace_root=tmp_path,
        vectors_db_path=tmp_path / "vectors.db",
        embeddings_api_key_provider=lambda: None,
    )
    assert not indexed
    assert code == "provider_key_delegation_required"
