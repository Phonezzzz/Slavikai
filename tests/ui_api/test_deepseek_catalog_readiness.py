from __future__ import annotations

# ruff: noqa: F403,F405
import asyncio
import json
from pathlib import Path

import pytest

from config.model_store import load_model_configs
from server.http.common import ui_settings

from .fakes import *


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("server.http_api.API_KEYS_PATH", tmp_path / "api_keys.json")
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", tmp_path / "ui_settings.json")
    monkeypatch.setattr("server.http_api.MODEL_CONFIG_PATH", tmp_path / "model_config.json")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


def test_catalog_metadata_preserved_only_for_exact_flash() -> None:
    payload = {
        "data": [
            {"id": "deepseek-chat", "context_length": 111, "supports_nonthinking": True},
            {
                "id": "deepseek-flash",
                "context_length": 222000,
                "max_output_tokens": 8000,
                "supports_nonthinking": True,
            },
        ]
    }
    assert ui_settings._parse_model_capabilities(payload, provider="deepseek") == {
        "deepseek-flash": {
            "basis": "provider_catalog",
            "context_limit_tokens": 222000,
            "output_limit_tokens": 8000,
            "nonthinking": "supported",
        }
    }
    # Same answer from any other provider is not trusted evidence.
    assert ui_settings._parse_model_capabilities(payload, provider="openrouter") == {}
    assert ui_settings._parse_model_capabilities(payload, provider="local") == {}


def test_catalog_metadata_unknown_without_evidence_and_no_alias_substitution() -> None:
    # Exact model present, no metadata: honest unknown, nothing invented.
    caps = ui_settings._parse_model_capabilities(
        {"data": [{"id": "deepseek-flash"}]}, provider="deepseek"
    )
    assert caps == {
        "deepseek-flash": {
            "basis": "provider_catalog",
            "context_limit_tokens": "unknown",
            "output_limit_tokens": "unknown",
            "nonthinking": "unknown",
        }
    }
    # Legacy alias alone never stands in for deepseek-flash.
    assert (
        ui_settings._parse_model_capabilities(
            {"data": [{"id": "deepseek-v4-flash", "context_length": 1}]},
            provider="deepseek",
        )
        == {}
    )
    # Invalid / conflicting values degrade to unknown, not a guess.
    caps = ui_settings._parse_model_capabilities(
        {
            "data": [
                {
                    "id": "deepseek-flash",
                    "context_length": 1000,
                    "max_context_length": 2000,
                    "max_output_tokens": True,
                    "supports_nonthinking": "yes",
                }
            ]
        },
        provider="deepseek",
    )
    assert caps["deepseek-flash"]["context_limit_tokens"] == "unknown"
    assert caps["deepseek-flash"]["output_limit_tokens"] == "unknown"
    assert caps["deepseek-flash"]["nonthinking"] == "unknown"


def test_catalog_official_context_window_field_is_verified_evidence() -> None:
    # Real official /models field names (synthetic numeric values).
    row = {
        "id": "deepseek-flash",
        "object": "model",
        "name": "DeepSeek Flash",
        "owned_by": "deepseek",
        "context_window": 1048576,
        "max_output_tokens": 393216,
    }
    caps = ui_settings._parse_model_capabilities({"data": [row]}, provider="deepseek")
    assert caps["deepseek-flash"]["context_limit_tokens"] == 1048576
    assert caps["deepseek-flash"]["output_limit_tokens"] == 393216
    assert caps["deepseek-flash"]["nonthinking"] == "unknown"
    cfg = ui_settings._build_model_config("deepseek", "deepseek-flash", catalog_capabilities=caps)
    assert cfg.context_limit_tokens == 1048576
    assert cfg.context_limit_source == "verified_capability"
    # bool/zero/invalid and conflicting aliases fail closed.
    for bad in (True, 0, -1, "1048576", 1048576.0):
        caps = ui_settings._parse_model_capabilities(
            {"data": [{**row, "context_window": bad}]}, provider="deepseek"
        )
        assert caps["deepseek-flash"]["context_limit_tokens"] == "unknown"
    caps = ui_settings._parse_model_capabilities(
        {"data": [{**row, "context_length": 8192}]}, provider="deepseek"
    )
    assert caps["deepseek-flash"]["context_limit_tokens"] == "unknown"
    # Conflicting duplicate official rows: unknown regardless of order.
    rows = [row, {**row, "context_window": 8192}]
    for ordered in (rows, list(reversed(rows))):
        caps = ui_settings._parse_model_capabilities({"data": ordered}, provider="deepseek")
        assert caps["deepseek-flash"]["context_limit_tokens"] == "unknown"


def test_models_endpoint_exposes_capabilities_from_official_catalog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    observed: dict[str, object] = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int = 8192):
            body = json.dumps(
                {
                    "data": [
                        {
                            "id": "deepseek-flash",
                            "capabilities": {
                                "context_limit_tokens": 333000,
                                "output_limit_tokens": 9000,
                                "nonthinking_supported": False,
                            },
                        }
                    ]
                }
            ).encode()
            yield body

        def close(self) -> None:
            return None

    def fake_get(url, *, headers, timeout, stream=False):
        observed["url"] = url
        return FakeResponse()

    monkeypatch.setattr("server.http.common.ui_settings.requests.get", fake_get)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/models?provider=deepseek&strict=1")
            assert response.status == 200
            providers = (await response.json())["providers"]
            row = next(item for item in providers if item["provider"] == "deepseek")
            assert row["models"] == ["deepseek-flash"]
            assert row["catalog_source"] == "endpoint"
            assert row["model_capabilities"] == {
                "deepseek-flash": {
                    "basis": "provider_catalog",
                    "context_limit_tokens": 333000,
                    "output_limit_tokens": 9000,
                    "nonthinking": "unsupported",
                }
            }
        finally:
            await client.close()

    asyncio.run(run())
    assert observed["url"] == ui_settings.DEEPSEEK_MODELS_ENDPOINT


def test_settings_save_exact_flash_without_invented_limits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["deepseek-chat", "deepseek-flash"], None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "deepseek", "model": "deepseek-flash"}},
            )
            assert response.status == 200
            settings = (await response.json())["settings"]
            assert settings["model"] == {
                "provider": "deepseek",
                "model": "deepseek-flash",
            }
        finally:
            await client.close()

    asyncio.run(run())
    persisted = json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))
    assert persisted["main"]["model"] == "deepseek-flash"
    # No catalog evidence was persisted as a limit: unknown stays absent.
    assert "context_limit_tokens" not in persisted["main"]
    assert "input_budget_chars" not in persisted["main"]
    assert "context_limit_source" not in persisted["main"]
    assert "max_tokens" not in persisted["main"]


def test_example_config_uses_exact_official_flash_id() -> None:
    config = load_model_configs(Path("config/model_config.example.json"))
    assert config is not None
    assert (config.provider, config.model) == ("deepseek", "deepseek-flash")


def test_build_config_uses_only_server_catalog_evidence() -> None:
    caps = {
        "deepseek-flash": {
            "basis": "provider_catalog",
            "context_limit_tokens": 1048576,
            "output_limit_tokens": 393216,
            "nonthinking": "unknown",
        }
    }
    config = ui_settings._build_model_config(
        "deepseek", "deepseek-flash", catalog_capabilities=caps
    )
    assert config.context_limit_tokens == 1048576
    assert config.context_limit_source == "verified_capability"
    # Output capability is not the manual reserve; nonthinking not inferred.
    assert config.max_tokens is None
    assert config.thinking_enabled is False
    # Alias / other model / unknown / wrong basis: honest unknown.
    for model_id, evidence in [
        ("deepseek-v4-flash", caps),
        ("deepseek-chat", caps),
        (
            "deepseek-flash",
            {"deepseek-flash": {"basis": "provider_catalog", "context_limit_tokens": "unknown"}},
        ),
        (
            "deepseek-flash",
            {"deepseek-flash": {"basis": "client", "context_limit_tokens": 1048576}},
        ),
        ("deepseek-flash", None),
    ]:
        cfg = ui_settings._build_model_config("deepseek", model_id, catalog_capabilities=evidence)
        assert cfg.context_limit_tokens is None
        assert cfg.context_limit_source is None


def test_settings_save_persists_verified_context_from_same_catalog_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "server.http_api._fetch_provider_catalog",
        lambda provider, **kwargs: (
            ["deepseek-flash"],
            {
                "deepseek-flash": {
                    "basis": "provider_catalog",
                    "context_limit_tokens": 1048576,
                    "output_limit_tokens": 393216,
                    "nonthinking": "unknown",
                }
            },
            None,
        ),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            # Client-supplied capability/source flags are rejected, not trusted.
            bad = await client.post(
                "/ui/api/settings",
                json={
                    "model": {
                        "provider": "deepseek",
                        "model": "deepseek-flash",
                        "context_limit_tokens": 999,
                        "context_limit_source": "verified_capability",
                    }
                },
            )
            assert bad.status == 400
            response = await client.post(
                "/ui/api/settings",
                json={"model": {"provider": "deepseek", "model": "deepseek-flash"}},
            )
            assert response.status == 200
            snapshot = (await response.json())["settings"]["model_config_snapshot"]
            assert snapshot["context_capability"] == {
                "status": "verified",
                "context_limit_tokens": 1048576,
                "source": "verified_capability",
            }
        finally:
            await client.close()

    asyncio.run(run())
    persisted = json.loads((tmp_path / "model_config.json").read_text(encoding="utf-8"))
    assert persisted["main"]["context_limit_tokens"] == 1048576
    assert persisted["main"]["context_limit_source"] == "verified_capability"
    assert "max_tokens" not in persisted["main"]


def test_catalog_duplicate_exact_rows_conflict_is_order_independent() -> None:
    rows = [
        {"id": "deepseek-flash", "context_length": 1048576, "max_output_tokens": 393216},
        {"id": "deepseek-flash", "context_length": 8192, "max_output_tokens": 393216},
    ]
    for ordered in (rows, list(reversed(rows))):
        caps = ui_settings._parse_model_capabilities({"data": ordered}, provider="deepseek")
        assert caps["deepseek-flash"]["context_limit_tokens"] == "unknown"
        # Identical output evidence across duplicates still confirms.
        assert caps["deepseek-flash"]["output_limit_tokens"] == 393216
        cfg = ui_settings._build_model_config(
            "deepseek", "deepseek-flash", catalog_capabilities=caps
        )
        assert cfg.context_limit_tokens is None
        assert cfg.context_limit_source is None
    # Exact identical duplicates are one confirmation, not a conflict.
    caps = ui_settings._parse_model_capabilities(
        {"data": [rows[0], dict(rows[0])]}, provider="deepseek"
    )
    assert caps["deepseek-flash"]["context_limit_tokens"] == 1048576


def test_session_selection_exact_default_route_uses_fresh_catalog_proof(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.types import ModelConfig

    _isolate(monkeypatch, tmp_path)
    proof = {
        "deepseek-flash": {
            "basis": "provider_catalog",
            "context_limit_tokens": 1048576,
            "output_limit_tokens": 393216,
            "nonthinking": "unknown",
        }
    }
    monkeypatch.setattr(
        "server.http_api._fetch_provider_catalog",
        lambda provider, **kwargs: (["deepseek-flash", "deepseek-chat"], proof, None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            app = client.server.app
            # Exact default route, context unknown, manual reserve/params set.
            await app["runtime_model_state"].set_global_main(
                ModelConfig(
                    provider="deepseek",
                    model="deepseek-flash",
                    max_tokens=4096,
                    temperature=0.2,
                )
            )
            created = await client.post("/ui/api/sessions")
            session_id = (await created.json())["session"]["session_id"]
            headers = {"X-Slavik-Session": session_id}
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-flash"},
            )
            assert response.status == 200, await response.text()
            effective = await app["runtime_model_resolver"].resolve_main(session_id)
            assert effective.context_limit_tokens == 1048576
            assert effective.context_limit_source == "verified_capability"
            # Manual reserve/params preserved; output capability not copied.
            assert effective.max_tokens == 4096
            assert effective.temperature == 0.2

            # Manual context limit is never overwritten by catalog proof.
            await app["runtime_model_state"].set_global_main(
                ModelConfig(
                    provider="deepseek",
                    model="deepseek-flash",
                    context_limit_tokens=32768,
                    context_limit_source="route_configuration",
                    max_tokens=4096,
                )
            )
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-flash"},
            )
            assert response.status == 200, await response.text()
            effective = await app["runtime_model_resolver"].resolve_main(session_id)
            assert effective.context_limit_tokens == 32768
            assert effective.context_limit_source == "route_configuration"

            # Near/wrong route gets no verified context from flash proof.
            response = await client.post(
                "/ui/api/session-model",
                headers=headers,
                json={"provider": "deepseek", "model": "deepseek-chat"},
            )
            assert response.status == 200, await response.text()
            effective = await app["runtime_model_resolver"].resolve_main(session_id)
            assert effective.context_limit_tokens is None
            assert effective.context_limit_source is None
        finally:
            await client.close()

    asyncio.run(run())


def test_session_selection_fresh_conflict_drops_saved_verified_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.types import ModelConfig

    _isolate(monkeypatch, tmp_path)
    conflict = {
        "deepseek-flash": {
            "basis": "provider_catalog",
            "context_limit_tokens": "unknown",
            "output_limit_tokens": "unknown",
            "nonthinking": "unknown",
        }
    }
    monkeypatch.setattr(
        "server.http_api._fetch_provider_catalog",
        lambda provider, **kwargs: (["deepseek-flash"], conflict, None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            app = client.server.app
            await app["runtime_model_state"].set_global_main(
                ModelConfig(
                    provider="deepseek",
                    model="deepseek-flash",
                    context_limit_tokens=1048576,
                    context_limit_source="verified_capability",
                    max_tokens=4096,
                )
            )
            created = await client.post("/ui/api/sessions")
            session_id = (await created.json())["session"]["session_id"]
            response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "deepseek", "model": "deepseek-flash"},
            )
            assert response.status == 200, await response.text()
            effective = await app["runtime_model_resolver"].resolve_main(session_id)
            # Saved evidence is not presented as live after a fresh conflict.
            assert effective.context_limit_tokens is None
            assert effective.context_limit_source is None
            assert effective.max_tokens == 4096
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("fresh_context", [8192, 2097152, 1048576])
def test_session_selection_fresh_verified_supersedes_saved_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fresh_context: int
) -> None:
    from llm.types import ModelConfig

    _isolate(monkeypatch, tmp_path)
    proof = {
        "deepseek-flash": {
            "basis": "provider_catalog",
            "context_limit_tokens": fresh_context,
            "output_limit_tokens": "unknown",
            "nonthinking": "unknown",
        }
    }
    monkeypatch.setattr(
        "server.http_api._fetch_provider_catalog",
        lambda provider, **kwargs: (["deepseek-flash"], proof, None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            app = client.server.app
            await app["runtime_model_state"].set_global_main(
                ModelConfig(
                    provider="deepseek",
                    model="deepseek-flash",
                    context_limit_tokens=1048576,
                    context_limit_source="verified_capability",
                    max_tokens=4096,
                )
            )
            created = await client.post("/ui/api/sessions")
            session_id = (await created.json())["session"]["session_id"]
            response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": session_id},
                json={"provider": "deepseek", "model": "deepseek-flash"},
            )
            assert response.status == 200, await response.text()
            effective = await app["runtime_model_resolver"].resolve_main(session_id)
            # Fresh unambiguous proof wins over saved verified evidence,
            # whether it is lower, higher, or equal; reserve preserved.
            assert effective.context_limit_tokens == fresh_context
            assert effective.context_limit_source == "verified_capability"
            assert effective.max_tokens == 4096
        finally:
            await client.close()

    asyncio.run(run())
