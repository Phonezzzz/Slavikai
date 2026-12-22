"""Bounded custom provider instances (E08 slice 81).

Probe on main before the fix: 200 instances saved without refusal,
then one record with a 100000-char display_name and a 100021-char
base_url persisted and read back (settings blob 226047 bytes).
Every save rewrites the whole blob and the model list re-reads it
per instance, so the persisted class needs the same caps the
folder/session/desktop-rule collections already have: explicit
typed refusal, never eviction, legacy records stay readable.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from server.http.common import ui_settings
from server.metrics import metrics_snapshot

from .fakes import DummyAgent, _create_client


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    settings_path = tmp_path / "ui_settings.json"
    monkeypatch.setattr(ui_settings, "UI_SETTINGS_PATH", settings_path)
    monkeypatch.setattr("server.http_api.UI_SETTINGS_PATH", settings_path)
    monkeypatch.setattr("server.http_api.API_KEYS_PATH", tmp_path / "config" / "api_keys.json")
    monkeypatch.setattr("server.http_api.MODEL_CONFIG_PATH", tmp_path / "model_config.json")
    return settings_path


def _seed_blob(path: Path, instances: dict[str, dict[str, str]]) -> None:
    path.write_text(json.dumps({"provider_instances": instances}), encoding="utf-8")


def _instance(index: int) -> dict[str, str]:
    return {
        "display_name": f"provider-{index}",
        "base_url": "https://example.test/v1",
    }


def _provider_id(index: int) -> str:
    return f"custom-{index:032x}"


def test_save_refuses_beyond_capacity_without_eviction(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    seeded = {
        _provider_id(index): _instance(index)
        for index in range(ui_settings.MAX_CUSTOM_PROVIDER_INSTANCES)
    }
    _seed_blob(path, seeded)
    with pytest.raises(ui_settings.ProviderInstanceCapacityError):
        ui_settings._save_provider_instance(
            display_name="one too many",
            base_url="https://example.test/v1",
            ui_settings_path=path,
        )
    # Nothing evicted, nothing added: the saved set is untouched.
    assert ui_settings._load_provider_instances(ui_settings_path=path) == seeded


def test_save_accepts_up_to_capacity(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    seeded = {
        _provider_id(index): _instance(index)
        for index in range(ui_settings.MAX_CUSTOM_PROVIDER_INSTANCES - 1)
    }
    _seed_blob(path, seeded)
    provider_id = ui_settings._save_provider_instance(
        display_name="last slot",
        base_url="https://example.test/v1",
        ui_settings_path=path,
    )
    loaded = ui_settings._load_provider_instances(ui_settings_path=path)
    assert len(loaded) == ui_settings.MAX_CUSTOM_PROVIDER_INSTANCES
    assert loaded[provider_id]["display_name"] == "last slot"


@pytest.mark.parametrize(
    ("display_name", "base_url"),
    [
        ("x" * (ui_settings.MAX_PROVIDER_DISPLAY_NAME_CHARS + 1), "https://example.test/v1"),
        ("ok", "https://example.test/" + "a" * ui_settings.MAX_PROVIDER_BASE_URL_CHARS),
    ],
    ids=["display_name", "base_url"],
)
def test_save_refuses_overlong_fields(tmp_path: Path, display_name: str, base_url: str) -> None:
    path = tmp_path / "ui_settings.json"
    with pytest.raises(ValueError, match="длиннее"):
        ui_settings._save_provider_instance(
            display_name=display_name,
            base_url=base_url,
            ui_settings_path=path,
        )
    assert ui_settings._load_provider_instances(ui_settings_path=path) == {}


def test_save_accepts_fields_at_cap(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    name = "x" * ui_settings.MAX_PROVIDER_DISPLAY_NAME_CHARS
    url = "https://example.test/" + "a" * (
        ui_settings.MAX_PROVIDER_BASE_URL_CHARS - len("https://example.test/")
    )
    assert len(url) == ui_settings.MAX_PROVIDER_BASE_URL_CHARS
    provider_id = ui_settings._save_provider_instance(
        display_name=name, base_url=url, ui_settings_path=path
    )
    loaded = ui_settings._load_provider_instances(ui_settings_path=path)
    assert loaded[provider_id] == {"display_name": name, "base_url": url}


def test_legacy_over_cap_records_stay_readable(tmp_path: Path) -> None:
    # A pre-cap blob: more instances than the cap, one overlong name
    # and one overlong URL. Loading must not silently drop them;
    # only new records are refused.
    path = tmp_path / "ui_settings.json"
    seeded = {
        _provider_id(index): _instance(index)
        for index in range(ui_settings.MAX_CUSTOM_PROVIDER_INSTANCES + 5)
    }
    seeded[_provider_id(10_000)] = {
        "display_name": "x" * 5000,
        "base_url": "https://example.test/" + "a" * 5000,
    }
    _seed_blob(path, seeded)
    loaded = ui_settings._load_provider_instances(ui_settings_path=path)
    assert loaded == seeded
    with pytest.raises(ui_settings.ProviderInstanceCapacityError):
        ui_settings._save_provider_instance(
            display_name="new",
            base_url="https://example.test/v1",
            ui_settings_path=path,
        )
    assert ui_settings._load_provider_instances(ui_settings_path=path) == seeded


def _denial_count(reason: str) -> int:
    snapshot = metrics_snapshot()
    metrics = snapshot["metrics"]
    assert isinstance(metrics, dict)
    series = metrics["request_resource_denials_total"]
    assert isinstance(series, list)
    for item in series:
        assert isinstance(item, dict)
        labels = item["labels"]
        if isinstance(labels, dict) and labels.get("reason") == reason:
            value = item["value"]
            assert isinstance(value, int)
            return value
    raise AssertionError(f"reason {reason} not registered")


def test_http_refusals_spend_no_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings_path = _isolate(monkeypatch, tmp_path)
    seeded = {
        _provider_id(index): _instance(index)
        for index in range(ui_settings.MAX_CUSTOM_PROVIDER_INSTANCES)
    }
    _seed_blob(settings_path, seeded)
    probes: list[str] = []

    def fake_probe(base_url: str, api_key: str) -> tuple[list[str], str, None]:
        probes.append(base_url)
        return [], "ok", None

    monkeypatch.setattr(ui_settings, "_probe_openai_models", fake_probe)
    before = _denial_count("provider_limit")

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            # At capacity: typed 503 before any network probe.
            create = await client.post(
                "/ui/api/provider-instances",
                json={
                    "display_name": "one too many",
                    "base_url": "https://example.test/v1",
                    "api_key": "test-secret",
                },
            )
            assert create.status == 503
            body = await create.json()
            assert body["error"]["code"] == "provider_capacity_exceeded"

            # Overlong name: typed 400, still no probe.
            long_name = await client.post(
                "/ui/api/provider-instances",
                json={
                    "display_name": "x" * (ui_settings.MAX_PROVIDER_DISPLAY_NAME_CHARS + 1),
                    "base_url": "https://example.test/v1",
                    "api_key": "test-secret",
                },
            )
            assert long_name.status == 400
            body = await long_name.json()
            assert body["error"]["code"] == "provider_display_name_too_long"

            # Overlong base_url on create and on probe: typed 400.
            huge_url = "https://example.test/" + "a" * 5000
            long_url = await client.post(
                "/ui/api/provider-instances",
                json={
                    "display_name": "ok",
                    "base_url": huge_url,
                    "api_key": "test-secret",
                },
            )
            assert long_url.status == 400
            assert (await long_url.json())["error"]["code"] == "invalid_base_url"
            probe = await client.post(
                "/ui/api/provider-instances/probe",
                json={"base_url": huge_url, "api_key": "test-secret"},
            )
            assert probe.status == 400
            assert (await probe.json())["error"]["code"] == "invalid_base_url"
        finally:
            await client.close()

    asyncio.run(run())
    assert probes == []
    assert _denial_count("provider_limit") == before + 1
    assert ui_settings._load_provider_instances() == seeded
