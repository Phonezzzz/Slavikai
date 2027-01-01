"""Saving API keys must not drop custom-provider keys on a bad registry read (slice 98).

_save_provider_api_keys rewrites the whole key store after
filtering it to builtin providers plus registered custom instances.
Filtering through the permissive registry read degraded an
unreadable (or transiently failing) ui_settings.json to "no such
instance", so an ordinary save of another provider silently erased
every custom-provider key. Membership now comes from one strict
load-for-update snapshot: an existing but unreadable registry
refuses typed before any write and the key store stays
byte-identical. A save carrying no non-builtin key never consults
the registry, and an absent registry still filters orphan custom
keys exactly as before.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from config.api_keys import load_api_keys, save_api_keys
from config.ui_embeddings_settings import UiSettingsUnreadableError
from server.http.common import ui_settings
from server.http.common.settings_runtime import SettingsRuntimeBindings
from server.http.common.ui_settings import _save_provider_api_keys

CUSTOM = "custom-" + "a" * 32
OTHER_CUSTOM = "custom-" + "b" * 32


def _seed_registry(path: Path, *provider_ids: str) -> None:
    path.write_text(
        json.dumps(
            {
                "provider_instances": {
                    provider_id: {
                        "display_name": "X",
                        "base_url": "http://127.0.0.1:9",
                    }
                    for provider_id in provider_ids
                }
            }
        )
    )


def _seed_store(path: Path) -> bytes:
    save_api_keys({CUSTOM: "custom-secret", "openai": "old-openai"}, path=path)
    return path.read_bytes()


def test_readable_registry_keeps_custom_and_drops_unknown(tmp_path: Path) -> None:
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    _seed_registry(settings, CUSTOM)
    _seed_store(keys)
    _save_provider_api_keys(
        {CUSTOM: "custom-secret", "openai": "new-openai", "unknown-x": "orphan"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert load_api_keys(path=keys) == {
        CUSTOM: "custom-secret",
        "openai": "new-openai",
    }


@pytest.mark.parametrize(
    "variant",
    [
        b'{"provider_instances": {}, "dup": 1, "dup": 2}',
        b'{"provider_instances": ',
        b'[{"provider_instances": {}}]',
        b"",
    ],
)
def test_unreadable_registry_refuses_and_preserves_key_store(
    tmp_path: Path, variant: bytes
) -> None:
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    settings.write_bytes(variant)
    original = _seed_store(keys)
    with pytest.raises(UiSettingsUnreadableError):
        _save_provider_api_keys(
            {CUSTOM: "custom-secret", "openai": "new-openai"},
            api_keys_path=keys,
            ui_settings_path=settings,
        )
    assert keys.read_bytes() == original
    assert settings.read_bytes() == variant


def test_transient_registry_failure_refuses_and_preserves_key_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The DOT scenario: the registry read fails only during
    # filtering. Even though a later read would succeed, the save
    # must refuse instead of writing a store without the custom key.
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    _seed_registry(settings, CUSTOM)
    original = _seed_store(keys)
    real_load = ui_settings.load_ui_settings_for_update
    calls = {"n": 0}

    def flaky(path: Path) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise UiSettingsUnreadableError("transient")
        return real_load(path)

    monkeypatch.setattr(ui_settings, "load_ui_settings_for_update", flaky)
    with pytest.raises(UiSettingsUnreadableError):
        _save_provider_api_keys(
            {CUSTOM: "custom-secret", "openai": "new-openai"},
            api_keys_path=keys,
            ui_settings_path=settings,
        )
    assert calls["n"] == 1
    assert keys.read_bytes() == original


def test_fifo_registry_refuses_without_opening(tmp_path: Path) -> None:
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    os.mkfifo(settings)
    original = _seed_store(keys)
    with pytest.raises(UiSettingsUnreadableError):
        _save_provider_api_keys(
            {CUSTOM: "custom-secret", "openai": "new-openai"},
            api_keys_path=keys,
            ui_settings_path=settings,
        )
    assert keys.read_bytes() == original


def test_builtin_only_save_does_not_consult_registry(tmp_path: Path) -> None:
    # Negative control: no non-builtin key in the set, so membership
    # cannot depend on the registry and a corrupt ui_settings.json
    # must not block saving a builtin key.
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    settings.write_bytes(b'{"dup": 1, "dup": 2}')
    _save_provider_api_keys(
        {"openai": "new-openai"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert load_api_keys(path=keys) == {"openai": "new-openai"}


def test_blank_custom_key_does_not_consult_registry(tmp_path: Path) -> None:
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    settings.write_bytes(b'{"dup": 1, "dup": 2}')
    _save_provider_api_keys(
        {CUSTOM: "  ", "openai": "new-openai"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert load_api_keys(path=keys) == {"openai": "new-openai"}


def test_absent_registry_still_filters_orphan_custom_key(tmp_path: Path) -> None:
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    _save_provider_api_keys(
        {CUSTOM: "orphan-secret", "openai": "new-openai"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert load_api_keys(path=keys) == {"openai": "new-openai"}


def test_one_snapshot_for_whole_key_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    customs = [f"custom-{index:032x}" for index in range(5)]
    _seed_registry(settings, *customs)
    real_load = ui_settings.load_ui_settings_for_update
    calls = {"n": 0}

    def counting(path: Path) -> dict[str, object]:
        calls["n"] += 1
        return real_load(path)

    monkeypatch.setattr(ui_settings, "load_ui_settings_for_update", counting)
    _save_provider_api_keys(
        {**{custom: "k" for custom in customs}, "openai": "k"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert calls["n"] == 1
    assert len(load_api_keys(path=keys)) == 6


def test_runtime_binding_uses_its_ui_settings_path(tmp_path: Path) -> None:
    # The runtime getter, not the module-global path, decides which
    # registry filters the save.
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    _seed_registry(settings, CUSTOM, OTHER_CUSTOM)
    original = _seed_store(keys)
    bindings = SettingsRuntimeBindings(
        ui_settings_path_getter=lambda: settings,
        api_keys_path_getter=lambda: keys,
        model_config_path_getter=lambda: tmp_path / "model.json",
        load_memory_config_fn=lambda: None,  # type: ignore[arg-type,return-value]
        save_memory_config_fn=lambda config: None,
        load_tools_config_fn=lambda: None,  # type: ignore[arg-type,return-value]
        save_tools_config_fn=lambda config: None,
    )
    bindings.save_provider_api_keys({CUSTOM: "custom-secret", "openai": "new"})
    assert load_api_keys(path=keys) == {CUSTOM: "custom-secret", "openai": "new"}
    settings.write_bytes(b'{"dup": 1, "dup": 2}')
    with pytest.raises(UiSettingsUnreadableError):
        bindings.save_provider_api_keys({CUSTOM: "custom-secret", "openai": "newer"})
    assert load_api_keys(path=keys) == {CUSTOM: "custom-secret", "openai": "new"}
    assert original != keys.read_bytes()


@pytest.mark.parametrize(
    "document",
    [
        {"provider_instances": "oops"},
        {"provider_instances": None},
        {"provider_instances": [CUSTOM]},
        {"provider_instances": {CUSTOM: "oops"}},
        {"provider_instances": {CUSTOM: {"display_name": "X"}}},
        {"provider_instances": {CUSTOM: {"base_url": "http://127.0.0.1:9"}}},
        {"provider_instances": {CUSTOM: {"display_name": " ", "base_url": "http://127.0.0.1:9"}}},
        {
            "provider_instances": {
                CUSTOM: {"display_name": "X", "base_url": "ftp://example.invalid"}
            }
        },
        {
            "provider_instances": {
                "custom-xyz": {"display_name": "X", "base_url": "http://127.0.0.1:9"}
            }
        },
        # One valid record does not excuse a malformed sibling: the
        # whole membership is uninterpretable, so nothing is rewritten.
        {
            "provider_instances": {
                CUSTOM: {"display_name": "X", "base_url": "http://127.0.0.1:9"},
                OTHER_CUSTOM: None,
            }
        },
    ],
)
def test_invalid_registry_structure_refuses_and_preserves_key_store(
    tmp_path: Path, document: dict[str, object]
) -> None:
    # Syntactically valid JSON, invalid registry structure: must not
    # read as empty membership and drop the custom key.
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    settings.write_text(json.dumps(document))
    original = _seed_store(keys)
    with pytest.raises(UiSettingsUnreadableError) as excinfo:
        _save_provider_api_keys(
            {CUSTOM: "custom-secret", "openai": "new-openai"},
            api_keys_path=keys,
            ui_settings_path=settings,
        )
    assert keys.read_bytes() == original
    assert settings.read_text() == json.dumps(document)
    # The refusal surfaces through the settings route error message,
    # so it must carry neither key material nor file content.
    assert "custom-secret" not in str(excinfo.value)
    assert "example.invalid" not in str(excinfo.value)


@pytest.mark.parametrize(
    "document",
    [{}, {"provider_instances": {}}, {"policy": {"profile": "safe"}}],
)
def test_valid_empty_registry_filters_orphan_and_saves_builtin(
    tmp_path: Path, document: dict[str, object]
) -> None:
    # Valid empty membership is not an error: the orphan custom key
    # filters out exactly as with an absent registry.
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    settings.write_text(json.dumps(document))
    _seed_store(keys)
    _save_provider_api_keys(
        {CUSTOM: "orphan-secret", "openai": "new-openai"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert load_api_keys(path=keys) == {"openai": "new-openai"}


def test_builtin_only_save_ignores_invalid_registry_structure(tmp_path: Path) -> None:
    # Scope preserved: a save carrying no non-builtin key never
    # consults the registry, valid structure or not.
    settings = tmp_path / "ui_settings.json"
    keys = tmp_path / "api_keys.json"
    settings.write_text(json.dumps({"provider_instances": "oops"}))
    _save_provider_api_keys(
        {"openai": "new-openai"},
        api_keys_path=keys,
        ui_settings_path=settings,
    )
    assert load_api_keys(path=keys) == {"openai": "new-openai"}
