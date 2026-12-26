"""Persistent-state locations: keys/model config must survive a deploy.

Regression for the origin incident where each deploy unpacked a fresh
code tree, ``.run`` (persistent) kept provider runtime-check flags,
but ``config/api_keys.json`` / ``config/model_config.json`` stayed in
the old tree -- Settings showed "no key" and "key valid" together
and model listing found no key.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from config import state_paths
from config.api_keys import load_api_keys, migrate_legacy_api_keys, save_api_keys
from config.model_store import load_model_configs, save_model_configs
from config.state_paths import migrate_legacy_state_file
from llm.types import ModelConfig


def test_default_state_paths_live_under_run_not_code_tree() -> None:
    for path in (
        state_paths.API_KEYS_PATH,
        state_paths.MODEL_CONFIG_PATH,
        state_paths.TOOLS_CONFIG_PATH,
        state_paths.MEMORY_CONFIG_PATH,
        state_paths.UI_SETTINGS_PATH,
        state_paths.WEB_SEARCH_KEY_PATH,
        state_paths.STATE_DOTENV_PATH,
    ):
        assert path.is_absolute()
        assert path.parent == state_paths.STATE_DIR
        assert path.parent.name == ".run"


def test_default_paths_do_not_depend_on_cwd(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    from config import model_store, tools_config
    from config.api_keys import DEFAULT_API_KEYS_PATH

    assert model_store.MODEL_CONFIG_PATH.is_absolute()
    assert tools_config.DEFAULT_PATH.is_absolute()
    assert DEFAULT_API_KEYS_PATH.is_absolute()
    # Loading defaults from a foreign cwd must not create config/ there.
    assert not (tmp_path / "config").exists()


def test_tree_swap_with_same_state_dir_keeps_keys_and_default_model(
    tmp_path: Path,
) -> None:
    state = tmp_path / "persistent" / ".run"
    state.mkdir(parents=True)
    keys_path = state / "api_keys.json"
    model_path = state / "model_config.json"
    save_api_keys({"deepseek": "sk-test-deepseek", "openai": "sk-test-openai"}, path=keys_path)
    save_model_configs(ModelConfig(provider="deepseek", model="deepseek-flash"), path=model_path)
    # A new deploy tree is a different directory; only state carries over.
    assert load_api_keys(path=keys_path) == {
        "deepseek": "sk-test-deepseek",
        "openai": "sk-test-openai",
    }
    loaded = load_model_configs(model_path)
    assert loaded is not None
    assert (loaded.provider, loaded.model) == ("deepseek", "deepseek-flash")
    assert stat.S_IMODE(keys_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(model_path.stat().st_mode) == 0o600


def test_legacy_api_keys_merge_state_wins_and_legacy_removed(tmp_path: Path) -> None:
    state_path = tmp_path / ".run" / "api_keys.json"
    legacy_path = tmp_path / "config" / "api_keys.json"
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(
        json.dumps({"deepseek": "sk-legacy", "openai": "sk-legacy-openai"}),
        encoding="utf-8",
    )
    os.chmod(legacy_path, 0o644)
    save_api_keys({"openai": "sk-state-openai"}, path=state_path)

    assert migrate_legacy_api_keys(state_path=state_path, legacy_path=legacy_path)
    assert load_api_keys(path=state_path) == {
        "deepseek": "sk-legacy",
        "openai": "sk-state-openai",
    }
    assert not legacy_path.exists()
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
    # Second run is a no-op; a deleted key cannot resurrect.
    save_api_keys({"openai": "sk-state-openai"}, path=state_path)
    assert not migrate_legacy_api_keys(state_path=state_path, legacy_path=legacy_path)
    assert "deepseek" not in load_api_keys(path=state_path)


def test_legacy_api_keys_symlink_refused(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"deepseek": "sk-foreign"}), encoding="utf-8")
    legacy_path = tmp_path / "config" / "api_keys.json"
    legacy_path.parent.mkdir(parents=True)
    legacy_path.symlink_to(target)
    state_path = tmp_path / ".run" / "api_keys.json"
    assert not migrate_legacy_api_keys(state_path=state_path, legacy_path=legacy_path)
    assert not state_path.exists()


def test_migrate_legacy_state_file_moves_with_private_mode(tmp_path: Path) -> None:
    legacy_path = tmp_path / "config" / "model_config.json"
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text('{"main": {"provider": "deepseek", "model": "m"}}', encoding="utf-8")
    os.chmod(legacy_path, 0o644)
    state_path = tmp_path / ".run" / "model_config.json"
    assert migrate_legacy_state_file(state_path, legacy_path)
    assert not legacy_path.exists()
    assert stat.S_IMODE(state_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(state_path.parent.stat().st_mode) == 0o700
    loaded = load_model_configs(state_path)
    assert loaded is not None and loaded.model == "m"
    # Existing state is never overwritten by a later legacy file.
    legacy_path.write_text('{"main": {"provider": "xai", "model": "other"}}', encoding="utf-8")
    assert not migrate_legacy_state_file(state_path, legacy_path)
    loaded = load_model_configs(state_path)
    assert loaded is not None and loaded.model == "m"


def test_stale_valid_suppressed_and_missing_signalled(tmp_path: Path, monkeypatch) -> None:
    for env_name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "INCEPTION_API_KEY"):
        monkeypatch.delenv(env_name, raising=False)
    from server.http.common import ui_settings

    ui_path = tmp_path / "ui_settings.json"
    ui_path.write_text(
        json.dumps(
            {
                "provider_runtime_checks": {
                    "deepseek": {
                        "api_key_valid": True,
                        "last_check_error": None,
                        "last_checked_at": "2026-12-25T02:35:49+00:00",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    payload = ui_settings._provider_settings_payload(
        ui_settings_path=ui_path,
        api_keys_path=tmp_path / "api_keys.json",  # missing file
        include_custom_providers=False,
    )
    deepseek = next(item for item in payload if item["provider"] == "deepseek")
    assert deepseek["api_key_set"] is False
    assert deepseek["api_key_source"] == "missing"
    assert deepseek["api_key_missing"] is True
    assert deepseek["api_key_valid"] is None
    assert deepseek["api_key_check_stale"] is True
    assert deepseek["last_checked_at"] == "2026-12-25T02:35:49+00:00"
    # A provider with a present key keeps its verdict, not stale.
    keys_path = tmp_path / "api_keys.json"
    save_api_keys({"deepseek": "sk-test"}, path=keys_path)
    payload = ui_settings._provider_settings_payload(
        ui_settings_path=ui_path,
        api_keys_path=keys_path,
        include_custom_providers=False,
    )
    deepseek = next(item for item in payload if item["provider"] == "deepseek")
    assert deepseek["api_key_valid"] is True
    assert deepseek["api_key_check_stale"] is False
    assert deepseek["api_key_missing"] is False


def test_state_backup_excludes_secret_run_files(tmp_path: Path) -> None:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "state_backup", Path(__file__).resolve().parent.parent / "scripts" / "state_backup.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    run_dir = tmp_path / ".run"
    run_dir.mkdir()
    (run_dir / "api_keys.json").write_text('{"deepseek": "sk-secret"}', encoding="utf-8")
    (run_dir / ".env").write_text("DEEPSEEK_API_KEY=sk-secret\n", encoding="utf-8")
    (run_dir / "web_search_api_key.txt").write_text("sk-secret", encoding="utf-8")
    (run_dir / "model_config.json").write_text(
        json.dumps({"main": {"provider": "deepseek", "model": "m", "api_key": "sk-embedded"}}),
        encoding="utf-8",
    )
    entries = {entry.path: entry for entry in module._collect_entries(tmp_path)}
    assert ".run/api_keys.json" not in entries
    assert ".run/.env" not in entries
    assert ".run/web_search_api_key.txt" not in entries
    assert entries[".run/model_config.json"].sanitize == "model_config"


@pytest.mark.parametrize("provider", ["deepseek", "inception", "openai"])
def test_missing_key_source_is_explicit(provider: str, tmp_path: Path, monkeypatch) -> None:
    from server.http.common import ui_settings

    monkeypatch.delenv(ui_settings.PROVIDER_API_KEY_ENV[provider], raising=False)
    assert (
        ui_settings._provider_api_key_source(provider, api_keys_path=tmp_path / "api_keys.json")
        == "missing"
    )
