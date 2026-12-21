"""Slice 119: strict JSON on the remaining Intelligence parsers.

Duplicate-key rejection (Slice 107/110/112/113/114) lived in per-file
hooks, but non-finite numbers, lone surrogates and unbounded nesting
(Slice 117/118) only reached ``llm.strict_json.loads_strict`` callers.
The config/identity/claim parsers below still accepted a surrogate
credential, a NaN expiry, or escaped as ``RecursionError`` past their
typed error paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.api_keys import ApiKeyStoreError, load_api_keys
from config.http_server_config import load_http_server_config
from config.memory_config import load_memory_config
from config.model_store import load_model_configs
from config.shell_config import load_shell_config
from config.tools_config import load_tools_config
from config.ui_embeddings_settings import load_ui_embeddings_settings
from core.skills.manifest import SkillManifestError, load_manifest
from llm.chatgpt_plan import _loads_object
from llm.strict_json import loads_strict

DEEP = "[" * 5000 + "]" * 5000


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_duplicate_key_prefix_names_key_without_value() -> None:
    with pytest.raises(json.JSONDecodeError, match="duplicate thing key: alpha"):
        loads_strict(
            '{"alpha": "first", "alpha": "second"}',
            duplicate_key_prefix="duplicate thing key",
        )
    with pytest.raises(json.JSONDecodeError, match="^duplicate JSON key"):
        loads_strict('{"alpha": 1, "alpha": 2}')


def test_api_keys_surrogate_credential_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "api_keys.json", '{"openai": "sk-\\ud800"}')
    with pytest.raises(ApiKeyStoreError):
        load_api_keys(path=path)


def test_api_keys_deep_nesting_stays_typed(tmp_path: Path) -> None:
    path = _write(tmp_path, "api_keys.json", '{"openai": ' + DEEP + "}")
    with pytest.raises(ApiKeyStoreError):
        load_api_keys(path=path)


def test_model_config_deep_nesting_degrades_typed(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "model_config.json",
        '{"main": {"provider": "x", "model": "m", "extra_headers": {"a": ' + DEEP + "}}}",
    )
    with pytest.raises(ValueError, match="nesting too deep"):
        load_model_configs(path)


def test_memory_config_surrogate_and_deep_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "memory.json", '{"unknown": "\\ud800"}')
    with pytest.raises(RuntimeError, match="surrogate"):
        load_memory_config(path)
    path.write_text('{"unknown": ' + DEEP + "}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="nesting too deep"):
        load_memory_config(path)


def test_manifest_deep_nesting_stays_typed(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "skills.manifest.json",
        '{"manifest_version": ' + DEEP + ', "skills": []}',
    )
    with pytest.raises(SkillManifestError, match="nesting too deep"):
        load_manifest(path, dev_mode=False)


@pytest.mark.parametrize(
    "raw",
    [
        '{"exp": NaN}',
        '{"exp": 1e999}',
        '{"sub": "\\ud800"}',
        '{"x": ' + DEEP + "}",
    ],
)
def test_chatgpt_plan_object_strict(raw: str) -> None:
    with pytest.raises(ValueError):
        _loads_object(raw)


def test_chatgpt_plan_valid_object_still_loads() -> None:
    assert _loads_object('{"exp": 123, "sub": "user"}') == {
        "exp": 123,
        "sub": "user",
    }


def test_tools_config_duplicate_safe_mode_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "tools.json", '{"safe_mode": true, "safe_mode": false, "shell": true}')
    with pytest.raises(RuntimeError, match="duplicate tools config key: safe_mode"):
        load_tools_config(path)


def test_shell_config_duplicate_allowed_commands_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "shell_config.json",
        '{"allowed_commands": ["ls"], "allowed_commands": ["rm"]}',
    )
    with pytest.raises(RuntimeError, match="duplicate shell config key: allowed_commands"):
        load_shell_config(path)


def test_http_server_config_duplicate_host_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "http_server.json", '{"host": "127.0.0.1", "host": "0.0.0.0"}')
    with pytest.raises(RuntimeError, match="duplicate http_server config key: host"):
        load_http_server_config(path)


def test_embeddings_duplicate_provider_degrades_to_local(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "ui_settings.json",
        '{"memory": {"embeddings": {"provider": "local", "provider": "openai"}}}',
    )
    assert load_ui_embeddings_settings(path).provider == "local"


def test_operator_configs_accept_utf8_bom(tmp_path: Path) -> None:
    tools = _write(tmp_path, "tools.json", '\ufeff{"shell": true}')
    assert load_tools_config(tools).shell is True
    shell = _write(tmp_path, "shell_config.json", '\ufeff{"timeout_seconds": 5}')
    assert load_shell_config(shell).timeout_seconds == 5
    http = _write(tmp_path, "http_server.json", '\ufeff{"port": 9000}')
    assert load_http_server_config(http).port == 9000
    ui = _write(
        tmp_path,
        "ui_settings.json",
        '\ufeff{"memory": {"embeddings": {"provider": "openai"}}}',
    )
    assert load_ui_embeddings_settings(ui).provider == "openai"


def test_operator_configs_surrogate_and_deep_stay_typed(tmp_path: Path) -> None:
    path = _write(tmp_path, "tools.json", '{"unknown": "\\ud800"}')
    with pytest.raises(RuntimeError, match="surrogate"):
        load_tools_config(path)
    path.write_text('{"unknown": ' + DEEP + "}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="nesting too deep"):
        load_shell_config(path)
