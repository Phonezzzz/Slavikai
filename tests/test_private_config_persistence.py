"""Private, atomic persistence for secret/posture config files (E08).

Every config writer that can carry a secret (persisted model
``api_key``/``extra_headers``, provider API keys) or security posture
(policy profile / ``yolo_armed``, tools shell/safe_mode, shell
allowlist) must write through one boundary: serialize before touching
the target, write a same-directory temp file that is ``0600`` before
any payload lands in it, fsync, then ``os.replace``. Readers therefore
see the old file or the new file, never a truncated one; a planted
symlink at the target is replaced itself instead of followed; an
existing wide-mode file is tightened by the new inode on rewrite.

The guarantee covers files this code creates or rewrites. A file that
already exists with a wide mode and is never rewritten keeps its mode
until the next save; auditing those modes is an operator check, not
something a load path does silently.
"""

from __future__ import annotations

import ast
import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from config.api_keys import ApiKeyStoreError, load_api_keys, save_api_keys
from config.memory_config import MemoryConfig, load_memory_config, save_memory_config
from config.model_store import load_model_configs, save_model_configs
from config.private_json import write_private_json
from config.shell_config import ShellConfig, load_shell_config, save_shell_config
from config.tools_config import ToolsConfig, load_tools_config, save_tools_config
from config.ui_embeddings_settings import (
    UIEmbeddingsSettings,
    load_ui_embeddings_settings,
    save_ui_embeddings_settings,
)
from llm.types import ModelConfig
from server.http.common.ui_settings import _load_ui_settings_blob, _save_ui_settings_blob

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def permissive_umask() -> Iterator[None]:
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _leftovers(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir() if entry.name.endswith(".tmp"))


def test_write_private_json_is_0600_under_permissive_umask(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "config.json"
    write_private_json(path, {"api_key": "secret-value"})
    assert _mode(path) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == {"api_key": "secret-value"}
    assert _leftovers(path.parent) == []


def test_rewrite_tightens_existing_wide_mode_file(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"old": true}', encoding="utf-8")
    path.chmod(0o644)
    write_private_json(path, {"new": True})
    assert _mode(path) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == {"new": True}


def test_write_replaces_symlink_instead_of_following_it(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    path = tmp_path / "config.json"
    path.symlink_to(victim)
    write_private_json(path, {"api_key": "secret-value"})
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"
    assert not path.is_symlink()
    assert _mode(path) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == {"api_key": "secret-value"}


def test_write_breaks_hardlink_so_other_name_keeps_old_content(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"old": true}', encoding="utf-8")
    alias = tmp_path / "alias.json"
    os.link(path, alias)
    write_private_json(path, {"api_key": "secret-value"})
    assert json.loads(alias.read_text(encoding="utf-8")) == {"old": True}
    assert json.loads(path.read_text(encoding="utf-8")) == {"api_key": "secret-value"}


def test_unserializable_payload_leaves_target_untouched(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"old": true}', encoding="utf-8")
    with pytest.raises(TypeError):
        write_private_json(path, {"bad": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"old": True}
    assert _leftovers(tmp_path) == []


def test_unencodable_payload_leaves_target_untouched_and_no_temp(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"old": true}', encoding="utf-8")
    with pytest.raises(UnicodeEncodeError):
        write_private_json(path, {"bad": "\ud800"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"old": True}
    assert _leftovers(tmp_path) == []


def test_target_directory_fails_without_touching_it(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.mkdir()
    (path / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(OSError):
        write_private_json(path, {"new": True})
    assert (path / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert _leftovers(tmp_path) == []


def test_replace_publishes_only_complete_private_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"old": true}', encoding="utf-8")
    seen: dict[str, object] = {}
    real_replace = os.replace

    def recording_replace(src: str | Path, dst: str | Path) -> None:
        temp = Path(src)
        seen["temp_mode"] = _mode(temp)
        seen["temp_payload"] = json.loads(temp.read_text(encoding="utf-8"))
        seen["target_before"] = json.loads(Path(dst).read_text(encoding="utf-8"))
        real_replace(src, dst)

    monkeypatch.setattr("config.private_json.os.replace", recording_replace)
    write_private_json(path, {"api_key": "secret-value"})
    assert seen == {
        "temp_mode": 0o600,
        "temp_payload": {"api_key": "secret-value"},
        "target_before": {"old": True},
    }


def test_every_config_saver_writes_0600_and_roundtrips(tmp_path: Path) -> None:
    model_path = tmp_path / "model_config.json"
    save_model_configs(
        ModelConfig(provider="openrouter", model="m", api_key="secret-value"),
        model_path,
    )
    assert _mode(model_path) == 0o600
    loaded_model = load_model_configs(model_path)
    assert loaded_model is not None and loaded_model.api_key == "secret-value"

    keys_path = tmp_path / "api_keys.json"
    save_api_keys({"openrouter": "secret-value"}, path=keys_path)
    assert _mode(keys_path) == 0o600
    assert load_api_keys(path=keys_path) == {"openrouter": "secret-value"}

    ui_path = tmp_path / "ui_settings.json"
    _save_ui_settings_blob(
        {"policy": {"profile": "yolo", "yolo_armed": True}},
        ui_settings_path=ui_path,
    )
    assert _mode(ui_path) == 0o600
    assert _load_ui_settings_blob(ui_settings_path=ui_path)["policy"] == {
        "profile": "yolo",
        "yolo_armed": True,
    }

    embeddings_path = tmp_path / "embeddings_ui_settings.json"
    save_ui_embeddings_settings(UIEmbeddingsSettings(provider="openai"), embeddings_path)
    assert _mode(embeddings_path) == 0o600
    assert load_ui_embeddings_settings(embeddings_path).provider == "openai"

    tools_path = tmp_path / "tools.json"
    save_tools_config(ToolsConfig(shell=True, safe_mode=False), tools_path)
    assert _mode(tools_path) == 0o600
    loaded_tools = load_tools_config(tools_path)
    assert loaded_tools.shell is True and loaded_tools.safe_mode is False

    shell_path = tmp_path / "shell_config.json"
    save_shell_config(ShellConfig(allowed_commands=["ls"]), shell_path)
    assert _mode(shell_path) == 0o600
    assert load_shell_config(shell_path).allowed_commands == ["ls"]

    memory_path = tmp_path / "memory.json"
    save_memory_config(MemoryConfig(inbox_max_items=7), memory_path)
    assert _mode(memory_path) == 0o600
    assert load_memory_config(memory_path).inbox_max_items == 7

    assert _leftovers(tmp_path) == []


def test_no_config_writer_bypasses_the_private_boundary() -> None:
    """Guard the class: config persistence must not return to write_text."""
    scanned = sorted((PROJECT_ROOT / "config").glob("*.py"))
    scanned.append(PROJECT_ROOT / "server" / "http" / "common" / "ui_settings.py")
    offenders: list[str] = []
    for source_path in scanned:
        if source_path.name == "private_json.py":
            continue
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"write_text", "write_bytes"}:
                    offenders.append(f"{source_path.name}:{node.lineno}")
    assert offenders == []


def test_save_api_keys_parent_mkdir_failure_is_raw_oserror(tmp_path: Path) -> None:
    """DOT P3 on #484: mkdir failure keeps the pre-existing raw OSError type.

    Before the write_private_json migration, save_api_keys created the
    parent directory outside the try that wraps write failures in
    ApiKeyStoreError. A parent path blocked by a regular file must surface
    as OSError, not ApiKeyStoreError.
    """
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(OSError) as excinfo:
        save_api_keys({"openrouter": "secret-value"}, path=blocker / "api_keys.json")
    assert not isinstance(excinfo.value, ApiKeyStoreError)


def test_load_api_keys_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    keys_path = tmp_path / "api_keys.json"
    keys_path.write_text('{"openai": "first-value", "openai": "second-value"}', encoding="utf-8")
    with pytest.raises(ApiKeyStoreError):
        load_api_keys(path=keys_path)


def test_load_api_keys_rejects_normalized_provider_collision(tmp_path: Path) -> None:
    keys_path = tmp_path / "api_keys.json"
    keys_path.write_text('{"OpenAI": "first-value", " openai ": "second-value"}', encoding="utf-8")
    with pytest.raises(ApiKeyStoreError) as excinfo:
        load_api_keys(path=keys_path)
    assert "first-value" not in str(excinfo.value)
    assert "second-value" not in str(excinfo.value)


def test_load_api_keys_blank_entry_does_not_collide_and_bom_tolerated(
    tmp_path: Path,
) -> None:
    keys_path = tmp_path / "api_keys.json"
    keys_path.write_text('\ufeff{"openai": "", "OpenAI": "kept-value"}', encoding="utf-8")
    assert load_api_keys(path=keys_path) == {"openai": "kept-value"}


def test_save_api_keys_rejects_normalized_provider_collision(tmp_path: Path) -> None:
    keys_path = tmp_path / "api_keys.json"
    save_api_keys({"openai": "previous-value"}, path=keys_path)
    with pytest.raises(ApiKeyStoreError) as excinfo:
        save_api_keys(
            {"OpenAI": "first-value", " openai ": "second-value"},
            path=keys_path,
        )
    assert "first-value" not in str(excinfo.value)
    assert "second-value" not in str(excinfo.value)
    # Rejected before any write: the previous credential survives.
    assert load_api_keys(path=keys_path) == {"openai": "previous-value"}


def test_save_api_keys_blank_entry_does_not_collide(tmp_path: Path) -> None:
    keys_path = tmp_path / "api_keys.json"
    save_api_keys({"openai": "", "OpenAI": "kept-value", " ": "orphan"}, path=keys_path)
    assert load_api_keys(path=keys_path) == {"openai": "kept-value"}
