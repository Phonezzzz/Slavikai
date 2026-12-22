"""Slice 133: bounded file read before strict parse.

Provider/stream/sync bodies are bounded (Slice 124-132) and the
ChatGPT plan record has MAX_RECORD, but the operator config loaders,
the skills manifest and the candidate fingerprint read the whole file
with ``read_text`` before any parse boundary could fire: an oversize
or substituted file materialized in memory whole. Legitimate files
are hundreds of bytes (configs) to tens of KiB (manifest).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.api_keys import ApiKeyStoreError, load_api_keys
from config.http_server_config import load_http_server_config
from config.memory_config import load_memory_config
from config.model_store import load_model_configs
from config.private_json import write_private_json
from config.shell_config import load_shell_config
from config.tools_config import load_tools_config
from config.ui_embeddings_settings import load_ui_embeddings_settings
from core.skills.candidates import _read_fingerprint
from core.skills.manifest import SkillManifestError, load_manifest
from llm.strict_json import MAX_JSON_FILE_BYTES, read_bounded_text_file

OVERSIZE = MAX_JSON_FILE_BYTES + 1


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _oversize_json(tmp_path: Path, name: str, payload: dict) -> Path:
    text = json.dumps(payload)
    assert len(text) > MAX_JSON_FILE_BYTES
    return _write(tmp_path, name, text)


def test_helper_exact_limit_and_oversize(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_bytes(b"x" * 16)
    assert read_bounded_text_file(path, limit=16) == "x" * 16
    path.write_bytes(b"secret-marker" + b"x" * 16)
    with pytest.raises(ValueError, match="too large") as excinfo:
        read_bounded_text_file(path, limit=16)
    assert "secret-marker" not in str(excinfo.value)


def test_helper_bom_and_decode_error_and_missing(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    path.write_bytes(b"\xef\xbb\xbf{}")
    assert read_bounded_text_file(path, encoding="utf-8-sig") == "{}"
    path.write_bytes(b"\xff\xfe{}")
    with pytest.raises(UnicodeDecodeError):
        read_bounded_text_file(path)
    with pytest.raises(OSError):
        read_bounded_text_file(tmp_path / "missing.json")


def test_model_config_oversize_rejected(tmp_path: Path) -> None:
    path = _oversize_json(
        tmp_path,
        "model_config.json",
        {"main": {"provider": "x", "model": "m", "system_prompt": "x" * OVERSIZE}},
    )
    with pytest.raises(ValueError, match="too large"):
        load_model_configs(path)


def test_api_keys_oversize_stays_typed(tmp_path: Path) -> None:
    path = _oversize_json(tmp_path, "api_keys.json", {"openai": "k" * OVERSIZE})
    with pytest.raises(ApiKeyStoreError, match="too large"):
        load_api_keys(path=path)


@pytest.mark.parametrize(
    "loader,name",
    [
        (load_memory_config, "memory.json"),
        (load_tools_config, "tools.json"),
        (load_shell_config, "shell_config.json"),
        (load_http_server_config, "http_server.json"),
    ],
)
def test_config_loaders_oversize_stays_typed(tmp_path: Path, loader, name: str) -> None:
    path = _oversize_json(tmp_path, name, {"pad": "x" * OVERSIZE})
    with pytest.raises(RuntimeError, match="too large"):
        loader(path)


def test_ui_embeddings_oversize_degrades_to_local(tmp_path: Path) -> None:
    blob = {"memory": {"embeddings": {"provider": "openai"}}}
    small = _write(tmp_path, "ui_settings.json", json.dumps(blob))
    assert load_ui_embeddings_settings(path=small).provider == "openai"
    path = _oversize_json(tmp_path, "ui_settings_big.json", {**blob, "pad": "x" * OVERSIZE})
    assert load_ui_embeddings_settings(path=path).provider == "local"


def test_manifest_oversize_stays_typed(tmp_path: Path) -> None:
    path = _oversize_json(
        tmp_path,
        "skills.manifest.json",
        {"manifest_version": 2, "skills": [], "pad": "x" * OVERSIZE},
    )
    with pytest.raises(SkillManifestError, match="too large"):
        load_manifest(path)


def test_candidate_fingerprint_oversize_is_none(tmp_path: Path) -> None:
    path = _write(tmp_path, "cand.md", "---\nfingerprint: abc123\n---\n" + "y" * OVERSIZE)
    assert _read_fingerprint(path) is None
    small = _write(tmp_path, "small.md", "---\nfingerprint: abc123\n---\nbody\n")
    assert _read_fingerprint(small) == "abc123"


def test_write_private_json_oversize_leaves_previous_intact(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    write_private_json(path, {"a": 1})
    before = path.read_bytes()
    with pytest.raises(ValueError, match="too large"):
        write_private_json(path, {"pad": "x" * OVERSIZE})
    assert path.read_bytes() == before
