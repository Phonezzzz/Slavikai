"""Bounded + strict ui_settings reads (slice 99).

Every config/ loader of ui_settings.json reads bounded
(MAX_JSON_FILE_BYTES) + loads_strict, and write_private_json refuses
to save past the same bound; the server-side blob reader was the one
unbounded plain-json.loads reader of the same file, and the legacy
web-search key file was read unbounded per resolve.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm.strict_json import MAX_JSON_FILE_BYTES
from server.http.common import ui_settings
from server.http.common.ui_settings import _load_legacy_tool_api_key, _load_ui_settings_blob


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_normal_settings_still_load(tmp_path: Path) -> None:
    path = _write(tmp_path / "ui_settings.json", json.dumps({"policy_profile": "strict"}))
    assert _load_ui_settings_blob(ui_settings_path=path) == {"policy_profile": "strict"}


def test_bom_settings_still_load(tmp_path: Path) -> None:
    path = tmp_path / "ui_settings.json"
    path.write_bytes(b'\xef\xbb\xbf{"policy_profile": "strict"}')
    assert _load_ui_settings_blob(ui_settings_path=path) == {"policy_profile": "strict"}


def test_oversize_settings_degrade_to_defaults_not_truncated(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "ui_settings.json",
        json.dumps({"x": "A" * (MAX_JSON_FILE_BYTES + 1)}),
    )
    assert _load_ui_settings_blob(ui_settings_path=path) == {}


def test_at_bound_settings_still_load(tmp_path: Path) -> None:
    payload = {"x": ""}
    overhead = len(json.dumps(payload).encode("utf-8"))
    payload["x"] = "A" * (MAX_JSON_FILE_BYTES - overhead)
    path = _write(tmp_path / "ui_settings.json", json.dumps(payload))
    assert _load_ui_settings_blob(ui_settings_path=path) == payload


def test_duplicate_key_does_not_switch_posture_last_wins(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "ui_settings.json",
        '{"policy_profile": "strict", "policy_profile": "permissive"}',
    )
    assert _load_ui_settings_blob(ui_settings_path=path) == {}


def test_nested_duplicate_key_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "ui_settings.json",
        '{"tools": {"shell": false, "shell": true}}',
    )
    assert _load_ui_settings_blob(ui_settings_path=path) == {}


@pytest.mark.parametrize("raw", ['{"a": NaN}', '{"a": Infinity}', '{"a": 1e999}'])
def test_non_finite_rejected(tmp_path: Path, raw: str) -> None:
    path = _write(tmp_path / "ui_settings.json", raw)
    assert _load_ui_settings_blob(ui_settings_path=path) == {}


def test_missing_and_corrupt_still_defaults(tmp_path: Path) -> None:
    assert _load_ui_settings_blob(ui_settings_path=tmp_path / "nope.json") == {}
    path = _write(tmp_path / "ui_settings.json", "{broken")
    assert _load_ui_settings_blob(ui_settings_path=path) == {}
    path = _write(tmp_path / "ui_settings.json", "[1, 2]")
    assert _load_ui_settings_blob(ui_settings_path=path) == {}


def test_legacy_key_normal_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = _write(tmp_path / "web_search_api_key.txt", "  secret-key\n")
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", key)
    assert _load_legacy_tool_api_key("serper", "web_search") == "secret-key"


def test_legacy_key_oversize_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = _write(tmp_path / "web_search_api_key.txt", "K" * (64 * 1024 + 1))
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", key)
    assert _load_legacy_tool_api_key("serper", "web_search") is None


def test_legacy_key_undecodable_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = tmp_path / "web_search_api_key.txt"
    key.write_bytes(b"\xff\xfe\xfd")
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", key)
    assert _load_legacy_tool_api_key("serpapi", "web_search") is None


def test_legacy_key_missing_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", tmp_path / "nope.txt")
    assert _load_legacy_tool_api_key("serper", "web_search") is None


def test_legacy_key_bom_stripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key = tmp_path / "web_search_api_key.txt"
    key.write_bytes(b"\xef\xbb\xbfsecret-key\n")
    monkeypatch.setattr(ui_settings, "WEB_SEARCH_LEGACY_API_KEY_PATH", key)
    assert _load_legacy_tool_api_key("serper", "web_search") == "secret-key"
