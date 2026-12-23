"""Slice 101: bounded+strict reads of persisted security configs.

The desktop approval store and the host-bridge config (roots and
process profiles, two readers of the same file) were the last
security-state readers using plain json.loads(read_text()):
duplicate keys silently kept the last value (a duplicated root
mode ro->rw or rule effect deny->allow widened access) and the
bridge config had no accumulation bound at all. They now mirror
the config loaders: read_bounded_text_file + loads_strict.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.desktop_policy import (
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyStore,
)
from host_bridge.fs import BridgeConfigError, load_registry
from host_bridge.process import load_profiles
from llm.strict_json import MAX_JSON_FILE_BYTES


@pytest.fixture()
def home(tmp_path: Path) -> Path:
    fake_home = tmp_path / "home"
    (fake_home / "Project" / "work").mkdir(parents=True)
    return fake_home


def _bridge_env(tmp_path: Path, text: str) -> dict[str, str]:
    config = tmp_path / "host-bridge.json"
    config.write_text(text, encoding="utf-8")
    return {"SLAVIK_HOST_BRIDGE_CONFIG": str(config)}


def _rule_json() -> str:
    rule = DesktopApprovalRule.create(
        effect="deny",
        source="persistent",
        scope=DesktopApprovalScope(
            tool="desktop_file_delete",
            action="delete",
            target_pattern="/tmp/blocked.iso",
            risk_class="destructive",
        ),
    )
    return json.dumps([rule.to_dict()])


# --- desktop approval store ---


def test_desktop_store_rejects_duplicate_effect_key(tmp_path: Path) -> None:
    path = tmp_path / "approvals.json"
    text = _rule_json().replace('"effect": "deny"', '"effect": "deny", "effect": "allow"')
    assert '"effect": "allow"' in text
    path.write_text(text, encoding="utf-8")
    store = DesktopPolicyStore(path)
    with pytest.raises(ValueError):
        store.list_rules()


def test_desktop_store_rejects_oversize_without_partial_load(tmp_path: Path) -> None:
    path = tmp_path / "approvals.json"
    path.write_text("[" + " " * 5000 + "]", encoding="utf-8")
    store = DesktopPolicyStore(path, max_load_bytes=1024)
    with pytest.raises(ValueError):
        store.list_rules()


def test_desktop_store_rejects_non_finite(tmp_path: Path) -> None:
    path = tmp_path / "approvals.json"
    path.write_text('[{"effect": NaN}]', encoding="utf-8")
    store = DesktopPolicyStore(path)
    with pytest.raises(ValueError):
        store.list_rules()


def test_desktop_store_valid_and_bom_still_load(tmp_path: Path) -> None:
    path = tmp_path / "approvals.json"
    path.write_bytes(b"\xef\xbb\xbf" + _rule_json().encode("utf-8"))
    store = DesktopPolicyStore(path)
    rules = store.list_rules()
    assert [rule.effect for rule in rules] == ["deny"]


# --- host-bridge config: roots reader ---


def test_bridge_config_rejects_duplicate_mode(tmp_path: Path, home: Path) -> None:
    env = _bridge_env(
        tmp_path,
        '{"roots": [{"id": "a", "path": "~/Project/work", "mode": "ro", "mode": "rw"}]}',
    )
    with pytest.raises(BridgeConfigError):
        load_registry(env=env, home=home)


def test_bridge_config_rejects_oversize(tmp_path: Path, home: Path) -> None:
    pad = "y" * (MAX_JSON_FILE_BYTES + 1)
    env = _bridge_env(
        tmp_path,
        f'{{"roots": [{{"id": "a", "path": "~/Project/work", "mode": "ro"}}], "pad": "{pad}"}}',
    )
    with pytest.raises(BridgeConfigError):
        load_registry(env=env, home=home)


def test_bridge_config_rejects_non_finite(tmp_path: Path, home: Path) -> None:
    env = _bridge_env(tmp_path, '{"roots": [], "x": NaN}')
    with pytest.raises(BridgeConfigError):
        load_registry(env=env, home=home)


def test_bridge_config_valid_and_bom_still_load(tmp_path: Path, home: Path) -> None:
    config = tmp_path / "host-bridge.json"
    config.write_bytes(
        b"\xef\xbb\xbf" + b'{"roots": [{"id": "a", "path": "~/Project/work", "mode": "ro"}]}'
    )
    registry = load_registry(env={"SLAVIK_HOST_BRIDGE_CONFIG": str(config)}, home=home)
    assert registry.describe() == [{"id": "a", "mode": "ro"}]


# --- host-bridge config: process profiles reader (same file) ---


def test_profiles_reader_rejects_duplicate_binary(tmp_path: Path, home: Path) -> None:
    env = _bridge_env(
        tmp_path,
        '{"roots": [{"id": "a", "path": "~/Project/work", "mode": "ro"}]}',
    )
    registry = load_registry(env=env, home=home)
    # The file changes after the roots read: the profiles reader
    # must apply the same strict contract to the same file.
    Path(env["SLAVIK_HOST_BRIDGE_CONFIG"]).write_text(
        '{"process_profiles": [{"id": "p", "binary": "/bin/true", "binary": "/bin/false"}]}',
        encoding="utf-8",
    )
    with pytest.raises(BridgeConfigError):
        load_profiles(registry)


def test_profiles_reader_rejects_oversize(tmp_path: Path, home: Path) -> None:
    env = _bridge_env(
        tmp_path,
        '{"roots": [{"id": "a", "path": "~/Project/work", "mode": "ro"}]}',
    )
    registry = load_registry(env=env, home=home)
    pad = "y" * (MAX_JSON_FILE_BYTES + 1)
    Path(env["SLAVIK_HOST_BRIDGE_CONFIG"]).write_text(
        f'{{"process_profiles": [], "pad": "{pad}"}}', encoding="utf-8"
    )
    with pytest.raises(BridgeConfigError):
        load_profiles(registry)
