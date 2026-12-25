"""Origin deployment layout: ``.run`` symlinks to a persistent data dir.

Every durable store the server opens under ``PROJECT_ROOT/.run`` must
work when ``.run`` itself is a symlink to a qualified private
directory outside the code tree.  PreferencesStore and state_backup
qualify the link target explicitly (their own test files cover the
refusals); the stores below never rejected a symlinked parent, and
these tests pin that deployment contract so a future hardening pass
cannot silently re-break the origin boot the way the preferences
qualification did.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from config.private_json import write_private_json
from core.bridge_effect_store import BridgeEffectStore
from core.desktop_policy import (
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyStore,
)
from core.task_run_storage import TaskRunStore
from core.workspace_process_registry import WorkspaceProcessRegistry
from core.workspace_process_service import UnavailableWorkspaceProcessBackend
from server.ui_session_storage import SQLiteUISessionStorage


def _run_link(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "state" / "data"
    data.mkdir(parents=True)
    data.chmod(0o700)
    root = tmp_path / "project"
    root.mkdir()
    link = root / ".run"
    link.symlink_to(data, target_is_directory=True)
    return link, data


def _user_version(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])


def test_ui_sessions_store_under_symlinked_run(tmp_path: Path) -> None:
    link, data = _run_link(tmp_path)
    storage = SQLiteUISessionStorage(link / "ui_sessions.db")
    assert (data / "ui_sessions.db").is_file()
    assert _user_version(data / "ui_sessions.db") == 4
    assert storage.load_sessions() == []


def test_task_run_store_under_symlinked_run(tmp_path: Path) -> None:
    link, data = _run_link(tmp_path)
    TaskRunStore(link / "task_runs.db")
    assert (data / "task_runs.db").is_file()
    assert _user_version(data / "task_runs.db") == 11
    assert (data / "task_runs.db").stat().st_mode & 0o777 == 0o600


def test_bridge_effect_store_under_symlinked_run(tmp_path: Path) -> None:
    link, data = _run_link(tmp_path)
    BridgeEffectStore(link / "bridge_effects.db")
    assert (data / "bridge_effects.db").is_file()
    assert (data / "bridge_effects.db").stat().st_mode & 0o777 == 0o600


def test_desktop_policy_store_under_symlinked_run(tmp_path: Path) -> None:
    link, data = _run_link(tmp_path)
    store = DesktopPolicyStore(link / "desktop_approvals.json")
    rule = DesktopApprovalRule.create(
        effect="allow",
        source="persistent",
        scope=DesktopApprovalScope(
            tool="desktop_file_delete",
            action="delete",
            target_pattern=str(tmp_path / "Downloads" / "**"),
            risk_class="destructive",
        ),
        description="downloads only",
    )
    store.add_rule(rule)
    assert (data / "desktop_approvals.json").is_file()
    assert (data / "desktop_approvals.json").stat().st_mode & 0o777 == 0o600
    assert DesktopPolicyStore(link / "desktop_approvals.json").list_rules() == [rule]


def test_ui_settings_write_under_symlinked_run(tmp_path: Path) -> None:
    link, data = _run_link(tmp_path)
    write_private_json(link / "ui_settings.json", {"theme": "oled"})
    assert json.loads((data / "ui_settings.json").read_text(encoding="utf-8")) == {"theme": "oled"}
    assert (data / "ui_settings.json").stat().st_mode & 0o777 == 0o600


def test_process_registry_under_symlinked_run(tmp_path: Path) -> None:
    link, data = _run_link(tmp_path)
    registry = WorkspaceProcessRegistry(
        link / "processes" / "registry.sqlite3",
        backend=UnavailableWorkspaceProcessBackend(),
    )
    assert registry is not None
    assert (data / "processes" / "registry.sqlite3").is_file()
    assert (data / "processes").stat().st_mode & 0o777 == 0o700
    assert (data / "processes" / "registry.sqlite3").stat().st_mode & 0o777 == 0o600
