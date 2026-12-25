"""E08 clean/backup-restore data-safety mechanism tests.

All state is isolated under tmp_path; the operator's real .run is
never touched. The mechanism under test is scripts/state_backup.py:
clean preserves durable state, destructive runtime-state deletion is
explicitly confirmed, and backup/restore round-trips project-local
state without overwriting an existing instance.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_state_backup() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "state_backup", ROOT / "scripts" / "state_backup.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


state_backup = _load_state_backup()


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _make_db(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE item (value TEXT NOT NULL)")
        conn.execute("INSERT INTO item VALUES (?)", (value,))


def _read_db(path: Path) -> str:
    with sqlite3.connect(path) as conn:
        row = conn.execute("SELECT value FROM item").fetchone()
    assert row is not None
    return str(row[0])


def _live_server_pid(root: Path) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "-m", "server"]
    )
    _write(root / ".run" / "slavikai-prod.pid", str(process.pid))
    return process


def _seed_state(root: Path) -> None:
    _make_db(root / ".run" / "ui_sessions.db", "session")
    _make_db(root / ".run" / "task_runs.db", "run")
    _write(
        root / ".run" / "ui_settings.json",
        '{"theme":"oled","providers":{"deepseek":{"api_key":"topsecret-value"}}}',
    )
    _write(root / ".run" / "desktop_approvals.json", '{"approved":[]}')
    _write(
        root / "config" / "model_config.json",
        '{"main":{"provider":"local","api_key":"topsecret-value",'
        '"extra_headers":{"Authorization":"topsecret-value"}}}',
    )
    _write(root / "config" / "http_server.json", '{"host":"0.0.0.0","port":8000}')
    _write(root / "config" / "api_keys.json", '{"deepseek":"topsecret-value"}')
    _write(root / ".env", "SLAVIK_API_TOKEN=topsecret-value\n")
    _make_db(root / "memory" / "memory.db", "owner-memory")
    _make_db(root / "memory" / "vectors.db", "derived")
    principal = "a" * 64
    _make_db(root / "memory" / "principals" / principal / "memory.db", "member-memory")
    _write(root / "sandbox" / "project" / "note.txt", "user file")
    _write(root / "sandbox-principals" / principal / "project" / "note.txt", "member file")
    _write(root / "skills" / "_candidates" / "candidate.md", "candidate")


def test_clean_preserves_durable_state_and_removes_only_ephemera(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait(timeout=5)
    _write(root / ".run" / "slavikai-prod.pid", str(dead.pid))
    _write(root / ".run" / "slavikai-prod.log", "log")
    _write(root / ".run" / "ci-artifacts" / "pytest.txt", "ci")
    _write(root / ".pytest_cache" / "state", "cache")
    _write(root / "ui" / "dist" / "index.html", "built")
    _write(root / "server" / "__pycache__" / "app.pyc", b"pyc")
    _write(root / "sandbox" / "project" / "keep.pyc", b"user artifact")

    state_backup.clean(str(root), ".run")

    assert _read_db(root / ".run" / "ui_sessions.db") == "session"
    assert (root / ".run" / "ui_settings.json").exists()
    assert (root / "config" / "model_config.json").exists()
    assert _read_db(root / "memory" / "memory.db") == "owner-memory"
    assert (root / "sandbox" / "project" / "note.txt").exists()
    assert (root / "sandbox" / "project" / "keep.pyc").exists()
    assert not (root / ".run" / "slavikai-prod.pid").exists()
    assert not (root / ".run" / "slavikai-prod.log").exists()
    assert not (root / ".run" / "ci-artifacts").exists()
    assert not (root / ".pytest_cache").exists()
    assert not (root / "ui" / "dist").exists()
    assert not (root / "server" / "__pycache__").exists()


@pytest.mark.parametrize("run_dir", ["../outside", "config", ".", "/tmp"])
def test_clean_refuses_unsafe_run_dir(tmp_path: Path, run_dir: str) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    with pytest.raises(state_backup.StateBackupError):
        state_backup.clean(str(root), run_dir)
    assert (root / ".run" / "ui_settings.json").exists()


def test_clean_refuses_live_server_pid(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    process = _live_server_pid(root)
    try:
        _write(root / ".pytest_cache" / "state", "cache")
        with pytest.raises(state_backup.StateBackupError, match="still running"):
            state_backup.clean(str(root), ".run")
    finally:
        process.terminate()
        process.wait(timeout=5)
    # Refusal happens before any deletion.
    assert (root / ".pytest_cache" / "state").exists()
    assert (root / ".run" / "slavikai-prod.pid").exists()


def test_clean_ui_refuses_live_server_and_preserves_tracking(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    process = _live_server_pid(root)
    _write(root / ".run" / "ui-server.pid", str(process.pid))
    try:
        _write(root / ".run" / "ui-server.log", "log")
        _write(root / "ui" / "dist" / "index.html", "built")
        with pytest.raises(state_backup.StateBackupError, match="still running"):
            state_backup.clean_ui(str(root), ".run")
    finally:
        process.terminate()
        process.wait(timeout=5)
    assert (root / ".run" / "ui-server.pid").exists()
    assert (root / "ui" / "dist" / "index.html").exists()


def _hold_server_operation_lock(root: Path) -> int:
    """Hold the lease the way a live server does: shared, no pid file.

    A systemd-managed server writes no pid file, so pid checks alone
    cannot see it; it holds ``.state-operation.lock`` shared for its
    whole lifetime (``_state_operation_shared_lock``).
    """
    import fcntl

    fd = os.open(root / state_backup.STATE_LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    return fd


@pytest.mark.parametrize(
    ("operation", "target"),
    [
        (lambda root: state_backup.clean(str(root), ".run"), "ui/dist/index.html"),
        (lambda root: state_backup.clean_ui(str(root), ".run"), "ui/dist/index.html"),
        (
            lambda root: state_backup.clean_ui_dist(str(root), ".run"),
            "ui/dist/index.html",
        ),
        (lambda root: state_backup.clean_venv(str(root), "venv"), "venv/bin/python"),
    ],
    ids=["clean", "clean-ui", "clean-ui-dist", "clean-venv"],
)
def test_ordinary_clean_refuses_held_server_lock_without_pid_file(
    tmp_path: Path, operation: Callable[[Path], None], target: str
) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    _write(root / "ui" / "dist" / "index.html", "built")
    _write(root / ".pytest_cache" / "state", "cache")
    _write(root / "venv" / "bin" / "python", "fake")
    assert not list((root / ".run").glob("*.pid"))
    fd = _hold_server_operation_lock(root)
    try:
        with pytest.raises(state_backup.StateBackupError, match="lease is held"):
            operation(root)
    finally:
        os.close(fd)
    # Refusal happens before any deletion: served artifacts stay.
    assert (root / target).exists()
    assert (root / "ui" / "dist" / "index.html").exists()
    assert (root / ".pytest_cache" / "state").exists()
    assert (root / "venv" / "bin" / "python").exists()
    # Once the server stops, the same clean proceeds.
    operation(root)
    assert not (root / target).exists()


def test_clean_refuses_held_task_run_lease_without_pid_file(tmp_path: Path) -> None:
    import fcntl

    root = tmp_path / "project"
    _seed_state(root)
    _write(root / "ui" / "dist" / "index.html", "built")
    assert not list((root / ".run").glob("*.pid"))
    fd = os.open(root / ".run" / "task_runs.db", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(state_backup.StateBackupError, match="lease is held"):
            state_backup.clean(str(root), ".run")
    finally:
        os.close(fd)
    assert (root / "ui" / "dist" / "index.html").exists()


def test_clean_runtime_state_requires_exact_confirmation(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    for confirm in ("", "yes", "DELETE", "delete-runtime-state"):
        with pytest.raises(state_backup.StateBackupError, match="confirmation"):
            state_backup.clean_runtime_state(str(root), confirm)
        assert (root / ".run" / "ui_settings.json").exists()

    state_backup.clean_runtime_state(str(root), state_backup.CONFIRM_RUNTIME_STATE)

    assert not (root / ".run").exists()
    assert (root / "config" / "model_config.json").exists()
    assert _read_db(root / "memory" / "memory.db") == "owner-memory"
    assert (root / "sandbox" / "project" / "note.txt").exists()


def test_clean_venv_only_removes_direct_venv_child(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _write(root / "venv" / "bin" / "python", "fake")
    _write(root / "config" / "keep.json", "{}")
    for unsafe in ("config", "../venv", str(tmp_path / "elsewhere" / "venv")):
        with pytest.raises(state_backup.StateBackupError):
            state_backup.clean_venv(str(root), unsafe)
    assert (root / "config" / "keep.json").exists()
    state_backup.clean_venv(str(root), "venv")
    assert not (root / "venv").exists()


def test_backup_restore_round_trip_project_local_state(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _seed_state(source)
    _write(source / ".run" / "slavikai-prod.log", "ephemeral")
    _write(source / "logs" / "trace.log", "diagnostic")
    target.mkdir()
    # Fresh checkout fixtures that restore must not overwrite.
    _write(target / "sandbox" / "shell_config.json", "{}")
    _write(target / "sandbox" / "audio" / "test.wav", b"fixture")
    archive = tmp_path / "backup.tar.gz"

    state_backup.backup(str(source), str(archive))

    assert archive.stat().st_mode & 0o777 == 0o600
    with tarfile.open(archive, "r:gz") as tar:
        names = set(tar.getnames())
    assert ".env" not in names
    assert "config/api_keys.json" not in names
    assert "config/http_server.json" not in names
    assert "memory/vectors.db" not in names
    with tarfile.open(archive, "r:gz") as tar:
        archive_bytes = b"".join(
            tar.extractfile(name).read()  # type: ignore[union-attr]
            for name in names
            if tar.getmember(name).isfile()
        )
    assert b"topsecret-value" not in archive_bytes
    assert "logs/trace.log" not in names
    assert ".run/slavikai-prod.log" not in names
    assert "sandbox/shell_config.json" not in names

    state_backup.restore(str(target), str(archive))

    assert _read_db(target / ".run" / "ui_sessions.db") == "session"
    assert _read_db(target / ".run" / "task_runs.db") == "run"
    ui_settings = json.loads((target / ".run" / "ui_settings.json").read_text(encoding="utf-8"))
    assert ui_settings == {"theme": "oled"}
    model_config = json.loads((target / "config" / "model_config.json").read_text(encoding="utf-8"))
    assert model_config == {"main": {"provider": "local"}}
    assert not (target / "config" / "http_server.json").exists()
    assert not (target / "memory" / "vectors.db").exists()
    assert (target / "config" / "model_config.json").exists()
    assert not (target / "config" / "api_keys.json").exists()
    assert not (target / ".env").exists()
    assert _read_db(target / "memory" / "memory.db") == "owner-memory"
    principal = "a" * 64
    assert _read_db(target / "memory" / "principals" / principal / "memory.db") == "member-memory"
    assert (target / "sandbox" / "project" / "note.txt").read_text(encoding="utf-8") == "user file"
    assert (target / "sandbox-principals" / principal / "project" / "note.txt").exists()
    assert (target / "skills" / "_candidates" / "candidate.md").exists()
    assert (target / "sandbox" / "audio" / "test.wav").read_bytes() == b"fixture"


def test_backup_refuses_existing_or_inside_root_output_and_live_pid(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    existing = _write(tmp_path / "existing.tar.gz", "old")
    with pytest.raises(state_backup.StateBackupError, match="overwrite"):
        state_backup.backup(str(root), str(existing))
    with pytest.raises(state_backup.StateBackupError, match="inside the project root"):
        state_backup.backup(str(root), str(root / "backup.tar.gz"))
    process = _live_server_pid(root)
    try:
        with pytest.raises(state_backup.StateBackupError, match="still running"):
            state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_backup_refuses_symlink_in_sandbox(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    outside = _write(tmp_path / "outside.txt", "outside")
    link = root / "sandbox" / "project" / "link.txt"
    link.symlink_to(outside)
    with pytest.raises(state_backup.StateBackupError, match="symlink"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_restore_refuses_to_overwrite_existing_state(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _seed_state(source)
    _write(target / ".run" / "ui_settings.json", "existing")
    archive = tmp_path / "backup.tar.gz"
    state_backup.backup(str(source), str(archive))
    with pytest.raises(state_backup.StateBackupError, match="overwrite"):
        state_backup.restore(str(target), str(archive))
    assert (target / ".run" / "ui_settings.json").read_text(encoding="utf-8") == "existing"
    assert not (target / ".run" / "ui_sessions.db").exists()


def _craft_archive(path: Path, entries: list[dict[str, object]], files: dict[str, bytes]) -> None:
    manifest = {
        "format_version": 1,
        "created_at": "2026-12-16T00:00:00+00:00",
        "entries": entries,
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(state_backup.MANIFEST_NAME)
        info.size = len(manifest_bytes)
        info.mode = 0o600
        tar.addfile(info, io.BytesIO(manifest_bytes))
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(content))


@pytest.mark.parametrize(
    "evil_path",
    ["../escape.txt", "/tmp/escape.txt", ".env", "server/http/app.py", "config/api_keys.json"],
)
def test_restore_refuses_paths_outside_allowlist(tmp_path: Path, evil_path: str) -> None:
    target = tmp_path / "target"
    target.mkdir()
    archive = tmp_path / "evil.tar.gz"
    content = b"evil"
    import hashlib

    _craft_archive(
        archive,
        [
            {
                "path": evil_path,
                "kind": "file",
                "mode": 0o600,
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ],
        {evil_path: content},
    )
    with pytest.raises(state_backup.StateBackupError):
        state_backup.restore(str(target), str(archive))
    assert not (tmp_path / "escape.txt").exists()
    assert [child.name for child in target.iterdir()] == [state_backup.STATE_LOCK_NAME]


def test_restore_refuses_hash_mismatch_without_partial_write(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    archive = tmp_path / "bad-hash.tar.gz"
    content = b"state"
    _craft_archive(
        archive,
        [
            {
                "path": ".run/ui_settings.json",
                "kind": "file",
                "mode": 0o600,
                "size": len(content),
                "sha256": "0" * 64,
            }
        ],
        {".run/ui_settings.json": content},
    )
    with pytest.raises(state_backup.StateBackupError, match="hash mismatch"):
        state_backup.restore(str(target), str(archive))
    assert [child.name for child in target.iterdir()] == [state_backup.STATE_LOCK_NAME]


def test_makefile_clean_targets_are_guarded_and_state_preserving() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "make clean           Remove caches/build/ephemeral pid+log; keep state" in makefile
    assert "clean-runtime-state" in makefile
    assert "CONFIRM=DELETE-RUNTIME-STATE" in makefile
    assert "backup-state" in makefile
    assert "restore-state" in makefile
    clean_block = makefile.split(".PHONY: clean\n", 1)[1].split("\n\n", 1)[0]
    assert "rm -rf" not in clean_block
    assert "state_backup.py clean" in clean_block
    # Every ordinary clean target that deletes served artifacts goes
    # through the state lease in state_backup.py, never a bare rm.
    for target, command in (
        ("ui-clean", "state_backup.py clean-ui"),
        ("ui-dist-clean", "state_backup.py clean-ui-dist"),
        ("clean-venv", "state_backup.py clean-venv"),
    ):
        block = makefile.split(f".PHONY: {target}\n", 1)[1].split("\n\n", 1)[0]
        assert "rm -rf" not in block, target
        assert command in block, target


def test_backup_refuses_when_task_run_lease_is_held(tmp_path: Path) -> None:
    import fcntl

    root = tmp_path / "project"
    _seed_state(root)
    fd = os.open(root / ".run" / "task_runs.db", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(state_backup.StateBackupError, match="lease is held"):
            state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    finally:
        os.close(fd)
    assert not (tmp_path / "backup.tar.gz").exists()


def test_backup_refuses_hardlink_in_sandbox(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    outside = _write(tmp_path / "outside.txt", "outside")
    os.link(outside, root / "sandbox" / "project" / "hardlink.txt")
    with pytest.raises(state_backup.StateBackupError, match="hardlink"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_restore_refuses_nonempty_sidecar_only_target(tmp_path: Path) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _seed_state(source)
    _write(target / ".run" / "ui_sessions.db-wal", "wal")
    archive = tmp_path / "backup.tar.gz"
    state_backup.backup(str(source), str(archive))
    with pytest.raises(state_backup.StateBackupError, match="not empty"):
        state_backup.restore(str(target), str(archive))
    assert (target / ".run" / "ui_sessions.db-wal").exists()
    assert not (target / ".run" / "ui_sessions.db").exists()


def test_restore_rollback_removes_marker_staging_and_published_files(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    _write(root / ".run" / "ui_settings.json", "{}")
    _write(
        root / ".run" / state_backup.RESTORE_MARKER_NAME,
        json.dumps({"entries": [".run/ui_settings.json"]}),
    )
    _write(root / ".restore-staging-crash" / "partial", "partial")
    with pytest.raises(state_backup.StateBackupError, match="confirmation"):
        state_backup.restore_rollback(str(root), "")
    state_backup.restore_rollback(str(root), "ROLLBACK-RESTORE")
    assert not (root / ".run" / "ui_settings.json").exists()
    assert not (root / ".run" / state_backup.RESTORE_MARKER_NAME).exists()
    assert not (root / ".restore-staging-crash").exists()


def test_backup_includes_sandbox_root_files_and_journal_suffix(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    _seed_state(source)
    _write(source / "sandbox" / "notes.txt", "owner root file")
    _write(source / "sandbox" / "project" / "notes-journal", "not a sidecar")
    _write(
        source / "sandbox-principals" / ("a" * 64) / "notes.txt",
        "member root file",
    )
    target.mkdir()
    archive = tmp_path / "backup.tar.gz"
    state_backup.backup(str(source), str(archive))
    state_backup.restore(str(target), str(archive))
    assert (target / "sandbox" / "notes.txt").read_text(encoding="utf-8") == ("owner root file")
    assert (target / "sandbox" / "project" / "notes-journal").read_text(
        encoding="utf-8"
    ) == "not a sidecar"
    assert (target / "sandbox-principals" / ("a" * 64) / "notes.txt").read_text(
        encoding="utf-8"
    ) == "member root file"


def test_state_lease_lock_inode_survives_failed_acquire(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    with state_backup._state_lease(root, root / ".run"):
        lock = root / state_backup.STATE_LOCK_NAME
        inode = lock.stat().st_ino
        with pytest.raises(state_backup.StateBackupError, match="already running"):
            with state_backup._state_lease(root, root / ".run"):
                pass
        assert lock.exists()
        assert lock.stat().st_ino == inode
        with pytest.raises(state_backup.StateBackupError, match="already running"):
            with state_backup._state_lease(root, root / ".run"):
                pass


def test_restore_rollback_with_hardlinked_task_runs_db(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _make_db(root / ".run" / "task_runs.db", "run")
    staging = root / ".restore-staging-crash"
    staging.mkdir(parents=True)
    os.link(root / ".run" / "task_runs.db", staging / "task_runs.db")
    _write(
        root / ".run" / state_backup.RESTORE_MARKER_NAME,
        json.dumps({"entries": [".run/task_runs.db"]}),
    )
    state_backup.restore_rollback(str(root), "ROLLBACK-RESTORE")
    assert not (root / ".run" / "task_runs.db").exists()
    assert not staging.exists()
    assert not (root / ".run" / state_backup.RESTORE_MARKER_NAME).exists()


def test_backup_refuses_manifest_over_restore_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    monkeypatch.setattr(state_backup, "MAX_MANIFEST_BYTES", 10)
    with pytest.raises(state_backup.StateBackupError, match="manifest exceeds"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_backup_refuses_staged_snapshot_over_file_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    real_snapshot = state_backup._snapshot_sqlite

    def oversized_snapshot(source: Path, dest: Path) -> tuple[int, str, int]:
        _size, digest, version = real_snapshot(source, dest)
        return state_backup.MAX_BACKUP_FILE_BYTES + 1, digest, version

    monkeypatch.setattr(state_backup, "_snapshot_sqlite", oversized_snapshot)
    with pytest.raises(state_backup.StateBackupError, match="staged state file"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_backup_refuses_symlinked_memory_root(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    real_memory = tmp_path / "real-memory"
    _make_db(real_memory / "memory.db", "memory")
    import shutil

    shutil.rmtree(root / "memory")
    (root / "memory").symlink_to(real_memory, target_is_directory=True)
    with pytest.raises(state_backup.StateBackupError, match="memory is not"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_state_lease_checks_incomplete_restore_under_lock(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    # Marker appears after the pre-lock check would have run; entering
    # the lease must still refuse.
    _write(root / ".run" / state_backup.RESTORE_MARKER_NAME, "{}")
    with pytest.raises(state_backup.StateBackupError, match="incomplete restore"):
        with state_backup._state_lease(root, root / ".run"):
            pass
    with state_backup._state_lease(root, root / ".run", allow_incomplete=True):
        pass


def _symlinked_run(root: Path, data: Path) -> Path:
    """Origin layout: root/.run -> qualified persistent data dir."""
    data.mkdir(parents=True, exist_ok=True)
    data.chmod(0o700)
    root.mkdir(parents=True, exist_ok=True)
    (root / ".run").symlink_to(data, target_is_directory=True)
    return data


def test_backup_and_restore_through_qualified_symlinked_run(tmp_path: Path) -> None:
    root = tmp_path / "project"
    data = _symlinked_run(root, tmp_path / "state" / "data")
    _make_db(data / "ui_sessions.db", "session")
    _make_db(data / "task_runs.db", "run")
    _write(data / "ui_settings.json", '{"theme":"oled"}')
    archive = tmp_path / "backup.tar.gz"
    state_backup.backup(str(root), str(archive))
    assert archive.is_file()

    restored_root = tmp_path / "restored"
    restored_data = _symlinked_run(restored_root, tmp_path / "restored-state" / "data")
    state_backup.restore(str(restored_root), str(archive))
    assert _read_db(restored_data / "ui_sessions.db") == "session"
    assert _read_db(restored_data / "task_runs.db") == "run"
    assert json.loads((restored_data / "ui_settings.json").read_text(encoding="utf-8")) == {
        "theme": "oled"
    }
    assert (restored_root / ".run").is_symlink()


def test_restore_refuses_non_empty_symlinked_run_target(tmp_path: Path) -> None:
    root = tmp_path / "project"
    _seed_state(root)
    archive = tmp_path / "backup.tar.gz"
    state_backup.backup(str(root), str(archive))

    restored_root = tmp_path / "restored"
    restored_data = _symlinked_run(restored_root, tmp_path / "restored-state" / "data")
    _write(restored_data / "existing.txt", "keep")
    with pytest.raises(state_backup.StateBackupError, match="not empty"):
        state_backup.restore(str(restored_root), str(archive))
    assert (restored_data / "existing.txt").read_text(encoding="utf-8") == "keep"
    assert not (restored_data / "ui_sessions.db").exists()


@pytest.mark.parametrize("mode", [0o777, 0o770])
def test_backup_refuses_writable_symlinked_run_target(tmp_path: Path, mode: int) -> None:
    root = tmp_path / "project"
    data = _symlinked_run(root, tmp_path / "state" / "data")
    _make_db(data / "task_runs.db", "run")
    data.chmod(mode)
    with pytest.raises(state_backup.StateBackupError, match="writable"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_backup_refuses_dangling_symlinked_run(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir(parents=True)
    missing = tmp_path / "missing-data"
    (root / ".run").symlink_to(missing, target_is_directory=True)
    with pytest.raises(state_backup.StateBackupError):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not missing.exists()
    assert not (tmp_path / "backup.tar.gz").exists()


def test_backup_refuses_symlinked_run_to_file(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("victim", encoding="utf-8")
    (root / ".run").symlink_to(victim)
    with pytest.raises(state_backup.StateBackupError):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert victim.read_text(encoding="utf-8") == "victim"


def test_backup_refuses_symlink_inside_symlinked_run(tmp_path: Path) -> None:
    root = tmp_path / "project"
    data = _symlinked_run(root, tmp_path / "state" / "data")
    _make_db(data / "task_runs.db", "run")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (data / "planted.txt").symlink_to(outside)
    with pytest.raises(state_backup.StateBackupError, match="symlink"):
        state_backup.backup(str(root), str(tmp_path / "backup.tar.gz"))
    assert not (tmp_path / "backup.tar.gz").exists()


def test_clean_through_symlinked_run_preserves_state(tmp_path: Path) -> None:
    root = tmp_path / "project"
    data = _symlinked_run(root, tmp_path / "state" / "data")
    _make_db(data / "task_runs.db", "run")
    _write(data / "ui_settings.json", '{"theme":"oled"}')
    _write(data / "slavikai-prod.log", "log")
    _write(root / "ui" / "dist" / "index.html", "built")
    state_backup.clean(str(root), ".run")
    assert _read_db(data / "task_runs.db") == "run"
    assert (data / "ui_settings.json").exists()
    assert not (data / "slavikai-prod.log").exists()
    assert not (root / "ui" / "dist").exists()
    assert (root / ".run").is_symlink()


def test_clean_runtime_state_empties_symlinked_run_target_and_keeps_link(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    data = _symlinked_run(root, tmp_path / "state" / "data")
    _make_db(data / "task_runs.db", "run")
    _write(data / "ui_settings.json", '{"theme":"oled"}')
    _write(data / "processes" / "registry.sqlite3", "registry")
    state_backup.clean_runtime_state(str(root), state_backup.CONFIRM_RUNTIME_STATE)
    assert list(data.iterdir()) == []
    assert data.is_dir()
    assert (root / ".run").is_symlink()


def test_clean_runtime_state_refuses_writable_symlinked_run_target(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    data = _symlinked_run(root, tmp_path / "state" / "data")
    _write(data / "ui_settings.json", '{"theme":"oled"}')
    data.chmod(0o777)
    with pytest.raises(state_backup.StateBackupError, match="writable"):
        state_backup.clean_runtime_state(str(root), state_backup.CONFIRM_RUNTIME_STATE)
    assert (data / "ui_settings.json").exists()
