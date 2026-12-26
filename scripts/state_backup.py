#!/usr/bin/env python3
"""Safe clean and project-local state backup/restore for SlavikAI (E08).

``make clean`` is a cache/build cleanup, not a data deletion command:
durable state under ``.run`` (UI sessions, preferences/settings,
desktop approvals, task-run and bridge-effect journals), local config,
memory databases and sandbox files survive it. Deleting the runtime
state directory is a separate, explicitly confirmed operation.

Backup covers project-local durable state only: ``.run`` (minus
pid/log/CI ephemera), non-secret local config, memory databases,
``sandbox``/``sandbox-principals`` user files and skill candidates.
Secrets (``.env``, provider API keys; embedded ``api_key`` /
``extra_headers`` and legacy ui-settings ``providers`` are stripped),
security-posture config, derived ``vectors.db``, logs, browser
profile/lease and ChatGPT-plan credentials outside the checkout,
managed/index/yolo workspace roots outside ``sandbox`` and tracked
fixtures are excluded by design; the operator re-enters secrets and
re-authenticates after a restore. The archive still contains private
state (sessions, memory, approvals) and is created mode 0600 -- store
it like a credential. It is a trusted archive: restore rolls back
approvals, sessions and STOP state to the backup point, and manifest
hashes detect corruption, not authenticity.

Consistency contract: stop the server first (``make down-prod`` /
``make down`` / ``systemctl stop slavikai``). Backup, restore,
runtime-state deletion and the ordinary clean targets (``clean``,
``clean-ui``, ``clean-ui-dist``, ``clean-venv``) hold the same flock
lease as the live server for the whole deletion: the server holds
``.state-operation.lock`` shared and ``.run/task_runs.db``
exclusively, a state operation takes both exclusively. A running
server -- including a systemd-managed one without a pid file, whose
served ``ui/dist`` an ordinary clean would otherwise delete --
therefore refuses the operation before anything is removed, and a
server cannot start in the middle of one. Standalone writers outside
the server are not covered by that lease and must also be stopped.
SQLite files are snapshotted with the SQLite backup API; the set as
a whole is consistent only for a stopped server.

The ``.run`` state directory itself may be a symlink to a qualified
persistent directory outside the checkout (the origin deployment
layout): the link and its target must be owned by the effective
user, the target a real directory and not group/other writable.
Every other symlink in the state tree -- and a ``.run`` link to a
foreign, widely writable, dangling, or non-directory target -- is
refused.  ``clean-runtime-state`` on a symlinked ``.run`` empties
the qualified target and keeps the link and directory in place.

Restore is empty-instance only: it never overwrites an existing file,
validates the manifest, hashes and an allowlist of state paths before
writing, stages inside the target root and rolls back created files on
failure. Restore does not start the server or any effect; starting the
restored instance is a separate operator decision. The first boot
after restore is the effects-disabled verification boot
(``SLAVIK_EFFECTS_DISABLED=true``): read surfaces serve the restored
state, mutations/effects are refused typed, and startup recovery
does not run until the first normal boot.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import io
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

MANIFEST_NAME = "slavikai-backup-manifest.json"
FORMAT_VERSION = 1
CONFIRM_RUNTIME_STATE = "DELETE-RUNTIME-STATE"

PID_FILES = ("slavikai-ui.pid", "slavikai-prod.pid", "ui-server.pid")
EPHEMERAL_RUN_FILES = frozenset(
    {
        *PID_FILES,
        "slavikai-ui.log",
        "slavikai-prod.log",
        "ui-server.log",
        "ollama.log",
    }
)
EPHEMERAL_RUN_DIRS = frozenset({"ci-artifacts"})
SQLITE_SIDECAR_SUFFIXES = (".db-wal", ".db-shm", ".db-journal")

# Local config that is state, not code and not a credential store.
# Legacy in-tree locations only: current state lives under .run/
# (config/state_paths.py) and is collected with the .run tree.
# api_keys.json / web_search_api_key.txt are excluded as secrets;
# shell_config.json is tracked in git and restored by checkout.
LOCAL_CONFIG_FILES = (
    "config/model_config.json",
    "config/memory.json",
    "config/tools.json",
)
# Credential stores inside .run: never backed up, re-enter after
# restore. Without this exclusion moving keys into persistent state
# would silently start shipping them in backup archives.
SECRET_RUN_FILES = frozenset({"api_keys.json", "web_search_api_key.txt", ".env"})


def _is_secret_run_name(name: str) -> bool:
    """Secret store, or its atomic-write temp, at any depth under ``.run``.

    ``write_private_json`` / legacy migration write ``.{name}.<random>.tmp``
    beside the target (for ``.env`` that is ``..env.<random>.tmp``); a
    crash can leave that temp holding the full secret. Excluding only
    the top level would ship a nested copy -- or a leftover temp -- in
    the backup archive.
    """
    if name in SECRET_RUN_FILES:
        return True
    return name.endswith(".tmp") and any(
        name.startswith(f".{secret}.") for secret in SECRET_RUN_FILES
    )


MEMORY_DB_NAMES = frozenset(
    {
        "memory.db",
        "memory_companion.db",
        "memory_categories.db",
        "canonical_atoms.db",
    }
)
MAX_BACKUP_ENTRIES = 100_000
MAX_BACKUP_TOTAL_BYTES = 10 * 1024 * 1024 * 1024
MAX_BACKUP_FILE_BYTES = 4 * 1024 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
STATE_LOCK_NAME = ".state-operation.lock"
RESTORE_MARKER_NAME = ".restore-in-progress"
TRACKED_SANDBOX_FILES = frozenset({"sandbox/shell_config.json", "sandbox/audio/test.wav"})
EXCLUDED_FROM_BACKUP = (
    ".env and .run/.env (secret; re-enter after restore)",
    ".run/api_keys.json and legacy config/api_keys.json (secret; re-enter after restore)",
    ".run/web_search_api_key.txt and legacy config/web_search_api_key.txt "
    "(secret; re-enter after restore)",
    "secret stores and their .<name>.<random>.tmp atomic-write temps at "
    "any depth under .run/ (secret; re-enter after restore)",
    "logs/ (diagnostics, not state)",
    "browser profile/lease and ChatGPT-plan state outside the checkout "
    "(credentials; re-authenticate after restore)",
    "config/http_server.json and config/shell_config.json (security posture; "
    "reconfigure after restore)",
    "memory vectors.db (derived index; rebuild after restore)",
    "managed/index/yolo workspace roots outside sandbox/ (operator backup)",
    "tracked fixtures sandbox/shell_config.json and sandbox/audio/test.wav",
)

CACHE_PATHS = (
    ".coverage",
    "htmlcov",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "ui/dist",
    "ui/.vite",
)
SOURCE_CACHE_ROOTS = (
    "config",
    "core",
    "host_bridge",
    "llm",
    "memory",
    "scripts",
    "server",
    "shared",
    "skills",
    "tests",
    "tools",
    "ui/src",
)
VENV_DIR_NAMES = frozenset({"venv", "venv-prod", ".venv", ".venv-lock"})


class StateBackupError(RuntimeError):
    """Refusal or failure that must not be turned into a silent success."""


@dataclass(slots=True)
class Entry:
    path: str
    kind: Literal["file", "dir"]
    mode: int
    source: Path | None = None
    sqlite: bool = False
    size: int = 0
    sha256: str = ""
    sanitize: str | None = None
    sanitized: list[str] = field(default_factory=list)
    db_user_version: int | None = None


@dataclass(slots=True)
class Manifest:
    created_at: str
    entries: list[Entry] = field(default_factory=list)


def _resolve_root(root_arg: str) -> Path:
    root = Path(root_arg).expanduser().resolve()
    if not root.is_dir():
        raise StateBackupError(f"project root is not a directory: {root_arg}")
    return root


def _is_relative_to(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _qualify_state_dir(path: Path) -> Path:
    """Qualify a state directory that may sit behind a symlink.

    The origin deployment symlinks ``.run`` to a persistent state
    directory outside the code tree, so a symlinked state directory
    is a supported layout -- but only a qualified one: the link
    itself and the resolved target are owned by the effective user,
    the target is a real directory, and it is not group/other
    writable.  The target is checked through an fd opened on the
    pathname, which resolves the whole chain at open time, so a
    dangling link, a loop, or a link to a file fails the open.  A
    missing path is returned as-is; the caller creates it.  A real
    directory keeps the historical behaviour (no owner/mode gate:
    a checkout ``.run`` created under umask 002 is group-writable
    and backup must still be able to rescue its state; the server
    stores apply their own stricter parent qualification at boot).
    The pathname race between qualification and the later operation
    is not claimed closed, matching the stores that open by
    pathname.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if not stat.S_ISLNK(info.st_mode):
        if not stat.S_ISDIR(info.st_mode):
            raise StateBackupError(f"state path is not a directory: {path.name}")
        return path
    if info.st_uid != os.geteuid():
        raise StateBackupError(
            f"refusing state directory symlink owned by another user: {path.name}"
        )
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise StateBackupError(
            f"refusing unqualified state directory {path.name}: {exc.strerror or exc}"
        ) from exc
    try:
        target = os.fstat(fd)
    finally:
        os.close(fd)
    if not stat.S_ISDIR(target.st_mode):
        raise StateBackupError(f"state path is not a directory: {path.name}")
    if target.st_uid != os.geteuid():
        raise StateBackupError(f"refusing state directory owned by another user: {path.name}")
    if target.st_mode & 0o022:
        raise StateBackupError(f"refusing group/other-writable state directory: {path.name}")
    return path


def _validate_run_dir(root: Path, run_dir_arg: str) -> Path:
    """RUN_DIR may only name a direct ``.run``-style child of the root.

    The durable state directory is the fixed ``<root>/.run`` in code;
    RUN_DIR only locates pid/log ephemera. Anything else (parent,
    absolute elsewhere, ``config``) is refused instead of being
    handed to a recursive delete.  The named child itself may be a
    symlink, but only to a qualified state directory (see
    ``_qualify_state_dir``): the origin deployment points ``.run``
    at its persistent data directory.  The returned path keeps the
    link component; operations through it land in the qualified
    target.
    """
    raw = Path(run_dir_arg)
    candidate = raw if raw.is_absolute() else root / raw
    candidate = Path(os.path.normpath(candidate))
    if candidate.parent != root or not (
        candidate.name == ".run" or candidate.name.startswith(".run-")
    ):
        raise StateBackupError(
            f"refusing RUN_DIR {run_dir_arg!r}: must be a direct .run child of the project root"
        )
    return _qualify_state_dir(candidate)


def _pid_is_live(pid_file: Path) -> bool:
    if pid_file.is_symlink() or not pid_file.is_file():
        return False
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise StateBackupError(f"cannot read pid file {pid_file.name}: {exc}") from exc
    try:
        pid = int(raw)
    except ValueError as exc:
        raise StateBackupError(
            f"pid file {pid_file.name} is unreadable; cannot prove the server is stopped"
        ) from exc
    if pid <= 0:
        raise StateBackupError(
            f"pid file {pid_file.name} is invalid; cannot prove the server is stopped"
        )
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        raise StateBackupError(f"cannot probe pid from {pid_file.name}: {exc}") from exc
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return True
    # A reused pid belonging to an unrelated process is a stale pid
    # file, not a live server. The Makefile launch shape is
    # ``<python> -m server``.
    return any(
        cmdline[index : index + 2] == [b"-m", b"server"] for index in range(len(cmdline) - 1)
    )


def _assert_stopped(root: Path, run_dir: Path | None = None) -> None:
    candidates = {root / ".run"}
    if run_dir is not None:
        candidates.add(run_dir)
    for directory in sorted(candidates):
        for name in PID_FILES:
            if _pid_is_live(directory / name):
                raise StateBackupError(
                    f"server process from {name} is still running; stop it first "
                    "(make down-prod / make down / systemctl stop slavikai)"
                )


def _incomplete_restore_artifacts(root: Path) -> list[str]:
    artifacts: list[str] = []
    run_dir = root / ".run"
    if os.path.lexists(run_dir / RESTORE_MARKER_NAME):
        artifacts.append(f".run/{RESTORE_MARKER_NAME}")
    if root.is_dir():
        artifacts.extend(
            sorted(
                child.name for child in root.iterdir() if child.name.startswith(".restore-staging-")
            )
        )
    return artifacts


def _assert_no_incomplete_restore(root: Path) -> None:
    artifacts = _incomplete_restore_artifacts(root)
    if artifacts:
        raise StateBackupError(
            "incomplete restore detected ("
            + ", ".join(artifacts)
            + "); inspect it and roll back with "
            "make restore-state-rollback CONFIRM=ROLLBACK-RESTORE"
        )


@contextmanager
def _state_lease(root: Path, run_dir: Path, *, allow_incomplete: bool = False) -> Iterator[None]:
    """Hold the server's task-run inode lease for a state operation.

    The live server holds an exclusive flock on ``.run/task_runs.db``
    for its whole lifetime (``open_task_run_server``). Taking the same
    flock proves no server is writing state; pid files alone cannot
    prove that for a systemd-managed server. A dedicated operation
    lock additionally serializes state operations (backup, restore,
    runtime-state deletion and the ordinary clean targets) against
    each other and against server startup, including when
    task_runs.db does not exist yet: the server holds it shared for
    its whole lifetime, so taking it exclusively also refuses while
    a pid-less server is serving.
    Standalone writers outside the server (for example a CLI agent
    writing memory) are not covered and must also be stopped.
    """
    _assert_stopped(root, run_dir)
    state_dir = root / ".run"
    created_state_dir = not os.path.lexists(state_dir)
    if created_state_dir:
        state_dir.mkdir(mode=0o700, exist_ok=True)
    # A symlinked .run (origin layout) is qualified, not refused:
    # link and target owned by us, target a real directory and not
    # group/other writable.
    _qualify_state_dir(state_dir)
    # Permanent lock file at the project root: unlinking it on release
    # would let a third operation create a new inode and acquire the
    # lease while the first still runs, and clean-runtime-state deletes
    # .run itself. The file is gitignored and never backed up.
    lock_path = root / STATE_LOCK_NAME
    lock_fd = os.open(
        lock_path,
        os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    task_fd: int | None = None
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise StateBackupError(
                "server is still running or another state operation is "
                "already running (state-operation lease is held); stop "
                "it first (make down-prod / make down / "
                "systemctl stop slavikai)"
            ) from exc
        # Checked under the lock: a restore that crashed while this
        # operation waited must not be backed up as valid state.
        if not allow_incomplete:
            _assert_no_incomplete_restore(root)
        task_path = state_dir / "task_runs.db"
        if os.path.lexists(task_path):
            task_fd = os.open(
                task_path,
                os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK,
                0o600,
            )
            info = os.fstat(task_fd)
            # A crashed restore can leave task_runs.db hardlinked to
            # its staging copy; rollback must still be able to enter.
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or (info.st_nlink != 1 and not allow_incomplete)
            ):
                raise StateBackupError(
                    "task_runs.db is not an owned regular file; refusing state operation"
                )
            try:
                fcntl.flock(task_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StateBackupError(
                    "server is still running (task_runs.db lease is held); "
                    "stop it first (make down-prod / make down / "
                    "systemctl stop slavikai)"
                ) from exc
            current = task_path.stat(follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
                raise StateBackupError("task_runs.db changed while acquiring its lease")
        yield
    finally:
        if task_fd is not None:
            os.close(task_fd)
        os.close(lock_fd)
        if created_state_dir:
            try:
                state_dir.rmdir()
            except OSError:
                pass


def _check_ancestors_not_symlinks(root: Path, relative: str) -> Path:
    """Resolve ``root/relative`` refusing symlinked ancestor components.

    The one exception is the ``.run`` component itself: the origin
    deployment symlinks it to a qualified persistent directory, so
    state paths below it are legitimate when the link qualifies.
    Every deeper component must still be a real directory.
    """
    current = root
    parts = PurePosixPath(relative).parts
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            if current != root / ".run":
                raise StateBackupError(f"refusing symlinked path component: {relative}")
            _qualify_state_dir(current)
        elif current.exists() and not current.is_dir():
            raise StateBackupError(f"path component is not a directory: {relative}")
    return root.joinpath(*parts)


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        path.unlink()


def _remove_known(root: Path, relative: str) -> None:
    _remove_path(_check_ancestors_not_symlinks(root, relative))


def _clean_source_caches(root: Path) -> None:
    for relative in SOURCE_CACHE_ROOTS:
        base = root / relative
        if base.is_symlink() or not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base, topdown=True, followlinks=False):
            current = Path(dirpath)
            kept: list[str] = []
            for name in dirnames:
                child = current / name
                if name == "__pycache__":
                    _remove_path(child)
                elif name in {"node_modules", "_candidates"} or child.is_symlink():
                    continue
                else:
                    kept.append(name)
            dirnames[:] = kept
            for name in filenames:
                if name.endswith((".pyc", ".pyo", ".tsbuildinfo")):
                    _remove_path(current / name)


def clean(root_arg: str, run_dir_arg: str) -> None:
    """Remove caches/build output and pid/log ephemera; keep all state.

    Deletion runs under the state lease: ``ui/dist`` is served by the
    live server, so a pid-less (systemd) server must refuse the clean
    before anything is removed, exactly like backup/restore.
    """
    root = _resolve_root(root_arg)
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir):
        for relative in CACHE_PATHS:
            _remove_known(root, relative)
        for name in sorted(EPHEMERAL_RUN_FILES):
            _remove_path(run_dir / name)
        for name in sorted(EPHEMERAL_RUN_DIRS):
            _remove_path(run_dir / name)
        _clean_source_caches(root)
    print("clean: caches/build/ephemeral pid+log removed; durable state preserved")


def clean_ui(root_arg: str, run_dir_arg: str) -> None:
    root = _resolve_root(root_arg)
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir):
        _remove_known(root, "ui/dist")
        for name in ("ui-server.pid", "ui-server.log"):
            _remove_path(run_dir / name)
    print("ui-clean: UI dist and ui pid/log removed; durable state preserved")


def clean_ui_dist(root_arg: str, run_dir_arg: str) -> None:
    """Remove only the served ``ui/dist``, under the same state lease."""
    root = _resolve_root(root_arg)
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir):
        _remove_known(root, "ui/dist")
    print("ui-dist-clean: UI dist removed; durable state preserved")


def clean_runtime_state(root_arg: str, confirm: str, run_dir_arg: str = ".run") -> None:
    root = _resolve_root(root_arg)
    if confirm != CONFIRM_RUNTIME_STATE:
        raise StateBackupError(
            "refusing to delete runtime state without explicit confirmation: "
            f"make clean-runtime-state CONFIRM={CONFIRM_RUNTIME_STATE}"
        )
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir):
        state_dir = _validate_run_dir(root, ".run")
        if state_dir.is_dir():
            archives = sorted(
                child.name
                for child in state_dir.iterdir()
                if child.name.endswith((".tar.gz", ".tgz", ".tar"))
            )
            if archives:
                raise StateBackupError(
                    "refusing to delete .run containing backup archive(s): "
                    + ", ".join(archives)
                    + "; move them outside the checkout first"
                )
            print(
                "clean-runtime-state: deleting .run contents: "
                + ", ".join(sorted(child.name for child in state_dir.iterdir()))
            )
        if state_dir.is_symlink():
            # Symlinked .run is deployment layout, not state: empty
            # the qualified target (re-qualified immediately before
            # the delete) and keep the link and directory, so the
            # next start finds its state directory in place.  Only
            # unlinking the link would leave every secret and
            # journal behind while claiming deletion.  Children are
            # removed one by one; a symlinked child is unlinked,
            # never followed (_remove_path checks the link first).
            _qualify_state_dir(state_dir)
            for child in list(state_dir.iterdir()):
                _remove_path(child)
        else:
            _remove_path(state_dir)
    print(
        "clean-runtime-state: .run deleted (sessions, preferences/settings, "
        "approvals, task-run/effect journals); config, memory and sandbox preserved"
    )


def clean_venv(root_arg: str, venv_dir_arg: str, run_dir_arg: str = ".run") -> None:
    root = _resolve_root(root_arg)
    run_dir = _validate_run_dir(root, run_dir_arg)
    raw = Path(venv_dir_arg)
    candidate = raw if raw.is_absolute() else root / raw
    if candidate.is_symlink():
        raise StateBackupError(f"refusing symlinked VENV_DIR: {venv_dir_arg}")
    resolved = candidate.resolve()
    if resolved.parent != root or resolved.name not in VENV_DIR_NAMES:
        raise StateBackupError(
            f"refusing VENV_DIR {venv_dir_arg!r}: must be a direct venv child of the project root"
        )
    # The live server runs from this venv; a pid-less server must
    # refuse the deletion under the same state lease as clean.
    with _state_lease(root, run_dir):
        _remove_path(resolved)
    print(f"clean-venv: removed {resolved.name}")


def _entry_mode(path: Path, *, private: bool) -> int:
    # Restored state never inherits executable/setuid/group/other bits
    # from the source tree or the archive.
    del private
    return 0o700 if path.is_dir() else 0o600


def _is_sqlite_sidecar(name: str) -> bool:
    return name.endswith(SQLITE_SIDECAR_SUFFIXES)


def _collect_tree(
    root: Path,
    relative: str,
    entries: dict[str, Entry],
    *,
    private: bool,
    exclude_top_files: frozenset[str] = frozenset(),
    exclude_top_dirs: frozenset[str] = frozenset(),
    exclude_any_level: Callable[[str], bool] | None = None,
    sqlite_dbs: bool = False,
    only_markdown: bool = False,
) -> None:
    base = _check_ancestors_not_symlinks(root, relative)
    if not os.path.lexists(base):
        return
    if base.is_symlink():
        # Only the .run root may sit behind a symlink, and only a
        # qualified one (origin layout); every entry below it is
        # still refused if symlinked, in visit() below.
        if relative != ".run":
            raise StateBackupError(f"state path is not a directory: {relative}")
        _qualify_state_dir(base)
    elif not base.is_dir():
        raise StateBackupError(f"state path is not a directory: {relative}")

    def visit(directory: Path, rel: str, *, top: bool) -> None:
        entries[rel] = Entry(path=rel, kind="dir", mode=_entry_mode(directory, private=private))
        with os.scandir(directory) as scan:
            children = sorted(scan, key=lambda item: item.name)
        for child in children:
            child_rel = f"{rel}/{child.name}"
            if child_rel in TRACKED_SANDBOX_FILES:
                continue
            if top and child.name in exclude_top_files:
                continue
            if exclude_any_level is not None and exclude_any_level(child.name):
                continue
            if sqlite_dbs and _is_sqlite_sidecar(child.name):
                continue
            if child.is_symlink():
                raise StateBackupError(f"refusing to back up symlink in state tree: {child_rel}")
            if child.is_dir(follow_symlinks=False):
                if top and child.name in exclude_top_dirs:
                    continue
                visit(Path(child.path), child_rel, top=False)
            elif child.is_file(follow_symlinks=False):
                if only_markdown and not child.name.endswith(".md"):
                    raise StateBackupError(
                        f"refusing to silently skip non-markdown skill candidate: {child_rel}"
                    )
                if child.stat(follow_symlinks=False).st_nlink != 1:
                    raise StateBackupError(
                        f"refusing to back up hardlinked state file: {child_rel}"
                    )
                entries[child_rel] = Entry(
                    path=child_rel,
                    kind="file",
                    mode=_entry_mode(Path(child.path), private=private),
                    source=Path(child.path),
                    sqlite=sqlite_dbs and child.name.endswith(".db"),
                )
            else:
                raise StateBackupError(
                    f"refusing to back up special file in state tree: {child_rel}"
                )

    visit(base, relative, top=True)


def _collect_memory(root: Path, entries: dict[str, Entry]) -> None:
    memory = _check_ancestors_not_symlinks(root, "memory")
    if not os.path.lexists(memory):
        return
    if memory.is_symlink() or not memory.is_dir():
        raise StateBackupError("memory is not a directory")
    found = False

    def add_db(path: Path, rel: str) -> None:
        nonlocal found
        if path.is_symlink() or not path.is_file():
            raise StateBackupError(f"memory database is not a regular file: {rel}")
        if path.lstat().st_nlink != 1:
            raise StateBackupError(f"refusing hardlinked memory database: {rel}")
        found = True
        entries[rel] = Entry(path=rel, kind="file", mode=0o600, source=path, sqlite=True)

    with os.scandir(memory) as scan:
        children = sorted(scan, key=lambda item: item.name)
    for child in children:
        if child.name in MEMORY_DB_NAMES:
            add_db(Path(child.path), f"memory/{child.name}")
        elif child.name == "vectors.db" or _is_sqlite_sidecar(child.name):
            continue  # derived index / WAL sidecars: excluded, see manifest
        elif child.name.endswith((".db", ".db-wal", ".db-shm")) or ".db.v" in child.name:
            if ".db.v" in child.name and child.name.endswith(".bak"):
                continue  # migration backup, excluded
            raise StateBackupError(
                f"refusing to silently skip unknown memory database: {child.name}"
            )
    principals = memory / "principals"
    if os.path.lexists(principals):
        if principals.is_symlink() or not principals.is_dir():
            raise StateBackupError("memory/principals is not a directory")
        with os.scandir(principals) as scan:
            principal_dirs = sorted(scan, key=lambda item: item.name)
        for principal in principal_dirs:
            if (
                principal.is_symlink()
                or not principal.is_dir(follow_symlinks=False)
                or len(principal.name) != 64
                or any(char not in "0123456789abcdef" for char in principal.name)
            ):
                raise StateBackupError(f"unexpected entry in memory/principals: {principal.name}")
            with os.scandir(principal.path) as scan:
                files = sorted(scan, key=lambda item: item.name)
            for item in files:
                if _is_sqlite_sidecar(item.name) or item.name == "vectors.db":
                    continue
                if ".db.v" in item.name and item.name.endswith(".bak"):
                    continue
                if item.name not in MEMORY_DB_NAMES:
                    raise StateBackupError(
                        "refusing to silently skip unknown memory principal file: "
                        f"{principal.name}/{item.name}"
                    )
                rel = f"memory/principals/{principal.name}/{item.name}"
                add_db(Path(item.path), rel)
                entries[f"memory/principals/{principal.name}"] = Entry(
                    path=f"memory/principals/{principal.name}", kind="dir", mode=0o700
                )
            entries["memory/principals"] = Entry(path="memory/principals", kind="dir", mode=0o700)
    if found:
        entries["memory"] = Entry(path="memory", kind="dir", mode=0o700)


def _collect_sandbox(root: Path, entries: dict[str, Entry]) -> None:
    # The filesystem tool's owner root is sandbox/ itself and a member
    # root is sandbox-principals/<hash>/ itself, so arbitrary regular
    # files there are user state, not unknown entries. Tracked
    # fixtures are excluded inside _collect_tree.
    _collect_tree(root, "sandbox", entries, private=False)
    principals = _check_ancestors_not_symlinks(root, "sandbox-principals")
    if not os.path.lexists(principals):
        return
    if principals.is_symlink() or not principals.is_dir():
        raise StateBackupError("sandbox-principals is not a directory")
    entries["sandbox-principals"] = Entry(path="sandbox-principals", kind="dir", mode=0o700)
    with os.scandir(principals) as scan:
        principal_dirs = sorted(scan, key=lambda item: item.name)
    for principal in principal_dirs:
        if (
            principal.is_symlink()
            or not principal.is_dir(follow_symlinks=False)
            or len(principal.name) != 64
            or any(char not in "0123456789abcdef" for char in principal.name)
        ):
            raise StateBackupError(f"unexpected entry in sandbox-principals: {principal.name}")
        _collect_tree(
            root,
            f"sandbox-principals/{principal.name}",
            entries,
            private=False,
        )


def _collect_entries(root: Path) -> list[Entry]:
    entries: dict[str, Entry] = {}
    _collect_tree(
        root,
        ".run",
        entries,
        private=True,
        exclude_top_files=EPHEMERAL_RUN_FILES | SECRET_RUN_FILES | {STATE_LOCK_NAME},
        exclude_top_dirs=EPHEMERAL_RUN_DIRS,
        exclude_any_level=_is_secret_run_name,
        sqlite_dbs=True,
    )
    if ".run/ui_settings.json" in entries:
        entries[".run/ui_settings.json"].sanitize = "ui_settings"
    if ".run/model_config.json" in entries:
        # Same embedded-api_key sanitization as the legacy location.
        entries[".run/model_config.json"].sanitize = "model_config"
    for relative in LOCAL_CONFIG_FILES:
        path = _check_ancestors_not_symlinks(root, relative)
        if not os.path.lexists(path):
            continue
        if path.is_symlink() or not path.is_file() or path.lstat().st_nlink != 1:
            raise StateBackupError(f"local config is not a regular file: {relative}")
        entries["config"] = Entry(path="config", kind="dir", mode=0o700)
        entries[relative] = Entry(
            path=relative,
            kind="file",
            mode=0o600,
            source=path,
            sanitize="model_config" if relative == "config/model_config.json" else None,
        )
    _collect_memory(root, entries)
    _collect_sandbox(root, entries)
    _collect_tree(root, "skills/_candidates", entries, private=True, only_markdown=True)
    collected = [entries[path] for path in sorted(entries)]
    if len(collected) > MAX_BACKUP_ENTRIES:
        raise StateBackupError("backup entry count exceeds the safety cap")
    total = 0
    for entry in collected:
        if entry.kind == "file" and entry.source is not None:
            size = entry.source.lstat().st_size
            if size > MAX_BACKUP_FILE_BYTES:
                raise StateBackupError(f"state file exceeds the safety cap: {entry.path}")
            total += size
    if total > MAX_BACKUP_TOTAL_BYTES:
        raise StateBackupError("backup total size exceeds the safety cap")
    return collected


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _copy_regular(source: Path, dest: Path, mode: int) -> tuple[int, str]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    source_fd = os.open(source, flags)
    try:
        before = os.fstat(source_fd)
        if not stat.S_ISREG(before.st_mode):
            raise StateBackupError(f"state path is not a regular file: {source.name}")
        dest_fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        digest = hashlib.sha256()
        size = 0
        try:
            while chunk := os.read(source_fd, 1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
                view = memoryview(chunk)
                while view:
                    written = os.write(dest_fd, view)
                    view = view[written:]
            os.fsync(dest_fd)
        finally:
            os.close(dest_fd)
        after = os.fstat(source_fd)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise StateBackupError(
                f"state file changed during backup (server stopped?): {source.name}"
            )
    finally:
        os.close(source_fd)
    os.chmod(dest, mode)
    return size, digest.hexdigest()


def _snapshot_sqlite(source: Path, dest: Path) -> tuple[int, str, int]:
    uri = f"{source.resolve().as_uri()}?mode=rw"
    try:
        source_conn = sqlite3.connect(uri, uri=True)
        try:
            dest_conn = sqlite3.connect(dest)
            try:
                source_conn.backup(dest_conn)
                row = dest_conn.execute("PRAGMA integrity_check").fetchone()
                if row is None or row[0] != "ok":
                    raise StateBackupError(f"SQLite integrity_check failed for {source.name}")
                if dest_conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise StateBackupError(f"SQLite foreign_key_check failed for {source.name}")
                version_row = dest_conn.execute("PRAGMA user_version").fetchone()
                user_version = int(version_row[0]) if version_row is not None else 0
            finally:
                dest_conn.close()
        finally:
            source_conn.close()
    except sqlite3.Error as exc:
        raise StateBackupError(f"cannot snapshot SQLite state {source.name}: {exc}") from exc
    os.chmod(dest, 0o600)
    size, digest = _hash_file(dest)
    return size, digest, user_version


def _strip_secret_keys(value: object, path: str, removed: list[str]) -> object:
    if isinstance(value, dict):
        cleaned: dict[str, object] = {}
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else key
            if key in {"api_key", "extra_headers"}:
                removed.append(child_path)
                continue
            cleaned[key] = _strip_secret_keys(item, child_path, removed)
        return cleaned
    if isinstance(value, list):
        return [
            _strip_secret_keys(item, f"{path}[{index}]", removed)
            for index, item in enumerate(value)
        ]
    return value


def _copy_sanitized_json(source: Path, dest: Path, kind: str) -> tuple[int, str, list[str]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(source, flags)
    try:
        before = os.fstat(fd)
        chunks: list[bytes] = []
        while chunk := os.read(fd, 1024 * 1024):
            chunks.append(chunk)
        after = os.fstat(fd)
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise StateBackupError(
                f"state file changed during backup (server stopped?): {source.name}"
            )
    finally:
        os.close(fd)
    try:
        payload = json.loads(b"".join(chunks).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StateBackupError(f"state JSON is not parseable: {source.name}") from exc
    if not isinstance(payload, dict):
        raise StateBackupError(f"state JSON is not an object: {source.name}")
    removed: list[str] = []
    if kind == "ui_settings" and "providers" in payload:
        # Legacy provider entries could carry keys before the drop
        # migration; never export them into an archive.
        removed.append("providers")
        payload = {key: value for key, value in payload.items() if key != "providers"}
    cleaned = _strip_secret_keys(payload, "", removed)
    encoded = json.dumps(cleaned, ensure_ascii=False, indent=2).encode("utf-8")
    dest_fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(encoded)
        while view:
            written = os.write(dest_fd, view)
            view = view[written:]
        os.fsync(dest_fd)
    finally:
        os.close(dest_fd)
    return len(encoded), hashlib.sha256(encoded).hexdigest(), sorted(removed)


def _validate_staged_state_file(path: Path, relative: str) -> None:
    if relative.endswith(".db") and (
        relative.startswith(".run/") or relative.startswith("memory/")
    ):
        try:
            conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
            try:
                row = conn.execute("PRAGMA integrity_check").fetchone()
                if row is None or row[0] != "ok":
                    raise StateBackupError(f"restored SQLite integrity_check failed: {relative}")
                if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise StateBackupError(f"restored SQLite foreign_key_check failed: {relative}")
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise StateBackupError(
                f"restored SQLite file is unreadable: {relative}: {exc}"
            ) from exc
    if relative in {
        ".run/ui_settings.json",
        ".run/desktop_approvals.json",
        *LOCAL_CONFIG_FILES,
    }:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StateBackupError(f"restored JSON is not parseable: {relative}") from exc


def _source_git_sha(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    sha = result.stdout.strip()
    if result.returncode == 0 and len(sha) == 40:
        return sha
    return "unknown"


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _backup_locked(root: Path, output_arg: str, run_dir: Path) -> None:
    if not output_arg.strip():
        raise StateBackupError("backup output path is required (BACKUP_FILE=...)")
    output = Path(output_arg).expanduser()
    if not output.is_absolute():
        output = (Path.cwd() / output).resolve()
    else:
        output = output.resolve()
    if _is_relative_to(output, root):
        raise StateBackupError("refusing backup output inside the project root")
    if os.path.lexists(output):
        raise StateBackupError(f"refusing to overwrite existing backup: {output.name}")
    if not output.parent.is_dir():
        raise StateBackupError("backup output directory does not exist")
    entries = _collect_entries(root)
    created_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    staging = Path(tempfile.mkdtemp(prefix=".slavikai-backup-", dir=output.parent))
    os.chmod(staging, 0o700)
    tmp_archive: Path | None = None
    try:
        for entry in entries:
            if entry.kind == "dir":
                continue
            assert entry.source is not None
            dest = staging.joinpath(*PurePosixPath(entry.path).parts)
            dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if entry.sqlite:
                entry.size, entry.sha256, entry.db_user_version = _snapshot_sqlite(
                    entry.source, dest
                )
            elif entry.sanitize is not None:
                entry.size, entry.sha256, entry.sanitized = _copy_sanitized_json(
                    entry.source, dest, entry.sanitize
                )
            else:
                entry.size, entry.sha256 = _copy_regular(entry.source, dest, entry.mode)
            _validate_staged_state_file(dest, entry.path)
        # Caps are re-checked on staged sizes: a SQLite snapshot can
        # be larger than its source file when WAL content is folded in,
        # and an archive restore would reject must not be published.
        staged_total = 0
        for entry in entries:
            if entry.kind != "file":
                continue
            if entry.size > MAX_BACKUP_FILE_BYTES:
                raise StateBackupError(f"staged state file exceeds the safety cap: {entry.path}")
            staged_total += entry.size
            if staged_total > MAX_BACKUP_TOTAL_BYTES:
                raise StateBackupError("staged backup total size exceeds the safety cap")
        manifest = {
            "format_version": FORMAT_VERSION,
            "created_at": created_at,
            "consistency": "stopped-server-required; task_runs.db flock lease held",
            "source_git_sha": _source_git_sha(root),
            "warning": (
                "trusted archive: restore rolls back approvals, sessions and "
                "STOP state to the backup point; manifest hashes detect "
                "corruption, not authenticity"
            ),
            "excluded": list(EXCLUDED_FROM_BACKUP),
            "entries": [
                {
                    "path": entry.path,
                    "kind": entry.kind,
                    "mode": entry.mode,
                    "size": entry.size,
                    "sha256": entry.sha256,
                    "db_user_version": entry.db_user_version,
                    "sanitized": entry.sanitized,
                }
                for entry in entries
            ],
        }
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True).encode(
            "utf-8"
        )
        if len(manifest_bytes) > MAX_MANIFEST_BYTES:
            raise StateBackupError(
                "backup manifest exceeds the restore safety cap; "
                "refusing to publish an unrestorable archive"
            )
        manifest_path = staging / MANIFEST_NAME
        manifest_path.write_bytes(manifest_bytes)
        os.chmod(manifest_path, 0o600)

        fd, tmp_name = tempfile.mkstemp(
            prefix=".slavikai-backup-", suffix=".tar.gz", dir=output.parent
        )
        tmp_archive = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as raw:
                with tarfile.open(fileobj=raw, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
                    info = tarfile.TarInfo(MANIFEST_NAME)
                    info.size = len(manifest_bytes)
                    info.mode = 0o600
                    info.mtime = int(datetime.now(UTC).timestamp())
                    tar.addfile(info, io.BytesIO(manifest_bytes))
                    for entry in entries:
                        info = tarfile.TarInfo(entry.path)
                        info.mode = entry.mode
                        info.mtime = int(datetime.now(UTC).timestamp())
                        if entry.kind == "dir":
                            info.type = tarfile.DIRTYPE
                            tar.addfile(info)
                        else:
                            staged = staging.joinpath(*PurePosixPath(entry.path).parts)
                            info.size = entry.size
                            with staged.open("rb") as handle:
                                tar.addfile(info, handle)
                raw.flush()
                os.fsync(raw.fileno())
            # link(2) publishes without overwriting a racing output.
            os.link(tmp_archive, output)
            tmp_archive.unlink()
            tmp_archive = None
            _fsync_dir(output.parent)
        finally:
            if tmp_archive is not None and os.path.lexists(tmp_archive):
                tmp_archive.unlink()
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(
        f"backup: wrote {output.name} ({len(entries)} entries, mode 0600); "
        "archive contains private state -- store it like a credential"
    )


def backup(root_arg: str, output_arg: str, run_dir_arg: str = ".run") -> None:
    root = _resolve_root(root_arg)
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir):
        _backup_locked(root, output_arg, run_dir)


def _validate_manifest_path(path: str) -> None:
    pure = PurePosixPath(path)
    if (
        not path
        or pure.is_absolute()
        or ".." in pure.parts
        or "." in pure.parts
        or path != pure.as_posix()
    ):
        raise StateBackupError(f"unsafe path in backup manifest: {path!r}")
    if path == ".run" or path.startswith(".run/"):
        rest = path.removeprefix(".run/")
        top = rest.split("/", 1)[0] if rest else ""
        if top in EPHEMERAL_RUN_FILES or top in EPHEMERAL_RUN_DIRS:
            raise StateBackupError(f"ephemeral path in backup manifest: {path}")
        if path != ".run" and any(_is_secret_run_name(part) for part in PurePosixPath(rest).parts):
            # Restore must not plant a secret store (or its temp) that
            # backup would never have collected, at any depth.
            raise StateBackupError(f"secret path in backup manifest: {path}")
        if _is_sqlite_sidecar(pure.name):
            raise StateBackupError(f"SQLite sidecar in backup manifest: {path}")
        return
    if path == "config" or path in LOCAL_CONFIG_FILES:
        return
    if path in {"memory", "memory/principals"}:
        return
    if pure.parent == PurePosixPath("memory") and pure.name in MEMORY_DB_NAMES:
        return
    parts = pure.parts
    if (
        len(parts) in {3, 4}
        and parts[0] == "memory"
        and parts[1] == "principals"
        and len(parts[2]) == 64
        and all(char in "0123456789abcdef" for char in parts[2])
        and (len(parts) == 3 or parts[3] in MEMORY_DB_NAMES)
    ):
        return
    if path in TRACKED_SANDBOX_FILES:
        raise StateBackupError(f"tracked fixture in backup manifest: {path}")
    if path == "sandbox" or path.startswith("sandbox/"):
        return
    parts = pure.parts
    if path == "sandbox-principals":
        return
    if (
        len(parts) >= 2
        and parts[0] == "sandbox-principals"
        and len(parts[1]) == 64
        and all(char in "0123456789abcdef" for char in parts[1])
    ):
        return
    if path == "skills/_candidates" or path.startswith("skills/_candidates/"):
        return
    raise StateBackupError(f"path outside backup allowlist: {path}")


def _parse_manifest(raw: bytes) -> Manifest:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StateBackupError("backup manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise StateBackupError("backup manifest is not an object")
    if payload.get("format_version") != FORMAT_VERSION:
        raise StateBackupError("unsupported backup format_version")
    created_at = payload.get("created_at")
    raw_entries = payload.get("entries")
    if not isinstance(created_at, str) or not isinstance(raw_entries, list):
        raise StateBackupError("backup manifest schema is invalid")
    if len(raw_entries) > MAX_BACKUP_ENTRIES:
        raise StateBackupError("backup entry count exceeds the safety cap")
    entries: list[Entry] = []
    seen: set[str] = set()
    total_size = 0
    for item in raw_entries:
        if not isinstance(item, dict):
            raise StateBackupError("backup manifest entry is not an object")
        path = item.get("path")
        kind = item.get("kind")
        mode = item.get("mode")
        size = item.get("size")
        sha256 = item.get("sha256")
        if not isinstance(path, str) or path in seen:
            raise StateBackupError("backup manifest has a duplicate or invalid path")
        seen.add(path)
        _validate_manifest_path(path)
        if kind not in {"file", "dir"}:
            raise StateBackupError(f"backup manifest kind is invalid: {path}")
        entry_kind: Literal["file", "dir"] = "dir" if kind == "dir" else "file"
        if (
            entry_kind == "file"
            and path.startswith("skills/_candidates/")
            and not path.endswith(".md")
        ):
            raise StateBackupError(f"skill candidate is not markdown: {path}")
        if not isinstance(mode, int) or isinstance(mode, bool) or not 0 <= mode <= 0o777:
            raise StateBackupError(f"backup manifest mode is invalid: {path}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise StateBackupError(f"backup manifest size is invalid: {path}")
        if not isinstance(sha256, str):
            raise StateBackupError(f"backup manifest hash is invalid: {path}")
        if kind == "dir" and (size != 0 or sha256 != ""):
            raise StateBackupError(f"backup manifest dir entry is invalid: {path}")
        if kind == "file" and (
            len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256)
        ):
            raise StateBackupError(f"backup manifest hash is invalid: {path}")
        if size > MAX_BACKUP_FILE_BYTES:
            raise StateBackupError(f"backup file exceeds the safety cap: {path}")
        total_size += size
        if total_size > MAX_BACKUP_TOTAL_BYTES:
            raise StateBackupError("backup total size exceeds the safety cap")
        db_user_version = item.get("db_user_version")
        if db_user_version is not None and (
            not isinstance(db_user_version, int) or isinstance(db_user_version, bool)
        ):
            raise StateBackupError(f"backup manifest db version is invalid: {path}")
        sanitized = item.get("sanitized", [])
        if not isinstance(sanitized, list) or not all(
            isinstance(value, str) for value in sanitized
        ):
            raise StateBackupError(f"backup manifest sanitized list is invalid: {path}")
        entries.append(
            Entry(
                path=path,
                kind=entry_kind,
                mode=mode,
                size=size,
                sha256=sha256,
                sanitized=list(sanitized),
                db_user_version=db_user_version,
            )
        )
    by_path = {entry.path: entry for entry in entries}
    for entry in entries:
        parent = PurePosixPath(entry.path).parent
        while str(parent) != ".":
            parent_entry = by_path.get(str(parent))
            if parent_entry is not None:
                if parent_entry.kind != "dir":
                    raise StateBackupError(
                        f"backup manifest parent is not a directory: {entry.path}"
                    )
            parent = parent.parent
    return Manifest(created_at=created_at, entries=entries)


def _assert_restore_empty(root: Path) -> None:
    """Restore target must be an empty instance, not a merge."""

    def refuse(path: str) -> None:
        raise StateBackupError(f"restore target is not empty ({path}); refusing to merge state")

    run_dir = root / ".run"
    if os.path.lexists(run_dir):
        # A symlinked .run is inspected through the qualified link:
        # skipping it would let restore merge into a non-empty
        # persistent directory while claiming an empty target.
        _qualify_state_dir(run_dir)
        for child in run_dir.iterdir():
            if child.name != STATE_LOCK_NAME:
                refuse(f".run/{child.name}")
    for relative in LOCAL_CONFIG_FILES:
        if os.path.lexists(root.joinpath(*PurePosixPath(relative).parts)):
            refuse(relative)
    memory = root / "memory"
    if memory.is_dir() and not memory.is_symlink():
        for child in memory.iterdir():
            if (
                child.name.endswith(".db")
                or _is_sqlite_sidecar(child.name)
                or ".db.v" in child.name
            ):
                refuse(f"memory/{child.name}")
        principals = memory / "principals"
        if principals.is_dir() and not principals.is_symlink():
            for dirpath, _dirnames, filenames in os.walk(principals, followlinks=False):
                if filenames:
                    refuse(str(Path(dirpath).relative_to(root)))
    for tree in ("sandbox", "sandbox-principals", "skills/_candidates"):
        base = root.joinpath(*PurePosixPath(tree).parts)
        if not os.path.lexists(base):
            continue
        if base.is_symlink() or not base.is_dir():
            refuse(tree)
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            for name in filenames:
                rel = (Path(dirpath) / name).relative_to(root).as_posix()
                if rel not in TRACKED_SANDBOX_FILES:
                    refuse(rel)
            for name in dirnames:
                if (Path(dirpath) / name).is_symlink():
                    refuse((Path(dirpath) / name).relative_to(root).as_posix())


def _restore_locked(root: Path, archive_arg: str, run_dir: Path) -> None:
    if not archive_arg.strip():
        raise StateBackupError("restore archive path is required (BACKUP_FILE=...)")
    archive = Path(archive_arg).expanduser().resolve()
    if not archive.is_file():
        raise StateBackupError("restore archive is not a regular file")
    try:
        tar = tarfile.open(archive, "r:gz")
    except (OSError, tarfile.TarError) as exc:
        raise StateBackupError(f"cannot open backup archive: {exc}") from exc
    staging: Path | None = None
    created_files: list[Path] = []
    created_dirs: list[Path] = []
    marker_path = root / ".run" / RESTORE_MARKER_NAME
    task_lease_fd: int | None = None
    try:
        with tar:
            members = tar.getmembers()
            names = [member.name for member in members]
            if len(names) != len(set(names)):
                raise StateBackupError("backup archive has duplicate members")
            by_name = {member.name: member for member in members}
            manifest_member = by_name.get(MANIFEST_NAME)
            if manifest_member is None or not manifest_member.isfile():
                raise StateBackupError("backup archive has no manifest")
            if manifest_member.size > MAX_MANIFEST_BYTES:
                raise StateBackupError("backup manifest is too large")
            manifest_file = tar.extractfile(manifest_member)
            if manifest_file is None:
                raise StateBackupError("backup manifest cannot be read")
            manifest = _parse_manifest(manifest_file.read())
            expected = {MANIFEST_NAME, *(entry.path for entry in manifest.entries)}
            if set(by_name) != expected:
                raise StateBackupError("backup archive members do not match the manifest")
            for entry in manifest.entries:
                member = by_name[entry.path]
                if entry.kind == "dir" and not member.isdir():
                    raise StateBackupError(f"backup member is not a directory: {entry.path}")
                if entry.kind == "file" and (not member.isfile() or member.size != entry.size):
                    raise StateBackupError(f"backup member size mismatch: {entry.path}")
                dest = _check_ancestors_not_symlinks(root, entry.path)
                if entry.kind == "file" and os.path.lexists(dest):
                    raise StateBackupError(
                        f"refusing to overwrite existing state file: {entry.path}"
                    )
                if entry.kind == "dir" and os.path.lexists(dest):
                    if dest.is_symlink():
                        # The .run entry may already exist as the
                        # deployment symlink to a qualified empty
                        # state directory; any other symlinked
                        # destination is refused.
                        if entry.path != ".run":
                            raise StateBackupError(
                                f"restore directory destination is not a directory: {entry.path}"
                            )
                        _qualify_state_dir(dest)
                    elif not dest.is_dir():
                        raise StateBackupError(
                            f"restore directory destination is not a directory: {entry.path}"
                        )

            _assert_restore_empty(root)
            staging = Path(tempfile.mkdtemp(prefix=".restore-staging-", dir=root))
            os.chmod(staging, 0o700)
            for entry in manifest.entries:
                staged = staging.joinpath(*PurePosixPath(entry.path).parts)
                if entry.kind == "dir":
                    staged.mkdir(parents=True, exist_ok=True, mode=0o700)
                    continue
                staged.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                source = tar.extractfile(by_name[entry.path])
                if source is None:
                    raise StateBackupError(f"backup member cannot be read: {entry.path}")
                digest = hashlib.sha256()
                size = 0
                fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        size += len(chunk)
                        view = memoryview(chunk)
                        while view:
                            written = os.write(fd, view)
                            view = view[written:]
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if size != entry.size or digest.hexdigest() != entry.sha256:
                    raise StateBackupError(f"backup hash mismatch: {entry.path}")
                os.chmod(staged, entry.mode)
                _validate_staged_state_file(staged, entry.path)

            # Publish only after every member verified. The marker is
            # written first and removed last: a crash mid-publish is
            # detectable and rollback-able instead of a locked mixed
            # instance. link(2) refuses to overwrite a destination
            # created after the checks.
            marker_path.parent.mkdir(mode=0o700, exist_ok=True)
            marker_fd = os.open(marker_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                marker_bytes = json.dumps(
                    {"entries": [entry.path for entry in manifest.entries]},
                    ensure_ascii=False,
                ).encode("utf-8")
                os.write(marker_fd, marker_bytes)
                os.fsync(marker_fd)
            finally:
                os.close(marker_fd)
            dir_entries = sorted(
                (entry for entry in manifest.entries if entry.kind == "dir"),
                key=lambda entry: len(PurePosixPath(entry.path).parts),
            )
            for entry in dir_entries:
                dest = root.joinpath(*PurePosixPath(entry.path).parts)
                if not os.path.lexists(dest):
                    missing_parents = []
                    parent = dest.parent
                    while parent != root and not os.path.lexists(parent):
                        missing_parents.append(parent)
                        parent = parent.parent
                    for missing in reversed(missing_parents):
                        missing.mkdir(mode=0o700)
                        created_dirs.append(missing)
                    dest.mkdir(mode=0o700)
                    created_dirs.append(dest)
            for entry in manifest.entries:
                if entry.kind != "file":
                    continue
                dest = root.joinpath(*PurePosixPath(entry.path).parts)
                file_parents: list[Path] = []
                parent = dest.parent
                while parent != root and not os.path.lexists(parent):
                    file_parents.append(parent)
                    parent = parent.parent
                for missing in reversed(file_parents):
                    missing.mkdir(mode=0o700)
                    created_dirs.append(missing)
                staged = staging.joinpath(*PurePosixPath(entry.path).parts)
                try:
                    os.link(staged, dest)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    # The qualified .run target can live on another
                    # filesystem than the staging tree (persistent
                    # state outside the checkout), where link(2)
                    # cannot publish.  Copy with O_EXCL instead:
                    # still refuses to overwrite, and the staged
                    # bytes were hash-verified before publish.
                    source_fd = os.open(staged, os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        dest_fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                        # O_EXCL proved this inode is ours: register
                        # it for rollback before copying, so a failed
                        # copy cannot leave a partial file behind.
                        created_files.append(dest)
                        try:
                            while chunk := os.read(source_fd, 1024 * 1024):
                                view = memoryview(chunk)
                                while view:
                                    written = os.write(dest_fd, view)
                                    view = view[written:]
                            os.fchmod(dest_fd, entry.mode)
                            os.fsync(dest_fd)
                        finally:
                            os.close(dest_fd)
                    finally:
                        os.close(source_fd)
                if dest not in created_files:
                    created_files.append(dest)
                if entry.path == ".run/task_runs.db":
                    # Hold the restored inode lease until publish ends
                    # so a starting server cannot become a second writer.
                    task_lease_fd = os.open(
                        dest,
                        os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK,
                        0o600,
                    )
                    try:
                        fcntl.flock(task_lease_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise StateBackupError(
                            "server started during restore; rolling back"
                        ) from exc
            for entry in reversed(dir_entries):
                dest = root.joinpath(*PurePosixPath(entry.path).parts)
                if dest in created_dirs:
                    os.chmod(dest, entry.mode)
            marker_path.unlink(missing_ok=True)
            _fsync_dir(root)
    except StateBackupError:
        for path in reversed(created_files):
            path.unlink(missing_ok=True)
        for path in sorted(created_dirs, key=lambda item: len(item.parts), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        marker_path.unlink(missing_ok=True)
        raise
    except (OSError, tarfile.TarError) as exc:
        for path in reversed(created_files):
            path.unlink(missing_ok=True)
        for path in sorted(created_dirs, key=lambda item: len(item.parts), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()
        marker_path.unlink(missing_ok=True)
        raise StateBackupError(f"restore failed and was rolled back: {exc}") from exc
    finally:
        if task_lease_fd is not None:
            os.close(task_lease_fd)
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
    print(
        "restore: state restored into empty destinations; server was not started "
        "and no effect was run -- re-enter secrets and re-authenticate before start"
    )


def restore(root_arg: str, archive_arg: str, run_dir_arg: str = ".run") -> None:
    root = _resolve_root(root_arg)
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir):
        _restore_locked(root, archive_arg, run_dir)


def restore_rollback(root_arg: str, confirm: str, run_dir_arg: str = ".run") -> None:
    """Remove a crashed restore's published files, marker and staging."""
    root = _resolve_root(root_arg)
    if confirm != "ROLLBACK-RESTORE":
        raise StateBackupError(
            "refusing restore rollback without explicit confirmation: "
            "make restore-state-rollback CONFIRM=ROLLBACK-RESTORE"
        )
    run_dir = _validate_run_dir(root, run_dir_arg)
    with _state_lease(root, run_dir, allow_incomplete=True):
        marker_path = root / ".run" / RESTORE_MARKER_NAME
        paths: list[str] = []
        if os.path.lexists(marker_path):
            try:
                payload = json.loads(marker_path.read_text(encoding="utf-8"))
                raw_paths = payload.get("entries") if isinstance(payload, dict) else None
                if not isinstance(raw_paths, list) or not all(
                    isinstance(value, str) for value in raw_paths
                ):
                    raise ValueError("marker entries invalid")
                paths = list(raw_paths)
                for path in paths:
                    _validate_manifest_path(path)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise StateBackupError(
                    f"restore marker is unreadable; inspect manually: {exc}"
                ) from exc
        for path in sorted(paths, key=lambda value: len(PurePosixPath(value).parts), reverse=True):
            dest = _check_ancestors_not_symlinks(root, path)
            if path == ".run" and dest.is_symlink():
                # Deployment layout, not a restore artifact: the
                # published files below it were removed above, the
                # qualified link and its directory stay.
                _qualify_state_dir(dest)
                continue
            if dest.is_symlink() or dest.is_file():
                dest.unlink()
            elif dest.is_dir() and not any(dest.iterdir()):
                dest.rmdir()
        for child in list(root.iterdir()):
            if child.name.startswith(".restore-staging-"):
                _remove_path(child)
        marker_path.unlink(missing_ok=True)
    print("restore-rollback: incomplete restore removed; state is empty again")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    clean_parser = subparsers.add_parser("clean")
    clean_parser.add_argument("--root", default=".")
    clean_parser.add_argument("--run-dir", default=".run")

    clean_ui_parser = subparsers.add_parser("clean-ui")
    clean_ui_parser.add_argument("--root", default=".")
    clean_ui_parser.add_argument("--run-dir", default=".run")

    clean_ui_dist_parser = subparsers.add_parser("clean-ui-dist")
    clean_ui_dist_parser.add_argument("--root", default=".")
    clean_ui_dist_parser.add_argument("--run-dir", default=".run")

    clean_state_parser = subparsers.add_parser("clean-runtime-state")
    clean_state_parser.add_argument("--root", default=".")
    clean_state_parser.add_argument("--confirm", default="")
    clean_state_parser.add_argument("--run-dir", default=".run")

    clean_venv_parser = subparsers.add_parser("clean-venv")
    clean_venv_parser.add_argument("--root", default=".")
    clean_venv_parser.add_argument("--venv-dir", default="venv")
    clean_venv_parser.add_argument("--run-dir", default=".run")

    backup_parser = subparsers.add_parser("backup")
    backup_parser.add_argument("--root", default=".")
    backup_parser.add_argument("--output", required=True)
    backup_parser.add_argument("--run-dir", default=".run")

    restore_parser = subparsers.add_parser("restore")
    restore_parser.add_argument("--root", default=".")
    restore_parser.add_argument("--archive", required=True)
    restore_parser.add_argument("--run-dir", default=".run")

    rollback_parser = subparsers.add_parser("restore-rollback")
    rollback_parser.add_argument("--root", default=".")
    rollback_parser.add_argument("--confirm", default="")
    rollback_parser.add_argument("--run-dir", default=".run")

    args = parser.parse_args(argv)
    root = Path(args.root).expanduser().resolve()
    if not (
        (root / "Makefile").is_file()
        and (root / "pyproject.toml").is_file()
        and (root / "scripts" / "state_backup.py").is_file()
    ):
        print(
            "error: --root is not a SlavikAI checkout (Makefile/pyproject.toml/"
            "scripts/state_backup.py markers missing)",
            file=sys.stderr,
        )
        return 2
    try:
        if args.command == "clean":
            clean(args.root, args.run_dir)
        elif args.command == "clean-ui":
            clean_ui(args.root, args.run_dir)
        elif args.command == "clean-ui-dist":
            clean_ui_dist(args.root, args.run_dir)
        elif args.command == "clean-runtime-state":
            clean_runtime_state(args.root, args.confirm, args.run_dir)
        elif args.command == "clean-venv":
            clean_venv(args.root, args.venv_dir, args.run_dir)
        elif args.command == "backup":
            backup(args.root, args.output, args.run_dir)
        elif args.command == "restore":
            restore(args.root, args.archive, args.run_dir)
        elif args.command == "restore-rollback":
            restore_rollback(args.root, args.confirm, args.run_dir)
    except (StateBackupError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
