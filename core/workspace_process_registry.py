"""Durable registry for long-running workspace processes (E04-T05).

The registry owns process metadata and the process identity proof. It is a
separate logical durable store, not a second copy of run-state authority:
TaskRunStore keeps run lifecycle and may store a RunProcessRef, while this
module resolves the referenced process by its stable ``process_id``.

An execution backend (E04-T03) performs the actual spawn, probe, kill and log
tail reads. The registry persists metadata before spawn, verifies identity on
every observation, and fails closed when the backend is unavailable or the
identity cannot be proven. It does not launch host processes itself and does
not duplicate ToolGateway, policy or approval checks.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import stat
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from shared.workspace_binding import WorkspaceBinding

logger = logging.getLogger(__name__)

REGISTRY_OWNER = "workspace_process_registry"
DEFAULT_MAX_ACTIVE_PROCESSES = 4
DEFAULT_MAX_RECORDS = 32
DEFAULT_RETENTION_SECONDS = 600.0
DEFAULT_MAX_LOG_CHUNK_BYTES = 65_536
SPAWN_ATTEMPT_LEASE_S = 30.0
SPAWN_ATTEMPT_HEARTBEAT_S = 5.0

ProcessState = Literal["starting", "running", "exited", "killed", "timed_out", "lost", "unknown"]
LogStream = Literal["stdout", "stderr"]
_ACTIVE_STATES = frozenset({"starting", "running", "unknown"})
_TERMINAL_STATES = frozenset({"exited", "killed", "timed_out", "lost"})
_ALL_STATES = _ACTIVE_STATES | _TERMINAL_STATES

_SCHEMA_VERSION = 2
_IDENTITY_FIELDS = ("pid", "start_ticks", "cgroup")


class ProcessRegistryError(RuntimeError):
    """Typed refusal of the process registry; never a live-process claim."""

    code = "process_registry_error"

    def __init__(self, message: str | None = None, *, process_id: str | None = None) -> None:
        super().__init__(message or self.code)
        self.process_id = process_id


class ProcessNotFound(ProcessRegistryError):
    code = "process_not_found"


class ProcessBackendUnavailable(ProcessRegistryError):
    code = "process_unavailable"


class ProcessQuotaExceeded(ProcessRegistryError):
    code = "too_many_processes"


class ProcessRegistryFull(ProcessRegistryError):
    code = "process_registry_full"


class ProcessInvalidRequest(ProcessRegistryError):
    code = "invalid_process_request"


class ProcessSpawnRejected(ProcessRegistryError):
    code = "process_spawn_rejected"


class ProcessSpawnUnconfirmed(ProcessRegistryError):
    code = "process_spawn_unconfirmed"


class ProcessKillUnconfirmed(ProcessRegistryError):
    code = "process_kill_unconfirmed"


class ProcessOffsetOutOfRange(ProcessRegistryError):
    code = "offset_out_of_range"


class ProcessLogInvalid(ProcessRegistryError):
    code = "process_log_invalid"


class ProcessRegistryCorrupt(ProcessRegistryError):
    code = "process_registry_corrupt"


def _nonempty_text(value: object, field: str, *, limit: int = 256) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ProcessInvalidRequest(f"{field} must be a bounded non-empty string")
    if "\x00" in value:
        raise ProcessInvalidRequest(f"{field} must not contain NUL")
    return value


def _optional_text(value: object, field: str, *, limit: int = 256) -> str | None:
    if value is None:
        return None
    return _nonempty_text(value, field, limit=limit)


def _now(clock: Callable[[], datetime]) -> datetime:
    value = clock()
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ProcessInvalidRequest("clock must return an aware datetime")
    return value.astimezone(UTC)


@dataclass(frozen=True)
class ProcessCaller:
    """Trusted (principal, run) pair for process reads and control."""

    principal_id: str
    run_id: str

    def __post_init__(self) -> None:
        _nonempty_text(self.principal_id, "caller.principal_id")
        _nonempty_text(self.run_id, "caller.run_id")


@dataclass(frozen=True)
class ProcessRegistryLimits:
    max_active_processes: int = DEFAULT_MAX_ACTIVE_PROCESSES
    max_records: int = DEFAULT_MAX_RECORDS
    retention_s: float = DEFAULT_RETENTION_SECONDS
    max_log_chunk_bytes: int = DEFAULT_MAX_LOG_CHUNK_BYTES

    def __post_init__(self) -> None:
        if type(self.max_active_processes) is not int or self.max_active_processes < 1:
            raise ValueError("max_active_processes must be a positive integer")
        if type(self.max_records) is not int or self.max_records < 1:
            raise ValueError("max_records must be a positive integer")
        if (
            type(self.retention_s) not in (int, float)
            or not math.isfinite(self.retention_s)
            or self.retention_s < 0
        ):
            raise ValueError("retention_s must be finite and non-negative")
        if type(self.max_log_chunk_bytes) is not int or self.max_log_chunk_bytes < 1:
            raise ValueError("max_log_chunk_bytes must be a positive integer")


@dataclass(frozen=True)
class ProcessIdentity:
    """Evidence that a PID is the exact process incarnation we launched."""

    pid: int
    start_ticks: int
    cgroup: str
    cgroup_inode: int | None = None
    container_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.pid) is not int or self.pid < 1:
            raise ValueError("pid must be a positive integer")
        if type(self.start_ticks) is not int or self.start_ticks < 0:
            raise ValueError("start_ticks must be a non-negative integer")
        _nonempty_text(self.cgroup, "identity.cgroup")
        if self.cgroup_inode is not None and (
            type(self.cgroup_inode) is not int or self.cgroup_inode < 0
        ):
            raise ValueError("cgroup_inode must be a non-negative integer or None")
        if self.container_id is not None:
            _nonempty_text(self.container_id, "identity.container_id", limit=128)


@dataclass(frozen=True)
class ProcessSpawnRequest:
    process_id: str
    binding: WorkspaceBinding
    run_id: str
    argv: tuple[str, ...]


@dataclass(frozen=True)
class ProcessSpawned:
    identity: ProcessIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProcessIdentity):
            raise ValueError("spawn must return a ProcessIdentity")


@dataclass(frozen=True)
class ProcessProbe:
    state: ProcessState
    identity: ProcessIdentity | None = None
    exit_code: int | None = None
    signal: int | None = None
    reason_code: str | None = None

    def __post_init__(self) -> None:
        if self.state not in _ALL_STATES or self.state == "starting":
            raise ValueError("probe state is invalid")
        if self.state == "running" and self.identity is None:
            raise ValueError("running probe requires identity evidence")
        if self.identity is not None and not isinstance(self.identity, ProcessIdentity):
            raise ValueError("probe identity must be ProcessIdentity")
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise ValueError("probe exit_code must be an integer or None")
        if self.signal is not None and (type(self.signal) is not int or self.signal < 0):
            raise ValueError("probe signal must be a non-negative integer or None")
        if self.reason_code is not None:
            _nonempty_text(self.reason_code, "probe.reason_code", limit=128)


@dataclass(frozen=True)
class ProcessKillResult:
    state: Literal["killed", "exited", "lost", "unknown"]
    exit_code: int | None = None
    signal: int | None = None
    reason_code: str | None = None

    def __post_init__(self) -> None:
        if self.state not in {"killed", "exited", "lost", "unknown"}:
            raise ValueError("kill result state is invalid")
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise ValueError("kill exit_code must be an integer or None")
        if self.signal is not None and (type(self.signal) is not int or self.signal < 0):
            raise ValueError("kill signal must be a non-negative integer or None")
        if self.reason_code is not None:
            _nonempty_text(self.reason_code, "kill.reason_code", limit=128)


@dataclass(frozen=True)
class ProcessLogTail:
    """One consistent tail snapshot from the backend's single log format."""

    retained_from: int
    total_bytes: int
    tail: bytes
    final: bool

    def __post_init__(self) -> None:
        if type(self.retained_from) is not int or self.retained_from < 0:
            raise ValueError("retained_from must be a non-negative integer")
        if type(self.total_bytes) is not int or self.total_bytes < self.retained_from:
            raise ValueError("total_bytes must be at least retained_from")
        if not isinstance(self.tail, bytes):
            raise TypeError("log tail must be bytes")
        if len(self.tail) != self.total_bytes - self.retained_from:
            raise ValueError("log tail length does not match total_bytes - retained_from")
        if type(self.final) is not bool:
            raise ValueError("log final flag must be bool")


@dataclass(frozen=True)
class ProcessLogFragment:
    stream: LogStream
    offset: int
    next_offset: int
    retained_from: int
    total_bytes: int
    data: bytes
    truncated: bool
    eof: bool


@dataclass(frozen=True)
class ProcessRecord:
    process_id: str
    state: ProcessState
    owner: str
    principal_id: str
    session_id: str
    run_id: str
    workspace_id: str
    workspace_revision: str
    environment_revision: str | None
    argv_sha256: str
    backend: str
    created_at: str
    started_at: str | None
    ended_at: str | None
    identity: ProcessIdentity | None
    exit_code: int | None
    signal: int | None
    reason_code: str | None
    kill_requested: bool = False
    kill_reason: str | None = None

    @property
    def occupies_slot(self) -> bool:
        """Unresolved and live processes retain quota until reconciled."""

        return self.state in _ACTIVE_STATES

    @property
    def live(self) -> bool:
        """Only a proven running identity is live; unknown/lost are never live."""

        return self.state == "running" and self.identity is not None


@dataclass(frozen=True)
class ProcessPoll:
    record: ProcessRecord
    stdout: ProcessLogFragment
    stderr: ProcessLogFragment


class WorkspaceProcessBackend(Protocol):
    """Execution backend boundary used by the registry.

    ``spawn`` returns a fresh identity proof. ``probe`` must compare the stored
    identity before reporting a process as running, and ``kill`` must signal
    only the exact identity; an unproven result is ``lost``/``unknown``.
    """

    name: str

    def is_available(self) -> bool: ...

    def spawn(self, request: ProcessSpawnRequest) -> ProcessSpawned: ...

    def probe(self, record: ProcessRecord) -> ProcessProbe: ...

    def kill(self, record: ProcessRecord) -> ProcessKillResult: ...

    def log_tail(self, record: ProcessRecord, stream: LogStream) -> ProcessLogTail: ...


def _argv_sha256(argv: Sequence[str]) -> str:
    if isinstance(argv, (str, bytes)) or not argv:
        raise ProcessInvalidRequest("argv must be a non-empty sequence of strings")
    values: list[str] = []
    total = 0
    for index, value in enumerate(argv):
        text = _nonempty_text(value, f"argv[{index}]", limit=8192)
        if len(text.encode("utf-8")) > 8192:
            raise ProcessInvalidRequest(f"argv[{index}] is too long")
        total += len(text)
        if total > 65_536:
            raise ProcessInvalidRequest("argv is too long")
        values.append(text)
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _identity_matches(expected: ProcessIdentity, observed: ProcessIdentity) -> bool:
    if (
        expected.pid != observed.pid
        or expected.start_ticks != observed.start_ticks
        or expected.cgroup != observed.cgroup
    ):
        return False
    if expected.cgroup_inode is not None and observed.cgroup_inode != expected.cgroup_inode:
        return False
    if (
        expected.container_id is not None
        and observed.container_id is not None
        and expected.container_id != observed.container_id
    ):
        return False
    return True


class WorkspaceProcessRegistry:
    """Separate SQLite-backed process metadata registry for workspace processes."""

    def __init__(
        self,
        path: Path,
        *,
        backend: WorkspaceProcessBackend,
        limits: ProcessRegistryLimits | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(backend, object) or not isinstance(getattr(backend, "name", None), str):
            raise ValueError("backend must expose a string name")
        backend_name = backend.name
        _nonempty_text(backend_name, "backend.name", limit=128)
        self.path = Path(path)
        self.backend = backend
        self.limits = limits or ProcessRegistryLimits()
        self._clock: Callable[[], datetime] = now or (lambda: datetime.now(UTC))
        self._prepare_path()
        try:
            with self._connection() as conn:
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                if version not in (0, 1, _SCHEMA_VERSION):
                    raise ProcessRegistryCorrupt("unsupported process registry schema version")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS processes (
                        process_id TEXT PRIMARY KEY,
                        state TEXT NOT NULL,
                        owner TEXT NOT NULL,
                        principal_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        run_id TEXT NOT NULL,
                        workspace_id TEXT NOT NULL,
                        workspace_revision TEXT NOT NULL,
                        environment_revision TEXT,
                        argv_sha256 TEXT NOT NULL,
                        backend TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        started_at TEXT,
                        ended_at TEXT,
                        pid INTEGER,
                        start_ticks INTEGER,
                        cgroup TEXT,
                        cgroup_inode INTEGER,
                        container_id TEXT,
                        exit_code INTEGER,
                        signal INTEGER,
                        reason_code TEXT,
                        kill_requested INTEGER NOT NULL DEFAULT 0,
                        kill_reason TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS processes_scope_idx
                    ON processes(principal_id, run_id, created_at)
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS process_spawn_attempts (
                        process_id TEXT PRIMARY KEY,
                        owner_token TEXT NOT NULL,
                        lease_expires_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
                conn.commit()
        except sqlite3.DatabaseError as exc:
            raise ProcessRegistryCorrupt("process registry is unreadable") from exc

    def _prepare_path(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise ProcessRegistryError("process registry path is unavailable") from exc
        self._verify_registry_path()

    def _verify_registry_path(self) -> None:
        """Symlink-safe check; also runs on every reopen of an existing database."""
        parent = self.path.parent
        try:
            parent_info = parent.lstat()
            if (
                stat.S_ISLNK(parent_info.st_mode)
                or not stat.S_ISDIR(parent_info.st_mode)
                or parent_info.st_uid != os.geteuid()
                or parent_info.st_mode & 0o077
            ):
                raise ProcessRegistryError("process registry directory must be private and owned")
            # O_NOFOLLOW refuses both live and dangling symlinks before any
            # open/create side effect.  The mode argument and fchmod make the
            # first creation 0600 regardless of umask, and re-check the mode
            # and link count when the existing database is reopened.
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
            try:
                fd = os.open(self.path, flags, 0o600)
            except OSError as exc:
                raise ProcessRegistryError(
                    "process registry file is unavailable or is a symlink"
                ) from exc
            try:
                info = os.fstat(fd)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != os.geteuid()
                    or info.st_nlink != 1
                    or info.st_mode & 0o077
                ):
                    raise ProcessRegistryError(
                        "process registry file must be regular, single-linked, owned and private"
                    )
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
        except ProcessRegistryError:
            raise
        except OSError as exc:
            raise ProcessRegistryError("process registry path is unavailable") from exc

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self._verify_registry_path()
        try:
            conn = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.row_factory = sqlite3.Row
        except sqlite3.DatabaseError as exc:
            raise ProcessRegistryCorrupt("process registry is unavailable") from exc
        with closing(conn):
            try:
                yield conn
            except sqlite3.DatabaseError as exc:
                raise ProcessRegistryCorrupt("process registry write failed") from exc

    @contextmanager
    def _transaction(self, conn: sqlite3.Connection) -> Iterator[None]:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            conn.rollback()
            raise
        else:
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> ProcessRecord:
        try:
            state = row["state"]
            if state not in _ALL_STATES:
                raise ValueError("invalid state")
            identity_values = tuple(row[name] for name in _IDENTITY_FIELDS)
            if any(value is None for value in identity_values):
                identity = None
                if any(value is not None for value in identity_values) or any(
                    row[name] is not None for name in ("cgroup_inode", "container_id")
                ):
                    raise ValueError("partial identity")
                if state == "running":
                    raise ValueError("running without identity")
            else:
                identity = ProcessIdentity(
                    pid=row["pid"],
                    start_ticks=row["start_ticks"],
                    cgroup=row["cgroup"],
                    cgroup_inode=row["cgroup_inode"],
                    container_id=row["container_id"],
                )
            record = ProcessRecord(
                process_id=row["process_id"],
                state=state,
                owner=row["owner"],
                principal_id=row["principal_id"],
                session_id=row["session_id"],
                run_id=row["run_id"],
                workspace_id=row["workspace_id"],
                workspace_revision=row["workspace_revision"],
                environment_revision=row["environment_revision"],
                argv_sha256=row["argv_sha256"],
                backend=row["backend"],
                created_at=row["created_at"],
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                identity=identity,
                exit_code=row["exit_code"],
                signal=row["signal"],
                reason_code=row["reason_code"],
                kill_requested=bool(row["kill_requested"]),
                kill_reason=row["kill_reason"],
            )
            _nonempty_text(record.process_id, "record.process_id", limit=128)
            _nonempty_text(record.owner, "record.owner", limit=64)
            for field in (
                "principal_id",
                "session_id",
                "run_id",
                "workspace_id",
                "workspace_revision",
                "backend",
            ):
                _nonempty_text(getattr(record, field), f"record.{field}")
            if len(record.argv_sha256) != 64 or any(
                character not in "0123456789abcdef" for character in record.argv_sha256
            ):
                raise ValueError("argv hash is invalid")
            if record.state == "running" and record.identity is None:
                raise ValueError("running row has no identity")
            return record
        except (KeyError, TypeError, ValueError, ProcessInvalidRequest) as exc:
            raise ProcessRegistryCorrupt("process registry row is invalid") from exc

    def _insert(self, conn: sqlite3.Connection, record: ProcessRecord) -> None:
        conn.execute(
            """
            INSERT INTO processes (
                process_id, state, owner, principal_id, session_id, run_id,
                workspace_id, workspace_revision, environment_revision,
                argv_sha256, backend, created_at, started_at, ended_at,
                pid, start_ticks, cgroup, cgroup_inode, container_id,
                exit_code, signal, reason_code, kill_requested, kill_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.process_id,
                record.state,
                record.owner,
                record.principal_id,
                record.session_id,
                record.run_id,
                record.workspace_id,
                record.workspace_revision,
                record.environment_revision,
                record.argv_sha256,
                record.backend,
                record.created_at,
                record.started_at,
                record.ended_at,
                record.identity.pid if record.identity else None,
                record.identity.start_ticks if record.identity else None,
                record.identity.cgroup if record.identity else None,
                record.identity.cgroup_inode if record.identity else None,
                record.identity.container_id if record.identity else None,
                record.exit_code,
                record.signal,
                record.reason_code,
                1 if record.kill_requested else 0,
                record.kill_reason,
            ),
        )

    def _save(self, conn: sqlite3.Connection, record: ProcessRecord) -> None:
        cursor = conn.execute(
            """
            UPDATE processes SET
                state = ?, started_at = ?, ended_at = ?,
                pid = ?, start_ticks = ?, cgroup = ?, cgroup_inode = ?, container_id = ?,
                exit_code = ?, signal = ?, reason_code = ?,
                kill_requested = ?, kill_reason = ?
            WHERE process_id = ?
            """,
            (
                record.state,
                record.started_at,
                record.ended_at,
                record.identity.pid if record.identity else None,
                record.identity.start_ticks if record.identity else None,
                record.identity.cgroup if record.identity else None,
                record.identity.cgroup_inode if record.identity else None,
                record.identity.container_id if record.identity else None,
                record.exit_code,
                record.signal,
                record.reason_code,
                1 if record.kill_requested else 0,
                record.kill_reason,
                record.process_id,
            ),
        )
        if cursor.rowcount != 1:
            raise ProcessRegistryCorrupt("process registry update lost its row")

    def _delete(self, conn: sqlite3.Connection, process_id: str) -> None:
        conn.execute("DELETE FROM process_spawn_attempts WHERE process_id = ?", (process_id,))
        conn.execute("DELETE FROM processes WHERE process_id = ?", (process_id,))

    def _prune_locked(self, conn: sqlite3.Connection) -> None:
        now = _now(self._clock)
        now_ts = now.timestamp()
        cutoff = now_ts - float(self.limits.retention_s)
        rows = conn.execute("SELECT * FROM processes ORDER BY created_at, process_id").fetchall()
        records = [self._row_to_record(row) for row in rows]
        for record in records:
            if record.state not in _TERMINAL_STATES or record.ended_at is None:
                continue
            try:
                ended = datetime.fromisoformat(record.ended_at).timestamp()
            except ValueError as exc:
                raise ProcessRegistryCorrupt("process timestamp is invalid") from exc
            if ended <= cutoff:
                self._delete(conn, record.process_id)

        rows = conn.execute("SELECT * FROM processes ORDER BY created_at, process_id").fetchall()
        records = [self._row_to_record(row) for row in rows]
        excess = len(records) - self.limits.max_records + 1
        if excess <= 0:
            return
        terminal = [record for record in records if record.state in _TERMINAL_STATES]
        if len(terminal) < excess:
            raise ProcessRegistryFull("process registry has no terminal records to evict")
        for record in terminal[:excess]:
            self._delete(conn, record.process_id)

    def _load_for_caller(
        self, conn: sqlite3.Connection, caller: ProcessCaller, process_id: str
    ) -> ProcessRecord:
        row = conn.execute("SELECT * FROM processes WHERE process_id = ?", (process_id,)).fetchone()
        if row is None:
            raise ProcessNotFound("unknown process", process_id=process_id)
        record = self._row_to_record(row)
        if record.principal_id != caller.principal_id or record.run_id != caller.run_id:
            # Do not confirm that a guessed id belongs to another scope.
            raise ProcessNotFound("unknown process", process_id=process_id)
        return record

    def _active_count(self, conn: sqlite3.Connection) -> int:
        placeholders = ",".join("?" for _ in _ACTIVE_STATES)
        row = conn.execute(
            f"SELECT COUNT(*) AS count FROM processes WHERE state IN ({placeholders})",
            tuple(sorted(_ACTIVE_STATES)),
        ).fetchone()
        return int(row["count"])

    def _new_process_id(self, conn: sqlite3.Connection) -> str:
        for _ in range(8):
            candidate = uuid.uuid4().hex
            if (
                conn.execute(
                    "SELECT 1 FROM processes WHERE process_id = ?", (candidate,)
                ).fetchone()
                is None
            ):
                return candidate
        raise ProcessRegistryError("could not allocate a unique process_id")

    def is_available(self) -> bool:
        """Backend health for tool availability; never spawns or probes a process."""
        return self.backend.is_available() is True

    def _require_backend(self) -> None:
        if not self.backend.is_available():
            raise ProcessBackendUnavailable("process backend is unavailable")

    def _attempt_expires_at(self, conn: sqlite3.Connection, process_id: str) -> float | None:
        row = conn.execute(
            "SELECT lease_expires_at FROM process_spawn_attempts WHERE process_id = ?",
            (process_id,),
        ).fetchone()
        if row is None:
            return None
        return float(row["lease_expires_at"])

    def _attempt_is_active(self, conn: sqlite3.Connection, process_id: str, now_ts: float) -> bool:
        expires_at = self._attempt_expires_at(conn, process_id)
        return expires_at is not None and expires_at > now_ts

    def _renew_spawn_attempt(
        self, process_id: str, owner_token: str, stop_event: threading.Event
    ) -> None:
        while not stop_event.wait(SPAWN_ATTEMPT_HEARTBEAT_S):
            try:
                now_ts = _now(self._clock).timestamp()
                with self._connection() as conn:
                    with self._transaction(conn):
                        conn.execute(
                            """
                            UPDATE process_spawn_attempts
                            SET lease_expires_at = ?
                            WHERE process_id = ? AND owner_token = ?
                            """,
                            (now_ts + SPAWN_ATTEMPT_LEASE_S, process_id, owner_token),
                        )
            except Exception:  # noqa: BLE001 - lease expiry remains fail-closed
                logger.warning("workspace process attempt lease renewal failed", exc_info=True)
                return

    def _clear_spawn_attempt(self, process_id: str, owner_token: str) -> None:
        try:
            with self._connection() as conn:
                with self._transaction(conn):
                    conn.execute(
                        """
                        DELETE FROM process_spawn_attempts
                        WHERE process_id = ? AND owner_token = ?
                        """,
                        (process_id, owner_token),
                    )
        except Exception:  # noqa: BLE001 - an expired marker is still fail-closed
            logger.warning("workspace process attempt marker cleanup failed", exc_info=True)

    def launch(
        self,
        *,
        binding: WorkspaceBinding,
        run_id: str,
        argv: Sequence[str],
        caller: ProcessCaller | None = None,
    ) -> ProcessRecord:
        if not isinstance(binding, WorkspaceBinding):
            raise ProcessInvalidRequest("workspace binding is required")
        _nonempty_text(run_id, "run_id")
        if caller is not None:
            _nonempty_text(caller.principal_id, "caller.principal_id")
            _nonempty_text(caller.run_id, "caller.run_id")
            if caller.principal_id != binding.principal_id or caller.run_id != run_id:
                raise ProcessInvalidRequest("caller does not match launch binding")
        _nonempty_text(binding.principal_id, "binding.principal_id")
        _nonempty_text(binding.session_id, "binding.session_id")
        _nonempty_text(binding.workspace_id, "binding.workspace_id")
        _nonempty_text(binding.revision, "binding.revision")
        _optional_text(binding.environment_revision, "binding.environment_revision")
        argv_digest = _argv_sha256(argv)
        self._require_backend()
        now_obj = _now(self._clock)
        now = now_obj.isoformat()
        lease_until = now_obj.timestamp() + SPAWN_ATTEMPT_LEASE_S

        process_id: str | None = None
        attempt_token: str | None = None
        record: ProcessRecord | None = None
        with self._connection() as conn:
            with self._transaction(conn):
                if self._active_count(conn) >= self.limits.max_active_processes:
                    raise ProcessQuotaExceeded("too many active processes")
                self._prune_locked(conn)
                total = int(
                    conn.execute("SELECT COUNT(*) AS count FROM processes").fetchone()["count"]
                )
                if total >= self.limits.max_records:
                    raise ProcessRegistryFull("process registry is full")
                process_id = self._new_process_id(conn)
                record = ProcessRecord(
                    process_id=process_id,
                    state="starting",
                    owner=REGISTRY_OWNER,
                    principal_id=binding.principal_id,
                    session_id=binding.session_id,
                    run_id=run_id,
                    workspace_id=binding.workspace_id,
                    workspace_revision=binding.revision,
                    environment_revision=binding.environment_revision,
                    argv_sha256=argv_digest,
                    backend=self.backend.name,
                    created_at=now,
                    started_at=None,
                    ended_at=None,
                    identity=None,
                    exit_code=None,
                    signal=None,
                    reason_code=None,
                )
                self._insert(conn, record)
                attempt_token = uuid.uuid4().hex
                # The durable attempt marker is committed with the starting
                # row, so every registry instance on this SQLite database can
                # tell an active launch from a stale post-crash starting row.
                conn.execute(
                    """
                    INSERT INTO process_spawn_attempts
                        (process_id, owner_token, lease_expires_at)
                    VALUES (?, ?, ?)
                    """,
                    (process_id, attempt_token, lease_until),
                )
        if process_id is None or attempt_token is None or record is None:  # pragma: no cover
            raise ProcessRegistryError("process launch did not allocate a record")

        stop_event = threading.Event()
        heartbeat = threading.Thread(
            target=self._renew_spawn_attempt,
            args=(process_id, attempt_token, stop_event),
            daemon=True,
            name=f"process-attempt-{process_id[:8]}",
        )
        heartbeat.start()
        # Only a confirmed durable non-starting write allows clearing the
        # attempt marker.  Any earlier failure keeps the marker so lease expiry
        # yields unknown with a held slot, never lost.
        keep_spawn_attempt = True
        spawned_identity: ProcessIdentity | None = None
        try:
            try:
                spawned = self.backend.spawn(
                    ProcessSpawnRequest(
                        process_id=process_id,
                        binding=binding,
                        run_id=run_id,
                        argv=tuple(argv),
                    )
                )
                if not isinstance(spawned, ProcessSpawned):
                    raise TypeError("backend spawn result is invalid")
                self._validate_spawn_identity(record, spawned.identity)
                spawned_identity = spawned.identity
            except ProcessBackendUnavailable as exc:
                self._settle_spawn_failure(process_id, "lost", "process_unavailable")
                keep_spawn_attempt = False
                raise ProcessBackendUnavailable(
                    "process backend is unavailable", process_id=process_id
                ) from exc
            except ProcessSpawnRejected as exc:
                self._settle_spawn_failure(process_id, "lost", "process_spawn_rejected")
                keep_spawn_attempt = False
                raise ProcessSpawnRejected(
                    "process spawn was rejected", process_id=process_id
                ) from exc
            except Exception as exc:  # noqa: BLE001 - a failed spawn may still have started
                logger.warning("workspace process spawn unconfirmed", exc_info=True)
                self._settle_spawn_failure(process_id, "unknown", "process_spawn_unconfirmed")
                keep_spawn_attempt = False
                raise ProcessSpawnUnconfirmed(
                    "process spawn was not confirmed", process_id=process_id
                ) from exc
            started = _now(self._clock).isoformat()
            confirmed = self._confirm_spawn_running(record, spawned_identity, started)
            keep_spawn_attempt = False
            return confirmed
        except BaseException as exc:
            if spawned_identity is not None:
                # After backend.spawn() returned identity, any failure to
                # durably confirm running (including ordinary Exception from
                # SQLite) must keep the identity in unknown, hold the slot and
                # preserve the durable attempt marker.  Never fall through to
                # a starting row that later becomes lost while the process is
                # alive.
                reason_code = (
                    "process_spawn_interrupted"
                    if not isinstance(exc, Exception)
                    else "process_spawn_unconfirmed"
                )
                logger.warning("workspace process spawn unconfirmed after identity", exc_info=True)
                try:
                    self._settle_spawn_failure(
                        process_id,
                        "unknown",
                        reason_code,
                        identity=spawned_identity,
                    )
                except Exception:  # noqa: BLE001 - keep the marker fail-closed
                    logger.warning(
                        "workspace process spawn settlement failed after identity",
                        exc_info=True,
                    )
                raise
            if not isinstance(exc, Exception) and keep_spawn_attempt:
                # KeyboardInterrupt/SystemExit during spawn before identity:
                # the process may have been born already.  Keep the row
                # unknown, hold the slot and keep the durable attempt marker
                # (the heartbeat stops, so its lease expires) instead of
                # clearing the marker and becoming lost.
                logger.warning("workspace process spawn interrupted", exc_info=True)
                try:
                    self._settle_spawn_failure(
                        process_id,
                        "unknown",
                        "process_spawn_interrupted",
                        identity=None,
                    )
                except Exception:  # noqa: BLE001 - keep the marker fail-closed
                    logger.warning(
                        "workspace process spawn settlement failed after interrupt",
                        exc_info=True,
                    )
                raise
            raise
        finally:
            stop_event.set()
            heartbeat.join(timeout=2.0)
            if not keep_spawn_attempt:
                self._clear_spawn_attempt(process_id, attempt_token)

    def _validate_spawn_identity(self, record: ProcessRecord, identity: ProcessIdentity) -> None:
        if not isinstance(identity, ProcessIdentity):
            raise ProcessSpawnUnconfirmed("spawn identity is invalid", process_id=record.process_id)

    def _settle_spawn_failure(
        self,
        process_id: str,
        state: Literal["lost", "unknown"],
        reason_code: str,
        *,
        identity: ProcessIdentity | None = None,
    ) -> None:
        now = _now(self._clock).isoformat()
        with self._connection() as conn:
            with self._transaction(conn):
                row = conn.execute(
                    "SELECT * FROM processes WHERE process_id = ?", (process_id,)
                ).fetchone()
                if row is None:
                    return
                record = self._row_to_record(row)
                if record.state != "starting":
                    return
                self._save(
                    conn,
                    replace(
                        record,
                        state=state,
                        ended_at=now,
                        reason_code=reason_code,
                        identity=identity if identity is not None else record.identity,
                    ),
                )

    def _confirm_spawn_running(
        self, record: ProcessRecord, identity: ProcessIdentity, started: str
    ) -> ProcessRecord:
        now = _now(self._clock).isoformat()
        evicted = False
        conflict = False
        with self._connection() as conn:
            with self._transaction(conn):
                row = conn.execute(
                    "SELECT * FROM processes WHERE process_id = ?", (record.process_id,)
                ).fetchone()
                if row is None:
                    # Another actor removed the starting row while the backend
                    # already returned identity.  Restore the record as
                    # unknown with the proof and slot preserved; never lose it
                    # through a best-effort kill whose result is not stored.
                    recovered = replace(
                        record,
                        state="unknown",
                        started_at=started,
                        ended_at=now,
                        identity=identity,
                        reason_code="process_spawn_record_evicted",
                    )
                    self._insert(conn, recovered)
                    evicted = True
                else:
                    current = self._row_to_record(row)
                    if current.state == "starting":
                        running = replace(
                            current, state="running", started_at=started, identity=identity
                        )
                        self._save(conn, running)
                        return running
                    if current.state == "running" and current.identity == identity:
                        return current
                    self._save(
                        conn,
                        replace(
                            current,
                            state="unknown",
                            started_at=started,
                            ended_at=now,
                            identity=identity,
                            reason_code="process_spawn_state_conflict",
                        ),
                    )
                    conflict = True
        if evicted:
            raise ProcessSpawnUnconfirmed(
                "process record was evicted; identity preserved in unknown",
                process_id=record.process_id,
            )
        if conflict:
            raise ProcessSpawnUnconfirmed(
                "process spawn state changed; identity preserved in unknown",
                process_id=record.process_id,
            )
        raise ProcessSpawnUnconfirmed(  # pragma: no cover - defensive
            "process spawn state changed", process_id=record.process_id
        )

    def _settle_stale_starting(self, record: ProcessRecord) -> ProcessRecord:
        now_obj = _now(self._clock)
        now = now_obj.isoformat()
        with self._connection() as conn:
            with self._transaction(conn):
                row = conn.execute(
                    "SELECT * FROM processes WHERE process_id = ?", (record.process_id,)
                ).fetchone()
                if row is None:
                    raise ProcessNotFound(
                        "process disappeared during refresh", process_id=record.process_id
                    )
                current = self._row_to_record(row)
                if current != record:
                    return current
                expires_at = self._attempt_expires_at(conn, record.process_id)
                if expires_at is not None and expires_at > now_obj.timestamp():
                    return current
                if expires_at is not None:
                    # Lease expiry is not proof that spawn stopped.  Hold the
                    # slot in unknown until backend proof (or identity return).
                    updated = replace(
                        record,
                        state="unknown",
                        ended_at=now,
                        reason_code="process_spawn_attempt_expired",
                    )
                    self._save(conn, updated)
                    conn.execute(
                        "DELETE FROM process_spawn_attempts WHERE process_id = ?",
                        (record.process_id,),
                    )
                    return updated
                updated = replace(
                    record,
                    state="lost",
                    ended_at=now,
                    reason_code="process_identity_unproven",
                )
                self._save(conn, updated)
                return updated

    def _write_if_unchanged(self, expected: ProcessRecord, updated: ProcessRecord) -> ProcessRecord:
        if updated == expected:
            return expected
        with self._connection() as conn:
            with self._transaction(conn):
                row = conn.execute(
                    "SELECT * FROM processes WHERE process_id = ?", (expected.process_id,)
                ).fetchone()
                if row is None:
                    raise ProcessNotFound(
                        "process disappeared during refresh", process_id=expected.process_id
                    )
                current = self._row_to_record(row)
                if current != expected:
                    return current
                self._save(conn, updated)
                return updated

    def _apply_probe_to_running(self, record: ProcessRecord, probe: object) -> ProcessRecord:
        now = _now(self._clock).isoformat()
        if not isinstance(probe, ProcessProbe):
            updated = replace(
                record,
                state="unknown",
                ended_at=now,
                reason_code="process_probe_invalid",
            )
            return self._write_if_unchanged(record, updated)
        if probe.state == "running":
            if probe.identity is None:
                updated = replace(
                    record,
                    state="lost",
                    ended_at=now,
                    reason_code="process_identity_unproven",
                )
                return self._write_if_unchanged(record, updated)
            if record.identity is None or not _identity_matches(record.identity, probe.identity):
                updated = replace(
                    record,
                    state="lost",
                    ended_at=now,
                    reason_code="process_identity_mismatch",
                )
                return self._write_if_unchanged(record, updated)
            return record
        if probe.state in _TERMINAL_STATES or probe.state == "unknown":
            reason = probe.reason_code or ("process_unknown" if probe.state == "unknown" else None)
            updated = replace(
                record,
                state=probe.state,
                ended_at=now,
                exit_code=probe.exit_code,
                signal=probe.signal,
                reason_code=reason,
            )
            return self._write_if_unchanged(record, updated)
        updated = replace(
            record,
            state="unknown",
            ended_at=now,
            reason_code="process_probe_invalid",
        )
        return self._write_if_unchanged(record, updated)

    def _resolve_unknown(self, record: ProcessRecord) -> ProcessRecord:
        """Resolve unknown only from backend proof; never promote to running."""

        now = _now(self._clock).isoformat()
        if record.backend != self.backend.name:
            updated = replace(
                record,
                state="lost",
                ended_at=now,
                reason_code="process_backend_mismatch",
            )
            return self._write_if_unchanged(record, updated)
        if record.identity is None and record.reason_code in {
            "process_spawn_attempt_expired",
            "process_spawn_interrupted",
        }:
            # The attempt lost its lease or was interrupted without returning
            # identity.  A probe keyed only by process_id cannot prove that a
            # still-live spawn stopped; keep unknown and the quota slot
            # fail-closed.
            return record
        if not self.backend.is_available():
            raise ProcessBackendUnavailable(
                "process backend is unavailable", process_id=record.process_id
            )
        try:
            probe = self.backend.probe(record)
        except ProcessBackendUnavailable:
            raise
        except Exception:  # noqa: BLE001 - keep unknown and its slot on failure
            logger.warning("workspace process unknown probe failed", exc_info=True)
            return record
        if not isinstance(probe, ProcessProbe):
            return record
        if probe.state in _TERMINAL_STATES:
            reason = probe.reason_code or ("process_lost" if probe.state == "lost" else None)
            updated = replace(
                record,
                state=probe.state,
                ended_at=now,
                exit_code=probe.exit_code,
                signal=probe.signal,
                reason_code=reason,
            )
            return self._write_if_unchanged(record, updated)
        if probe.state != "running":
            return record
        if record.identity is None:
            # No stored identity proof: cannot adopt or signal, keep the slot.
            return record
        if probe.identity is None:
            return record
        if not _identity_matches(record.identity, probe.identity):
            updated = replace(
                record,
                state="lost",
                ended_at=now,
                reason_code="process_identity_mismatch",
            )
            return self._write_if_unchanged(record, updated)
        # Identity matches, but unknown must never become running on poll or
        # reconcile.  Confirm the terminal outcome with the backend kill.
        try:
            result = self.backend.kill(record)
        except ProcessBackendUnavailable:
            raise
        except Exception:  # noqa: BLE001 - keep unknown and its slot
            logger.warning("workspace process unknown kill failed", exc_info=True)
            return record
        if not isinstance(result, ProcessKillResult):
            return record
        if result.state in {"killed", "exited"}:
            updated = replace(
                record,
                state=result.state,
                ended_at=now,
                exit_code=result.exit_code,
                signal=result.signal,
                reason_code=result.reason_code
                or record.kill_reason
                or ("killed" if result.state == "killed" else None),
            )
            return self._write_if_unchanged(record, updated)
        if result.state == "lost":
            updated = replace(
                record,
                state="lost",
                ended_at=now,
                exit_code=result.exit_code,
                signal=result.signal,
                reason_code=result.reason_code or "process_lost",
            )
            return self._write_if_unchanged(record, updated)
        updated = replace(
            record,
            state="unknown",
            ended_at=record.ended_at or now,
            exit_code=result.exit_code,
            signal=result.signal,
            reason_code=result.reason_code or record.reason_code,
        )
        return self._write_if_unchanged(record, updated)

    def _refresh_one(self, record: ProcessRecord, *, resolve_unknown: bool) -> ProcessRecord:
        now = _now(self._clock).isoformat()
        if record.state == "starting":
            # An active durable attempt marker on this database protects the
            # row even from another WorkspaceProcessRegistry instance.
            return self._settle_stale_starting(record)
        if record.state in {"running", "unknown"} and record.backend != self.backend.name:
            # Name mismatch is deterministic and needs no backend calls, so it
            # resolves before any availability check for running/unknown rows.
            updated = replace(
                record,
                state="lost",
                ended_at=now,
                reason_code="process_backend_mismatch",
            )
            return self._write_if_unchanged(record, updated)
        if record.state == "unknown":
            if resolve_unknown:
                return self._resolve_unknown(record)
            return record
        if record.state != "running":
            return record
        if not self.backend.is_available():
            raise ProcessBackendUnavailable(
                "process backend is unavailable", process_id=record.process_id
            )
        try:
            probe = self.backend.probe(record)
        except ProcessBackendUnavailable:
            raise
        except Exception:  # noqa: BLE001 - unknown probe result must not claim live
            logger.warning("workspace process probe unconfirmed", exc_info=True)
            updated = replace(
                record,
                state="unknown",
                ended_at=now,
                reason_code="process_probe_unconfirmed",
            )
            return self._write_if_unchanged(record, updated)
        return self._apply_probe_to_running(record, probe)

    def _get_and_refresh(self, caller: ProcessCaller, process_id: str) -> ProcessRecord:
        _nonempty_text(process_id, "process_id", limit=128)
        with self._connection() as conn:
            record = self._load_for_caller(conn, caller, process_id)
        return self._refresh_one(record, resolve_unknown=False)

    def _refresh_active(
        self, active: Sequence[ProcessRecord], *, resolve_unknown: bool
    ) -> tuple[ProcessRecord, ...]:
        refreshed: dict[str, ProcessRecord] = {}
        requires_backend: list[ProcessRecord] = []
        for record in active:
            if record.backend != self.backend.name:
                # Deterministic mismatch resolution does not need the new
                # backend and must not be blocked by its availability.
                refreshed[record.process_id] = self._refresh_one(
                    record, resolve_unknown=resolve_unknown
                )
            else:
                requires_backend.append(record)
        if requires_backend and not self.backend.is_available():
            raise ProcessBackendUnavailable("process backend is unavailable")
        for record in requires_backend:
            refreshed[record.process_id] = self._refresh_one(
                record, resolve_unknown=resolve_unknown
            )
        return tuple(refreshed[record.process_id] for record in active)

    def reconcile(self, caller: ProcessCaller) -> tuple[ProcessRecord, ...]:
        """Refresh active records in caller scope without holding write-lock."""

        if not isinstance(caller, ProcessCaller):
            raise ProcessInvalidRequest("caller is required")
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM processes
                WHERE principal_id = ? AND run_id = ?
                ORDER BY created_at, process_id
                """,
                (caller.principal_id, caller.run_id),
            ).fetchall()
        records = [self._row_to_record(row) for row in rows]
        active = [record for record in records if record.state in _ACTIVE_STATES]
        return self._refresh_active(active, resolve_unknown=True)

    def _validate_log_request(self, offset: int, max_bytes: int) -> None:
        if type(offset) is not int or offset < 0:
            raise ProcessInvalidRequest("log offset must be a non-negative integer")
        if (
            type(max_bytes) is not int
            or max_bytes < 1
            or max_bytes > self.limits.max_log_chunk_bytes
        ):
            raise ProcessInvalidRequest("max_bytes is outside registry bounds")

    def _empty_log_fragment(
        self, record: ProcessRecord, stream: LogStream, offset: int, *, final: bool
    ) -> ProcessLogFragment:
        if offset > 0:
            raise ProcessOffsetOutOfRange(
                "offset is beyond the stream end", process_id=record.process_id
            )
        return ProcessLogFragment(
            stream=stream,
            offset=0,
            next_offset=0,
            retained_from=0,
            total_bytes=0,
            data=b"",
            truncated=False,
            eof=final,
        )

    def _log_fragment(
        self,
        record: ProcessRecord,
        stream: LogStream,
        *,
        offset: int,
        max_bytes: int,
    ) -> ProcessLogFragment:
        if stream not in ("stdout", "stderr"):
            raise ProcessInvalidRequest("stream must be stdout or stderr")
        if record.state == "starting":
            return self._empty_log_fragment(record, stream, offset, final=False)
        if record.backend != self.backend.name:
            # A different backend cannot read or fabricate this process's logs.
            return self._empty_log_fragment(record, stream, offset, final=True)
        if not self.backend.is_available():
            raise ProcessBackendUnavailable(
                "process backend is unavailable", process_id=record.process_id
            )
        try:
            tail = self.backend.log_tail(record, stream)
        except ProcessBackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - never invent log bytes
            logger.warning("workspace process log tail failed", exc_info=True)
            raise ProcessLogInvalid(
                "process log tail unavailable", process_id=record.process_id
            ) from exc
        if not isinstance(tail, ProcessLogTail):
            raise ProcessLogInvalid("process log tail is invalid", process_id=record.process_id)
        if offset > tail.total_bytes:
            raise ProcessOffsetOutOfRange(
                "offset is beyond the stream end", process_id=record.process_id
            )
        start = max(offset, tail.retained_from)
        truncated = offset < tail.retained_from
        relative = start - tail.retained_from
        data = tail.tail[relative : relative + max_bytes]
        next_offset = start + len(data)
        eof = tail.final and next_offset >= tail.total_bytes
        return ProcessLogFragment(
            stream=stream,
            offset=start,
            next_offset=next_offset,
            retained_from=tail.retained_from,
            total_bytes=tail.total_bytes,
            data=data,
            truncated=truncated,
            eof=eof,
        )

    def poll(
        self,
        caller: ProcessCaller,
        process_id: str,
        *,
        stdout_offset: int = 0,
        stderr_offset: int = 0,
        max_bytes: int = 4096,
    ) -> ProcessPoll:
        if not isinstance(caller, ProcessCaller):
            raise ProcessInvalidRequest("caller is required")
        _nonempty_text(process_id, "process_id", limit=128)
        self._validate_log_request(stdout_offset, max_bytes)
        self._validate_log_request(stderr_offset, max_bytes)
        record = self._get_and_refresh(caller, process_id)
        stdout = self._log_fragment(record, "stdout", offset=stdout_offset, max_bytes=max_bytes)
        stderr = self._log_fragment(record, "stderr", offset=stderr_offset, max_bytes=max_bytes)
        return ProcessPoll(record=record, stdout=stdout, stderr=stderr)

    def log(
        self,
        caller: ProcessCaller,
        process_id: str,
        *,
        stream: LogStream,
        offset: int = 0,
        max_bytes: int = 4096,
    ) -> ProcessLogFragment:
        if not isinstance(caller, ProcessCaller):
            raise ProcessInvalidRequest("caller is required")
        _nonempty_text(process_id, "process_id", limit=128)
        if stream not in ("stdout", "stderr"):
            raise ProcessInvalidRequest("stream must be stdout or stderr")
        self._validate_log_request(offset, max_bytes)
        record = self._get_and_refresh(caller, process_id)
        return self._log_fragment(record, stream, offset=offset, max_bytes=max_bytes)

    def _write_kill_outcome(self, expected: ProcessRecord, updated: ProcessRecord) -> ProcessRecord:
        with self._connection() as conn:
            with self._transaction(conn):
                row = conn.execute(
                    "SELECT * FROM processes WHERE process_id = ?", (expected.process_id,)
                ).fetchone()
                if row is None:
                    raise ProcessNotFound(
                        "process disappeared during kill", process_id=expected.process_id
                    )
                current = self._row_to_record(row)
                if current == expected:
                    self._save(conn, updated)
                    return updated
                if (
                    current.backend == expected.backend
                    and current.identity is not None
                    and current.identity == expected.identity
                    and current.state in {"running", "unknown"}
                ):
                    merged = replace(
                        current,
                        state=updated.state,
                        ended_at=updated.ended_at,
                        exit_code=updated.exit_code,
                        signal=updated.signal,
                        reason_code=updated.reason_code,
                        kill_requested=updated.kill_requested,
                        kill_reason=updated.kill_reason,
                    )
                    self._save(conn, merged)
                    return merged
                return current

    def kill(
        self,
        caller: ProcessCaller,
        process_id: str,
        *,
        reason: str = "stop",
    ) -> ProcessRecord:
        if not isinstance(caller, ProcessCaller):
            raise ProcessInvalidRequest("caller is required")
        _nonempty_text(process_id, "process_id", limit=128)
        _nonempty_text(reason, "kill.reason", limit=128)
        refusal: str | None = None
        backend_unavailable = False
        intent: ProcessRecord | None = None
        with self._connection() as conn:
            with self._transaction(conn):
                record = self._load_for_caller(conn, caller, process_id)
                if record.state in _TERMINAL_STATES:
                    return record
                if record.state == "starting":
                    now_ts = _now(self._clock).timestamp()
                    expires_at = self._attempt_expires_at(conn, record.process_id)
                    if expires_at is not None and expires_at > now_ts:
                        refusal = "process launch is still in progress"
                    elif expires_at is not None:
                        conn.execute(
                            "DELETE FROM process_spawn_attempts WHERE process_id = ?",
                            (record.process_id,),
                        )
                        self._save(
                            conn,
                            replace(
                                record,
                                state="unknown",
                                ended_at=_now(self._clock).isoformat(),
                                reason_code="process_spawn_attempt_expired",
                            ),
                        )
                        refusal = "process spawn attempt lease expired; identity is unknown"
                    else:
                        self._save(
                            conn,
                            replace(
                                record,
                                state="lost",
                                ended_at=_now(self._clock).isoformat(),
                                reason_code="process_identity_unproven",
                            ),
                        )
                        refusal = "process identity was never proven"
                elif record.backend != self.backend.name:
                    if record.state in {"running", "unknown"}:
                        self._save(
                            conn,
                            replace(
                                record,
                                state="lost",
                                ended_at=_now(self._clock).isoformat(),
                                reason_code="process_backend_mismatch",
                            ),
                        )
                        refusal = "process backend identity changed"
                    else:  # pragma: no cover - terminal and starting handled above
                        refusal = "process backend does not match record"
                elif record.state == "unknown" and record.identity is None:
                    refusal = "process identity is unknown; kill is not confirmed"
                elif record.state not in {"running", "unknown"} or record.identity is None:
                    refusal = "process is not in a killable proven state"
                elif not self.backend.is_available():
                    backend_unavailable = True
                else:
                    kill_reason = record.kill_reason or reason
                    intent = replace(record, kill_requested=True, kill_reason=kill_reason)
                    self._save(conn, intent)
        if refusal is not None:
            raise ProcessKillUnconfirmed(refusal, process_id=process_id)
        if backend_unavailable:
            raise ProcessBackendUnavailable("process backend is unavailable", process_id=process_id)
        assert intent is not None

        try:
            result = self.backend.kill(intent)
        except ProcessBackendUnavailable as exc:
            # The kill intent is already durable.  Do not leave the row as a
            # live-looking running record with kill_requested=True: mark it
            # unknown with a reason code, keep the slot and the kill intent.
            self._persist_kill_unconfirmed(intent, "process_kill_backend_unavailable")
            raise ProcessBackendUnavailable(
                "process backend is unavailable", process_id=process_id
            ) from exc
        except Exception as exc:  # noqa: BLE001 - unconfirmed kill is not success
            logger.warning("workspace process kill unconfirmed", exc_info=True)
            self._persist_kill_unconfirmed(intent, "process_kill_unconfirmed")
            raise ProcessKillUnconfirmed(
                "process kill was not confirmed", process_id=process_id
            ) from exc
        if not isinstance(result, ProcessKillResult):
            self._persist_kill_unconfirmed(intent, "process_kill_invalid")
            raise ProcessKillUnconfirmed("process kill result is invalid", process_id=process_id)
        now = _now(self._clock).isoformat()
        if result.state in {"killed", "exited"}:
            updated = replace(
                intent,
                state=result.state,
                ended_at=now,
                exit_code=result.exit_code,
                signal=result.signal,
                reason_code=result.reason_code
                or (intent.kill_reason if result.state == "killed" else None),
            )
            return self._write_kill_outcome(intent, updated)
        state: Literal["lost", "unknown"] = "unknown" if result.state == "unknown" else "lost"
        updated = replace(
            intent,
            state=state,
            ended_at=now,
            exit_code=result.exit_code,
            signal=result.signal,
            reason_code=result.reason_code
            or ("process_kill_unconfirmed" if state == "unknown" else "process_lost"),
        )
        self._write_kill_outcome(intent, updated)
        raise ProcessKillUnconfirmed("process kill was not confirmed", process_id=process_id)

    def _persist_kill_unconfirmed(self, record: ProcessRecord, reason_code: str) -> None:
        updated = replace(
            record,
            state="unknown",
            ended_at=_now(self._clock).isoformat(),
            reason_code=reason_code,
        )
        self._write_kill_outcome(record, updated)

    def maintenance_records(self) -> tuple[ProcessRecord, ...]:
        """All durable records, for trusted backend reconciliation only.

        This method is not a model-facing view: it takes no caller and must not
        be exposed through tools. Backend slot reconciliation and orphan cleanup
        need the complete durable record set to prove that a container has no
        active owner.
        """

        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM processes ORDER BY created_at, process_id"
            ).fetchall()
        return tuple(self._row_to_record(row) for row in rows)

    def list_for_run(
        self, caller: ProcessCaller, *, refresh: bool = True
    ) -> tuple[ProcessRecord, ...]:
        if not isinstance(caller, ProcessCaller):
            raise ProcessInvalidRequest("caller is required")
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM processes
                WHERE principal_id = ? AND run_id = ?
                ORDER BY created_at, process_id
                """,
                (caller.principal_id, caller.run_id),
            ).fetchall()
        records = [self._row_to_record(row) for row in rows]
        if not refresh:
            return tuple(records)
        active = [record for record in records if record.state in _ACTIVE_STATES]
        refreshed = {
            record.process_id: record for record in records if record.state not in _ACTIVE_STATES
        }
        if active:
            refreshed.update(
                (record.process_id, record)
                for record in self._refresh_active(active, resolve_unknown=False)
            )
        return tuple(refreshed[record.process_id] for record in records)
