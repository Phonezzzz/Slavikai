"""Rootless Podman backend for long-running workspace processes (E04-T05 slice 4).

This adapter implements ``WorkspaceProcessBackend`` over the already qualified
rootless Podman profile from E04-T03. It reuses the same image, confinement
flags, bounded staging snapshot, cgroup scope proof (``libpod-<id>.scope``),
PID/start-ticks/cgroup identity checks and engine ``stop``/``rm`` controls.
It does not start a second engine or a daemon.

One ``process_id`` maps to one container named
``slavikai-workspace-<process_id>`` with label ``slavikai.process.id``. Spawn
returns the container id plus host PID/start ticks/cgroup from ``/proc``;
probe and kill verify ownership and exact identity before any signal or
running claim. A PID mismatch or an unreadable proof is fail-closed
(``lost``/``unknown``), never ``running``. Logs are written by the engine
``k8s-file`` driver with ``max-size`` so the engine bounds and rotates the log
file; the adapter only reads the bounded engine log, preserves it in a
bounded private spool before container removal, and exposes honest byte
offsets/``retained_from`` without inventing bytes.

Out of scope for this slice: durable staging-slot retention across restart,
reaper/orphan cleanup of abandoned processes, non-desktop STOP-fence wiring
and live acceptance of those features.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.managed_workspace import ManagedWorkspace, ManagedWorkspacePool, WorkspaceLimits
from core.rootless_podman import (
    EngineProcessIdentity,
    RootlessPodmanProfile,
    normalize_process_cwd,
)
from core.rootless_staging import BoundedStage, RootlessStagePool
from core.workspace_process_registry import (
    LogStream,
    ProcessBackendUnavailable,
    ProcessIdentity,
    ProcessKillResult,
    ProcessLogInvalid,
    ProcessLogTail,
    ProcessProbe,
    ProcessRecord,
    ProcessSpawned,
    ProcessSpawnRejected,
    ProcessSpawnRequest,
    ProcessSpawnUnconfirmed,
)
from shared.workspace_binding import (
    ProcessCwdInvalid,
    WorkspaceAdmissionUnconfirmed,
    WorkspaceBinding,
    WorkspaceUnavailable,
)

logger = logging.getLogger(__name__)

WORKSPACE_PROCESS_CONTAINER_PREFIX = "slavikai-workspace-"
_TERMINAL_STATES = frozenset({"exited", "killed", "timed_out", "lost"})
_MAX_ENGINE_LOG_READ_EXTRA = 65_536
_DEFAULT_MAX_LOG_BYTES = 1_048_576
_DEFAULT_IDENTITY_TIMEOUT_S = 5.0
_DEFAULT_POLL_INTERVAL_S = 0.02


def _signal_from_exit_code(exit_code: int | None) -> int | None:
    """OCI/runc reports a signal-terminated process as 128 + signal."""
    if exit_code is None or not 129 <= exit_code <= 255:
        return None
    return exit_code - 128


def _state_field(record: dict[str, Any], *path: str) -> object:
    value: object = record
    for name in path:
        if not isinstance(value, dict) or name not in value:
            raise WorkspaceUnavailable("container metadata unavailable")
        value = value[name]
    return value


def _engine_log_records(raw: bytes) -> list[bytes]:
    """Split k8s-file bytes into records on ``\n`` only.

    conmon divides records at ``\n`` (``memchr(buf, '\n', ...)`` in
    ``ctr_logging.c``); ``\r`` is ordinary payload (progress bars, CRLF
    output) and must not split a record. The separator is restored on complete
    records; a trailing fragment without ``\n`` is kept as-is (an in-progress
    write is not distinguished from a complete final record).
    """
    fragments = raw.split(b"\n")
    if fragments and fragments[-1] == b"":
        fragments.pop()
        return [fragment + b"\n" for fragment in fragments]
    records = [fragment + b"\n" for fragment in fragments[:-1]]
    if fragments[-1]:
        records.append(fragments[-1])
    return records


def parse_engine_log(raw: bytes) -> dict[str, bytes]:
    """Parse Podman k8s-file log bytes into stdout/stderr payload bytes.

    Record format: ``<timestamp> <stdout|stderr> <F|P> <payload>``. Records
    are split on ``\n`` only, so ``\r`` stays inside the payload. A complete
    ``F`` record ends the logical line and keeps its payload. conmon appends a
    newline to every partial ``P`` record itself; that newline is not process
    output, so it is removed and the fragment is joined with the following
    record of the same stream without inserting newlines. Trailing partial
    fragments without a final ``F`` are emitted as-is, without a newline. An
    unparseable header fragment is ignored instead of inventing log bytes.
    """
    out: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    pending: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    for chunk in _engine_log_records(raw):
        parts = chunk.split(b" ", 3)
        if len(parts) != 4:
            continue
        stream_bytes, flag, payload = parts[1], parts[2], parts[3]
        if stream_bytes not in (b"stdout", b"stderr") or flag not in (b"F", b"P"):
            continue
        stream = stream_bytes.decode("ascii")
        if flag == b"P":
            if payload.endswith(b"\n"):
                payload = payload[:-1]
            pending[stream].extend(payload)
        else:
            out[stream].extend(pending[stream])
            pending[stream].clear()
            out[stream].extend(payload)
    for stream in ("stdout", "stderr"):
        out[stream].extend(pending[stream])
    return {"stdout": bytes(out["stdout"]), "stderr": bytes(out["stderr"])}


def _appended_bytes(previous: bytes, current: bytes) -> int:
    """Honest monotonic logical-stream growth under engine-side rotation.

    Engine rotation drops whole k8s-file lines from the front. If the new
    window starts with a suffix of the previous window, only the bytes after
    that overlap are new; otherwise the whole retained window counts as
    growth. The logical total never decreases.
    """
    if not previous:
        return len(current)
    if current.startswith(previous):
        return len(current) - len(previous)
    previous_lines = previous.splitlines(keepends=True)
    current_lines = current.splitlines(keepends=True)
    if not previous_lines or not current_lines:
        return len(current)
    # KMP prefix function over lines: longest prefix of current_lines that is
    # a suffix of previous_lines.
    prefix = [0] * len(current_lines)
    matched = 0
    for index in range(1, len(current_lines)):
        while matched and current_lines[index] != current_lines[matched]:
            matched = prefix[matched - 1]
        if current_lines[index] == current_lines[matched]:
            matched += 1
        prefix[index] = matched
    matched = 0
    for line in previous_lines:
        while matched and line != current_lines[matched]:
            matched = prefix[matched - 1]
        if line == current_lines[matched]:
            matched += 1
        if matched == len(current_lines):
            matched = prefix[matched - 1]
    overlap = sum(len(line) for line in current_lines[:matched])
    if overlap:
        return len(current) - overlap
    return len(current)


class RootlessPodmanWorkspaceProcessBackend:
    """``WorkspaceProcessBackend`` over the qualified rootless Podman path."""

    name = "podman-rootless"

    def __init__(
        self,
        profile: RootlessPodmanProfile,
        *,
        limits: WorkspaceLimits,
        staging_pool: RootlessStagePool,
        workspace: ManagedWorkspace | None = None,
        workspace_pool: ManagedWorkspacePool | None = None,
        max_log_bytes: int = _DEFAULT_MAX_LOG_BYTES,
        log_state_root: Path | None = None,
        identity_timeout_s: float = _DEFAULT_IDENTITY_TIMEOUT_S,
        poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if (workspace is None) == (workspace_pool is None):
            raise ValueError("pass workspace or workspace_pool, not both and not neither")
        if type(max_log_bytes) is not int or max_log_bytes <= 0:
            raise ValueError("max_log_bytes must be a positive integer")
        if (
            isinstance(identity_timeout_s, bool)
            or not isinstance(identity_timeout_s, (int, float))
            or identity_timeout_s <= 0
        ):
            raise ValueError("identity_timeout_s must be positive")
        if (
            isinstance(poll_interval_s, bool)
            or not isinstance(poll_interval_s, (int, float))
            or poll_interval_s <= 0
        ):
            raise ValueError("poll_interval_s must be positive")
        self.profile = profile
        self.limits = limits
        self.staging_pool = staging_pool
        self.workspace = workspace
        self.workspace_pool = workspace_pool
        self.max_log_bytes = max_log_bytes
        self.log_state_root = log_state_root or (profile.state_root / "workspace-process-logs")
        self.identity_timeout_s = float(identity_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self._sleep = sleep
        self._monotonic = monotonic
        self._stages: dict[str, BoundedStage] = {}
        self._lock = threading.Lock()

    # --- availability --------------------------------------------------------

    def is_available(self) -> bool:
        try:
            self.profile.check_current()
            self.staging_pool.check_current()
        except (OSError, ValueError, subprocess.SubprocessError, WorkspaceUnavailable):
            return False
        return True

    def _require_available(self) -> None:
        if not self.is_available():
            raise ProcessBackendUnavailable("podman process backend is unavailable")

    # --- workspace binding ---------------------------------------------------

    def _resolve_workspace(self, binding: WorkspaceBinding) -> ManagedWorkspace:
        if self.workspace is not None:
            owner = self.workspace
        else:
            assert self.workspace_pool is not None
            try:
                owner = self.workspace_pool.for_principal(binding.principal_id, create=False)
            except (OSError, WorkspaceUnavailable) as exc:
                raise ProcessSpawnRejected("managed workspace is unavailable") from exc
        try:
            current = owner.bind(principal_id=binding.principal_id, session_id=binding.session_id)
        except WorkspaceUnavailable as exc:
            raise ProcessSpawnRejected("workspace binding is not trusted") from exc
        if current.workspace_id != binding.workspace_id or current.revision != binding.revision:
            raise ProcessSpawnRejected("workspace binding does not match the current workspace")
        return owner

    # --- process identity ----------------------------------------------------

    @staticmethod
    def _to_identity(observed: EngineProcessIdentity) -> ProcessIdentity:
        if (
            observed.host_pid is None
            or observed.start_ticks is None
            or observed.cgroup_path is None
            or observed.container_id is None
        ):
            raise WorkspaceUnavailable("container process identity is incomplete")
        return ProcessIdentity(
            pid=observed.host_pid,
            start_ticks=observed.start_ticks,
            cgroup=observed.cgroup_path,
            container_id=observed.container_id,
        )

    @staticmethod
    def _identity_matches(expected: ProcessIdentity, observed: ProcessIdentity) -> bool:
        return (
            expected.pid == observed.pid
            and expected.start_ticks == observed.start_ticks
            and expected.cgroup == observed.cgroup
            and expected.container_id == observed.container_id
        )

    def _container_exists(self, container_id: str) -> bool | None:
        try:
            return self.profile.process_container_exists(container_id)
        except (OSError, ValueError, subprocess.SubprocessError, WorkspaceUnavailable):
            return None

    def _inspect(
        self, container_id: str, process_id: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Return (record, failure) where failure is missing/unavailable."""
        try:
            record = self.profile.inspect_workspace_process_container(container_id, process_id)
        except (OSError, ValueError, subprocess.SubprocessError, WorkspaceUnavailable):
            exists = self._container_exists(container_id)
            if exists is False:
                return None, "missing"
            return None, "unavailable"
        return record, None

    # --- bounded log state ---------------------------------------------------

    def _private_log_root(self) -> Path:
        root = self.log_state_root
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = root.lstat()
        except OSError as exc:
            raise WorkspaceUnavailable("process log state is unavailable") from exc
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise WorkspaceUnavailable("process log state directory is unqualified")
        return root

    @staticmethod
    def _write_private(path: Path, data: bytes) -> None:
        fd = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, data)
        finally:
            os.close(fd)

    def _read_private(self, path: Path, *, limit: int) -> bytes | None:
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
                return None
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                raw = os.read(fd, limit + 1)
            finally:
                os.close(fd)
        except OSError:
            return None
        if len(raw) > limit:
            return None
        return raw

    def _log_state_path(self, process_id: str) -> Path:
        return self._private_log_root() / f"{process_id}.json"

    def _seen_path(self, process_id: str, stream: LogStream) -> Path:
        return self._private_log_root() / f"{process_id}.{stream}.seen"

    def _spool_path(self, process_id: str) -> Path:
        return self._private_log_root() / f"{process_id}.log"

    def _load_log_state(self, process_id: str) -> dict[str, int]:
        raw = self._read_private(self._log_state_path(process_id), limit=4096)
        if raw is None:
            return {}
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeError):
            return {}
        if not isinstance(value, dict):
            return {}
        state: dict[str, int] = {}
        for stream in ("stdout", "stderr"):
            total = value.get(stream)
            if type(total) is int and total >= 0:
                state[stream] = total
        return state

    def _save_log_state(self, process_id: str, state: dict[str, int]) -> None:
        try:
            payload = json.dumps(
                {name: value for name, value in state.items() if type(value) is int},
                separators=(",", ":"),
            ).encode("ascii")
            self._write_private(self._log_state_path(process_id), payload)
        except (OSError, WorkspaceUnavailable):
            logger.warning("workspace process log state was not saved", exc_info=True)

    def _engine_log_path(self, container_id: str, process_id: str) -> Path | None:
        record, failure = self._inspect(container_id, process_id)
        if record is None:
            return None
        try:
            raw_path = _state_field(record, "HostConfig", "LogConfig", "Path")
        except WorkspaceUnavailable:
            return None
        if not isinstance(raw_path, str) or not raw_path:
            return None
        path = Path(raw_path)
        try:
            if not path.is_relative_to(self.profile.state_root):
                return None
            info = path.lstat()
        except OSError:
            return None
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
            return None
        return path

    def _read_engine_log(self, container_id: str, process_id: str) -> bytes | None:
        spool = self._spool_path(process_id)
        spooled = self._read_private(spool, limit=self.max_log_bytes + _MAX_ENGINE_LOG_READ_EXTRA)
        if spooled is not None:
            return spooled
        path = self._engine_log_path(container_id, process_id)
        if path is None:
            return None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                raw = os.read(fd, self.max_log_bytes + _MAX_ENGINE_LOG_READ_EXTRA + 1)
            finally:
                os.close(fd)
        except OSError as exc:
            raise ProcessLogInvalid("engine process log is unreadable") from exc
        if len(raw) > self.max_log_bytes + _MAX_ENGINE_LOG_READ_EXTRA:
            raise ProcessLogInvalid("engine process log exceeds the bounded limit")
        return raw

    def _spool_log(self, container_id: str, process_id: str) -> None:
        try:
            raw = self._read_engine_log(container_id, process_id)
            if raw is None:
                return
            self._write_private(self._spool_path(process_id), raw)
        except (OSError, WorkspaceUnavailable, ProcessLogInvalid):
            logger.warning("workspace process log spool was not preserved", exc_info=True)

    # --- stage / container settlement ---------------------------------------

    def _mark_stage_unknown(self, bounded: BoundedStage) -> None:
        try:
            bounded.stage.mark_unknown()
        except WorkspaceUnavailable:
            pass

    def _release_unstarted(self, process_id: str, bounded: BoundedStage) -> None:
        try:
            if bounded.stage._state == "running":
                bounded.stage.mark_settled()
            self.staging_pool.release_unstarted(bounded)
        except (OSError, WorkspaceUnavailable):
            logger.warning(
                "workspace process staging slot release failed after refusal", exc_info=True
            )
            self._mark_stage_unknown(bounded)
        with self._lock:
            self._stages.pop(process_id, None)

    def _release_stage(self, process_id: str) -> None:
        with self._lock:
            bounded = self._stages.pop(process_id, None)
        if bounded is None:
            return
        try:
            if bounded.stage._state == "running":
                bounded.stage.mark_settled()
            self.staging_pool.release_unpublished(bounded)
        except (OSError, WorkspaceUnavailable):
            logger.warning(
                "workspace process staging slot release failed after terminal state",
                exc_info=True,
            )
            self._mark_stage_unknown(bounded)

    def _settle_terminal_container(self, process_id: str, container_id: str) -> None:
        """Preserve bounded logs, remove the owned container, release its stage."""
        self._spool_log(container_id, process_id)
        exists = self._container_exists(container_id)
        if exists:
            if not self.profile.remove_process_container(container_id, process_id):
                logger.warning("workspace process container removal was not confirmed")
                return
        if exists is None:
            return
        self._release_stage(process_id)

    # --- WorkspaceProcessBackend protocol ------------------------------------

    def spawn(self, request: ProcessSpawnRequest) -> ProcessSpawned:
        self._require_available()
        process_id = request.process_id
        if len(process_id) != 32 or any(
            character not in "0123456789abcdef" for character in process_id
        ):
            raise ProcessSpawnRejected("invalid workspace process identity")
        argv = tuple(request.argv)
        if len(argv) != 2 or argv[0] != "python3":
            raise ProcessSpawnRejected("detached workspace process requires python3 script")
        try:
            relative = normalize_process_cwd(argv[1])
        except ProcessCwdInvalid as exc:
            raise ProcessSpawnRejected("workspace script path is invalid") from exc
        if relative == "." or not relative.endswith(".py"):
            raise ProcessSpawnRejected("workspace script path is invalid")
        workspace = self._resolve_workspace(request.binding)
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            raise ProcessBackendUnavailable("bounded staging environment is unavailable")
        if request.binding.environment_revision != pool.execution_revision:
            raise ProcessSpawnRejected("workspace binding environment changed")
        try:
            snapshot = workspace.capture(request.binding, limits=self.limits)
        except (OSError, ValueError, WorkspaceUnavailable) as exc:
            raise ProcessSpawnRejected("workspace snapshot is unavailable") from exc
        if relative not in {item.path for item in snapshot.files}:
            raise ProcessSpawnRejected("workspace script is not in the captured snapshot")

        bounded: BoundedStage | None = None
        prepared = None
        try:
            bounded = pool.prepare(workspace, snapshot)
            prepared = self.profile.create_workspace_process_container(
                bounded,
                argv,
                cwd=".",
                process_id=process_id,
                log_max_bytes=self.max_log_bytes,
            )
        except WorkspaceAdmissionUnconfirmed as exc:
            if bounded is not None:
                self._mark_stage_unknown(bounded)
                with self._lock:
                    self._stages[process_id] = bounded
            raise ProcessSpawnUnconfirmed(
                "workspace process container admission was not confirmed"
            ) from exc
        except WorkspaceUnavailable as exc:
            if bounded is not None:
                self._release_unstarted(process_id, bounded)
            raise ProcessSpawnRejected("workspace process container was refused") from exc
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logger.warning("workspace process spawn preparation failed", exc_info=True)
            if bounded is not None:
                self._release_unstarted(process_id, bounded)
            raise ProcessSpawnRejected("workspace process runtime is unavailable") from exc
        except Exception as exc:  # noqa: BLE001 - unconfirmed preparation keeps fail-closed
            logger.warning("workspace process spawn preparation unconfirmed", exc_info=True)
            if bounded is not None:
                self._mark_stage_unknown(bounded)
                with self._lock:
                    self._stages[process_id] = bounded
            raise ProcessSpawnUnconfirmed(
                "workspace process preparation was not confirmed"
            ) from exc
        if bounded is None or prepared is None:  # pragma: no cover - defensive
            raise ProcessSpawnUnconfirmed("workspace process container was not prepared")

        container_id = prepared.container_id
        try:
            bounded.stage.begin_process()
            with self._lock:
                self._stages[process_id] = bounded
            self.profile.start_process_container(container_id, process_id)
        except WorkspaceUnavailable as exc:
            if self._container_exists(container_id):
                self.profile.remove_process_container(container_id, process_id)
            self._release_unstarted(process_id, bounded)
            raise ProcessSpawnRejected("workspace process start was refused") from exc
        except Exception as exc:  # noqa: BLE001 - start may have happened
            logger.warning("workspace process start unconfirmed", exc_info=True)
            self._mark_stage_unknown(bounded)
            raise ProcessSpawnUnconfirmed("workspace process start was not confirmed") from exc

        deadline = self._monotonic() + self.identity_timeout_s
        last_error: Exception | None = None
        while True:
            try:
                observed = self._to_identity(
                    self.profile.running_process_identity(container_id, process_id)
                )
                return ProcessSpawned(identity=observed)
            except WorkspaceUnavailable as exc:
                last_error = exc
                record, failure = self._inspect(container_id, process_id)
                if record is not None:
                    status = _state_field(record, "State", "Status")
                    if status in ("exited", "stopped"):
                        self._settle_terminal_container(process_id, container_id)
                        raise ProcessSpawnUnconfirmed(
                            "workspace process exited before identity was proven"
                        ) from exc
                elif failure == "missing":
                    self._release_stage(process_id)
                    raise ProcessSpawnUnconfirmed(
                        "workspace process container disappeared before identity was proven"
                    ) from exc
                if self._monotonic() >= deadline:
                    break
                self._sleep(self.poll_interval_s)
        # Identity was not proven in time: fail closed, try a bounded cleanup.
        exists = self._container_exists(container_id)
        if exists and self.profile.stop_process_container(container_id, process_id):
            self._settle_terminal_container(process_id, container_id)
        elif exists is False:
            self._release_stage(process_id)
        else:
            self._mark_stage_unknown(bounded)
        raise ProcessSpawnUnconfirmed(
            "workspace process identity was not confirmed"
        ) from last_error

    def probe(self, record: ProcessRecord) -> ProcessProbe:
        self._require_available()
        identity = record.identity
        if identity is None or identity.container_id is None:
            return ProcessProbe(state="lost", reason_code="process_identity_unproven")
        container_id = identity.container_id
        container, failure = self._inspect(container_id, record.process_id)
        if container is None:
            if failure == "missing":
                return ProcessProbe(state="lost", reason_code="container_missing")
            return ProcessProbe(state="unknown", reason_code="process_inspect_unavailable")
        try:
            status = _state_field(container, "State", "Status")
            running = _state_field(container, "State", "Running")
            pid = _state_field(container, "State", "Pid")
        except WorkspaceUnavailable:
            return ProcessProbe(state="unknown", reason_code="process_inspect_unavailable")
        if status == "running" and running is True and type(pid) is int and pid > 0:
            try:
                observed = self._to_identity(
                    self.profile.running_process_identity(container_id, record.process_id)
                )
            except WorkspaceUnavailable:
                current, failure = self._inspect(container_id, record.process_id)
                if current is None:
                    if failure == "missing":
                        return ProcessProbe(state="lost", reason_code="container_missing")
                    return ProcessProbe(state="unknown", reason_code="process_inspect_unavailable")
                current_status = _state_field(current, "State", "Status")
                if current_status in ("exited", "stopped"):
                    exit_code = _state_field(current, "State", "ExitCode")
                    exit_int = exit_code if type(exit_code) is int else None
                    self._settle_terminal_container(record.process_id, container_id)
                    return ProcessProbe(
                        state="exited",
                        exit_code=exit_int,
                        signal=_signal_from_exit_code(exit_int),
                    )
                return ProcessProbe(state="unknown", reason_code="process_identity_unavailable")
            if not self._identity_matches(identity, observed):
                return ProcessProbe(state="lost", reason_code="process_identity_mismatch")
            return ProcessProbe(state="running", identity=observed)
        if status in ("exited", "stopped"):
            exit_code = _state_field(container, "State", "ExitCode")
            exit_int = exit_code if type(exit_code) is int else None
            self._settle_terminal_container(record.process_id, container_id)
            return ProcessProbe(
                state="exited",
                exit_code=exit_int,
                signal=_signal_from_exit_code(exit_int),
            )
        return ProcessProbe(state="unknown", reason_code="container_state_unknown")

    def kill(self, record: ProcessRecord) -> ProcessKillResult:
        self._require_available()
        identity = record.identity
        if identity is None or identity.container_id is None:
            return ProcessKillResult(state="unknown", reason_code="process_identity_unproven")
        container_id = identity.container_id
        container, failure = self._inspect(container_id, record.process_id)
        if container is None:
            if failure == "missing":
                return ProcessKillResult(state="lost", reason_code="container_missing")
            return ProcessKillResult(state="unknown", reason_code="process_inspect_unavailable")
        status = _state_field(container, "State", "Status")
        running = _state_field(container, "State", "Running")
        if status in ("exited", "stopped"):
            exit_code = _state_field(container, "State", "ExitCode")
            exited_code = exit_code if type(exit_code) is int else None
            self._settle_terminal_container(record.process_id, container_id)
            return ProcessKillResult(
                state="exited",
                exit_code=exited_code,
                signal=_signal_from_exit_code(exited_code),
            )
        if status != "running" or running is not True:
            return ProcessKillResult(state="unknown", reason_code="container_state_unknown")
        try:
            observed = self._to_identity(
                self.profile.running_process_identity(container_id, record.process_id)
            )
        except WorkspaceUnavailable:
            return ProcessKillResult(state="unknown", reason_code="process_identity_unavailable")
        if not self._identity_matches(identity, observed):
            # Never signal a process whose stored identity proof differs.
            return ProcessKillResult(state="lost", reason_code="process_identity_mismatch")
        if not self.profile.stop_process_container(container_id, record.process_id):
            return ProcessKillResult(state="unknown", reason_code="process_kill_unconfirmed")
        killed_exit: int | None = None
        final, _ = self._inspect(container_id, record.process_id)
        if final is not None:
            try:
                exit_code = _state_field(final, "State", "ExitCode")
                killed_exit = exit_code if type(exit_code) is int else None
            except WorkspaceUnavailable:
                killed_exit = None
        self._settle_terminal_container(record.process_id, container_id)
        return ProcessKillResult(
            state="killed",
            exit_code=killed_exit,
            signal=_signal_from_exit_code(killed_exit),
        )

    def log_tail(self, record: ProcessRecord, stream: LogStream) -> ProcessLogTail:
        if stream not in ("stdout", "stderr"):
            raise ProcessLogInvalid("stream must be stdout or stderr")
        self._require_available()
        identity = record.identity
        container_id = identity.container_id if identity is not None else None
        raw = b""
        if container_id is not None:
            read = self._read_engine_log(container_id, record.process_id)
            if read is not None:
                raw = read
        parsed_full = parse_engine_log(raw)[stream]
        state = self._load_log_state(record.process_id)
        previous_total = state.get(stream, 0)
        seen_path = self._seen_path(record.process_id, stream)
        previous = self._read_private(seen_path, limit=self.max_log_bytes) or b""
        total = max(previous_total, 0) + _appended_bytes(previous, parsed_full)
        parsed = (
            parsed_full[-self.max_log_bytes :]
            if len(parsed_full) > self.max_log_bytes
            else parsed_full
        )
        state[stream] = total
        self._save_log_state(record.process_id, state)
        try:
            self._write_private(seen_path, parsed)
        except (OSError, WorkspaceUnavailable):
            logger.warning("workspace process log seen state was not saved", exc_info=True)
        retained_from = max(0, total - len(parsed))
        final = record.state in _TERMINAL_STATES
        # Keep invariant total_bytes - retained_from == len(tail).
        total = retained_from + len(parsed)
        return ProcessLogTail(
            retained_from=retained_from,
            total_bytes=total,
            tail=parsed,
            final=final,
        )
