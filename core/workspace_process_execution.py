"""Qualified generic process backend (E04-T03 S5).

The existing rootless Podman profile, bounded staging and scoped
``WorkspaceBinding`` are reused without widening the verifier profile. One
exact allowlisted argv runs in one container with one unique ``process_id`` per
run; cwd, timeout and captured output are bounded. The result is a typed
handle with engine identity (container + owner-bound host PID/start
ticks/cgroup when observed running) and honest states. There is no host shell,
no ``shell=True``, no writable live mount and no publication back into the
canonical workspace; durable registry, poll/log/stop API, quotas and model
wiring remain E04-T05.
"""

from __future__ import annotations

import hashlib
import logging
import math
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from core.managed_workspace import (
    ManagedWorkspace,
    WorkspaceLimits,
    WorkspaceStage,
)
from core.rootless_podman import (
    EngineProcessIdentity,
    PreparedProcessContainer,
    QualifiedProcessProfile,
    RootlessPodmanProfile,
    normalize_process_cwd,
)
from core.rootless_staging import BoundedStage, RootlessStagePool
from core.workspace_python_execution import _AttachedCapture, _collect
from shared.workspace_binding import (
    ProcessCwdInvalid,
    WorkspaceAdmissionUnconfirmed,
    WorkspaceBinding,
    WorkspaceConflict,
    WorkspaceUnavailable,
)

logger = logging.getLogger(__name__)

ProcessHandleState = Literal["exited", "timed_out", "unknown"]
ProcessOutcomeState = Literal["exited", "timed_out", "unknown", "unavailable", "conflict"]


def argv_sha256(argv: tuple[str, ...]) -> str:
    """Stable hash of the exact argv; the handle does not expose raw argv."""
    digest = hashlib.sha256()
    for arg in argv:
        digest.update(arg.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def signal_from_exit_code(exit_code: int | None) -> int | None:
    """OCI/runc reports a signal-terminated process as 128 + signal."""
    if exit_code is None or not 129 <= exit_code <= 255:
        return None
    return exit_code - 128


def _unavailable_process(reason_code: str) -> WorkspaceProcessOutcome:
    return WorkspaceProcessOutcome(
        state="unavailable",
        stdout=b"",
        stderr=b"",
        exit_code=None,
        signal=None,
        execution_started=False,
        reason_code=reason_code,
        publication="none",
    )


@dataclass(frozen=True)
class ProcessHandle:
    """Typed handle of one qualified process run (T03 slice).

    Run/task/attempt ids are not part of ``WorkspaceBinding``; the durable
    record generation and run binding are added by E04-T05.
    """

    process_id: str
    principal_id: str
    session_id: str
    workspace_id: str
    workspace_revision: str
    environment_revision: str
    argv_sha256: str
    cwd: str
    state: ProcessHandleState
    exit_code: int | None
    signal: int | None
    started_at: str
    finished_at: str
    started_monotonic: float
    finished_monotonic: float
    deadline_monotonic: float
    process_profile_id: str
    process_profile_revision: str
    engine_identity: EngineProcessIdentity


@dataclass(frozen=True)
class WorkspaceProcessOutcome:
    state: ProcessOutcomeState
    stdout: bytes
    stderr: bytes
    exit_code: int | None
    signal: int | None
    execution_started: bool | None
    reason_code: str | None
    publication: Literal["none", "retained"]
    retained_stage: Path | None = None
    container_id: str | None = None
    retained_operation: str | None = None
    process_id: str | None = None
    cleanup_warning: bool = False
    handle: ProcessHandle | None = None


@dataclass(frozen=True)
class RootlessProcessExecutor:
    """Единственный generic process primitive ниже Gateway/Tool layer.

    Принимает только доверенные ``QualifiedProcessProfile`` из собственного
    зарегистрированного набора; argv вне allowlist, синтаксически некорректный
    cwd (абсолютный или с выходом из workspace) и профиль вне allowlist
    отказываются до capture/staging/engine; cwd, отсутствующий в captured
    snapshot, — после capture, до staging/engine. Результат процесса не
    публикуется в canonical workspace (staged snapshot освобождается после
    settlement).
    """

    profile: RootlessPodmanProfile
    workspace: ManagedWorkspace
    limits: WorkspaceLimits
    max_output_bytes: int
    profiles: tuple[QualifiedProcessProfile, ...] = ()
    staging_pool: RootlessStagePool | None = None

    def __post_init__(self) -> None:
        if type(self.max_output_bytes) is not int or self.max_output_bytes <= 0:
            raise ValueError("output byte limit must be a positive integer")
        if not isinstance(self.profiles, tuple) or not all(
            isinstance(item, QualifiedProcessProfile) for item in self.profiles
        ):
            raise ValueError("trusted process profiles required")
        if len({item.profile_id for item in self.profiles}) != len(self.profiles):
            raise ValueError("duplicate process profile id")

    @property
    def environment_revision(self) -> str:
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            raise WorkspaceUnavailable("bounded staging environment unavailable")
        return pool.execution_revision

    def is_available(self) -> bool:
        """Живая проверка profile и staging pool без capture и engine."""
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            return False
        try:
            self.profile.check_current()
            pool.check_current()
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return True

    def _release_unstarted_stage(self, bounded: BoundedStage) -> bool:
        try:
            pool = self.staging_pool
            if pool is None or pool.profile is not self.profile:
                return False
            pool.release_unstarted(bounded)
        except (OSError, WorkspaceUnavailable):
            logger.warning(
                "Staging slot release after an unstarted process refusal "
                "did not complete for stage %s",
                bounded.stage.root,
                exc_info=True,
            )
            try:
                bounded.stage.mark_unknown()
            except WorkspaceUnavailable:
                pass
            return False
        return True

    def _record_retention(
        self,
        stage: WorkspaceStage,
        operation: str | None,
        container_id: str | None,
    ) -> None:
        logger.warning(
            "Retained workspace stage %s is bound to process container %s (id=%s)",
            stage.root,
            operation,
            container_id,
        )

    def _prelaunch_refusal(
        self,
        stage: WorkspaceStage | None,
        bounded: BoundedStage | None,
        exc: BaseException,
    ) -> WorkspaceProcessOutcome:
        publication: Literal["none", "retained"] = "none"
        retained_stage: Path | None = None
        retained_operation: str | None = None
        retained_container: str | None = None
        if stage is not None and bounded is not None:
            if isinstance(exc, WorkspaceAdmissionUnconfirmed):
                try:
                    stage.mark_unknown()
                except WorkspaceUnavailable:
                    pass
                publication, retained_stage = "retained", stage.root
                retained_operation = exc.operation
                retained_container = exc.container_id
                if retained_operation is not None or retained_container is not None:
                    self._record_retention(stage, retained_operation, retained_container)
            elif not self._release_unstarted_stage(bounded):
                try:
                    stage.mark_unknown()
                except WorkspaceUnavailable:
                    pass
                publication, retained_stage = "retained", stage.root
                self._record_retention(stage, None, None)
        reason = (
            exc.reason_code if isinstance(exc, WorkspaceUnavailable) else "workspace_unavailable"
        )
        return WorkspaceProcessOutcome(
            state="conflict" if isinstance(exc, WorkspaceConflict) else "unavailable",
            stdout=b"",
            stderr=b"",
            exit_code=None,
            signal=None,
            execution_started=False,
            reason_code=reason,
            publication=publication,
            retained_stage=retained_stage,
            container_id=retained_container,
            retained_operation=retained_operation,
            process_id=None,
        )

    def _unexpected_prelaunch_refusal(
        self, stage: WorkspaceStage | None
    ) -> WorkspaceProcessOutcome:
        logger.exception("Unexpected isolated process pre-launch fault")
        if stage is not None:
            try:
                stage.mark_unknown()
            except WorkspaceUnavailable:
                pass
            self._record_retention(stage, None, None)
            return WorkspaceProcessOutcome(
                state="unavailable",
                stdout=b"",
                stderr=b"",
                exit_code=None,
                signal=None,
                execution_started=False,
                reason_code="workspace_transport_unknown",
                publication="retained",
                retained_stage=stage.root,
            )
        return WorkspaceProcessOutcome(
            state="unavailable",
            stdout=b"",
            stderr=b"",
            exit_code=None,
            signal=None,
            execution_started=False,
            reason_code="workspace_transport_unknown",
            publication="none",
        )

    def _retain(
        self,
        stage: WorkspaceStage,
        prepared: PreparedProcessContainer,
        *,
        removed: bool,
        state: ProcessOutcomeState,
        reason_code: str,
        execution_started: bool,
        attached: _AttachedCapture,
        handle: ProcessHandle | None,
    ) -> WorkspaceProcessOutcome:
        self._record_retention(
            stage,
            None if removed else prepared.name,
            None if removed else prepared.container_id,
        )
        try:
            stage.mark_unknown()
        except WorkspaceUnavailable:
            logger.warning(
                "Workspace process stage %s could not be marked unknown",
                stage.root,
            )
        return WorkspaceProcessOutcome(
            state=state,
            stdout=attached.stdout,
            stderr=attached.stderr,
            exit_code=None,
            signal=None,
            execution_started=execution_started,
            reason_code=reason_code,
            publication="retained",
            retained_stage=stage.root,
            container_id=None if removed else prepared.container_id,
            retained_operation=None if removed else prepared.name,
            process_id=prepared.process_id,
            handle=handle,
        )

    def execute_process(
        self,
        binding: WorkspaceBinding,
        argv: list[str] | tuple[str, ...],
        *,
        process_profile: QualifiedProcessProfile,
        cwd: str = ".",
        timeout: float,
    ) -> WorkspaceProcessOutcome:
        """Run one exact allowlisted argv in one staged rootless container."""
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("process timeout must be finite and positive")
        if (
            not isinstance(process_profile, QualifiedProcessProfile)
            or process_profile not in self.profiles
        ):
            return _unavailable_process("process_profile_not_allowlisted")
        if (
            not isinstance(argv, (list, tuple))
            or not argv
            or not all(isinstance(arg, str) for arg in argv)
            or not process_profile.permits(tuple(argv))
        ):
            return _unavailable_process("process_command_not_allowlisted")
        try:
            cwd_path = normalize_process_cwd(cwd)
        except ProcessCwdInvalid as exc:
            return _unavailable_process(exc.reason_code)
        if not self.is_available():
            return _unavailable_process("sandbox_execution_unavailable")

        argv_tuple = tuple(argv)
        stage: WorkspaceStage | None = None
        bounded: BoundedStage | None = None
        prepared: PreparedProcessContainer | None = None
        try:
            snapshot = self.workspace.capture(binding, limits=self.limits)
            pool = self.staging_pool
            if pool is None or pool.profile is not self.profile:
                raise WorkspaceUnavailable("bounded staging environment unavailable")
            if binding.environment_revision != self.environment_revision:
                raise WorkspaceConflict("workspace staging environment binding changed")
            if cwd_path != "." and cwd_path not in snapshot.directories:
                raise ProcessCwdInvalid("workspace process cwd is unavailable in the snapshot")
            bounded = pool.prepare(self.workspace, snapshot)
            stage = bounded.stage
            process_id = uuid.uuid4().hex
            prepared = self.profile.create_process_container(
                bounded,
                argv_tuple,
                cwd=cwd_path,
                process_profile=process_profile,
                process_id=process_id,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return self._prelaunch_refusal(stage, bounded, exc)
        except Exception:
            return self._unexpected_prelaunch_refusal(stage)
        if stage is None or bounded is None or prepared is None:
            return self._unexpected_prelaunch_refusal(stage)

        attached = _AttachedCapture(b"", b"", None, "workspace_transport_unknown")
        reason: str | None = None
        child_exit: int | None = None
        start_attempted = False
        spawn_failed = False
        removed = False
        stop_confirmed = False
        engine_identity: EngineProcessIdentity | None = None
        started_at = ""
        finished_at = ""
        started_mono = 0.0
        finished_mono = 0.0
        deadline = 0.0
        try:
            if self.workspace.capture(binding, limits=self.limits) != snapshot:
                raise WorkspaceConflict("workspace changed before process admission")
            self.profile.verify_created_process(prepared)
            stage.begin_process()
            pool.check_stage(bounded)
            self.profile.check_current()
            start_attempted = True
            started_mono = time.monotonic()
            started_at = datetime.now(UTC).isoformat()
            deadline = started_mono + float(timeout)
            try:
                process = subprocess.Popen(
                    self.profile.argv() + ["start", "--attach", prepared.container_id],
                    env=self.profile.environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    close_fds=True,
                )
            except OSError as exc:
                spawn_failed = True
                raise WorkspaceUnavailable("isolated process spawn unavailable") from exc
            # Один deadline на весь запуск: identity polling и сбор вывода
            # тратят тот же бюджет, что и timeout процесса.
            identity_deadline = min(deadline, time.monotonic() + 2.0)
            while process.poll() is None and time.monotonic() < identity_deadline:
                try:
                    engine_identity = self.profile.running_identity(prepared)
                    break
                except (OSError, ValueError, subprocess.SubprocessError):
                    time.sleep(0.02)
            remaining = max(0.0, deadline - time.monotonic())
            attached = _collect(
                process,
                timeout=remaining,
                limit=self.max_output_bytes,
                capture=None,
            )
            reason = attached.reason
            if reason is None and attached.returncode is not None:
                child_exit = self.profile.finished_exit(
                    prepared, cli_returncode=attached.returncode
                )
                if child_exit is None:
                    reason = "workspace_transport_unknown"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            reason = (
                exc.reason_code
                if isinstance(exc, WorkspaceUnavailable)
                else "workspace_transport_unknown"
            )
        except Exception:
            logger.exception("Unexpected isolated process execution fault")
            reason = "workspace_transport_unknown"
        finally:
            finished_mono = time.monotonic()
            finished_at = datetime.now(UTC).isoformat()
            if start_attempted and not spawn_failed and reason is not None and not stop_confirmed:
                try:
                    stop_confirmed = self.profile.stop_owned(prepared)
                except Exception:
                    logger.exception("Isolated process stop confirmation failed")
            try:
                removed = self.profile.remove_owned(prepared)
            except Exception:
                logger.exception("Isolated process container settlement failed")

        if engine_identity is None:
            engine_identity = EngineProcessIdentity(
                prepared.container_id,
                prepared.name,
                self.profile.revision,
            )

        def make_handle(
            handle_state: ProcessHandleState,
            exit_code: int | None,
            signal: int | None,
        ) -> ProcessHandle:
            return ProcessHandle(
                process_id=prepared.process_id,
                principal_id=binding.principal_id,
                session_id=binding.session_id,
                workspace_id=binding.workspace_id,
                workspace_revision=binding.revision,
                environment_revision=binding.environment_revision or "",
                argv_sha256=argv_sha256(argv_tuple),
                cwd=cwd_path,
                state=handle_state,
                exit_code=exit_code,
                signal=signal,
                started_at=started_at,
                finished_at=finished_at,
                started_monotonic=started_mono,
                finished_monotonic=finished_mono,
                deadline_monotonic=deadline,
                process_profile_id=process_profile.profile_id,
                process_profile_revision=process_profile.revision,
                engine_identity=engine_identity,
            )

        release_unstarted = removed and (spawn_failed or not start_attempted)
        if release_unstarted and self._release_unstarted_stage(bounded):
            reason_code = (
                "sandbox_execution_unavailable"
                if spawn_failed
                else (reason or "workspace_unavailable")
            )
            return WorkspaceProcessOutcome(
                state="conflict" if reason_code == "workspace_conflict" else "unavailable",
                stdout=attached.stdout,
                stderr=attached.stderr,
                exit_code=None,
                signal=None,
                execution_started=False,
                reason_code=reason_code,
                publication="none",
            )
        if spawn_failed:
            return self._retain(
                stage,
                prepared,
                removed=removed,
                state="unavailable",
                reason_code="sandbox_execution_unavailable",
                execution_started=False,
                attached=attached,
                handle=None,
            )
        if not start_attempted:
            return self._retain(
                stage,
                prepared,
                removed=removed,
                state="conflict" if reason == "workspace_conflict" else "unavailable",
                reason_code=reason or "workspace_unavailable",
                execution_started=False,
                attached=attached,
                handle=None,
            )

        if removed and reason is None and child_exit is not None:
            signal = signal_from_exit_code(child_exit)
            handle = make_handle("exited", child_exit, signal)
            try:
                stage.mark_settled()
            except WorkspaceUnavailable:
                return self._retain(
                    stage,
                    prepared,
                    removed=removed,
                    state="unknown",
                    reason_code="workspace_settlement_unknown",
                    execution_started=True,
                    attached=attached,
                    handle=make_handle("unknown", None, None),
                )
            try:
                pool.check_stage(bounded)
                pool.release_unpublished(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(stage, None, None)
                return WorkspaceProcessOutcome(
                    state="exited",
                    stdout=attached.stdout,
                    stderr=attached.stderr,
                    exit_code=child_exit,
                    signal=signal,
                    execution_started=True,
                    reason_code=None,
                    publication="none",
                    retained_stage=stage.root,
                    process_id=prepared.process_id,
                    cleanup_warning=True,
                    handle=handle,
                )
            return WorkspaceProcessOutcome(
                state="exited",
                stdout=attached.stdout,
                stderr=attached.stderr,
                exit_code=child_exit,
                signal=signal,
                execution_started=True,
                reason_code=None,
                publication="none",
                process_id=prepared.process_id,
                handle=handle,
            )

        if stop_confirmed and removed and reason == "workspace_process_timeout":
            handle = make_handle("timed_out", None, None)
            try:
                stage.mark_settled()
                pool.check_stage(bounded)
                pool.release_unpublished(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(stage, None, None)
                return WorkspaceProcessOutcome(
                    state="timed_out",
                    stdout=attached.stdout,
                    stderr=attached.stderr,
                    exit_code=None,
                    signal=None,
                    execution_started=True,
                    reason_code=reason,
                    publication="none",
                    retained_stage=stage.root,
                    process_id=prepared.process_id,
                    cleanup_warning=True,
                    handle=handle,
                )
            return WorkspaceProcessOutcome(
                state="timed_out",
                stdout=attached.stdout,
                stderr=attached.stderr,
                exit_code=None,
                signal=None,
                execution_started=True,
                reason_code=reason,
                publication="none",
                process_id=prepared.process_id,
                handle=handle,
            )

        return self._retain(
            stage,
            prepared,
            removed=removed,
            state="unknown",
            reason_code=reason or "workspace_settlement_unknown",
            execution_started=True,
            attached=attached,
            handle=make_handle("unknown", None, None),
        )
