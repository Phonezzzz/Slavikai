"""Execution-owned seam between the workspace process registry and a durable Run.

The registry stays the single owner of process metadata (state, identity,
output). ``TaskRunStore`` stores only a ``RunProcessRef`` in the run's
``processes`` operating-state record: which stable ``process_id`` belongs to
which run, so a server restart keeps the binding. The trusted
``(principal_id, run_id)`` pair for ``ProcessCaller`` comes only from the
execution context (``CaptureBinding.run``), never from model arguments.

The common STOP adapter enumerates the run's processes from the registry,
closes dispatch admission first, kills each process through the registry and
records each outcome as a STOP target. A backend that cannot confirm the kill
is recorded as unconfirmed, never as a stopped process.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from core.run_state_stop import (
    RunStopResult,
    StopTargetReport,
    StopTargetState,
    UnifiedStop,
    validate_stop_target,
)
from core.workspace_process_registry import (
    LogStream,
    ProcessCaller,
    ProcessInvalidRequest,
    ProcessLogFragment,
    ProcessPoll,
    ProcessRecord,
    ProcessRegistryError,
    WorkspaceProcessRegistry,
)
from shared.task_run import RunProcessRef, RunScope, TaskRun
from shared.workspace_binding import WorkspaceBinding

logger = logging.getLogger(__name__)

WORKSPACE_PROCESS_STOP_TARGET_PREFIX = "workspace_process:"
_SCRIPTS_ARGV_PREFIX = ("python3",)
_CONFIRMED_STOP_STATES = frozenset({"killed", "exited", "timed_out"})
_SAFE_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


class ProcessRunBindingError(ProcessRegistryError):
    """The process started, but its RunProcessRef was not recorded."""

    code = "process_run_binding_failed"


@runtime_checkable
class ProcessReferenceStore(Protocol):
    """Durable Run store capable of appending one process reference."""

    def record_process_reference(
        self, scope: RunScope, task_run_id: str, ref: RunProcessRef
    ) -> int: ...


@dataclass(frozen=True)
class WorkspaceProcessService:
    """Thin Execution seam: trusted caller derivation and Run reference linking."""

    registry: WorkspaceProcessRegistry

    def __post_init__(self) -> None:
        if not isinstance(self.registry, WorkspaceProcessRegistry):
            raise TypeError("workspace process registry is required")

    def is_available(self) -> bool:
        return self.registry.is_available()

    @staticmethod
    def caller_for_run(run: TaskRun) -> ProcessCaller:
        return ProcessCaller(run.scope.principal_id, run.task_run_id)

    def launch_script(
        self,
        *,
        run: TaskRun,
        store: object,
        binding: WorkspaceBinding,
        relative_path: str,
    ) -> ProcessRecord:
        """Launch one validated workspace script and bind its id to the Run.

        The caller pair is derived from the trusted Run, and the workspace
        binding must belong to the same principal/session. If the RunState
        reference cannot be written, the process is not left unbound silently:
        a best-effort kill is attempted and a typed failure names the
        ``process_id`` so the caller can reconcile.
        """
        if not isinstance(run, TaskRun):
            raise ProcessInvalidRequest("trusted run is required")
        if not isinstance(binding, WorkspaceBinding):
            raise ProcessInvalidRequest("workspace binding is required")
        if binding.principal_id != run.scope.principal_id or (
            binding.session_id != run.scope.session_id
        ):
            raise ProcessInvalidRequest("workspace binding does not match trusted run")
        if not isinstance(store, ProcessReferenceStore):
            raise ProcessRunBindingError("run store cannot record process references")
        caller = self.caller_for_run(run)
        record = self.registry.launch(
            binding=binding,
            run_id=run.task_run_id,
            argv=(*_SCRIPTS_ARGV_PREFIX, relative_path),
            caller=caller,
        )
        ref = RunProcessRef(
            process_id=record.process_id,
            owner=record.owner,
            started_at=record.started_at or record.created_at,
        )
        try:
            store.record_process_reference(run.scope, run.task_run_id, ref)
        except Exception as exc:  # noqa: BLE001 - keep the failure typed and bounded
            logger.warning("workspace process run reference was not recorded", exc_info=True)
            try:
                self.registry.kill(caller, record.process_id, reason="run_binding_failed")
            except Exception:  # noqa: BLE001 - cleanup is best-effort and fail-closed
                logger.warning(
                    "workspace process cleanup after run reference failure did not complete",
                    exc_info=True,
                )
            raise ProcessRunBindingError(
                "process started but the run reference was not recorded",
                process_id=record.process_id,
            ) from exc
        return record

    def poll(
        self,
        caller: ProcessCaller,
        process_id: str,
        *,
        stdout_offset: int = 0,
        stderr_offset: int = 0,
        max_bytes: int = 4096,
    ) -> ProcessPoll:
        return self.registry.poll(
            caller,
            process_id,
            stdout_offset=stdout_offset,
            stderr_offset=stderr_offset,
            max_bytes=max_bytes,
        )

    def log(
        self,
        caller: ProcessCaller,
        process_id: str,
        *,
        stream: LogStream,
        offset: int = 0,
        max_bytes: int = 4096,
    ) -> ProcessLogFragment:
        return self.registry.log(
            caller,
            process_id,
            stream=stream,
            offset=offset,
            max_bytes=max_bytes,
        )

    def kill(self, caller: ProcessCaller, process_id: str, *, reason: str) -> ProcessRecord:
        return self.registry.kill(caller, process_id, reason=reason)


def workspace_process_stop_target(process_id: str) -> str:
    """Stable STOP target name for one registry process."""

    if not isinstance(process_id, str) or not process_id:
        raise ProcessInvalidRequest("process_id is required")
    return validate_stop_target(f"{WORKSPACE_PROCESS_STOP_TARGET_PREFIX}{process_id}")


def _stop_evidence(state: str, code: str | None = None) -> str:
    base = f"workspace_process_registry:{state}"
    if code is not None and _SAFE_CODE.fullmatch(code):
        return f"{base}:{code}"
    return base


def stop_workspace_processes(
    stop: UnifiedStop,
    registry: WorkspaceProcessRegistry,
    principal_id: str,
    run_id: str,
    *,
    expected_targets: tuple[str, ...] = (),
    reason: str = "run_stop",
) -> RunStopResult:
    """Kill one run's workspace processes and record each STOP target outcome.

    The durable STOP request is written before any kill, with the run's
    workspace process targets added to ``expected_targets`` (the rest of the
    authoritative census). Every process is then killed through the registry
    with the trusted caller pair. Only a confirmed terminal registry state
    (``killed``/``exited``/``timed_out``) is recorded as confirmed; an
    unavailable backend, an unconfirmed kill, a lost process or a missing
    record is recorded as unconfirmed with a stable reason code.
    """

    if not isinstance(stop, UnifiedStop):
        raise TypeError("UnifiedStop is required")
    if not isinstance(registry, WorkspaceProcessRegistry):
        raise TypeError("WorkspaceProcessRegistry is required")
    caller = ProcessCaller(principal_id, run_id)
    records = registry.list_for_run(caller, refresh=False)
    workspace_targets = {workspace_process_stop_target(record.process_id) for record in records}
    extra = {validate_stop_target(target) for target in expected_targets}
    census = tuple(sorted(workspace_targets | extra))
    # Close new dispatch admission first; no kill happens while tools can start.
    stop.stop(principal_id, run_id, expected_targets=census)
    reports: list[StopTargetReport] = []
    for record in records:
        target = workspace_process_stop_target(record.process_id)
        try:
            killed = registry.kill(caller, record.process_id, reason=reason)
        except ProcessRegistryError as exc:
            reports.append(
                StopTargetReport(
                    target,
                    StopTargetState.UNCONFIRMED,
                    _stop_evidence("unconfirmed", exc.code),
                )
            )
            continue
        except Exception:  # noqa: BLE001 - unexpected kill fault is never a confirmed stop
            logger.warning("workspace process STOP kill failed unexpectedly", exc_info=True)
            reports.append(
                StopTargetReport(
                    target,
                    StopTargetState.UNCONFIRMED,
                    _stop_evidence("unconfirmed", "process_kill_error"),
                )
            )
            continue
        confirmed = killed.state in _CONFIRMED_STOP_STATES
        state = StopTargetState.CONFIRMED if confirmed else StopTargetState.UNCONFIRMED
        evidence = (
            _stop_evidence(killed.state, killed.reason_code)
            if confirmed
            else _stop_evidence("unconfirmed", f"state_{killed.state}")
        )
        reports.append(StopTargetReport(target, state, evidence))
    return stop.stop(principal_id, run_id, reports, expected_targets=census)
