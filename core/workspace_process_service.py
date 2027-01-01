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
    ProcessBackendUnavailable,
    ProcessCaller,
    ProcessInvalidRequest,
    ProcessKillResult,
    ProcessLogFragment,
    ProcessLogTail,
    ProcessPoll,
    ProcessProbe,
    ProcessRecord,
    ProcessRegistryError,
    ProcessSpawned,
    ProcessSpawnRequest,
    ProcessSpawnUnconfirmed,
    WorkspaceProcessRegistry,
)
from shared.task_run import RunProcessRef, RunScope, TaskRun
from shared.workspace_binding import WorkspaceBinding

logger = logging.getLogger(__name__)

WORKSPACE_PROCESS_STOP_TARGET_PREFIX = "workspace_process:"
_SCRIPTS_ARGV_PREFIX = ("python3",)
_CONFIRMED_STOP_STATES = frozenset({"killed", "exited", "timed_out"})
_SAFE_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


class ProcessReferenceStoreUnsupported(ProcessRegistryError):
    """The run store cannot record a process reference; nothing was launched."""

    code = "process_reference_store_unsupported"


class ProcessRunBindingError(ProcessSpawnUnconfirmed):
    """The process started, but its RunProcessRef was not recorded.

    Subclassing ``ProcessSpawnUnconfirmed`` keeps the tool result meta honest:
    the execution outcome is unknown (``execution_started`` is omitted), never
    a false "not started", because the process is already in the registry.
    """

    code = "process_run_binding_failed"


class UnavailableWorkspaceProcessBackend:
    """Fail-closed backend used until a qualified rootless adapter exists.

    The production registry is wired in the server composition root, but no
    real Podman/workspace process backend adapter exists yet. This backend
    reports unavailable and refuses every call with a typed error, so the
    registry is present while no process can be launched or changed.
    """

    name = "unavailable"

    def is_available(self) -> bool:
        return False

    def spawn(self, request: ProcessSpawnRequest) -> ProcessSpawned:
        raise ProcessBackendUnavailable("process backend is unavailable")

    def probe(self, record: ProcessRecord) -> ProcessProbe:
        raise ProcessBackendUnavailable("process backend is unavailable")

    def kill(self, record: ProcessRecord) -> ProcessKillResult:
        raise ProcessBackendUnavailable("process backend is unavailable")

    def log_tail(self, record: ProcessRecord, stream: LogStream) -> ProcessLogTail:
        raise ProcessBackendUnavailable("process backend is unavailable")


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
            # Pre-launch refusal: no process exists, so execution_started=False
            # stays true. This is a separate code from the post-launch binding
            # failure, where the process is already running in the registry.
            raise ProcessReferenceStoreUnsupported("run store cannot record process references")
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


def _kill_process_report(
    registry: WorkspaceProcessRegistry,
    caller: ProcessCaller,
    record: ProcessRecord,
    reason: str,
) -> StopTargetReport:
    """Kill one registry process and report confirmed or unconfirmed."""

    target = workspace_process_stop_target(record.process_id)
    try:
        killed = registry.kill(caller, record.process_id, reason=reason)
    except ProcessRegistryError as exc:
        return StopTargetReport(
            target,
            StopTargetState.UNCONFIRMED,
            _stop_evidence("unconfirmed", exc.code),
        )
    except Exception:  # noqa: BLE001 - unexpected kill fault is never a confirmed stop
        logger.warning("workspace process STOP kill failed unexpectedly", exc_info=True)
        return StopTargetReport(
            target,
            StopTargetState.UNCONFIRMED,
            _stop_evidence("unconfirmed", "process_kill_error"),
        )
    confirmed = killed.state in _CONFIRMED_STOP_STATES
    state = StopTargetState.CONFIRMED if confirmed else StopTargetState.UNCONFIRMED
    evidence = (
        _stop_evidence(killed.state, killed.reason_code)
        if confirmed
        else _stop_evidence("unconfirmed", f"state_{killed.state}")
    )
    return StopTargetReport(target, state, evidence)


@dataclass(frozen=True)
class WorkspaceStopResult(RunStopResult):
    """Durable STOP result plus whether the workspace census was complete.

    UnifiedStop keeps its invariant: an empty expected-target census is never
    ``stopped`` without a fixed target list. The caller still needs to tell
    a complete empty census (no workspace processes exist) from an unreadable
    census; ``census_complete`` carries that fact without changing the durable
    record or the UnifiedStop contract.
    """

    census_complete: bool = True

    def to_payload(self) -> dict[str, object]:
        payload = super().to_payload()
        payload["census_complete"] = self.census_complete
        return payload


def _workspace_stop_result(result: RunStopResult, *, census_complete: bool) -> WorkspaceStopResult:
    return WorkspaceStopResult(
        principal_id=result.principal_id,
        run_id=result.run_id,
        requested=result.requested,
        stopped=result.stopped,
        unconfirmed=result.unconfirmed,
        reason_code=result.reason_code,
        expected_targets=result.expected_targets,
        targets=result.targets,
        pending_dispatches=result.pending_dispatches,
        pending_provider_attempts=result.pending_provider_attempts,
        census_complete=census_complete,
    )


def stop_workspace_processes(
    stop: UnifiedStop,
    registry: WorkspaceProcessRegistry,
    principal_id: str,
    run_id: str,
    *,
    expected_targets: tuple[str, ...] = (),
    reason: str = "run_stop",
) -> WorkspaceStopResult:
    """Kill one run's workspace processes and record each STOP target outcome.

    The durable STOP fence opens first, before any enumeration or kill, so an
    enumeration failure still closes dispatch admission. The census is taken
    after the fence, then taken again after the kills: a process admitted
    before the fence that appeared after the first snapshot is handled too.
    If either census cannot be read, or a kill cannot be confirmed, the result
    stays unconfirmed and never reports ``stopped=True``. Only a confirmed
    terminal registry state (``killed``/``exited``/``timed_out``) is confirmed.
    """

    if not isinstance(stop, UnifiedStop):
        raise TypeError("UnifiedStop is required")
    if not isinstance(registry, WorkspaceProcessRegistry):
        raise TypeError("WorkspaceProcessRegistry is required")
    caller = ProcessCaller(principal_id, run_id)
    extra = {validate_stop_target(target) for target in expected_targets}
    # Durable dispatch fence first: no enumeration or kill happens while new
    # dispatch is still admitted. An empty census here leaves room to set the
    # real census once the process records are known.
    initial_stop = stop.stop(principal_id, run_id, expected_targets=())
    # An admitted handler may publish a process after both snapshots. Kill
    # everything observed, but withhold the census until a fresh STOP starts
    # after the outstanding dispatch has received a terminal observation.
    dispatch_clear_at_start = initial_stop.pending_dispatches == 0
    try:
        records = registry.list_for_run(caller, refresh=False)
    except Exception:  # noqa: BLE001 - a failed census must not leave admission open
        logger.warning("workspace process census failed after STOP fence", exc_info=True)
        return _workspace_stop_result(
            stop.stop(principal_id, run_id, expected_targets=()), census_complete=False
        )

    handled: set[str] = set()
    workspace_targets: set[str] = set()
    reports_by_target: dict[str, StopTargetReport] = {}
    for record in records:
        handled.add(record.process_id)
        target = workspace_process_stop_target(record.process_id)
        workspace_targets.add(target)
        reports_by_target[target] = _kill_process_report(registry, caller, record, reason)

    # Repeat census after the fence and the kills: a process admitted before
    # the fence can be inserted after the first snapshot. It is killed too, or
    # stays UNCONFIRMED; an incomplete second census never settles as stopped.
    census_complete = True
    try:
        later = registry.list_for_run(caller, refresh=False)
    except Exception:  # noqa: BLE001 - an unread census is never a full stop
        logger.warning("workspace process second census failed after STOP fence", exc_info=True)
        census_complete = False
        later = ()
    for record in later:
        if record.process_id in handled:
            continue
        handled.add(record.process_id)
        target = workspace_process_stop_target(record.process_id)
        workspace_targets.add(target)
        reports_by_target[target] = _kill_process_report(registry, caller, record, reason)

    if not dispatch_clear_at_start:
        return _workspace_stop_result(stop.status(principal_id, run_id), census_complete=False)
    census = tuple(sorted(workspace_targets | extra))
    if census_complete:
        reports = [reports_by_target[target] for target in sorted(reports_by_target)]
    else:
        reports = [
            StopTargetReport(
                target,
                StopTargetState.UNCONFIRMED,
                _stop_evidence("unconfirmed", "census_incomplete"),
            )
            for target in sorted(reports_by_target)
        ]
    return _workspace_stop_result(
        stop.stop(principal_id, run_id, reports, expected_targets=census),
        census_complete=census_complete,
    )
