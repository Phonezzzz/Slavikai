from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from core.tool_gateway import ToolGateway
from core.workspace_python_execution import WorkspacePythonOutcome, unavailable_python_execution
from shared.models import ToolRequest, ToolResult
from shared.tool_availability import ToolAvailability
from shared.tool_capture import ToolCaptureContext
from shared.workspace_binding import WorkspaceBinding


@dataclass(frozen=True)
class PythonAvailabilityReading:
    """One reading of the run backend (E04-T04).

    The probe result and the principal-stage fact come from the same pass, so a
    reason built from it never describes a different moment than the decision
    it explains (DOT P2 on #342).
    """

    availability: ToolAvailability
    principal_stage_busy: bool = False


@runtime_checkable
class PythonAvailabilityReadingProbe(Protocol):
    """Backend that answers the probe and the stage question in one pass."""

    def python_availability_reading(
        self, *, principal_id: str | None = None
    ) -> PythonAvailabilityReading: ...


@runtime_checkable
class PythonAvailabilityProbe(Protocol):
    """Backend that can answer whether Python execution is available now.

    Separate from ``ComputerBackend``: a backend that cannot answer is not
    assumed healthy, and a test double without the method must not silently
    publish the tool (E04-T04 negative 3).
    """

    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability: ...


def python_execution_availability(
    backend: ComputerBackend | None, *, principal_id: str | None = None
) -> ToolAvailability:
    """Availability of ``workspace_run`` from the backend that would run it.

    One criterion for listing and calling: a backend that is absent cannot run
    the script, a probing backend reports its own typed state, and a failure of
    the probe itself is ``UNKNOWN`` — never availability.
    """
    if backend is None:
        return ToolAvailability.UNAVAILABLE
    if not isinstance(backend, PythonAvailabilityProbe):
        return ToolAvailability.UNKNOWN
    try:
        return backend.python_availability(principal_id=principal_id)
    except Exception:  # noqa: BLE001 - a failed probe proves nothing (E04-T04)
        return ToolAvailability.UNKNOWN


def python_execution_reading(
    backend: ComputerBackend | None, *, principal_id: str | None = None
) -> PythonAvailabilityReading:
    """The probe and the stage fact, read once from the backend.

    A backend that cannot answer the stage question reports no stage fact: the
    reason then stays about the probe only instead of inventing one.
    """
    if backend is None:
        return PythonAvailabilityReading(availability=ToolAvailability.UNAVAILABLE)
    if isinstance(backend, PythonAvailabilityReadingProbe):
        try:
            return backend.python_availability_reading(principal_id=principal_id)
        except Exception:  # noqa: BLE001 - a failed probe proves nothing (E04-T04)
            return PythonAvailabilityReading(availability=ToolAvailability.UNKNOWN)
    return PythonAvailabilityReading(
        availability=python_execution_availability(backend, principal_id=principal_id)
    )


@runtime_checkable
class ComputerBackend(Protocol):
    """Execution boundary for Computer operations.

    Implementations route operations to local workspace tools, a container,
    or any other backend without callers knowing the difference.
    """

    def list_files(self, path: str = "") -> ToolResult: ...

    def read_file(self, path: str) -> ToolResult: ...

    def write_file(self, path: str, content: str) -> ToolResult: ...

    def apply_patch(self, path: str, patch: str) -> ToolResult: ...

    def run_command(self, command: str) -> ToolResult: ...

    def git_diff(self, path: str = "") -> ToolResult: ...

    def run_tests(self, path: str = "") -> ToolResult: ...

    def check(self) -> ToolResult: ...

    def execute_python(
        self,
        binding: WorkspaceBinding,
        script: str,
        *,
        timeout: float,
        capture: ToolCaptureContext | None = None,
        max_files_touched: int | None = None,
        already_touched: frozenset[str] = frozenset(),
    ) -> WorkspacePythonOutcome: ...


@dataclass
class LocalComputerBackend:
    """Thin wrapper over ToolGateway for local workspace execution.

    All operations pass through the gateway, preserving approval policy,
    safe-mode, and activity logging hooks already in place.
    """

    gateway: ToolGateway

    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
        """This backend never runs a script, so it never publishes the tool."""
        return self.python_availability_reading(principal_id=principal_id).availability

    def python_availability_reading(
        self, *, principal_id: str | None = None
    ) -> PythonAvailabilityReading:
        del principal_id
        return PythonAvailabilityReading(availability=ToolAvailability.UNAVAILABLE)

    def execute_python(
        self,
        binding: WorkspaceBinding,
        script: str,
        *,
        timeout: float,
        capture: ToolCaptureContext | None = None,
        max_files_touched: int | None = None,
        already_touched: frozenset[str] = frozenset(),
    ) -> WorkspacePythonOutcome:
        return unavailable_python_execution()

    def list_files(self, path: str = "") -> ToolResult:
        return self.gateway.call(ToolRequest("workspace_list", {"path": path}))

    def read_file(self, path: str) -> ToolResult:
        return self.gateway.call(ToolRequest("workspace_read", {"path": path}))

    def write_file(self, path: str, content: str) -> ToolResult:
        return self.gateway.call(ToolRequest("workspace_write", {"path": path, "content": content}))

    def apply_patch(self, path: str, patch: str) -> ToolResult:
        return self.gateway.call(ToolRequest("workspace_patch", {"path": path, "patch": patch}))

    def run_command(self, command: str) -> ToolResult:
        return self.gateway.call(ToolRequest("workspace_terminal_run", {"command": command}))

    def git_diff(self, path: str = "") -> ToolResult:
        cmd = f"git diff -- {path}" if path else "git diff"
        return self.gateway.call(ToolRequest("workspace_terminal_run", {"command": cmd}))

    def run_tests(self, path: str = "") -> ToolResult:
        cmd = f"pytest {path}" if path else "pytest"
        return self.gateway.call(ToolRequest("workspace_terminal_run", {"command": cmd}))

    def check(self) -> ToolResult:
        return self.gateway.call(ToolRequest("workspace_terminal_run", {"command": "make check"}))
