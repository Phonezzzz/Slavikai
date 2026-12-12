from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from core.computer_backend import (
    ComputerBackend,  # noqa: F401 (re-exported for type checks)
    PythonAvailabilityReading,
)
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE
from core.tool_gateway import ToolGateway
from core.workspace_python_execution import (
    RootlessPythonExecutor,
    WorkspacePythonOutcome,
    unavailable_python_execution,
)
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.sandbox_execution import SandboxExecutionUnavailable, sandbox_execution_failure
from shared.tool_availability import ToolAvailability
from shared.tool_capture import ToolCaptureContext
from shared.workspace_binding import WorkspaceBinding, WorkspaceUnavailable


class ContainerCommandRunner(Protocol):
    """Injectable CLI runner. Production uses subprocess; tests use a fake."""

    def run(self, args: list[str]) -> tuple[int, str, str]:
        """Return (returncode, stdout, stderr)."""
        ...


@dataclass
class SubprocessContainerRunner:
    """Неквалифицированный runner: host CLI не запускается."""

    timeout: int = 60

    def run(self, args: list[str]) -> tuple[int, str, str]:
        raise SandboxExecutionUnavailable()


@dataclass
class ContainerComputerBackend:
    """Opt-in factory candidate без квалифицированной process environment.

    File operations используют прежние host path guards. Command operations
    закрыты I0 fence независимо от image/engine/injected runner.
    """

    image: str
    project_root: Path
    container_workspace: str = "/workspace"
    runtime: str = "docker"
    runner: ContainerCommandRunner = field(default_factory=SubprocessContainerRunner)
    python_executor: RootlessPythonExecutor | None = None
    file_gateway: ToolGateway | None = None

    def _python_execution_qualified(self) -> bool:
        """The shape a Python run requires: qualified engine, image and root.

        One predicate, used by both the listing probe and the dispatch gate, so
        a published tool and a call can never disagree about the environment.
        """
        executor = self.python_executor
        return (
            executor is not None
            and self.runtime == "podman"
            and self.image == QUALIFIED_PYTHON_IMAGE
            and self.container_workspace == "/workspace"
            and self.project_root.absolute() == executor.workspace.root
        )

    @staticmethod
    def _staging_ready(executor: RootlessPythonExecutor) -> bool:
        """The bounded staging helper a Python run needs must be alive.

        ``RootlessPythonExecutor.is_available`` qualifies the profile only; a
        run additionally takes a slot from the staging pool, whose helper can
        die on its own (``RootlessStagePool.prepare`` then refuses). Publishing
        on the profile alone would advertise a tool that cannot execute, so
        the listing criterion includes the pool fact the dispatch path needs.
        """
        pool = executor.staging_pool
        if pool is None or pool.profile is not executor.profile:
            return False
        try:
            pool.check_current()
        except WorkspaceUnavailable:
            return False
        return True

    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
        """Whether ``workspace_run`` may be published and would execute now.

        ``UNKNOWN`` is reserved for a probe that cannot answer: a check raising
        anything untyped proves nothing about the environment.
        """
        return self.python_availability_reading(principal_id=principal_id).availability

    def python_availability_reading(
        self, *, principal_id: str | None = None
    ) -> PythonAvailabilityReading:
        """The probe and the stage fact in one pass (DOT P2 on #342).

        The stage question is asked here, once, and its answer travels with the
        availability it belongs to, so the reason for hiding the tool and the
        decision to hide it describe the same observation.
        """
        if not self._python_execution_qualified():
            return PythonAvailabilityReading(availability=ToolAvailability.UNAVAILABLE)
        executor = self.python_executor
        assert executor is not None  # justified by the qualification above
        try:
            if not executor.is_available():
                return PythonAvailabilityReading(availability=ToolAvailability.UNAVAILABLE)
            if not self._staging_ready(executor):
                return PythonAvailabilityReading(availability=ToolAvailability.UNAVAILABLE)
            if principal_id is not None:
                pool = executor.staging_pool
                assert pool is not None  # justified by _staging_ready
                if pool.principal_blocked(principal_id):
                    # A retained stage refuses this principal on the next run
                    # (``prepare``), so a green helper does not make the tool
                    # available to it (E04-T04, DOT P2). The reason keeps its
                    # own code: a busy stage is not a lost environment.
                    return PythonAvailabilityReading(
                        availability=ToolAvailability.UNAVAILABLE,
                        principal_stage_busy=True,
                    )
        except Exception:  # noqa: BLE001 - a failed probe is not availability
            return PythonAvailabilityReading(availability=ToolAvailability.UNKNOWN)
        return PythonAvailabilityReading(availability=ToolAvailability.AVAILABLE)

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
        executor = self.python_executor
        if not self._python_execution_qualified() or executor is None:
            return unavailable_python_execution()
        return executor.execute_python(
            binding,
            script,
            timeout=timeout,
            capture=capture,
            max_files_touched=max_files_touched,
            already_touched=already_touched,
        )

    def _qualified_file_call(self, request: ToolRequest) -> ToolResult:
        if self.file_gateway is None:
            return ToolResult.failure(
                "Отсутствует scoped Gateway для managed workspace.",
                meta={"reason_code": "workspace_unavailable", "execution_started": False},
            )
        return self.file_gateway.call(request)

    # ── Path guards ───────────────────────────────────────────────────────────

    def _ensure_in_project(self, rel_path: str) -> Path:
        """Resolve rel_path under project_root, rejecting traversal."""
        if not rel_path:
            return self.project_root
        candidate = (self.project_root / rel_path).resolve()
        try:
            candidate.relative_to(self.project_root.resolve())
        except ValueError as exc:
            raise ValueError(f"Path outside project root: {rel_path!r}") from exc
        return candidate

    def _container_path(self, rel_path: str) -> str:
        """Map a relative host path to its container-side equivalent."""
        if not rel_path:
            return self.container_workspace
        normalized = rel_path.strip().lstrip("/")
        if ".." in Path(normalized).parts:
            raise ValueError(f"Path traversal not allowed: {rel_path!r}")
        return f"{self.container_workspace}/{normalized}"

    # ── Container command helper ──────────────────────────────────────────────

    def _run_in_container(self, command: str) -> ToolResult:
        return sandbox_execution_failure()

    # ── ComputerBackend implementation ────────────────────────────────────────

    def list_files(self, path: str = "") -> ToolResult:
        if self.python_executor is not None:
            return self._qualified_file_call(ToolRequest("workspace_list", {"path": path}))
        target = self._ensure_in_project(path)
        if not target.exists():
            return ToolResult.failure(f"Path not found: {path!r}")
        entries: list[JSONValue] = []
        if target.is_file():
            entries.append({"name": target.name, "path": path or target.name, "type": "file"})
        else:
            for child in sorted(target.iterdir()):
                rel = str(child.relative_to(self.project_root))
                entries.append(
                    {
                        "name": child.name,
                        "path": rel,
                        "type": "dir" if child.is_dir() else "file",
                    }
                )
        return ToolResult.success(
            {"tree": entries, "meta": {"truncated": False, "truncated_reasons": []}}
        )

    def read_file(self, path: str) -> ToolResult:
        if self.python_executor is not None:
            return self._qualified_file_call(ToolRequest("workspace_read", {"path": path}))
        target = self._ensure_in_project(path)
        if not target.exists() or not target.is_file():
            return ToolResult.failure(f"File not found: {path!r}")
        try:
            content = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolResult.failure(f"Read failed: {exc}")
        return ToolResult.success({"output": content})

    def write_file(self, path: str, content: str) -> ToolResult:
        if self.python_executor is not None:
            return self._qualified_file_call(
                ToolRequest("workspace_write", {"path": path, "content": content})
            )
        target = self._ensure_in_project(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ToolResult.failure(f"Write failed: {exc}")
        return ToolResult.success({"output": f"written: {path}"})

    def apply_patch(self, path: str, patch: str) -> ToolResult:
        if self.python_executor is not None:
            return self._qualified_file_call(
                ToolRequest("workspace_patch", {"path": path, "patch": patch})
            )
        self._ensure_in_project(path)
        self._container_path(path)
        return sandbox_execution_failure()

    def run_command(self, command: str) -> ToolResult:
        return self._run_in_container(command)

    def git_diff(self, path: str = "") -> ToolResult:
        cmd = f"git diff -- {path}" if path else "git diff"
        return self._run_in_container(cmd)

    def run_tests(self, path: str = "") -> ToolResult:
        cmd = f"pytest {path}" if path else "pytest"
        return self._run_in_container(cmd)

    def check(self) -> ToolResult:
        return self._run_in_container("make check")
