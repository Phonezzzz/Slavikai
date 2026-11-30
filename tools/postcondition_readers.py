"""Concrete :class:`PostconditionReader` implementations (E05-T01).

- :class:`DesktopPostconditionReader`: reads desktop state through
  the desktop security layer (path canonicalization first), psutil
  (pid liveness + create_time) and ``systemctl show`` (unit state).
  The file read cap defaults to the ``DesktopVerifyTool`` limit; the
  tool passes it explicitly so the constant stays in one place.
- :class:`WorkspaceScopedPostconditionReader`: like the desktop
  reader, but the agent's own managed workspace is readable for
  typed verification even though the workspace root is protected
  for Desktop tools (F2, PR #211). The fallback is confined to the
  agent's own workspace root; every other deny rule still applies.
- :class:`BridgePostconditionReader`: bridge-backed process checks
  (test-only until T11 adoption — there is no ``host.process.poll``
  client helper yet, so the poll is an injected callable). File,
  service and canonical-check reads delegate to a wrapped desktop
  reader.

Neither reader trusts a tool's ``ok`` flag: every answer comes from
a fresh read of real state.

A dangling symlink counts as a present path (F5, PR #211): existence
is the directory entry itself (``lstat``), not the resolved target —
``describe_file`` reports it present (and not a regular file), so
``file_absent`` fails on a leftover entry instead of passing.
"""

from __future__ import annotations

import os
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from core.desktop_security import DesktopPathSecurity, ResolvedDesktopPath
from core.mwv.models import RunContext, TaskPacket, VerificationResult
from core.mwv.verifier import sandbox_verification_unavailable
from core.mwv.verifier_runtime import (
    CANONICAL_CHECK_COMMAND,
    VerifierRuntime,
    canonical_check_command,
)
from core.postconditions import FileInfo, FileTooLargeError, PathDeniedError, PostconditionReader
from shared.models import JSONValue
from tools.desktop_system_tools import (
    UNIT_RE,
    CommandRunner,
    _parse_key_values,
    _run_command,
    _safe_int,
)

if TYPE_CHECKING:
    from core.managed_workspace import ManagedWorkspace

_SYSTEMCTL_PROPERTIES = "Id,LoadState,ActiveState,SubState,UnitFileState,MainPID,Result"


def _describe_resolved(resolved: ResolvedDesktopPath) -> FileInfo:
    """FileInfo for an already security-checked path.

    Existence is the directory entry itself (``os.path.lexists`` on
    the lexical path), NOT the resolved target: a dangling symlink
    is a present path, so ``file_absent`` must fail on it (F5).
    The target's containment was already enforced by the security
    resolution that produced ``resolved`` — a symlink escaping the
    root never reaches this helper. ``is_directory`` is the
    canonical target's type, so a dangling symlink (no target) is
    neither a regular file nor a directory.
    """
    if not os.path.lexists(resolved.lexical):
        return FileInfo(exists=False, is_regular_file=False)
    return FileInfo(
        exists=True,
        is_regular_file=resolved.canonical.is_file(),
        is_directory=resolved.canonical.is_dir(),
    )


def _read_resolved(resolved: ResolvedDesktopPath, max_read_bytes: int) -> bytes | None:
    """File bytes for an already security-checked path (None = absent).

    Reads through the canonical path, so a symlink is followed to
    its (already containment-checked) target, exactly as before.
    """
    try:
        size = resolved.canonical.stat().st_size
    except FileNotFoundError:
        return None
    if size > max_read_bytes:
        raise FileTooLargeError(f"file exceeds the read limit of {max_read_bytes} bytes")
    try:
        return resolved.canonical.read_bytes()
    except FileNotFoundError:
        return None


class DesktopPostconditionReader:
    """Desktop-state reader: security-checked files, psutil, systemd."""

    def __init__(
        self,
        security: DesktopPathSecurity,
        *,
        systemd_runner: CommandRunner | None = None,
        canonical_check: Callable[[str | None], VerificationResult] | None = None,
        max_read_bytes: int = 1_048_576,
    ) -> None:
        self._security = security
        self._systemd_runner = systemd_runner if systemd_runner is not None else _run_command
        self._canonical_check = canonical_check
        self._max_read_bytes = max_read_bytes

    def describe_file(self, path: str) -> FileInfo:
        try:
            resolved = self._security.require_not_denied(path)
        except (PermissionError, ValueError) as exc:
            raise PathDeniedError(str(exc)) from exc
        return _describe_resolved(resolved)

    def read_file(self, path: str) -> bytes | None:
        try:
            resolved = self._security.require_not_denied(path)
        except (PermissionError, ValueError) as exc:
            raise PathDeniedError(str(exc)) from exc
        return _read_resolved(resolved, self._max_read_bytes)

    def process_status(self, process_id: str) -> dict[str, JSONValue] | None:
        # The desktop reader has no bridge/registry access: there is no
        # record to report. Bridge process checks use
        # BridgePostconditionReader (test-only until T11 adoption).
        del process_id
        return None

    def os_process_running(self, pid: int) -> tuple[bool, float | None]:
        try:
            process = psutil.Process(pid)
            if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                return (False, None)
            return (True, process.create_time())
        except psutil.NoSuchProcess:
            return (False, None)
        except psutil.AccessDenied as exc:
            raise PermissionError(str(exc)) from exc

    def service_status(self, unit: str, scope: str) -> dict[str, JSONValue] | None:
        if scope not in ("user", "system"):
            raise ValueError(f"unknown systemd scope: {scope!r}")
        if not UNIT_RE.match(unit):
            raise ValueError(f"invalid systemd unit name: {unit!r}")
        argv: list[str] = ["systemctl"]
        if scope == "user":
            argv.append("--user")
        argv += [
            "show",
            "--no-pager",
            f"--property={_SYSTEMCTL_PROPERTIES}",
            "--",
            unit,
        ]
        # Same invocation shape as DesktopSystemdTool._status (same
        # runner, same parser); the reader owns the not-found vs
        # error distinction _status collapses into one failure.
        try:
            completed = self._systemd_runner(argv, timeout=20)
        except subprocess.TimeoutExpired as exc:
            # A hung systemctl is "could not tell", not a crash of the
            # verification: the evaluator maps OSError to INCONCLUSIVE.
            raise OSError(f"systemctl show timed out for {unit}") from exc
        if completed.returncode != 0:
            raise OSError(f"systemctl show failed for {unit}: exit_code={completed.returncode}")
        values = _parse_key_values(completed.stdout)
        if values.get("LoadState") == "not-found":
            return None
        return {
            "unit": values.get("Id", unit),
            "load_state": values.get("LoadState", ""),
            "active_state": values.get("ActiveState", ""),
            "sub_state": values.get("SubState", ""),
            "unit_file_state": values.get("UnitFileState", ""),
            "main_pid": _safe_int(values.get("MainPID")),
            "result": values.get("Result", ""),
            "scope": scope,
        }

    def canonical_check(self, criterion_sha256: str | None = None) -> VerificationResult:
        if self._canonical_check is not None:
            # The declared criterion hash travels to the executor, so
            # it can enforce it at execution (see
            # VerifierRuntime.run / execute_command).
            return self._canonical_check(criterion_sha256)
        return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))


class WorkspaceScopedPostconditionReader:
    """Desktop reader with the agent's own workspace readable (F2).

    ``desktop`` is the plain desktop reader built over the agent's
    security (which denies the managed-workspace root for Desktop
    tools); ``workspace_security`` is that same security with the
    workspace root's protected prefix lifted; ``workspace_root`` is
    the agent's own managed workspace directory.

    A file read first tries the desktop reader. On
    ``PathDeniedError`` it retries through the workspace security —
    but only inside ``workspace_root``: a path (or a symlink target)
    outside the root stays denied, so a sibling principal's
    workspace or an escaping symlink is INCONCLUSIVE, never read.
    Process, service and canonical checks delegate to the desktop
    reader unchanged.
    """

    def __init__(
        self,
        desktop: DesktopPostconditionReader,
        *,
        workspace_security: DesktopPathSecurity,
        workspace_root: Path,
        max_read_bytes: int = 1_048_576,
    ) -> None:
        self._desktop = desktop
        self._workspace_security = workspace_security
        self._workspace_root = workspace_root.resolve()
        self._max_read_bytes = max_read_bytes

    def _resolve_workspace(self, path: str) -> ResolvedDesktopPath:
        resolved = self._workspace_security.require_not_denied(path)
        if not resolved.canonical.is_relative_to(self._workspace_root):
            raise PathDeniedError(f"path outside the managed workspace: {path}")
        return resolved

    @property
    def workspace_root(self) -> Path:
        """The agent's own managed workspace root (F1, Codex round 2).

        The binder normalizes relative expected paths against this
        root — the same root the workspace tools resolve them against.
        """
        return self._workspace_root

    def describe_file(self, path: str) -> FileInfo:
        try:
            return self._desktop.describe_file(path)
        except PathDeniedError:
            try:
                resolved = self._resolve_workspace(path)
            except (PermissionError, ValueError) as exc:
                raise PathDeniedError(str(exc)) from exc
            return _describe_resolved(resolved)

    def read_file(self, path: str) -> bytes | None:
        try:
            return self._desktop.read_file(path)
        except PathDeniedError:
            try:
                resolved = self._resolve_workspace(path)
            except (PermissionError, ValueError) as exc:
                raise PathDeniedError(str(exc)) from exc
            return _read_resolved(resolved, self._max_read_bytes)

    def process_status(self, process_id: str) -> dict[str, JSONValue] | None:
        return self._desktop.process_status(process_id)

    def os_process_running(self, pid: int) -> tuple[bool, float | None]:
        return self._desktop.os_process_running(pid)

    def service_status(self, unit: str, scope: str) -> dict[str, JSONValue] | None:
        return self._desktop.service_status(unit, scope)

    def canonical_check(self, criterion_sha256: str | None = None) -> VerificationResult:
        return self._desktop.canonical_check(criterion_sha256=criterion_sha256)


def _canonical_check_callback(
    agent: Any,
    *,
    principal_id: str | None = None,
    session_id: str | None = None,
) -> Callable[[str | None], VerificationResult] | None:
    """Canonical-check callback from the agent's workspace executor (F3).

    Mirrors the Auto path's ``_verifier_command_executor`` checks
    (``core/auto_preset.py``): the executor must be the agent's own
    qualified rootless executor, bound to the same workspace access,
    with a matching environment revision. Anything else — no
    executor, a stub, a mismatched binding — returns None and the
    reader keeps the ``sandbox_verification_unavailable`` fallback:
    an expected ``custom_command`` stays UNKNOWN instead of running
    an unqualified command or passing on nothing. The callback runs
    THE SAME safe canonical executor (``make -B -r -f Makefile
    check`` through ``VerifierRuntime`` + ``RootlessCommandExecutor``,
    which enforces the criterion hash itself) — never an arbitrary
    shell.
    """
    # Local imports: these modules pull in the podman/staging stack;
    # the reader module stays importable without it.
    from core.managed_workspace import WorkspaceAccess
    from core.workspace_python_execution import (
        RootlessCommandExecutor,
        RootlessPythonExecutor,
    )

    python_executor = getattr(agent, "_workspace_executor", None)
    if not isinstance(python_executor, RootlessPythonExecutor):
        return None
    access = getattr(agent, "_workspace_access", None)
    if not isinstance(access, WorkspaceAccess):
        return None
    try:
        run_root = Path(access.workspace.root).resolve()
    except (OSError, ValueError):
        return None
    executor = RootlessCommandExecutor.from_python_executor(python_executor)
    if executor is None:
        return None
    try:
        binding = access.bind()
    except (OSError, ValueError):
        return None
    if principal_id is not None and binding.principal_id != principal_id:
        return None
    if session_id is not None and binding.session_id != session_id:
        return None
    try:
        environment_revision = executor.environment_revision
    except (OSError, ValueError):
        return None
    if environment_revision is None or binding.environment_revision != environment_revision:
        return None
    if not executor.is_available():
        return None

    def callback(criterion_sha256: str | None) -> VerificationResult:
        task_session = session_id or getattr(agent, "session_id", None) or "local"
        tools_enabled = getattr(agent, "tools_enabled", {}) or {}
        verifier = VerifierRuntime(
            project_root=run_root,
            executor=executor,
            binding=binding,
            criterion_sha256=criterion_sha256,
        )
        task = TaskPacket(
            task_id=f"canonical-check-{uuid.uuid4().hex}",
            session_id=task_session,
            trace_id=str(uuid.uuid4()),
            goal="canonical check",
            verifier={
                "command": canonical_check_command(),
                "cwd": str(run_root),
            },
        )
        context = RunContext(
            session_id=task_session,
            trace_id=task.trace_id,
            workspace_root=str(run_root),
            safe_mode=bool(tools_enabled.get("safe_mode", False)),
            approved_categories=sorted(getattr(agent, "approved_categories", set()) or []),
            max_retries=2,
            attempt=1,
        )
        return verifier.run(task, context)

    return callback


def make_user_postcondition_reader(
    agent: Any,
    *,
    principal_id: str | None = None,
    session_id: str | None = None,
) -> PostconditionReader | None:
    """Postcondition reader for an agent's user runs (F1, F2).

    Returns None when the agent has no ``desktop_security`` — the
    caller keeps its no-reader behaviour. With security only, the
    plain desktop reader. With a managed-workspace binding on the
    agent (``_workspace_access.workspace.root`` +
    ``_workspace_pool.protected_root``), the workspace-scoped reader,
    so typed verification can read the agent's own workspace.

    When the agent carries a qualified workspace executor, the
    reader's canonical check is wired to the same safe canonical
    executor (F3): an expected ``custom_command`` evaluates instead
    of staying UNKNOWN. Without one, the fallback is unchanged.
    """
    security = getattr(agent, "desktop_security", None)
    if security is None:
        return None
    desktop = DesktopPostconditionReader(
        security,
        canonical_check=_canonical_check_callback(
            agent, principal_id=principal_id, session_id=session_id
        ),
    )
    access = getattr(agent, "_workspace_access", None)
    pool = getattr(agent, "_workspace_pool", None)
    workspace: ManagedWorkspace | None = getattr(access, "workspace", None) if access else None
    protected_root = getattr(pool, "protected_root", None) if pool else None
    if workspace is None or protected_root is None:
        return desktop
    return WorkspaceScopedPostconditionReader(
        desktop,
        workspace_security=security.without_protected_prefix(Path(protected_root)),
        workspace_root=Path(workspace.root),
    )


class BridgePostconditionReader:
    """Bridge-backed reader for process checks (test-only until T11).

    ``poll`` answers ``process_status`` from the host bridge
    (``host.process.poll`` record shape: ``{"state": ...,
    "exit_code": ...}``). Every other read delegates to the wrapped
    desktop reader, so the bridge reader never bypasses the desktop
    security layer for files.
    """

    def __init__(
        self,
        poll: Callable[[str], dict[str, JSONValue] | None],
        desktop: DesktopPostconditionReader,
    ) -> None:
        self._poll = poll
        self._desktop = desktop

    def describe_file(self, path: str) -> FileInfo:
        return self._desktop.describe_file(path)

    def read_file(self, path: str) -> bytes | None:
        return self._desktop.read_file(path)

    def process_status(self, process_id: str) -> dict[str, JSONValue] | None:
        result = self._poll(process_id)
        if result is None:
            return None
        if not isinstance(result, dict):
            raise ValueError("bridge poll must return a dict or None")
        return result

    def os_process_running(self, pid: int) -> tuple[bool, float | None]:
        return self._desktop.os_process_running(pid)

    def service_status(self, unit: str, scope: str) -> dict[str, JSONValue] | None:
        return self._desktop.service_status(unit, scope)

    def canonical_check(self, criterion_sha256: str | None = None) -> VerificationResult:
        return self._desktop.canonical_check(criterion_sha256=criterion_sha256)


__all__ = [
    "BridgePostconditionReader",
    "DesktopPostconditionReader",
    "WorkspaceScopedPostconditionReader",
    "make_user_postcondition_reader",
]
