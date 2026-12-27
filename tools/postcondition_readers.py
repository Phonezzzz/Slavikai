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
  With ``workspace_only=True`` (F1, PR #211 round 3) the reader
  never falls back to the desktop reader at all — plan execution
  reads strictly inside the managed workspace, so an expected check
  on a host path is denied instead of turning a sandbox-plan run
  into an oracle of host contents. Round 4 confines process and
  service checks the same way (``service_status`` /
  ``os_process_running`` are blocked, ``process_status`` returns
  None); only the canonical check still delegates, through the safe
  executor with a pinned trusted hash.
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

The canonical check's criterion hash (F2, PR #211 round 3) is fixed
once, before the loop, by the trusted layer: the factory captures it
from the workspace Makefile at reader creation
(``core.criterion.read_criterion`` — the same safe read Auto uses),
or takes the hash a resume checkpoint carried over. A
``custom_command`` without a pinned hash never executes — the check
stays UNKNOWN; a Makefile the safe read rejected is an explicit
``verifier_criterion_rejected`` ERROR. The model never supplies the
hash (schema Q9).
"""

from __future__ import annotations

import os
import stat
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import psutil

from core.criterion import read_criterion
from core.desktop_security import DesktopPathSecurity, ResolvedDesktopPath
from core.mwv.models import RunContext, TaskPacket, VerificationResult, VerificationStatus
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
    from core.managed_workspace import ManagedWorkspace, WorkspaceAccess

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
    """Desktop-state reader: security-checked files, psutil, systemd.

    ``captured_criterion_sha256`` / ``criterion_rejected`` (F2, PR
    #211 round 3) are the trusted criterion pin fixed at run start
    by the factory: the hash of the workspace Makefile as read before
    the loop, or the rejection flag when the safe read refused it.
    They travel to the step hook (and from there into the resume
    checkpoint) so a Makefile planted mid-run never becomes the
    criterion. A directly-built reader (tests) carries no pin.
    """

    def __init__(
        self,
        security: DesktopPathSecurity,
        *,
        systemd_runner: CommandRunner | None = None,
        canonical_check: Callable[[str | None], VerificationResult] | None = None,
        max_read_bytes: int = 1_048_576,
        captured_criterion_sha256: str | None = None,
        criterion_rejected: bool = False,
    ) -> None:
        self._security = security
        self._systemd_runner = systemd_runner if systemd_runner is not None else _run_command
        self._canonical_check = canonical_check
        self._max_read_bytes = max_read_bytes
        self._captured_criterion_sha256 = captured_criterion_sha256
        self._criterion_rejected = criterion_rejected

    @property
    def captured_criterion_sha256(self) -> str | None:
        """Trusted criterion hash fixed at run start (None = no pin)."""
        return self._captured_criterion_sha256

    @property
    def criterion_rejected(self) -> bool:
        """True when the run-start criterion read rejected the Makefile."""
        return self._criterion_rejected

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
    reader unchanged — except under ``workspace_only`` (below), where
    process/service checks are blocked and only the canonical check
    still delegates (it runs through the safe canonical executor
    with a pinned trusted hash, never an arbitrary host read).

    With ``workspace_only=True`` (F1, PR #211 round 3) the desktop
    attempt is skipped entirely: file reads resolve only through
    the workspace security, so a plan step can never read host
    content — not even a path the desktop layer would allow (home,
    ``/etc`` ASK paths). The plan hook always builds its reader this
    way; direct desktop/auto runs keep the default. Round 4 extends
    the confinement to host state: ``service_status`` and
    ``os_process_running`` no longer delegate to the desktop reader
    (an expected ``service_state`` used to run ``systemctl show`` on
    the host without Desktop approval), and ``process_status``
    returns None without delegating.
    """

    def __init__(
        self,
        desktop: DesktopPostconditionReader,
        *,
        workspace_security: DesktopPathSecurity,
        workspace_root: Path,
        max_read_bytes: int = 1_048_576,
        workspace_only: bool = False,
        managed_access: WorkspaceAccess | None = None,
    ) -> None:
        self._desktop = desktop
        self._workspace_security = workspace_security
        self._workspace_root = workspace_root.resolve()
        self._max_read_bytes = max_read_bytes
        self._workspace_only = workspace_only
        self._managed_access = managed_access

    def _is_workspace_path(self, path: str) -> bool:
        return Path(path).is_absolute() and Path(os.path.normpath(path)).is_relative_to(
            self._workspace_root
        )

    @property
    def managed_workspace(self) -> bool:
        return self._managed_access is not None

    def _resolve_workspace(self, path: str) -> ResolvedDesktopPath:
        resolved = self._workspace_security.require_not_denied(path)
        if not resolved.lexical.is_relative_to(
            self._workspace_root
        ) or not resolved.canonical.is_relative_to(self._workspace_root):
            raise PathDeniedError(f"path outside the managed workspace: {path}")
        return resolved

    @property
    def workspace_root(self) -> Path:
        """The agent's own managed workspace root (F1, Codex round 2).

        The binder normalizes relative expected paths against this
        root — the same root the workspace tools resolve them against.
        """
        return self._workspace_root

    @property
    def workspace_only(self) -> bool:
        """True when file/process/service reads are confined to the workspace (F1)."""
        return self._workspace_only

    @property
    def captured_criterion_sha256(self) -> str | None:
        """Trusted criterion hash fixed at run start (delegated, F2)."""
        return self._desktop.captured_criterion_sha256

    @property
    def criterion_rejected(self) -> bool:
        """True when the run-start criterion read rejected the Makefile."""
        return self._desktop.criterion_rejected

    def describe_file(self, path: str) -> FileInfo:
        if self._managed_access is not None and self._is_workspace_path(path):
            return self._managed_file(path, read=False)
        if not self._workspace_only:
            try:
                return self._desktop.describe_file(path)
            except PathDeniedError:
                pass
        try:
            resolved = self._resolve_workspace(path)
        except (PermissionError, ValueError) as exc:
            raise PathDeniedError(str(exc)) from exc
        return _describe_resolved(resolved)

    def read_file(self, path: str) -> bytes | None:
        if self._managed_access is not None and self._is_workspace_path(path):
            return self._managed_file(path, read=True)
        if not self._workspace_only:
            try:
                return self._desktop.read_file(path)
            except PathDeniedError:
                pass
        try:
            resolved = self._resolve_workspace(path)
        except (PermissionError, ValueError) as exc:
            raise PathDeniedError(str(exc)) from exc
        return _read_resolved(resolved, self._max_read_bytes)

    @overload
    def _managed_file(self, path: str, *, read: Literal[False]) -> FileInfo: ...
    @overload
    def _managed_file(self, path: str, *, read: Literal[True]) -> bytes | None: ...

    def _managed_file(self, path: str, *, read: bool) -> FileInfo | bytes | None:
        """Observe only a currently bound, principal-owned managed workspace.

        Never use the lifted security copy for desktop fallback or a
        sibling. Read bytes on the bounded pinned descriptor, not via a
        second pathname open; foreign symlink/hardlink targets fail closed.
        """
        from tools.workspace_tools import _PinnedWorkspace

        access = self._managed_access
        assert access is not None
        try:
            with access.workspace.inspection(access.bind()):
                resolved = self._resolve_workspace(path)
                rel = resolved.lexical.relative_to(self._workspace_root)
                with _PinnedWorkspace(self._workspace_root) as pinned:
                    # Inspection holds the owner's lock; also compare the
                    # pinned descriptor to the independently identity-checked
                    # root. A pathname replacement cannot turn the verifier
                    # into a read of another workspace.
                    root_fd = access.workspace._open_root()
                    try:
                        expected, opened = os.fstat(root_fd), os.fstat(pinned.fd)
                        if (expected.st_dev, expected.st_ino) != (opened.st_dev, opened.st_ino):
                            raise PathDeniedError("managed workspace root identity changed")
                    finally:
                        os.close(root_fd)
                    try:
                        fd, actual = pinned.open(rel)
                    except FileNotFoundError:
                        # Keep a dangling symlink visible as a directory entry.
                        return None if read else _describe_resolved(resolved)
                    try:
                        self._resolve_workspace(str(self._workspace_root / actual))
                        info = os.fstat(fd)
                        regular = stat.S_ISREG(info.st_mode)
                        if regular and info.st_nlink != 1:
                            raise PathDeniedError("managed file has external aliases")
                        if not read:
                            return FileInfo(True, regular, stat.S_ISDIR(info.st_mode))
                        if not regular:
                            raise PathDeniedError("not a regular managed file")
                        with os.fdopen(os.dup(fd), "rb") as handle:
                            content = handle.read(self._max_read_bytes + 1)
                        if len(content) > self._max_read_bytes:
                            raise FileTooLargeError("managed file exceeds verification read limit")
                        return content
                    finally:
                        os.close(fd)
        except (PermissionError, ValueError) as exc:
            raise PathDeniedError(str(exc)) from exc

    def process_status(self, process_id: str) -> dict[str, JSONValue] | None:
        if self._workspace_only:
            # F1 (Codex round 4): a plan reader must not reach host
            # process state at all. The desktop reader returns None
            # here anyway (no bridge/registry access), so refuse
            # locally instead of delegating.
            return None
        return self._desktop.process_status(process_id)

    def os_process_running(self, pid: int) -> tuple[bool, float | None]:
        if self._workspace_only:
            # F1 (Codex round 4): block the psutil host read. The
            # raise is PermissionError on purpose: the pid branch of
            # evaluate_process_running maps it to INCONCLUSIVE
            # ("access_denied"), while a ValueError would escape the
            # evaluator (no top-level catch) and crash the loop.
            raise PermissionError("process checks are not available in workspace-only mode")
        return self._desktop.os_process_running(pid)

    def service_status(self, unit: str, scope: str) -> dict[str, JSONValue] | None:
        if self._workspace_only:
            # F1 (Codex round 4): block the `systemctl show` host
            # read. PathDeniedError is caught by
            # evaluate_service_state as a reader error
            # (INCONCLUSIVE), never PASSED/FAILED from host state.
            raise PathDeniedError("service checks are not available in workspace-only mode")
        return self._desktop.service_status(unit, scope)

    def canonical_check(self, criterion_sha256: str | None = None) -> VerificationResult:
        return self._desktop.canonical_check(criterion_sha256=criterion_sha256)


def _canonical_check_callback(
    agent: Any,
    *,
    principal_id: str | None = None,
    session_id: str | None = None,
    captured_criterion_sha256: str | None = None,
    criterion_rejected: bool = False,
) -> Callable[[str | None], VerificationResult] | None:
    """Canonical-check callback from the agent's workspace executor (F3).

    Mirrors the Auto path's ``_verifier_command_executor`` checks
    (``core/auto_preset.py``): the executor must be the agent's own
    qualified rootless executor, bound to the same workspace access,
    with a matching environment revision. Anything else — no
    executor, a stub — returns None and the reader keeps the
    ``sandbox_verification_unavailable`` fallback: an expected
    ``custom_command`` stays UNKNOWN instead of running an
    unqualified command or passing on nothing. The callback runs
    THE SAME safe canonical executor (``make -B -r -f Makefile
    check`` through ``VerifierRuntime`` + ``RootlessCommandExecutor``,
    which enforces the criterion hash itself) — never an arbitrary
    shell.

    The criterion hash (F2, PR #211 round 3; F1, round 13) is the
    hash captured at run start (``captured_criterion_sha256``) — or
    the pin a resume checkpoint carried over. A check-supplied
    ``criterion_sha256`` is accepted ONLY when it equals the
    capture; a different hash — or any hash when nothing was
    captured — is a substitution attempt and the check never
    executes: it returns ``sandbox_verification_unavailable``
    (UNKNOWN), so an approved ``custom_command`` cannot pass a
    Makefile the plan itself replaced. With neither hash the check
    never executes either. When the run-start read rejected the
    Makefile (``criterion_rejected``), the callback returns an
    explicit ``verifier_criterion_rejected`` ERROR instead — the
    same rule as Auto's ``_verify_after_loop``. The model never
    supplies the hash (schema Q9): the pin comes only from the
    trusted capture or a resume checkpoint. The distinction matters
    for the rest of the expected payload: the criterion hash is a
    runtime-captured FACT, like a process ``create_time`` — while
    the other expected fields are a BAR the caller declares and the
    checker evaluates fresh against live state.

    The workspace binding (F5, PR #211 round 3) is obtained and
    re-verified inside the callback, after the effect — never
    captured at reader creation. Every successful managed-workspace
    mutation rotates the revision, so a binding taken before the
    plan ran is stale by the time the check evaluates, and
    ``workspace.capture`` would answer "workspace revision changed".
    The principal/session/environment checks run on the fresh
    binding on every call; a mismatch returns the unavailable
    fallback, never a pass.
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

    def callback(criterion_sha256: str | None) -> VerificationResult:
        # F1 (Codex round 13): the criterion hash is a
        # runtime-captured fact, not a declaration the caller may
        # supply. A check-supplied hash that differs from the
        # run-start capture — or any check-supplied hash when
        # nothing was captured — is a substitution attempt: never
        # execute a criterion the plan itself could have planted (a
        # step can replace the Makefile via workspace_run and declare
        # the new file's hash). Return the unavailable fallback
        # (UNKNOWN) instead. A matching hash behaves exactly like no
        # hash: the effective pin is always the capture.
        if criterion_sha256 is not None and criterion_sha256 != captured_criterion_sha256:
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        effective = captured_criterion_sha256
        if effective is None:
            if criterion_rejected:
                return VerificationResult(
                    status=VerificationStatus.ERROR,
                    command=list(CANONICAL_CHECK_COMMAND),
                    exit_code=None,
                    stdout="",
                    stderr="verifier_criterion_rejected",
                    duration_seconds=0.0,
                    error="verifier_criterion_rejected",
                    fail_type="criterion_rejected",
                    excerpt="verifier_criterion_rejected",
                    verifier_profile="canonical",
                )
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        # F5: fresh binding + checks on every call, after the effect.
        try:
            binding = access.bind()
        except (OSError, ValueError):
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        if principal_id is not None and binding.principal_id != principal_id:
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        if session_id is not None and binding.session_id != session_id:
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        try:
            environment_revision = executor.environment_revision
        except (OSError, ValueError):
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        if environment_revision is None or binding.environment_revision != environment_revision:
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        if not executor.is_available():
            return sandbox_verification_unavailable(list(CANONICAL_CHECK_COMMAND))
        task_session = session_id or getattr(agent, "session_id", None) or "local"
        tools_enabled = getattr(agent, "tools_enabled", {}) or {}
        verifier = VerifierRuntime(
            project_root=run_root,
            executor=executor,
            binding=binding,
            criterion_sha256=effective,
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
    workspace_only: bool = False,
    criterion_sha256: str | None = None,
    criterion_rejected: bool = False,
    capture_criterion: bool = True,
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

    ``workspace_only=True`` (F1, PR #211 round 3, plan hook only):
    file reads are confined to the managed workspace — the reader
    never falls back to the desktop reader, and with no workspace
    to confine to the factory returns None (fail closed, legacy
    UNVERIFIED) instead of the plain desktop reader. Round 4
    confines process/service checks the same way (blocked in the
    workspace-only reader); the canonical check is unaffected — it
    still runs through the safe executor with the pinned hash.

    The criterion hash (F2, PR #211 round 3) is fixed here, before
    the loop, from the workspace Makefile through the trusted safe
    read (``core.criterion.read_criterion`` — the same read Auto
    uses): ``criterion_sha256`` pins it explicitly (resume: the hash
    a checkpoint carried over — ``capture_criterion=False`` then
    means "do not re-read the workspace, the stored pin is the
    criterion"); otherwise the factory captures it fresh. With no
    Makefile and no stored pin there is nothing to pin, and a
    ``custom_command`` stays UNKNOWN rather than executing an
    unpinned criterion. A Makefile the safe read rejects sets
    ``criterion_rejected`` — the callback answers that explicitly.
    """
    security = getattr(agent, "desktop_security", None)
    if security is None:
        return None
    access = getattr(agent, "_workspace_access", None)
    pool = getattr(agent, "_workspace_pool", None)
    workspace: ManagedWorkspace | None = getattr(access, "workspace", None) if access else None
    protected_root = getattr(pool, "protected_root", None) if pool else None
    if workspace_only and (workspace is None or protected_root is None):
        # Nothing to confine the reader to: no reader at all, not
        # the plain desktop reader (F1).
        return None
    # F2: pin the trusted criterion hash before the loop — the same
    # capture Auto performs at run start. A resume passes its stored
    # pin and skips the fresh capture, so a Makefile planted mid-run
    # (or replaced before a pause) never becomes the criterion.
    if criterion_sha256 is not None:
        pinned, rejected = criterion_sha256, criterion_rejected
    elif not capture_criterion:
        pinned, rejected = None, criterion_rejected
    elif workspace is not None:
        read = read_criterion(Path(workspace.root))
        pinned = read.sha256 if read.status == "ok" else None
        rejected = read.status == "rejected"
    else:
        pinned, rejected = None, False
    desktop = DesktopPostconditionReader(
        security,
        canonical_check=_canonical_check_callback(
            agent,
            principal_id=principal_id,
            session_id=session_id,
            captured_criterion_sha256=pinned,
            criterion_rejected=rejected,
        ),
        captured_criterion_sha256=pinned,
        criterion_rejected=rejected,
    )
    if workspace is None or protected_root is None:
        return desktop
    from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess

    scoped_security = security.without_protected_prefix(Path(protected_root))
    managed_access = None
    if isinstance(access, WorkspaceAccess) and isinstance(pool, ManagedWorkspacePool):
        principal = principal_id or getattr(agent, "user_id", None)
        session = session_id or getattr(agent, "session_id", None)
        if (
            access.principal_id != principal
            or access.session_id != session
            or not pool.owns(access.principal_id, access.workspace)
        ):
            return None
        managed_access = access
        # The file-only pool is deliberately under the application .run/
        # directory, which is denied wholesale to desktop tools because
        # it also contains the policy store. The managed access is a
        # separate principal-owned authority. Lift ONLY this ancestor
        # check on the scoped copy, never the desktop reader, and only
        # when the actual policy file is outside the managed root.
        policy_root = scoped_security.policy_store_root
        policy_path = scoped_security.policy_store_path
        root = Path(workspace.root).resolve()
        if (
            policy_root is not None
            and policy_path is not None
            and root != policy_root
            and root.is_relative_to(policy_root)
            and not policy_path.is_relative_to(root)
        ):
            scoped_security.policy_store_root = None
    return WorkspaceScopedPostconditionReader(
        desktop,
        workspace_security=scoped_security,
        workspace_root=Path(workspace.root),
        workspace_only=workspace_only,
        managed_access=managed_access,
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
