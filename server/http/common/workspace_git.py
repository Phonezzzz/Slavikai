from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from core.git_observation_command import git_mutation_command
from core.git_publication_guard import validate_git_snapshot
from core.managed_workspace import (
    ManagedWorkspacePool,
    WorkspaceAccess,
    WorkspaceLimits,
    _snapshot_sha256,
)
from core.rootless_podman import RootlessPodmanProfile
from core.rootless_staging import RootlessStagePool
from core.workspace_python_execution import RootlessCommandExecutor
from shared.models import JSONValue
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE
from shared.workspace_binding import WorkspaceBinding, WorkspaceConflict, WorkspaceUnavailable


def _unavailable_status(error: str = SANDBOX_EXECUTION_MESSAGE) -> dict[str, JSONValue]:
    return {
        "ok": False,
        "error": error,
        "write_available": False,
        "branch": None,
        "upstream": None,
        "ahead": 0,
        "behind": 0,
        "staged": [],
        "unstaged": [],
        "untracked": [],
        "conflicted": [],
    }


def git_status(root: Path) -> dict[str, JSONValue]:
    # Compatibility path for callers without an explicitly qualified observer.
    return _unavailable_status()


def _parse_observation(raw: bytes) -> dict[str, JSONValue]:
    """Strict porcelain-v2 parser; malformed/truncated output never means clean."""
    payload = json.loads(raw)
    if not isinstance(payload, dict) or set(payload) != {"status", "staged_diff", "unstaged_diff"}:
        raise ValueError("invalid Git observation")
    status = base64.b64decode(payload["status"], validate=True).decode("utf-8")
    staged_diff = base64.b64decode(payload["staged_diff"], validate=True).decode("utf-8")
    unstaged_diff = base64.b64decode(payload["unstaged_diff"], validate=True).decode("utf-8")
    if not status.endswith("\0"):
        raise ValueError("incomplete Git observation")
    branch: str | None = None
    upstream: str | None = None
    ahead = behind = 0
    headers: set[str] = set()
    staged: list[JSONValue] = []
    unstaged: list[JSONValue] = []
    untracked: list[JSONValue] = []
    conflicted: list[JSONValue] = []
    for line in status[:-1].split("\0"):
        if line.startswith("# "):
            key, _, value = line[2:].partition(" ")
            if key in headers or not value:
                raise ValueError("invalid Git branch header")
            headers.add(key)
            if key == "branch.head":
                branch = None if value == "(detached)" else value
            elif key == "branch.upstream":
                upstream = value
            elif key == "branch.ab":
                parts = value.split(" ")
                if len(parts) != 2 or not parts[0].startswith("+") or not parts[1].startswith("-"):
                    raise ValueError("invalid Git ahead/behind")
                ahead, behind = int(parts[0][1:]), int(parts[1][1:])
                if ahead < 0 or behind < 0:
                    raise ValueError("invalid Git ahead/behind")
            elif key != "branch.oid":
                raise ValueError("unknown Git branch header")
        elif line.startswith("1 ") or line.startswith("u "):
            conflict = line.startswith("u ")
            fields = line.split(" ", 10 if conflict else 8)
            if len(fields) != (11 if conflict else 9):
                raise ValueError("invalid Git status entry")
            xy, sub, path = fields[1], fields[2], fields[-1]
            if len(xy) != 2 or sub != "N..." or not path:
                raise ValueError("unsupported Git status entry")
            if conflict:
                if xy not in ("DD", "AU", "UD", "UA", "DU", "AA", "UU"):
                    raise ValueError("invalid Git conflict status")
                conflicted.append({"path": path, "status": xy})
            else:
                if any(c not in ".MTAD" for c in xy) or xy == "..":
                    raise ValueError("unsupported Git file status")
                if xy[0] != ".":
                    staged.append({"path": path, "status": xy[0]})
                if xy[1] != ".":
                    unstaged.append({"path": path, "status": xy[1]})
        elif line.startswith("? ") and len(line) > 2:
            untracked.append({"path": line[2:], "status": "?"})
        else:
            raise ValueError("unknown Git status record")
    if not {"branch.head", "branch.oid"} <= headers:
        raise ValueError("missing Git branch headers")
    patches = []
    if staged_diff:
        patches.append("Staged changes (index vs HEAD):\n" + staged_diff)
    if unstaged_diff:
        patches.append("Unstaged changes (working tree vs index):\n" + unstaged_diff)
    return {
        "ok": True,
        "error": None,
        "write_available": False,
        "branch": branch,
        "upstream": upstream,
        "ahead": ahead,
        "behind": behind,
        "staged": staged,
        "unstaged": unstaged,
        "untracked": untracked,
        "conflicted": conflicted,
        "diff": "\n".join(patches),
    }


def observe_workspace_git(
    root: Path,
    principal_id: str,
    session_id: str,
    *,
    pool: ManagedWorkspacePool,
    profile: RootlessPodmanProfile,
    limits: WorkspaceLimits,
    staging_pool: RootlessStagePool,
    max_output_bytes: int,
) -> dict[str, JSONValue]:
    try:
        # Never create or silently choose the principal's managed root in
        # place of the selected file-only workspace.
        owner = pool.for_principal(principal_id, create=False)
        if owner.root != root or not pool.owns(principal_id, owner):
            return _unavailable_status("Git observation requires the selected managed workspace.")
        executor = RootlessCommandExecutor(
            profile, owner, limits, max_output_bytes, staging_pool=staging_pool
        )
        if not executor.is_available():
            return _unavailable_status()
        binding = WorkspaceAccess(
            owner, principal_id, session_id, executor.environment_revision
        ).bind()
        snapshot = owner.capture(binding, limits=limits)
        digest = _snapshot_sha256(snapshot)
        outcome = executor.observe_git(binding, timeout=15, expected_snapshot_sha256=digest)
        if (
            outcome.state != "finished"
            or outcome.execution_started is not True
            or outcome.exit_code != 0
            or outcome.stderr
            or outcome.publication != "none"
            or outcome.cleanup_warning
        ):
            return _unavailable_status("Git observation unavailable or incomplete.")
        result = _parse_observation(outcome.stdout)
        try:
            current = owner.capture(binding, limits=limits)
            if _snapshot_sha256(current) != digest:
                raise WorkspaceConflict("observed Git snapshot changed")
            validate_git_snapshot(snapshot)
        except (OSError, WorkspaceUnavailable):
            pass
        else:
            result["write_available"] = True
            result["observed_binding"] = {
                "workspace_id": binding.workspace_id,
                "principal_id": binding.principal_id,
                "session_id": binding.session_id,
                "revision": binding.revision,
                "environment_revision": binding.environment_revision,
            }
            result["snapshot_sha256"] = digest
        return result
    except (OSError, WorkspaceUnavailable, ValueError, TypeError):
        return _unavailable_status("Git observation unavailable or incomplete.")


@dataclass(frozen=True)
class _GitMutationTicket:
    root: Path
    binding: WorkspaceBinding
    incarnation: str
    snapshot_sha256: str
    operation_json: str
    expires_at: float


class GitMutationService:
    """One-use, in-memory approval binding; absent after process restart.

    Only direct authenticated manual handlers issue tickets. A saved/imported
    decision or replayed request cannot reconstruct a valid ticket.
    """

    def __init__(
        self,
        *,
        pool: ManagedWorkspacePool,
        profile: RootlessPodmanProfile,
        limits: WorkspaceLimits,
        staging_pool: RootlessStagePool,
        max_output_bytes: int,
    ) -> None:
        self.pool = pool
        self.profile = profile
        self.limits = limits
        self.staging_pool = staging_pool
        self.max_output_bytes = max_output_bytes
        self._lock = threading.Lock()
        self._tickets: dict[str, _GitMutationTicket] = {}

    def _executor(self, root: Path, principal: str) -> RootlessCommandExecutor:
        owner = self.pool.for_principal(principal, create=False)
        if owner.root != root or not self.pool.owns(principal, owner):
            raise WorkspaceUnavailable("selected managed workspace required")
        executor = RootlessCommandExecutor(
            self.profile, owner, self.limits, self.max_output_bytes, self.staging_pool
        )
        if not executor.is_available():
            raise WorkspaceUnavailable("qualified Git mutation unavailable")
        return executor

    def prepare(
        self,
        root: Path,
        principal: str,
        session: str,
        incarnation: str,
        operation: str,
        *,
        paths: list[str] | None = None,
        all_files: bool = False,
        message: str | None = None,
        expected_binding: WorkspaceBinding | None = None,
        expected_snapshot_sha256: str | None = None,
    ) -> str:
        command = git_mutation_command(operation, paths=paths, all_files=all_files, message=message)
        executor = self._executor(root, principal)
        binding = WorkspaceAccess(
            executor.workspace, principal, session, executor.environment_revision
        ).bind()
        if expected_binding is not None and binding != expected_binding:
            raise WorkspaceConflict("observed workspace binding changed")
        snapshot = executor.workspace.capture(binding, limits=self.limits)
        digest = _snapshot_sha256(snapshot)
        if expected_snapshot_sha256 is not None and digest != expected_snapshot_sha256:
            raise WorkspaceConflict("observed Git snapshot changed")
        validate_git_snapshot(snapshot)
        ticket = uuid.uuid4().hex
        now = time.monotonic()
        with self._lock:
            self._tickets = {
                key: value for key, value in self._tickets.items() if value.expires_at > now
            }
            if len(self._tickets) >= 128:
                raise WorkspaceUnavailable("too many pending Git operations")
            self._tickets[ticket] = _GitMutationTicket(
                root, binding, incarnation, digest, command[-1], now + 600
            )
        return ticket

    def execute(
        self,
        ticket: str,
        root: Path,
        principal: str,
        session: str,
        incarnation: str,
        operation: str,
        *,
        paths: list[str] | None = None,
        all_files: bool = False,
        message: str | None = None,
    ) -> tuple[bool, str]:
        try:
            operation_json = git_mutation_command(
                operation, paths=paths, all_files=all_files, message=message
            )[-1]
        except ValueError:
            return False, "Git request no longer matches approved operation."
        with self._lock:
            # Do not let a mismatched caller consume another principal's ticket.
            expected = self._tickets.get(ticket)
            if (
                expected is None
                or expected.root != root
                or expected.binding.principal_id != principal
                or expected.binding.session_id != session
                or expected.incarnation != incarnation
                or expected.operation_json != operation_json
                or expected.expires_at <= time.monotonic()
            ):
                return False, "Git request no longer matches approved workspace and session."
            self._tickets.pop(ticket)
        try:
            executor = self._executor(root, principal)
            binding = WorkspaceAccess(
                executor.workspace, principal, session, executor.environment_revision
            ).bind()
            if binding != expected.binding:
                return False, "Approved workspace changed; request the Git operation again."
            arguments = json.loads(expected.operation_json)
            outcome = executor.mutate_git(
                binding, snapshot_sha256=expected.snapshot_sha256, **arguments
            )
            if (
                outcome.state == "finished"
                and outcome.exit_code == 0
                and outcome.publication == "published"
            ):
                return True, (
                    "Git metadata published; cleanup warning, inspect before retry."
                    if outcome.cleanup_warning
                    else "Git metadata published."
                )
            if outcome.state == "unknown" or outcome.publication == "retained":
                return False, "Git outcome/cleanup unconfirmed; inspect status before any retry."
            return False, "Git mutation refused; no confirmed publication."
        except (OSError, WorkspaceUnavailable, ValueError, TypeError):
            return False, "Git mutation unavailable; no confirmed publication."


def git_stage(
    root: Path, paths: list[str] | None = None, *, all_files: bool = False
) -> tuple[bool, str]:
    if not all_files and not paths:
        return False, "paths or all_files required"
    return False, SANDBOX_EXECUTION_MESSAGE


def git_unstage(
    root: Path, paths: list[str] | None = None, *, all_files: bool = False
) -> tuple[bool, str]:
    if not all_files and not paths:
        return False, "paths or all_files required"
    return False, SANDBOX_EXECUTION_MESSAGE


def git_commit(root: Path, message: str) -> tuple[bool, str]:
    return False, SANDBOX_EXECUTION_MESSAGE


def parse_git_operation_paths(
    paths_raw: object,
    all_raw: object,
) -> tuple[list[str] | None, bool]:
    """Strict contract validation for stage/unstage payloads.

    Rules:
    - `all`, если передан, обязан быть boolean;
    - `paths`, если передан, обязан быть непустым list[str], каждый
      элемент — непустая строка (проверка через strip, но возвращается
      ОРИГИНАЛЬНЫЙ filename без модификации);
    - `all == True` требует отсутствие paths (paths must be None);
    - `all == False` (или отсутствует) требует валидные paths;
    - если нет ни all==True, ни paths — ValueError.

    Returns (paths, all_flag). Raises ValueError on malformed input.
    """
    all_flag: bool = False
    if all_raw is not None:
        if not isinstance(all_raw, bool):
            raise ValueError("all должен быть boolean.")
        all_flag = all_raw

    if all_flag:
        if paths_raw is not None:
            raise ValueError("Нельзя передавать одновременно all=true и paths.")
        return None, True

    if paths_raw is None:
        raise ValueError("Необходимо передать paths (или all=true).")
    if not isinstance(paths_raw, list) or len(paths_raw) == 0:
        raise ValueError("paths должен быть непустым списком строк.")
    normalized: list[str] = []
    for item in paths_raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("paths должен быть списком непустых строк.")
        normalized.append(item)
    return normalized, False
