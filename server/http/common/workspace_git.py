from __future__ import annotations

import base64
import json
from pathlib import Path

from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess, WorkspaceLimits
from core.rootless_podman import RootlessPodmanProfile
from core.rootless_staging import RootlessStagePool
from core.workspace_python_execution import RootlessCommandExecutor
from shared.models import JSONValue
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE
from shared.workspace_binding import WorkspaceUnavailable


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
        outcome = executor.observe_git(binding, timeout=15)
        if (
            outcome.state != "finished"
            or outcome.execution_started is not True
            or outcome.exit_code != 0
            or outcome.stderr
            or outcome.publication != "none"
            or outcome.cleanup_warning
        ):
            return _unavailable_status("Git observation unavailable or incomplete.")
        return _parse_observation(outcome.stdout)
    except (OSError, WorkspaceUnavailable, ValueError, TypeError):
        return _unavailable_status("Git observation unavailable or incomplete.")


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
