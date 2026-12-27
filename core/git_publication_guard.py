"""Git-only publication authority over bounded workspace snapshots."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from core.managed_workspace import WorkspaceSnapshot, changed_workspace_paths
from shared.workspace_binding import WorkspacePublicationScopeExceeded, WorkspaceUnavailable


def validate_git_snapshot(snapshot: WorkspaceSnapshot) -> str:
    """Return exact active branch ref for a standalone repository."""
    files = {item.path: item.content for item in snapshot.files}
    paths = set(snapshot.directories) | set(files)
    forbidden = {
        ".git/commondir",
        ".git/gitdir",
        ".git/config.worktree",
        ".git/objects/info/alternates",
        ".git/objects/info/http-alternates",
        ".gitmodules",
        ".git/MERGE_HEAD",
        ".git/CHERRY_PICK_HEAD",
        ".git/REVERT_HEAD",
        ".git/rebase-merge",
        ".git/rebase-apply",
        ".git/sequencer",
        ".git/BISECT_LOG",
        ".git/index.lock",
    }
    if ".git" not in snapshot.directories or any(
        path in forbidden or (not path.startswith(".git/") and path.endswith("/.git"))
        for path in paths
    ):
        raise WorkspaceUnavailable("standalone Git workspace required")
    # Reject index/reflog/packed ref lock files and unmerged work.
    if any(path.startswith(".git/") and path.endswith(".lock") for path in paths):
        raise WorkspaceUnavailable("Git lock or operation in progress")
    try:
        head = files[".git/HEAD"].decode("utf-8").strip()
    except (KeyError, UnicodeError) as exc:
        raise WorkspaceUnavailable("Git HEAD unavailable") from exc
    prefix = "ref: refs/heads/"
    if not head.startswith(prefix):
        raise WorkspaceUnavailable("Git mutation requires an active branch")
    branch = head[len(prefix) :]
    parts = PurePosixPath(branch).parts
    if (
        not branch
        or len(branch) > 1024
        or not parts
        or ".." in branch
        or any(
            part in (".", "..") or part.startswith(".") or part.endswith(".lock") for part in parts
        )
        or not re.fullmatch(r"[A-Za-z0-9._/-]+", branch)
        or branch.endswith(".")
        or "//" in branch
        or branch.startswith("/")
        or branch.endswith("/")
    ):
        raise WorkspaceUnavailable("unsupported Git branch")
    return f".git/refs/heads/{branch}"


def guard_git_publication(
    before: WorkspaceSnapshot, after: WorkspaceSnapshot, *, operation: str, branch: str
) -> None:
    """Only intended Git metadata may change at final atomic exchange."""
    source = {file.path: file for file in before.files}
    output = {file.path: file for file in after.files}
    directories = set(after.directories)
    branch_log = ".git/logs/" + branch.removeprefix(".git/")
    branch_parents = {
        str(parent)
        for ref in (branch, branch_log, ".git/logs/HEAD")
        for parent in PurePosixPath(ref).parents
        if str(parent).startswith(".git/")
    }
    for path in changed_workspace_paths(before, after):
        # Source bytes and paths outside this set, including mode bits, must
        # match. Object storage may acquire immutable new loose objects only.
        if path == ".git/index" and path in output:
            continue
        if operation in ("stage", "commit") and (
            re.fullmatch(r"\.git/objects/[0-9a-f]{2}/[0-9a-f]{38}", path)
            and path not in source
            and path in output
            or re.fullmatch(r"\.git/objects/[0-9a-f]{2}", path)
            and path not in before.directories
            and path in directories
        ):
            continue
        if operation == "commit":
            if path == ".git/COMMIT_EDITMSG" and path in output:
                continue
            if (
                path == branch
                and path in output
                and re.fullmatch(rb"[0-9a-f]{40}\n", output[path].content)
            ):
                continue
            if path in (".git/logs/HEAD", branch_log) and path in output:
                old = source[path].content if path in source else b""
                if output[path].content.startswith(old):
                    continue
            if path in branch_parents and path not in before.directories and path in directories:
                continue
        raise WorkspacePublicationScopeExceeded("Git mutation changed unauthorized workspace path")
