"""Git-only, inode-preserving publication for a dedicated executor project.

The mutation command runs in the existing qualified rootless image. This
module only admits exact path/message/digest intents and publishes the validated
Git metadata subtree atomically; regular project files never get exchanged.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import stat
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from core.git_observation_command import git_mutation_command
from core.git_publication_guard import guard_git_publication, validate_git_snapshot
from core.managed_workspace import (
    ManagedWorkspace,
    WorkspaceLimits,
    WorkspaceSnapshot,
    WorkspaceStage,
    _capture_tree,
    _directory,
    _private_directory,
    _snapshot_sha256,
    changed_workspace_paths,
)
from executor.files import protected_project_path
from shared.models import JSONValue
from shared.sandbox import crosses_nested_mount, read_mount_bindings
from shared.tool_capture import WorkspacePublicationMarker
from shared.workspace_binding import (
    WorkspaceBinding,
    WorkspaceConflict,
    WorkspacePublicationScopeExceeded,
    WorkspaceUnavailable,
)


@dataclass(frozen=True)
class GitMutationIntent:
    operation: str
    paths: tuple[str, ...]
    expected_snapshot_sha256: str
    message: str | None = None

    @classmethod
    def parse(cls, name: str, args: dict[str, JSONValue]) -> GitMutationIntent:
        names = {"workspace_git_stage": "stage", "workspace_git_commit": "commit"}
        operation = names.get(name)
        if operation is None:
            raise ValueError("unsupported Git mutation")
        expected_keys = {"paths", "expected_snapshot_sha256"}
        if operation == "commit":
            expected_keys.add("message")
        if set(args) != expected_keys:
            raise ValueError("exact Git intent fields required")
        digest = args.get("expected_snapshot_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("exact observed snapshot digest required")
        raw = args.get("paths")
        if not isinstance(raw, list) or not 1 <= len(raw) <= 100:
            raise ValueError("exact Git file paths required")
        paths: list[str] = []
        for path in raw:
            if (
                not isinstance(path, str)
                or not path
                or len(path) > 1024
                or any(ord(c) < 32 for c in path)
                or "\\" in path
            ):
                raise ValueError("invalid Git file path")
            pure = PurePosixPath(path)
            if (
                pure.is_absolute()
                or pure.as_posix() != path
                or any(part in {".", ".."} or part.startswith(".") for part in pure.parts)
                or not pure.parts
                or protected_project_path(Path(path))
            ):
                raise ValueError("protected or noncanonical Git file path")
            paths.append(path)
        if (
            len(set(paths)) != len(paths)
            or sum(len(path.encode("utf-8")) for path in paths) > 16000
        ):
            raise ValueError("duplicate or oversized Git file list")
        message = args.get("message")
        if operation == "commit" and not isinstance(message, str):
            raise ValueError("commit message required")
        # Reuse the canonical fixed-script argument validation as the final gate.
        typed = cls(operation, tuple(paths), digest, message if isinstance(message, str) else None)
        typed.command()
        return typed

    def command(self) -> tuple[str, ...]:
        if self.operation == "stage":
            return git_mutation_command("stage", paths=list(self.paths))
        if self.operation == "commit":
            return git_mutation_command("commit", message=self.message)
        raise ValueError("unsupported Git mutation")


def snapshot_git_metadata(snapshot: WorkspaceSnapshot) -> dict[str, JSONValue]:
    """Digest binds the complete tree incl. Git HEAD/index/working diff inputs."""
    import hashlib

    branch = validate_git_snapshot(snapshot)
    files = {item.path: item.content for item in snapshot.files}
    head = files.get(branch)
    if head is None:
        for line in files.get(".git/packed-refs", b"").splitlines():
            oid, sep, ref = line.partition(b" ")
            if sep and ref == branch.removeprefix(".git/").encode("utf-8"):
                head = oid
                break
    if head is None or not re.fullmatch(rb"[0-9a-f]{40}\n?", head):
        raise WorkspaceUnavailable("active Git HEAD is not a qualified commit")
    index = files.get(".git/index")
    return {
        "snapshot_sha256": _snapshot_sha256(snapshot),
        "head_oid": head.strip().decode("ascii"),
        "index_sha256": None if index is None else hashlib.sha256(index).hexdigest(),
    }


def _git_fp(snapshot: WorkspaceSnapshot) -> tuple[int, ...]:
    fingerprint = next((value for path, value in snapshot.fingerprints if path == ".git"), None)
    if fingerprint is None or not stat.S_ISDIR(fingerprint[2]):
        raise WorkspacePublicationScopeExceeded("standalone Git metadata directory required")
    return fingerprint


def _git_fd(parent: int, fingerprint: tuple[int, ...]) -> int:
    fd = os.open(".git", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if (
            (info.st_dev, info.st_ino) != fingerprint[:2]
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o022
        ):
            raise WorkspacePublicationScopeExceeded("Git metadata identity or permissions changed")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _verify_displaced_git(fd: int, snapshot: WorkspaceSnapshot, limits: WorkspaceLimits) -> None:
    """Compare the exact displaced graph, not just its root inode.

    RENAME_EXCHANGE changes the top directory's ctime. All child fingerprints
    and bytes must remain exact, including modes/owners and unexpected entries.
    The dedicated project must not have unrelated same-UID writers; this
    detects observable concurrent changes, not a same-UID isolation boundary.
    """
    prefix = ".git/"
    actual = _capture_tree(fd, binding=snapshot.binding, limits=limits)
    expected_files = {
        item.path.removeprefix(prefix): (item.content, item.executable)
        for item in snapshot.files
        if item.path.startswith(prefix)
    }
    expected_dirs = {
        path.removeprefix(prefix) for path in snapshot.directories if path.startswith(prefix)
    }
    expected_fingerprints = {
        path.removeprefix(prefix): value
        for path, value in snapshot.fingerprints
        if path.startswith(prefix)
    }
    actual_fingerprints = dict(actual.fingerprints)
    actual_root = actual_fingerprints.pop("", ())
    if (
        {item.path: (item.content, item.executable) for item in actual.files} != expected_files
        or set(actual.directories) != expected_dirs
        or actual_fingerprints != expected_fingerprints
        or actual_root[:-1] != _git_fp(snapshot)[:-1]
    ):
        raise WorkspaceUnavailable("displaced Git metadata differs; retain for review")


def _sync_tree(fd: int, dev: int, *, limit: int) -> None:
    """Fsync every copied Git inode, bounded by the validated snapshot entry cap."""
    count = 0

    def walk(directory: int) -> None:
        nonlocal count
        with os.scandir(directory) as entries:
            for entry in entries:
                count += 1
                if count > limit:
                    raise WorkspacePublicationScopeExceeded("Git metadata sync entry cap")
                child = os.open(
                    entry.name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                    dir_fd=directory,
                )
                try:
                    info = os.fstat(child)
                    if info.st_dev != dev or info.st_uid != os.geteuid():
                        raise WorkspacePublicationScopeExceeded("unexpected Git metadata inode")
                    if stat.S_ISDIR(info.st_mode):
                        walk(child)
                    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise WorkspacePublicationScopeExceeded("unsafe Git metadata file")
                    else:
                        os.fsync(child)
                finally:
                    os.close(child)
        os.fsync(directory)

    walk(fd)


def _exchange_git(source_fd: int, stage_fd: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        rename = libc.renameat2
    except AttributeError as exc:
        raise WorkspacePublicationScopeExceeded("atomic Git metadata exchange unavailable") from exc
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(source_fd, b".git", stage_fd, b".git", 2) != 0:
        raise WorkspacePublicationScopeExceeded("atomic Git metadata exchange refused")


class GitPublicationWorkspace(ManagedWorkspace):
    """Reuse canonical staging/publication, replacing only the final exchange seam.

    This class is constructed for one exact authorized mutation. It never
    grants a second generic publisher, and keeps the physical root inode stable.
    """

    def __init__(
        self,
        root: Path,
        *,
        principal_id: str,
        identity: tuple[int, int],
        parent_identity: tuple[int, int],
        intent: GitMutationIntent,
        declared_output: str | None = None,
    ) -> None:
        super().__init__(
            root, principal_id=principal_id, identity=identity, parent_identity=parent_identity
        )
        self.intent = intent
        self.declared_output = declared_output
        self._retain_retired = False
        self._retired_limits: WorkspaceLimits | None = None

    def stage(self, snapshot: WorkspaceSnapshot, *, storage: Path | None = None) -> WorkspaceStage:
        from executor.processes import validate_stage_snapshot

        validate_stage_snapshot(snapshot, for_git=True, declared_output=self.declared_output)
        return super().stage(snapshot, storage=storage)

    def _publish(
        self,
        snapshot: WorkspaceSnapshot,
        stage: WorkspaceStage,
        *,
        limits: WorkspaceLimits,
        max_files_touched: int | None = None,
        already_touched: frozenset[str] = frozenset(),
        marker: WorkspacePublicationMarker | None = None,
        pre_exchange_guard: Callable[[], None] | None = None,
        output_guard: Callable[[WorkspaceSnapshot, WorkspaceSnapshot], None] | None = None,
    ) -> tuple[WorkspaceBinding, frozenset[str], str | None]:
        # _IsolatedRunner's cancellation-aware publication supplies a final guard.
        # No generic model-request marker or callback can replace our Git guard.
        if (
            marker is not None
            or output_guard is not None
            or pre_exchange_guard is None
            or max_files_touched is not None
            or already_touched
        ):
            raise WorkspacePublicationScopeExceeded(
                "Git publication requires exact dedicated authority"
            )
        with self._lock, stage.publication():
            self._validate(snapshot.binding)
            if (
                stage.binding != snapshot.binding
                or stage.root.parent != self.root.parent
                or stage.root == self.root
            ):
                raise WorkspacePublicationScopeExceeded("Git stage binding mismatch")
            if _snapshot_sha256(snapshot) != self.intent.expected_snapshot_sha256:
                raise WorkspacePublicationScopeExceeded("Git observation digest changed")
            swapped = False

            def close(fd: int) -> None:
                try:
                    os.close(fd)
                except OSError:
                    if swapped:
                        self._retain_retired = True
                    else:
                        raise

            source_fd = self._open_root()
            try:
                stage_fd = _directory(stage.root)
                try:
                    info = os.fstat(stage_fd)
                    _private_directory(info)
                    if (info.st_dev, info.st_ino) != stage.identity or info.st_dev != os.fstat(
                        source_fd
                    ).st_dev:
                        raise WorkspacePublicationScopeExceeded(
                            "Git stage identity or filesystem changed"
                        )
                    mounts = read_mount_bindings()
                    if (
                        not mounts
                        or crosses_nested_mount(self.root, mounts)
                        or crosses_nested_mount(stage.root, mounts)
                    ):
                        raise WorkspacePublicationScopeExceeded("Git mount topology unavailable")
                    output = _capture_tree(stage_fd, binding=stage.binding, limits=limits)
                    if _capture_tree(stage_fd, binding=stage.binding, limits=limits) != output:
                        raise WorkspacePublicationScopeExceeded("Git output still changing")
                    branch = validate_git_snapshot(snapshot)
                    guard_git_publication(
                        snapshot, output, operation=self.intent.operation, branch=branch
                    )
                    changed = changed_workspace_paths(snapshot, output)
                    if not changed or any(not p.startswith(".git/") for p in changed):
                        raise WorkspacePublicationScopeExceeded(
                            "non-Git metadata or empty publication"
                        )
                    old = snapshot_git_metadata(snapshot)
                    new = snapshot_git_metadata(output)
                    if (
                        self.intent.operation == "stage"
                        and old["head_oid"] != new["head_oid"]
                        or self.intent.operation == "commit"
                        and old["head_oid"] == new["head_oid"]
                    ):
                        raise WorkspacePublicationScopeExceeded(
                            "Git HEAD transition inconsistent with intent"
                        )
                    source_git = _git_fd(source_fd, _git_fp(snapshot))
                    try:
                        stage_git = _git_fd(stage_fd, _git_fp(output))
                        try:
                            _sync_tree(stage_git, info.st_dev, limit=limits.entries)
                            os.fsync(stage_fd)
                            mounts = read_mount_bindings()
                            if (
                                not mounts
                                or crosses_nested_mount(self.root, mounts)
                                or crosses_nested_mount(stage.root, mounts)
                            ):
                                raise WorkspacePublicationScopeExceeded(
                                    "Git mount topology unavailable"
                                )
                            # Check the complete original bytes and scope after all
                            # expensive work, and recheck both exact directory inodes.
                            if self.capture(snapshot.binding, limits=limits) != snapshot:
                                raise WorkspacePublicationScopeExceeded(
                                    "Git source changed before publication"
                                )
                            if (
                                _capture_tree(stage_fd, binding=stage.binding, limits=limits)
                                != output
                            ):
                                raise WorkspacePublicationScopeExceeded(
                                    "Git output changed before publication"
                                )
                            for parent, child in ((source_fd, source_git), (stage_fd, stage_git)):
                                current = os.stat(".git", dir_fd=parent, follow_symlinks=False)
                                pinned = os.fstat(child)
                                if (current.st_dev, current.st_ino) != (
                                    pinned.st_dev,
                                    pinned.st_ino,
                                ):
                                    raise WorkspacePublicationScopeExceeded(
                                        "Git directory replaced"
                                    )
                            revision = uuid.uuid4().hex
                            digest = _snapshot_sha256(output)
                            returned = WorkspaceBinding(
                                self._workspace_id,
                                stage.binding.principal_id,
                                stage.binding.session_id,
                                revision,
                                stage.binding.environment_revision,
                            )
                            pre_exchange_guard()
                            _exchange_git(source_fd, stage_fd)
                            swapped = True
                            # No exception after swap may make base cleanup discard
                            # the old Git graph or claim no effect. Retain on fsync failure.
                            self._revision = revision
                            self._retired_limits = limits
                            try:
                                # The still-pinned source Git descriptor now names
                                # the displaced tree. Never discard concurrent edits.
                                _verify_displaced_git(source_git, snapshot, limits)
                            except BaseException:
                                self._retain_retired = True
                            try:
                                os.fsync(source_fd)
                                os.fsync(stage_fd)
                            except BaseException:
                                self._retain_retired = True
                            return returned, changed, digest
                        finally:
                            close(stage_git)
                    finally:
                        close(source_git)
                finally:
                    close(stage_fd)
            finally:
                close(source_fd)

    def discard_retired(self, snapshot: WorkspaceSnapshot, stage: WorkspaceStage) -> None:
        """Delete only our scratch copied tree, now holding the displaced old .git."""
        with self._lock, stage._lock:
            if (
                self._retain_retired
                or self._retired_limits is None
                or stage._state != "published"
                or stage.binding != snapshot.binding
                or stage.binding.workspace_id != self._workspace_id
                or stage.root.parent != self.root.parent
                or stage.root == self.root
                or not shutil.rmtree.avoids_symlink_attacks
            ):
                raise WorkspaceUnavailable("Git retired metadata retained for inspection")
            parent = self._open_parent()
            try:
                fd = os.open(
                    stage.root.name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=parent,
                )
                try:
                    st = os.fstat(fd)
                    if (st.st_dev, st.st_ino) != stage.identity:
                        raise WorkspaceConflict("Git retired stage identity changed")
                    old_git = _git_fd(fd, _git_fp(snapshot))
                    try:
                        mounts = read_mount_bindings()
                        if not mounts or crosses_nested_mount(stage.root, mounts):
                            raise WorkspaceUnavailable("retired Git mount topology changed")
                        _verify_displaced_git(old_git, snapshot, self._retired_limits)
                    finally:
                        os.close(old_git)
                finally:
                    os.close(fd)
                shutil.rmtree(stage.root.name, dir_fd=parent)
                os.fsync(parent)
            finally:
                os.close(parent)
