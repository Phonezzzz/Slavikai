"""One operator-qualified staged Python script, one absent-only artifact output."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from core.managed_workspace import (
    BoundedPublication,
    ManagedWorkspace,
    WorkspaceLimits,
    WorkspaceSnapshot,
    WorkspaceStage,
    _capture_tree,
    _directory,
)
from core.rootless_podman import QualifiedProcessProfile
from executor.files import protected_project_path, root_identity
from shared.executor_protocol import canonical
from shared.models import JSONValue
from shared.sandbox import crosses_nested_mount, read_mount_bindings
from shared.workspace_binding import (
    WorkspaceBinding,
    WorkspaceConflict,
    WorkspacePublicationScopeExceeded,
    WorkspaceUnavailable,
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ordinary_path(path: str) -> bool:
    p = PurePosixPath(path)
    return bool(
        path
        and p.parts
        and not p.is_absolute()
        and p.as_posix() == path
        and ".." not in p.parts
        and not protected_project_path(Path(path))
        and not any(ord(c) < 32 or c == "\\" for c in path)
    )


@dataclass(frozen=True)
class ArtifactScriptProfile:
    script: str
    script_sha256: str
    argv: tuple[str, ...]
    input_path: str
    output_path: str
    timeout_seconds: int

    def __post_init__(self) -> None:
        if (
            not _ordinary_path(self.script)
            or not self.script.endswith(".py")
            or not re.fullmatch(r"[a-f0-9]{64}", self.script_sha256)
            or not _ordinary_path(self.input_path)
            or self.input_path == self.script
            or not re.fullmatch(r"\.[a-zA-Z0-9_-]+\.(?:jsonl|json|txt)", self.output_path)
            or any(
                word in self.output_path.casefold()
                for word in ("secret", "credential", "token", "key", "password")
            )
            or type(self.timeout_seconds) is not int
            or not 30 <= self.timeout_seconds <= 45
            or self.argv[:2] != ("python", self.script)
        ):
            raise ValueError("invalid bounded artifact script profile")
        self.process_profile()

    def process_profile(self) -> QualifiedProcessProfile:
        return QualifiedProcessProfile("connected-artifact", (self.argv,))

    @property
    def digest(self) -> str:
        return _digest(
            canonical(
                {
                    "script": self.script,
                    "script_sha256": self.script_sha256,
                    "command": list(self.argv),
                    "input_path": self.input_path,
                    "output_path": self.output_path,
                    "timeout_seconds": self.timeout_seconds,
                }
            )
        )

    def observe(self, snapshot: WorkspaceSnapshot) -> dict[str, JSONValue]:
        files = {f.path: f.content for f in snapshot.files}
        if self.script not in files or _digest(files[self.script]) != self.script_sha256:
            raise WorkspaceConflict("operator-qualified script changed")
        if self.input_path not in files:
            raise WorkspaceConflict("declared input unavailable")
        output = files.get(self.output_path)
        if output is not None and len(output) > 4096:
            raise WorkspaceConflict("declared output exceeds observation bound")
        return {
            "profile_sha256": self.digest,
            "command": list(self.argv),
            "script": self.script,
            "script_sha256": self.script_sha256,
            "input_path": self.input_path,
            "input_sha256": _digest(files[self.input_path]),
            "output_path": self.output_path,
            "output_sha256": None if output is None else _digest(output),
            "output": "" if output is None else output.decode("utf-8"),
        }

    def check_intent(self, snapshot: WorkspaceSnapshot, args: dict[str, JSONValue]) -> None:
        observed = self.observe(snapshot)
        if (
            args
            != {
                "profile_sha256": self.digest,
                "command": list(self.argv),
                "input_path": self.input_path,
                "output_path": self.output_path,
                "expected_input_sha256": observed["input_sha256"],
                "expected_output_sha256": None,
            }
            or observed["output_sha256"] is not None
        ):
            raise WorkspaceConflict("artifact intent is stale, mismatched or already published")

    def projection(self, snapshot: WorkspaceSnapshot) -> WorkspaceSnapshot:
        paths = {self.script, self.input_path}
        directories = {
            str(parent) for path in paths for parent in Path(path).parents if str(parent) != "."
        }
        return replace(
            snapshot,
            files=tuple(f for f in snapshot.files if f.path in paths),
            directories=tuple(p for p in snapshot.directories if p in directories),
        )


class ArtifactWorkspace(ManagedWorkspace):
    def __init__(
        self,
        root: Path,
        *,
        principal_id: str,
        identity: tuple[int, int],
        parent_identity: tuple[int, int],
        artifact: ArtifactScriptProfile,
        mounts: Callable[[], list[tuple[Path, Path]]] = read_mount_bindings,
    ) -> None:
        super().__init__(
            root, principal_id=principal_id, identity=identity, parent_identity=parent_identity
        )
        self.artifact = artifact
        self._mounts = mounts

    def _check_topology(self, *additional: Path) -> None:
        mounts = self._mounts()
        if not mounts or any(
            not any(path.is_relative_to(mount) for mount, _ in mounts)
            or crosses_nested_mount(path, mounts)
            for path in (self.root, *additional)
        ):
            raise WorkspaceUnavailable("artifact mount topology unavailable")
        if (
            root_identity(self.root) != self._identity
            or root_identity(self.root.parent) != self._parent_identity
        ):
            raise WorkspaceConflict("artifact physical root changed")

    def capture(self, binding: WorkspaceBinding, *, limits: WorkspaceLimits) -> WorkspaceSnapshot:
        self._check_topology()
        snapshot = super().capture(binding, limits=limits)
        self._check_topology()
        return snapshot

    def stage(self, snapshot: WorkspaceSnapshot, *, storage: Path | None = None) -> WorkspaceStage:
        self._check_topology()
        return super().stage(self.artifact.projection(snapshot), storage=storage)

    def publish_bounded(
        self,
        snapshot: WorkspaceSnapshot,
        stage: WorkspaceStage,
        *,
        limits: WorkspaceLimits,
        pre_exchange_guard: Callable[[], None] | None = None,
        preserve_owner_modes: bool = False,
        **kwargs: object,
    ) -> BoundedPublication:
        # Only the settled dedicated runner can publish. It receives no generic
        # publication operation/override or arbitrary destination.
        if kwargs or pre_exchange_guard is None or not preserve_owner_modes:
            raise WorkspacePublicationScopeExceeded("artifact dedicated authority required")
        p = self.artifact
        with self._lock, stage.publication():
            self._validate(snapshot.binding)
            if stage.binding != snapshot.binding or stage._state != "settled":
                raise WorkspaceConflict("artifact stage mismatch")
            self._check_topology(stage.root)
            fd = _directory(stage.root)
            try:
                if (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != stage.identity:
                    raise WorkspaceConflict("artifact stage identity changed")
                after = _capture_tree(fd, binding=stage.binding, limits=limits)
                self._check_topology(stage.root)
                if _capture_tree(fd, binding=stage.binding, limits=limits) != after:
                    raise WorkspaceConflict("artifact stage changed")
                self._check_topology(stage.root)
            finally:
                os.close(fd)
            before = p.projection(snapshot)
            output = next((f for f in after.files if f.path == p.output_path), None)
            if (
                output is None
                or output.executable
                or not 0 < len(output.content) <= 4096
                or before.files != tuple(f for f in after.files if f.path != p.output_path)
                or before.directories != after.directories
            ):
                raise WorkspacePublicationScopeExceeded("artifact script changed undeclared paths")
            output.content.decode("utf-8")
            if p.observe(snapshot)["output_sha256"] is not None:
                raise WorkspaceConflict("artifact already exists")
            self._check_topology()
            root_fd = self._open_root()
            published = False
            temporary = ".artifact-stage-" + uuid.uuid4().hex
            try:
                tfd = os.open(
                    temporary,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=root_fd,
                )
                try:
                    with os.fdopen(tfd, "wb") as stream:
                        stream.write(output.content)
                        stream.flush()
                        os.fsync(stream.fileno())
                except BaseException:
                    raise
                # Ignore only our freshly created private temp entry; compare
                # every pre-existing inode, path and byte against admitted snapshot.
                self._check_topology()
                current = _capture_tree(root_fd, binding=snapshot.binding, limits=limits)
                self._check_topology()
                current = replace(
                    current,
                    files=tuple(f for f in current.files if f.path != temporary),
                    fingerprints=tuple(
                        (name, fp)
                        for name, fp in current.fingerprints
                        if name not in {"", temporary}
                    ),
                )
                original = replace(
                    snapshot,
                    fingerprints=tuple((name, fp) for name, fp in snapshot.fingerprints if name),
                )
                if current != original:
                    raise WorkspaceConflict("artifact source changed before publication")
                if root_identity(self.root) != (os.fstat(root_fd).st_dev, os.fstat(root_fd).st_ino):
                    raise WorkspaceConflict("artifact physical root changed")
                pre_exchange_guard()
                self._check_topology()
                os.link(
                    temporary,
                    p.output_path,
                    src_dir_fd=root_fd,
                    dst_dir_fd=root_fd,
                    follow_symlinks=False,
                )
                published = True
                os.unlink(temporary, dir_fd=root_fd)
                os.fsync(root_fd)
                if root_identity(self.root) != (os.fstat(root_fd).st_dev, os.fstat(root_fd).st_ino):
                    raise WorkspaceConflict("artifact physical root changed after publication")
                self._check_topology()
                settled = _capture_tree(root_fd, binding=snapshot.binding, limits=limits)
                self._check_topology()
                observed = next((f for f in settled.files if f.path == p.output_path), None)
                remaining = replace(
                    settled,
                    files=tuple(f for f in settled.files if f.path != p.output_path),
                    fingerprints=tuple(
                        (name, fp)
                        for name, fp in settled.fingerprints
                        if name not in {"", p.output_path}
                    ),
                )
                if observed != output or remaining != original:
                    raise WorkspaceConflict("artifact or inputs changed during publication")
            except BaseException as exc:
                if published:
                    # Do not return known refusal after actual link publication.
                    raise RuntimeError("artifact publication receipt unknown") from exc
                try:
                    os.unlink(temporary, dir_fd=root_fd)
                except FileNotFoundError:
                    pass
                raise
            finally:
                os.close(root_fd)
            return BoundedPublication(frozenset({p.output_path}), None, _digest(output.content))
