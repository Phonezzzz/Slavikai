import time
from pathlib import Path
from types import SimpleNamespace

from executor.files import root_identity
from executor.processes import QualifiedRunner
from host_bridge.fs import CancelToken
from shared.executor_protocol import ExecutorBinding, Operation
from tests.test_connected_artifact import LIMITS, _setup


def test_observation_refuses_nested_mount(tmp_path, monkeypatch):
    root, profile, workspace = _setup(tmp_path)
    (root / profile.output_path).write_text("SYNTHETIC_OUTSIDE_MOUNT_CANARY")
    monkeypatch.setattr(
        "executor.processes.read_mount_bindings",
        lambda: [(Path("/"), Path("/")), (root / profile.output_path, Path("/outside/canary"))],
    )
    runner = object.__new__(QualifiedRunner)
    runner.artifact = profile
    runner.root = root
    runner.principal_id = "alice"
    runner.root_inode = root_identity(root)
    runner.parent_inode = root_identity(tmp_path)
    runner.limits = LIMITS
    runner.staging_pool = SimpleNamespace(execution_revision="1")
    binding = ExecutorBinding("alice", "project", "host", "gen", 1, "root")
    result = runner._execute_artifact(
        Operation(binding, "run", "observe", "executor_artifact_observe", {}),
        CancelToken(deadline=time.monotonic() + 10, request_id="observe"),
    )
    assert not result.ok and "SYNTHETIC_OUTSIDE_MOUNT_CANARY" not in str(result)


def test_observation_mountinfo_missing_or_changes_after_capture(tmp_path, monkeypatch):
    import pytest

    from core.managed_workspace import ManagedWorkspace
    from executor.artifact import ArtifactWorkspace
    from shared.workspace_binding import WorkspaceUnavailable

    root, profile, _ = _setup(tmp_path)
    (root / profile.output_path).write_text("synthetic")
    mounts = []
    workspace = ArtifactWorkspace(
        root,
        principal_id="alice",
        identity=root_identity(root),
        parent_identity=root_identity(tmp_path),
        artifact=profile,
        mounts=lambda: list(mounts),
    )
    binding = workspace.bind(principal_id="alice", session_id="run")
    with pytest.raises(WorkspaceUnavailable):
        workspace.capture(binding, limits=LIMITS)
    mounts.append((Path("/"), Path("/")))
    actual_capture = ManagedWorkspace.capture

    def after_capture(self, *args, **kwargs):
        snapshot = actual_capture(self, *args, **kwargs)
        mounts.append((root / profile.output_path, Path("/foreign")))
        return snapshot

    monkeypatch.setattr(ManagedWorkspace, "capture", after_capture)
    with pytest.raises(WorkspaceUnavailable):
        workspace.capture(binding, limits=LIMITS)


def test_refuse_mount_at_final_publication_gate(tmp_path):
    import pytest

    from executor.artifact import ArtifactWorkspace
    from shared.workspace_binding import WorkspaceUnavailable
    from tests.test_connected_artifact import _stage

    root, profile, _ = _setup(tmp_path)
    mounts = [(Path("/"), Path("/"))]
    workspace = ArtifactWorkspace(
        root,
        principal_id="alice",
        identity=root_identity(root),
        parent_identity=root_identity(tmp_path),
        artifact=profile,
        mounts=lambda: list(mounts),
    )
    binding = workspace.bind(principal_id="alice", session_id="run")
    before = workspace.capture(binding, limits=LIMITS)
    stage = _stage(workspace, before, profile)

    def race():
        mounts.append((root / "report.json", Path("/foreign")))

    with pytest.raises(WorkspaceUnavailable):
        workspace.publish_bounded(
            before, stage, limits=LIMITS, pre_exchange_guard=race, preserve_owner_modes=True
        )
    assert not (root / profile.output_path).exists()
    assert not list(root.glob(".artifact-stage-*"))


def test_mount_after_actual_link_is_unknown_not_success(tmp_path, monkeypatch):
    import os

    import pytest

    from executor.artifact import ArtifactWorkspace
    from tests.test_connected_artifact import _stage

    root, profile, _ = _setup(tmp_path)
    mounts = [(Path("/"), Path("/"))]
    workspace = ArtifactWorkspace(
        root,
        principal_id="alice",
        identity=root_identity(root),
        parent_identity=root_identity(tmp_path),
        artifact=profile,
        mounts=lambda: list(mounts),
    )
    binding = workspace.bind(principal_id="alice", session_id="run")
    before = workspace.capture(binding, limits=LIMITS)
    stage = _stage(workspace, before, profile)
    link = os.link

    def link_then_mount(*args, **kwargs):
        link(*args, **kwargs)
        mounts.append((root / profile.output_path, Path("/foreign")))

    monkeypatch.setattr("executor.artifact.os.link", link_then_mount)
    with pytest.raises(RuntimeError, match="receipt unknown"):
        workspace.publish_bounded(
            before, stage, limits=LIMITS, pre_exchange_guard=lambda: None, preserve_owner_modes=True
        )
    assert (root / profile.output_path).exists()
