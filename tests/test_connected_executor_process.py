from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def test_exact_argv_lane_is_not_a_host_shell(tmp_path: Path) -> None:
    from executor.device import DeviceExecutor
    from executor.processes import classify_command
    from shared.executor_protocol import ExecutorBinding, Operation

    assert classify_command("python -m unittest discover") == "unittest"
    assert classify_command("git diff") == "git-observe"
    assert classify_command("python -m unittest discover; touch outside") is None
    assert classify_command("python -c 'print(1)'") is None
    assert classify_command("git status --porcelain") is None
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    device = DeviceExecutor.create(
        tmp_path / "device.db", Ed25519PrivateKey.generate(), binding, root
    )
    result = device.execute(
        Operation(
            binding,
            "run",
            "process",
            "workspace_terminal_run",
            {"command": "python -m unittest discover"},
        )
    )
    assert not result.ok and result.meta["execution_started"] is False
    assert result.meta["reason_code"] == "executor_process_unavailable"


def test_stage_admission_denies_hidden_credentials_and_omits_git_history(tmp_path: Path) -> None:
    import pytest

    from core.managed_workspace import WorkspaceLimits, WorkspaceSnapshot
    from executor.files import root_identity
    from executor.processes import ProjectedWorkspace, validate_stage_snapshot
    from shared.workspace_binding import WorkspaceUnavailable

    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    (root / ".git").mkdir(mode=0o700)
    (root / ".git" / "config").write_text("synthetic credential canary in history")
    (root / "test.py").write_text("pass")
    (root / ".npmrc").write_text("synthetic token canary")
    workspace = ProjectedWorkspace(
        root,
        principal_id="owner",
        identity=root_identity(root),
        parent_identity=root_identity(tmp_path),
        for_git=False,
    )
    binding = workspace.bind(principal_id="owner", session_id="run")
    limits = WorkspaceLimits(10000, 100000, 100, 8)
    snapshot: WorkspaceSnapshot = workspace.capture(binding, limits=limits)
    with pytest.raises(WorkspaceUnavailable):
        validate_stage_snapshot(snapshot, for_git=False)
    (root / ".npmrc").unlink()
    snapshot = workspace.capture(binding, limits=limits)
    validate_stage_snapshot(snapshot, for_git=False)
    stage = workspace.stage(snapshot, storage=tmp_path)
    assert (stage.root / "test.py").read_text() == "pass"
    assert not (stage.root / ".git").exists()


def test_failed_git_observation_never_exports_raw_partial_buffers() -> None:
    from core.workspace_python_execution import WorkspacePythonOutcome
    from executor.processes import QualifiedRunner

    outcome = WorkspacePythonOutcome(
        "finished",
        b"SYNTHETIC_GIT_RAW_CANARY",
        b"SYNTHETIC_GIT_STDERR_CANARY",
        1,
        True,
        None,
        "none",
    )
    result = QualifiedRunner._result(outcome, "git-observe")
    assert not result.ok and result.meta["execution_started"] is True
    assert "SYNTHETIC_GIT" not in str(result)
