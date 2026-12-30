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
