"""Engine-runtime fence of connected commands, distinct from receipt settlement."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from core.managed_workspace import WorkspaceLimits
from core.rootless_podman import (
    CANONICAL_CHECK_COMMAND,
    QualifiedProcessProfile,
    RootlessPodmanProfile,
)
from core.rootless_staging import RootlessStagePool, StagingLimits
from executor.device import DeviceExecutor
from executor.processes import QualifiedRunner
from shared.executor_protocol import ExecutorBinding, Operation
from shared.workspace_binding import WorkspaceUnavailable
from tests.qualified_e2e_state import STAGING_LIMITS, qualify_run, release_run
from tests.test_workspace_process_execution import OK_CMD, _bounded_stage


@pytest.mark.parametrize("kind", ["process", "verify", "observe", "mutation"])
def test_connected_engine_timeout_is_forwarded_to_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from executor.git_mutation import GitMutationIntent

    profile, bounded = _bounded_stage(tmp_path)
    # The test-only pool is a mutable synthetic fixture; the real pool is
    # already bound to the exact qualified profile.
    object.__setattr__(profile, "command_revision", "qualified-command")
    args_seen = []

    def admit(self, args, *, operation):
        args_seen.extend(args)
        raise WorkspaceUnavailable("synthetic prelaunch cutoff")

    monkeypatch.setattr(RootlessPodmanProfile, "_admit", admit)
    with pytest.raises(WorkspaceUnavailable, match="synthetic prelaunch cutoff"):
        if kind == "process":
            profile.create_process_container(
                bounded,
                OK_CMD,
                cwd=".",
                process_profile=QualifiedProcessProfile("test", (OK_CMD,)),
                process_id="a" * 32,
                engine_timeout_seconds=20,
            )
        elif kind == "verify":
            profile.create_command_container(
                bounded, list(CANONICAL_CHECK_COMMAND), engine_timeout_seconds=20
            )
        elif kind == "observe":
            profile.create_git_observation_container(bounded, engine_timeout_seconds=20)
        else:
            intent = GitMutationIntent.parse(
                "workspace_git_stage",
                {"paths": ["source.py"], "expected_snapshot_sha256": "a" * 64},
            )
            profile.create_git_mutation_container(
                bounded, intent.command(), engine_timeout_seconds=20
            )
    assert args_seen.count("--timeout=20") == 1
    assert "--timeout=0" not in args_seen


def _process_alive(pid: int, start: str) -> bool:
    try:
        # PID-reuse-safe identity independent from engine control calls.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] == start and fields[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_CONNECTED_DEADMAN_E2E") != "1",
    reason="requires opt-in fresh qualified Linux rootless profile",
)
def test_controller_sigkill_engine_kills_container_without_settling_unknown(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    # PID 1 and a descendant both outlive the controller's 20 s runtime
    # unless the engine independently kills the container.
    (root / "test_slow.py").write_text(
        "import subprocess, sys, time, unittest\n"
        "class Long(unittest.TestCase):\n"
        "    def test_slow(self):\n"
        "        subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        "        time.sleep(120)\n"
    )
    profile = qualify_run()
    key = Ed25519PrivateKey.generate()
    binding = ExecutorBinding("owner", "project", "home", "generation", 1, "root-handle")
    state = tmp_path / "device.db"
    device = DeviceExecutor.create(state, key, binding, root)
    op = Operation(
        binding,
        "run",
        "deadman",
        "workspace_terminal_run",
        {"command": "python -m unittest discover"},
    )
    # The child owns its own collector process (Popen.poll cannot be
    # called by a fork sibling) and the dedicated controller/ledger.
    child = os.fork()
    if child == 0:
        try:
            pool = RootlessStagePool.open(profile, StagingLimits(*STAGING_LIMITS))
            worker = QualifiedRunner(
                root, "owner", profile, pool, WorkspaceLimits(2_000_000, 8_000_000, 512, 12), 4096
            )
            local = DeviceExecutor(
                state, key, binding, root, device.ledger_id, create=False, processes=worker
            )
            result = local.execute(op)
            (tmp_path / "early-result.txt").write_text(str(result))
            worker.close()
        except BaseException as exc:
            (tmp_path / "early-result.txt").write_text(repr(exc))
        finally:
            os._exit(3)
    waited = False
    try:
        deadline = time.monotonic() + 15
        running = None
        while time.monotonic() < deadline:
            names = (
                profile.control(["ps", "--no-trunc", "--format", "{{.ID}}"]).stdout.decode().split()
            )
            if names:
                assert len(names) == 1
                record = profile.json_control(["inspect", names[0]])[0]
                if record["State"]["Running"]:
                    running = record
                    break
            if (tmp_path / "early-result.txt").exists():
                break
            time.sleep(0.1)
        assert running is not None, (
            (tmp_path / "early-result.txt").read_text()
            if (tmp_path / "early-result.txt").exists()
            else "synthetic container failed to start"
        )
        container_id = running["Id"]
        pid = running["State"]["Pid"]
        start = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
        assert _process_alive(pid, start)
        # Descendant exists before killing the device, and process lifetime is
        # observed independently without any Podman inspect/stop/rm calls.
        descendants = Path(f"/proc/{pid}/task/{pid}/children")
        for _ in range(50):
            children = descendants.read_text().split()
            if children:
                break
            time.sleep(0.05)
        assert children
        descendant = int(children[0])
        descendant_start = (
            Path(f"/proc/{descendant}/stat").read_text().rsplit(")", 1)[1].split()[19]
        )
        os.kill(child, signal.SIGKILL)
        _, status = os.waitpid(child, 0)
        waited = True
        assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
        assert _process_alive(pid, start), "controller death itself is not timeout evidence"
        killed_at = time.monotonic()
        while (_process_alive(pid, start) or _process_alive(descendant, descendant_start)) and (
            time.monotonic() - killed_at < 27
        ):
            time.sleep(0.1)
        elapsed = time.monotonic() - killed_at
        assert not _process_alive(pid, start), "orphan container process survived bounded runtime"
        assert not _process_alive(descendant, descendant_start), (
            "orphan descendant survived runtime"
        )
        final = profile.json_control(["inspect", container_id])[0]
        assert final["State"]["Running"] is False
        assert final["State"]["Status"] == "exited"
        # Lost controller/attach can leave Podman's exit code unknown (-1).
        # Neither an engine exit code nor absence of PIDs settles a Run.
        print(
            "controller=SIGKILL; container_pid_dead; descendant_dead; "
            f"elapsed={elapsed:.2f}s; exit={final['State']['ExitCode']}"
        )
        assert 10 <= elapsed < 27, "expected independent timer, not immediate controller exit"
        assert final["State"]["ExitCode"] in {-1, 137}, final["State"]
        fresh = DeviceExecutor(state, key, binding, root, device.ledger_id, create=False)
        receipt = fresh.lookup(op)
        assert receipt.meta["execution_started"] is None
        assert fresh.stop(binding, "run").meta["execution_started"] is None
        assert not fresh.execute(op).ok
        assert (root / "test_slow.py").is_file()
    finally:
        if not waited:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(child, 0)
        release_run(profile.state_root)
