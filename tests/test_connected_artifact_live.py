"""Opt-in real rootless process + authenticated receipt drop for synthetic artifact."""

from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from core.managed_workspace import WorkspaceLimits
from executor.artifact import ArtifactScriptProfile, ArtifactWorkspace
from executor.device import DeviceExecutor
from executor.processes import QualifiedRunner
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from shared.executor_protocol import ExecutorBinding
from tests.qualified_e2e_state import qualify_run_with_pool, release_run

pytestmark = pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_ARTIFACT_E2E") != "1", reason="real isolated rootless opt-in"
)


def test_artifact_real_auth_loss_stop_and_recovery(tmp_path: Path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    script = b"""import os, time
from pathlib import Path
assert Path('report.json').read_text() == '{}'
assert not Path('.git').exists()
with Path('.release.jsonl').open('a') as f:
    f.write('{"synthetic":true}\\n')
    f.flush()
    os.fsync(f.fileno())
time.sleep(21)
"""
    (root / "record.py").write_bytes(script)
    (root / "report.json").write_text("{}")
    (root / ".gitignore").write_text(".release.jsonl\n")
    (root / "test_sample.py").write_text(
        "import unittest\nclass Test(unittest.TestCase):\n"
        " def test_ok(self): self.assertTrue(True)\n"
    )

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True, timeout=10
        ).stdout.strip()

    git("init", "-q")
    git("config", "--local", "user.name", "S1 Synthetic")
    git("config", "--local", "user.email", "s1@example.invalid")
    git("add", "--", "record.py", "report.json", ".gitignore", "test_sample.py")
    git("commit", "-qm", "Synthetic baseline")
    source_identity = [
        (p.stat().st_ino, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in (root / "record.py", root / "report.json")
    ]
    inode = root.stat().st_ino
    artifact = ArtifactScriptProfile(
        "record.py",
        hashlib.sha256(script).hexdigest(),
        ("python", "record.py"),
        "report.json",
        ".release.jsonl",
        40,
    )
    profile, pool = qualify_run_with_pool()
    runner = QualifiedRunner(
        root,
        "owner",
        profile,
        pool,
        WorkspaceLimits(2_000_000, 8_000_000, 512, 12),
        128 * 1024,
        artifact,
    )
    key = Ed25519PrivateKey.generate()
    binding = ExecutorBinding("owner", "project", "home", "test-generation", 1, "root-handle")
    state = tmp_path / "device.db"
    device = DeviceExecutor.create(state, key, binding, root, processes=runner)
    registration = DeviceRegistration(
        "home",
        "test-generation",
        device.ledger_id,
        key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
    )
    server_state = tmp_path / "server.db"

    async def connected(router, url, current):
        task = asyncio.create_task(current.connect_once(url, allow_insecure_loopback=True))
        for _ in range(500):
            if router.available(binding):
                return task
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise AssertionError("authentication failed")

    async def exercise():
        router = ConnectedExecutorRouter((binding,), (registration,), server_state, initialize=True)
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            task = await connected(router, str(server.make_url("/executor/v1/connect")), device)
            release = threading.Event()
            publish_reached = threading.Event()
            original_publish = ArtifactWorkspace.publish_bounded

            def pause(self, *args, **kwargs):
                publish_reached.set()
                assert release.wait(10)
                return original_publish(self, *args, **kwargs)

            monkeypatch.setattr(ArtifactWorkspace, "publish_bounded", pause)
            committed = threading.Event()
            release_ack = threading.Event()
            try:
                observed = await router.dispatch(
                    binding, "main", "observe", "executor_artifact_observe", {}
                )
                assert observed.ok, observed
                args = {
                    "profile_sha256": observed.data["profile_sha256"],
                    "command": observed.data["command"],
                    "input_path": "report.json",
                    "output_path": ".release.jsonl",
                    "expected_input_sha256": observed.data["input_sha256"],
                    "expected_output_sha256": None,
                }
                stopped_task = asyncio.create_task(
                    router.dispatch(binding, "stop", "stop-op", "executor_artifact_run", args)
                )
                assert await asyncio.to_thread(publish_reached.wait, 45)
                assert not (root / ".release.jsonl").exists()
                stopping = await router.stop(binding, "stop")
                assert not stopping.ok, stopping
                release.set()
                stopped = await stopped_task
                monkeypatch.setattr(ArtifactWorkspace, "publish_bounded", original_publish)
                assert not stopped.ok and not (root / ".release.jsonl").exists(), stopped
                assert (await router.stop(binding, "stop")).ok
                print("STOP_PREPUBLICATION_OK", flush=True)
                original_execute = device.execute

                def pause_receipt(operation, connection=None):
                    answer = original_execute(operation, connection)
                    if operation.operation_id == "lost":
                        assert answer.ok, answer
                        committed.set()
                        assert release_ack.wait(10)
                    return answer

                device.execute = pause_receipt
                started = time.monotonic()
                call = asyncio.create_task(
                    router.dispatch(binding, "main", "lost", "executor_artifact_run", args)
                )
                assert await asyncio.to_thread(committed.wait, 50)
                elapsed = time.monotonic() - started
                assert elapsed > 20
                output = (root / ".release.jsonl").read_bytes()
                assert output == b'{"synthetic":true}\n'
                print(
                    "PUBLISHED_BEFORE_RECEIPT",
                    elapsed,
                    hashlib.sha256(output).hexdigest(),
                    flush=True,
                )
                await router._links[binding.digest].ws.close()
                lost = await call
                assert not lost.ok and lost.meta["execution_started"] is None
                release_ack.set()
                await asyncio.wait_for(task, 10)
            finally:
                release.set()
                release_ack.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        fresh = ConnectedExecutorRouter((binding,), (registration,), server_state)
        app = web.Application()
        fresh.register_routes(app)
        reopened = DeviceExecutor(
            state, key, binding, root, device.ledger_id, create=False, processes=runner
        )
        async with TestServer(app) as server:
            task = await connected(fresh, str(server.make_url("/executor/v1/connect")), reopened)
            try:
                receipt = await fresh.lookup_receipt(binding, "main", "lost")
                assert receipt.ok and receipt.data["publication"] == "artifact_only", receipt
                assert receipt.data["output_sha256"] == hashlib.sha256(output).hexdigest()
                duplicate = await fresh.dispatch(
                    binding, "main", "lost", "executor_artifact_run", args
                )
                assert duplicate == receipt
                stale = await fresh.dispatch(
                    binding, "main", "repeat", "executor_artifact_run", args
                )
                assert not stale.ok and stale.meta["execution_started"] is False, stale
                assert (root / ".release.jsonl").read_bytes() == output
                print(
                    "ACK_RECOVERED_AND_DUPLICATE_BLOCKED", receipt.data["output_sha256"], flush=True
                )
                for id, command in [
                    ("test", "python -m unittest discover"),
                    ("status", "git status"),
                ]:
                    result = await fresh.dispatch(
                        binding, "main", id, "workspace_terminal_run", {"command": command}
                    )
                    assert result.ok, result
                status = await fresh.dispatch(
                    binding, "main", "git2", "workspace_terminal_run", {"command": "git status"}
                )
                (root / "test_sample.py").write_text("import unittest\n# synthetic update\n")
                status = await fresh.dispatch(
                    binding, "main", "git3", "workspace_terminal_run", {"command": "git status"}
                )
                staged = await fresh.dispatch(
                    binding,
                    "main",
                    "stage",
                    "workspace_git_stage",
                    {
                        "paths": ["test_sample.py"],
                        "expected_snapshot_sha256": status.data["git"]["snapshot_sha256"],
                    },
                )
                assert staged.ok, staged
                assert git("diff", "--cached", "--name-only") == "test_sample.py"
                assert root.stat().st_ino == inode
                assert source_identity == [
                    (p.stat().st_ino, hashlib.sha256(p.read_bytes()).hexdigest())
                    for p in (root / "record.py", root / "report.json")
                ]
                assert (root / ".release.jsonl").read_bytes() == output
                print("POST_ARTIFACT_GIT_AND_TEST_OK", flush=True)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(exercise())
    finally:
        runner.close()
        release_run(profile.state_root)
