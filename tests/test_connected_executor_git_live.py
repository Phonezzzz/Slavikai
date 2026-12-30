"""Opt-in real Linux rootless + authenticated connected-executor Git lifecycle."""

from __future__ import annotations

import asyncio
import os
import subprocess
import threading
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from core.managed_workspace import WorkspaceLimits
from executor.device import DeviceExecutor
from executor.git_mutation import GitPublicationWorkspace
from executor.processes import QualifiedRunner
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from shared.executor_protocol import ExecutorBinding
from tests.qualified_e2e_state import qualify_run_with_pool, release_run

pytestmark = pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_CONNECTED_GIT_E2E") != "1",
    reason="requires opt-in fresh qualified Linux rootless profile",
)


def _git(root: Path, *args: str) -> str:
    # Test fixture/evidence only, never a remotely requested command.
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
        # External umask 0002 otherwise creates .git mode 0775, which the
        # product correctly refuses for its dedicated mutation root.
        umask=0o077,
    ).stdout.strip()


def test_connected_git_real_auth_stage_commit_stop_and_lost_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    (root / "source.py").write_text("value = 1\n")
    (root / "other.py").write_text("other = 1\n")
    _git(root, "init", "-q")
    _git(root, "config", "--local", "user.name", "S1 Synthetic")
    _git(root, "config", "--local", "user.email", "s1@example.invalid")
    _git(root, "add", "--", "source.py", "other.py")
    _git(root, "commit", "-qm", "Initial synthetic fixture")
    initial = _git(root, "rev-parse", "HEAD")
    root_inode = root.stat().st_ino
    profile, pool = qualify_run_with_pool()
    runner = QualifiedRunner(
        root, "owner", profile, pool, WorkspaceLimits(2_000_000, 8_000_000, 512, 12), 128 * 1024
    )
    private = Ed25519PrivateKey.generate()
    binding = ExecutorBinding("owner", "project", "home", "test-generation", 1, "root-handle")
    state = tmp_path / "device.db"
    device = DeviceExecutor.create(state, private, binding, root, processes=runner)
    registration = DeviceRegistration(
        "home",
        "test-generation",
        device.ledger_id,
        private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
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
        raise AssertionError("device never authenticated")

    async def exercise() -> None:
        router = ConnectedExecutorRouter((binding,), (registration,), server_state, initialize=True)
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            task = await connected(router, str(server.make_url("/executor/v1/connect")), device)
            committed = threading.Event()
            release_ack = threading.Event()
            try:
                assert router.supports(binding, "workspace_git_stage") and router.supports(
                    binding, "workspace_git_commit"
                )

                async def run(id, name, args, run_id="run"):
                    return await router.dispatch(binding, run_id, id, name, args)

                first_status = await run(
                    "status-1", "workspace_terminal_run", {"command": "git status"}
                )
                assert first_status.ok, first_status
                old_digest = first_status.data["git"]["snapshot_sha256"]
                assert first_status.data["git"]["head_oid"] == initial
                assert (
                    await run(
                        "modify", "workspace_write", {"path": "source.py", "content": "value = 2\n"}
                    )
                ).ok
                source_inode = (root / "source.py").stat().st_ino
                stale = await run(
                    "stale",
                    "workspace_git_stage",
                    {"paths": ["source.py"], "expected_snapshot_sha256": old_digest},
                )
                assert not stale.ok and stale.meta["execution_started"] is False
                assert not _git(root, "diff", "--cached", "--name-only")
                status = await run("status-2", "workspace_terminal_run", {"command": "git status"})
                assert status.ok, status
                digest = status.data["git"]["snapshot_sha256"]
                bad = await run(
                    "hidden",
                    "workspace_git_stage",
                    {"paths": [".git/config"], "expected_snapshot_sha256": digest},
                )
                assert not bad.ok and bad.meta["execution_started"] is False
                assert not (await run("read-git", "workspace_read", {"path": ".git/config"})).ok
                assert not (
                    await run(
                        "write-git", "workspace_write", {"path": ".git/index.txt", "content": "bad"}
                    )
                ).ok
                # Real staged Git command reaches publication, then a real STOP
                # closes its final admission gate before the metadata exchange.
                reached = threading.Event()
                release_publish = threading.Event()
                original_publish = GitPublicationWorkspace._publish

                def paused_publish(self, *args, **kwargs):
                    reached.set()
                    assert release_publish.wait(10)
                    return original_publish(self, *args, **kwargs)

                monkeypatch.setattr(GitPublicationWorkspace, "_publish", paused_publish)
                stop_stage = asyncio.create_task(
                    run(
                        "stage-stopped",
                        "workspace_git_stage",
                        {"paths": ["source.py"], "expected_snapshot_sha256": digest},
                        run_id="stop-run",
                    )
                )
                try:
                    assert await asyncio.to_thread(reached.wait, 15)
                    stopping = await router.stop(binding, "stop-run")
                    assert not stopping.ok and stopping.meta["execution_started"] is None
                finally:
                    release_publish.set()
                stopped = await stop_stage
                monkeypatch.setattr(GitPublicationWorkspace, "_publish", original_publish)
                assert not stopped.ok and stopped.meta["execution_started"] is True, stopped
                assert not _git(root, "diff", "--cached", "--name-only")
                assert (await router.stop(binding, "stop-run")).ok
                status_again = await run(
                    "status-3", "workspace_terminal_run", {"command": "git status"}
                )
                assert status_again.ok
                digest = status_again.data["git"]["snapshot_sha256"]
                exact_stage = {"paths": ["source.py"], "expected_snapshot_sha256": digest}
                staged = await run("stage", "workspace_git_stage", exact_stage)
                assert staged.ok and staged.data["publication"] == "git_metadata_only", staged
                assert staged.meta["workspace_changed_paths"] == []
                assert _git(root, "diff", "--cached", "--name-only") == "source.py"
                assert _git(root, "rev-parse", "HEAD") == initial
                assert (
                    root.stat().st_ino == root_inode
                    and (root / "source.py").stat().st_ino == source_inode
                )
                metadata_inode = (root / ".git").stat().st_ino
                duplicate = await run("stage", "workspace_git_stage", exact_stage)
                assert duplicate == staged and (root / ".git").stat().st_ino == metadata_inode
                digest = staged.data["git"]["snapshot_sha256"]
                wrong_set = await run(
                    "commit-wrong",
                    "workspace_git_commit",
                    {"paths": ["other.py"], "message": "wrong", "expected_snapshot_sha256": digest},
                )
                assert not wrong_set.ok and wrong_set.meta["execution_started"] is False, wrong_set
                assert _git(root, "rev-list", "--count", "HEAD") == "1"
                # Drop the authenticated socket only after real Git commit and
                # durable device receipt; fresh control plane must query it.
                original_execute = device.execute

                def pause_after_commit(operation, connection=None):
                    answer = original_execute(operation, connection)
                    if operation.operation_id == "commit-lost":
                        assert answer.ok and answer.data["publication"] == "git_metadata_only", (
                            answer
                        )
                        committed.set()
                        assert release_ack.wait(10)
                    return answer

                device.execute = pause_after_commit
                call = asyncio.create_task(
                    run(
                        "commit-lost",
                        "workspace_git_commit",
                        {
                            "paths": ["source.py"],
                            "message": "S1 verified commit",
                            "expected_snapshot_sha256": digest,
                        },
                    )
                )
                assert await asyncio.to_thread(committed.wait, 25), "real commit did not settle"
                assert _git(root, "rev-list", "--count", "HEAD") == "2"
                await router._links[binding.digest].ws.close()
                lost = await call
                assert not lost.ok and lost.meta["execution_started"] is None
                release_ack.set()
                await asyncio.wait_for(task, 10)
            finally:
                release_ack.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        fresh_router = ConnectedExecutorRouter((binding,), (registration,), server_state)
        fresh_app = web.Application()
        fresh_router.register_routes(fresh_app)
        reopened = DeviceExecutor(
            state, private, binding, root, device.ledger_id, create=False, processes=runner
        )
        async with TestServer(fresh_app) as second_server:
            task = await connected(
                fresh_router, str(second_server.make_url("/executor/v1/connect")), reopened
            )
            try:
                receipt = await fresh_router.lookup_receipt(binding, "run", "commit-lost")
                assert receipt.ok and receipt.data["publication"] == "git_metadata_only", receipt
                assert receipt.meta["workspace_changed_paths"] == []
                assert receipt.data["git"]["head_oid"] == _git(root, "rev-parse", "HEAD")
                assert _git(root, "rev-list", "--count", "HEAD") == "2"
                assert _git(root, "log", "-1", "--format=%s") == "S1 verified commit"
                assert _git(root, "status", "--porcelain") == ""
                assert (
                    root.stat().st_ino == root_inode
                    and (root / "source.py").stat().st_ino == source_inode
                )
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(exercise())
    finally:
        runner.close()
        release_run(profile.state_root)
