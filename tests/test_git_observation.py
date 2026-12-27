from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from core.git_observation_command import GIT_OBSERVATION_COMMAND, GIT_OBSERVATION_SCRIPT
from core.rootless_podman import RootlessPodmanProfile
from server.http.common.workspace_git import _parse_observation
from shared.workspace_binding import WorkspaceUnavailable


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)


def _repo(root: Path) -> None:
    _git(root, "init", "--initial-branch=main")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "config", "user.email", "fixture@example.test")
    (root / "edit.txt").write_text("first\n")
    _git(root, "add", "edit.txt")
    _git(root, "commit", "-m", "fixture")


def _run_fixture(root: Path) -> subprocess.CompletedProcess[bytes]:
    # The production command has a fixed /workspace mount. Substitute only
    # the test fixture root, never a request parameter, in this local test.
    script = GIT_OBSERVATION_SCRIPT.replace("/workspace", str(root))
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        cwd=root,
        capture_output=True,
        check=False,
    )


def test_git_observation_real_fixture(tmp_path: Path) -> None:
    _repo(tmp_path)
    (tmp_path / "edit.txt").write_text("staged\n")
    _git(tmp_path, "add", "edit.txt")
    (tmp_path / "edit.txt").write_text("unstaged\n")
    (tmp_path / "with spaces.txt").write_text("new\n")
    before = (tmp_path / ".git/index").read_bytes()
    result = _run_fixture(tmp_path)
    assert result.returncode == 0, result.stderr
    status = _parse_observation(result.stdout)
    assert status["branch"] == "main"
    assert status["staged"] == [{"path": "edit.txt", "status": "M"}]
    assert status["unstaged"] == [{"path": "edit.txt", "status": "M"}]
    assert status["untracked"] == [{"path": "with spaces.txt", "status": "?"}]
    assert "+staged" in status["diff"]
    assert "+unstaged" in status["diff"]
    assert status["write_available"] is False
    assert (tmp_path / ".git/index").read_bytes() == before


def test_git_observation_refuses_external_helpers_before_status(tmp_path: Path) -> None:
    _repo(tmp_path)
    marker = tmp_path / "executed"
    _git(tmp_path, "config", "filter.custom.clean", f"touch {marker}")
    (tmp_path / ".gitattributes").write_text("edit.txt filter=custom\n")
    (tmp_path / "edit.txt").write_text("changed\n")
    result = _run_fixture(tmp_path)
    assert result.returncode != 0
    assert not marker.exists()


def test_git_observation_malformed_record_never_clean() -> None:
    payload = {
        "status": base64.b64encode(b"# branch.oid abc\0# branch.head main\0truncated").decode(),
        "staged_diff": "",
        "unstaged_diff": "",
    }
    with pytest.raises(ValueError):
        _parse_observation(json.dumps(payload).encode())


def test_verifier_api_does_not_accept_git_command(tmp_path: Path) -> None:
    profile = RootlessPodmanProfile(tmp_path, 1000, 1000, "test", (), ())
    with patch.object(RootlessPodmanProfile, "_admit", side_effect=AssertionError):
        with pytest.raises(WorkspaceUnavailable, match="allowlisted"):
            profile.create_command_container(None, list(GIT_OBSERVATION_COMMAND))
        with pytest.raises(WorkspaceUnavailable, match="not qualified"):
            profile.create_git_observation_container(None)


def test_observation_executor_validates_snapshot_and_never_publishes(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.managed_workspace import ManagedWorkspace, WorkspaceLimits, WorkspaceSnapshot
    from core.workspace_python_execution import RootlessCommandExecutor

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="s1")
    profile = RootlessPodmanProfile(tmp_path, 1000, 1000, "test", (), (), "command")
    executor = RootlessCommandExecutor(profile, owner, WorkspaceLimits(1024, 4096, 20, 8), 4096)
    marker = object()

    def execute(actual_binding, *, timeout, capture, admit, publish, validate):
        assert actual_binding == binding
        assert capture is None and publish is False
        for paths in ((), (".git", ".git/commondir"), (".git", "nested/.git")):
            with pytest.raises(WorkspaceUnavailable):
                validate(WorkspaceSnapshot(binding, (), paths, ()))
        clean = WorkspaceSnapshot(binding, (), (".git",), ())
        validate(clean)
        assert admit(clean, marker) is marker
        return marker

    with (
        patch.object(RootlessCommandExecutor, "is_available", return_value=True),
        patch.object(
            RootlessCommandExecutor,
            "_runner",
            return_value=SimpleNamespace(_execute_isolated=execute),
        ),
        patch.object(
            RootlessPodmanProfile, "create_git_observation_container", return_value=marker
        ) as admit,
    ):
        assert executor.observe_git(binding, timeout=15) is marker
        admit.assert_called_once_with(marker)


def test_real_qualified_git_observer_opt_in(tmp_path: Path) -> None:
    import os

    from core.managed_workspace import ManagedWorkspace, WorkspaceAccess, WorkspaceLimits
    from core.workspace_python_execution import RootlessCommandExecutor
    from tests import qualified_e2e_state

    if os.environ.get("SLAVIK_RUN_QUALIFIED_VERIFIER_E2E") != "1":
        pytest.skip(
            "qualified Git observer needs opt-in real rootless Podman and pinned command image"
        )
    profile, pool = qualified_e2e_state.qualify_run_with_pool()
    try:
        assert profile.command_revision is not None
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id="git-observation-e2e")
        _repo(workspace.root)
        (workspace.root / "edit.txt").write_text("staged\n")
        _git(workspace.root, "add", "edit.txt")
        (workspace.root / "edit.txt").write_text("unstaged\n")
        before = (workspace.root / ".git/index").read_bytes()
        executor = RootlessCommandExecutor(
            profile, workspace, WorkspaceLimits(65536, 1048576, 250, 12), 65536, pool
        )
        binding = WorkspaceAccess(
            workspace, "git-observation-e2e", "test", executor.environment_revision
        ).bind()
        outcome = executor.observe_git(binding, timeout=30)
        assert outcome.state == "finished"
        assert outcome.exit_code == 0
        assert outcome.publication == "none"
        assert not outcome.cleanup_warning
        observation = _parse_observation(outcome.stdout)
        assert "+staged" in observation["diff"]
        assert "+unstaged" in observation["diff"]
        assert (workspace.root / ".git/index").read_bytes() == before
        names = profile.control(["ps", "--all", "--format", "{{.Names}}"]).stdout.decode().split()
        assert not any(name.startswith("slavikai-workspace-") for name in names)
    finally:
        pool.close()
        qualified_e2e_state.release_run(profile.state_root)
