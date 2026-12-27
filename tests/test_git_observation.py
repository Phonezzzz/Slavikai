from __future__ import annotations

import base64
import json
import os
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
    # Fixture creation must not start detached maintenance, whose transient
    # lock is correctly rejected by the production snapshot guard.
    return subprocess.check_output(
        ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-C", str(root), *args],
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"},
        stderr=subprocess.DEVNULL,
    )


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
        from core.managed_workspace import _snapshot_sha256

        def mutate(operation, **kwargs):
            current = WorkspaceAccess(
                workspace, "git-observation-e2e", "test", executor.environment_revision
            ).bind()
            snapshot = workspace.capture(current, limits=executor.limits)
            result = executor.mutate_git(
                current,
                snapshot_sha256=_snapshot_sha256(snapshot),
                operation=operation,
                timeout=30,
                **kwargs,
            )
            diagnostics = (
                operation,
                result.state,
                result.reason_code,
                result.exit_code,
                result.execution_started,
                result.publication,
                result.cleanup_warning,
                result.container_id is not None,
            )
            assert result.state == "finished", diagnostics
            assert result.exit_code == 0 and result.publication == "published", diagnostics
            assert not result.cleanup_warning, diagnostics
            assert result.changed_paths is not None
            assert all(path.startswith(".git/") for path in result.changed_paths)

        mutate("unstage", paths=["edit.txt"])
        assert not _git(workspace.root, "diff", "--cached", "--name-only")
        mutate("stage", paths=["edit.txt"])
        assert b"edit.txt" in _git(workspace.root, "diff", "--cached", "--name-only")
        mutate("commit", message="Qualified Git fixture")
        assert b"Qualified Git fixture" in _git(workspace.root, "log", "-1", "--format=%s")
        assert (workspace.root / "edit.txt").read_text() == "unstaged\n"
        names = profile.control(["ps", "--all", "--format", "{{.Names}}"]).stdout.decode().split()
        assert not any(name.startswith("slavikai-workspace-") for name in names)
    finally:
        pool.close()
        qualified_e2e_state.release_run(profile.state_root)


def test_git_mutations_publish_only_metadata_and_preserve_file_mode(tmp_path: Path) -> None:
    from core.git_observation_command import git_mutation_command
    from core.git_publication_guard import guard_git_publication, validate_git_snapshot
    from core.managed_workspace import ManagedWorkspace, WorkspaceLimits

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    _repo(owner.root)
    (owner.root / "edit.txt").write_text("changed\n")
    (owner.root / "edit.txt").chmod(0o644)
    limits = WorkspaceLimits(65536, 1048576, 250, 12)

    def publish_git(operation, **kwargs):
        binding = owner.bind(principal_id="alice", session_id="s1")
        snapshot = owner.capture(binding, limits=limits)
        branch = validate_git_snapshot(snapshot)
        stage = owner.stage(snapshot)
        command = list(git_mutation_command(operation, **kwargs))
        command[0] = sys.executable
        command[4] = command[4].replace("/workspace", str(stage.root))
        stage.begin_process()
        result = subprocess.run(command, cwd=stage.root, capture_output=True, check=False)
        assert result.returncode == 0, (operation, result.stderr)
        stage.mark_settled()
        publication = owner.publish_bounded(
            snapshot,
            stage,
            limits=limits,
            output_guard=lambda before, after: guard_git_publication(
                before, after, operation=operation, branch=branch
            ),
        )
        assert all(path.startswith(".git/") for path in publication.changed_paths)
        assert (owner.root / "edit.txt").read_text() == "changed\n"
        assert (owner.root / "edit.txt").stat().st_mode & 0o777 == 0o644

    publish_git("stage", paths=["edit.txt"])
    assert b"edit.txt" in _git(owner.root, "diff", "--cached", "--name-only")
    publish_git("unstage", paths=["edit.txt"])
    assert not _git(owner.root, "diff", "--cached", "--name-only")
    publish_git("stage", all_files=True)
    publish_git("commit", message="Approved message")
    assert b"Approved message" in _git(owner.root, "log", "-1", "--format=%s")
    assert not _git(owner.root, "status", "--porcelain")


def test_git_guard_refuses_non_git_content_and_existing_object_change(tmp_path: Path) -> None:
    from core.git_publication_guard import guard_git_publication, validate_git_snapshot
    from core.managed_workspace import ManagedWorkspace, WorkspaceLimits
    from shared.workspace_binding import WorkspacePublicationScopeExceeded

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    _repo(owner.root)
    limits = WorkspaceLimits(65536, 1048576, 250, 12)
    binding = owner.bind(principal_id="alice", session_id="s1")
    before = owner.capture(binding, limits=limits)
    branch = validate_git_snapshot(before)
    stage = owner.stage(before)
    (stage.root / "edit.txt").write_text("tampered")
    stage.begin_process()
    stage.mark_settled()
    with pytest.raises(WorkspacePublicationScopeExceeded):
        owner.publish_bounded(
            before,
            stage,
            limits=limits,
            output_guard=lambda b, a: guard_git_publication(b, a, operation="stage", branch=branch),
        )
    assert (owner.root / "edit.txt").read_text() == "first\n"


def test_invalid_git_mutation_paths_and_command() -> None:
    from core.git_observation_command import git_mutation_command, is_git_mutation_command

    for paths in (["../outside"], ["/tmp/out"], [".git/config"], ["./.git/config"]):
        with pytest.raises(ValueError):
            git_mutation_command("stage", paths=paths)
    for operation in ("reset", "push", "checkout", "merge"):
        with pytest.raises(ValueError):
            git_mutation_command(operation, all_files=True)
    command = git_mutation_command("stage", paths=["-d.txt", "with spaces.txt"])
    assert is_git_mutation_command(command)
    assert not is_git_mutation_command((*command, "extra"))


def test_git_mutation_ticket_is_scoped_exact_and_consumed_once(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.managed_workspace import ManagedWorkspace, WorkspaceLimits
    from core.workspace_python_execution import WorkspacePythonOutcome
    from server.http.common.workspace_git import GitMutationService

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    _repo(owner.root)
    service = GitMutationService(
        pool=None,
        profile=None,
        limits=WorkspaceLimits(65536, 1048576, 250, 12),
        staging_pool=None,
        max_output_bytes=65536,
    )
    calls = []

    def mutate(binding, **kwargs):
        calls.append((binding, kwargs))
        return WorkspacePythonOutcome("finished", b"ok\n", b"", 0, True, None, "published")

    executor = SimpleNamespace(workspace=owner, environment_revision="env", mutate_git=mutate)
    with patch.object(service, "_executor", return_value=executor):
        ticket = service.prepare(owner.root, "alice", "s1", "i1", "stage", paths=["edit.txt"])
        assert not service.execute(
            ticket, owner.root, "bob", "s1", "i1", "stage", paths=["edit.txt"]
        )[0]
        assert not service.execute(
            ticket, owner.root, "alice", "s1", "i2", "stage", paths=["edit.txt"]
        )[0]
        assert not service.execute(
            ticket, owner.root, "alice", "s1", "i1", "commit", message="different"
        )[0]
        assert service.execute(
            ticket, owner.root, "alice", "s1", "i1", "stage", paths=["edit.txt"]
        )[0]
        assert not service.execute(
            ticket, owner.root, "alice", "s1", "i1", "stage", paths=["edit.txt"]
        )[0]
        assert len(calls) == 1
        assert calls[0][1]["paths"] == ["edit.txt"]
        assert len(calls[0][1]["snapshot_sha256"]) == 64


def test_expected_git_snapshot_and_revision_refused_before_ticket(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from core.managed_workspace import (
        ManagedWorkspace,
        WorkspaceAccess,
        WorkspaceLimits,
        _snapshot_sha256,
    )
    from server.http.common.workspace_git import GitMutationService
    from shared.workspace_binding import WorkspaceConflict

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    _repo(owner.root)
    limits = WorkspaceLimits(65536, 1048576, 250, 12)
    service = GitMutationService(
        pool=None, profile=None, limits=limits, staging_pool=None, max_output_bytes=65536
    )
    executor = SimpleNamespace(workspace=owner, environment_revision="env")
    binding = WorkspaceAccess(owner, "alice", "s1", "env").bind()
    digest = _snapshot_sha256(owner.capture(binding, limits=limits))
    # Direct index modification after observation is detected even if the
    # managed revision has not changed. No ticket may cover the new snapshot.
    (owner.root / "edit.txt").write_text("different\n")
    _git(owner.root, "add", "edit.txt")
    with patch.object(service, "_executor", return_value=executor):
        with pytest.raises(WorkspaceConflict):
            service.prepare(
                owner.root,
                "alice",
                "s1",
                "i1",
                "commit",
                message="old",
                expected_binding=binding,
                expected_snapshot_sha256=digest,
            )
        assert not service._tickets
        current_digest = _snapshot_sha256(owner.capture(binding, limits=limits))
        with owner.mutation(binding):
            pass
        with pytest.raises(WorkspaceConflict):
            service.prepare(
                owner.root,
                "alice",
                "s1",
                "i1",
                "commit",
                message="old",
                expected_binding=binding,
                expected_snapshot_sha256=current_digest,
            )
        assert not service._tickets
        fresh = WorkspaceAccess(owner, "alice", "s1", "env").bind()
        ticket = service.prepare(
            owner.root,
            "alice",
            "s1",
            "i1",
            "commit",
            message="new",
            expected_binding=fresh,
            expected_snapshot_sha256=current_digest,
        )
        assert service._tickets[ticket].snapshot_sha256 == current_digest
