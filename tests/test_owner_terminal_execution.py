from __future__ import annotations

import stat
import subprocess
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.managed_workspace import ManagedWorkspace, WorkspaceAccess, WorkspaceLimits
from core.rootless_podman import RootlessPodmanProfile
from core.workspace_python_execution import (
    RootlessPythonExecutor,
    WorkspacePythonOutcome,
    _AttachedCapture,
)
from shared.models import OwnerTerminalIntent, ToolRequest
from shared.workspace_binding import WorkspaceBinding, WorkspaceUnavailable
from tests import qualified_e2e_state
from tests.test_workspace_process_execution import (
    _executor_fixture,
    _process_e2e_skip_reason,
    _stub_lifecycle,
)
from tools.workspace_tools import WorkspaceTerminalRunTool


def test_owner_terminal_general_argv_requires_exact_trusted_intent():
    binding = WorkspaceBinding("workspace", "principal", "session", "revision", "environment")
    seen = []

    def execute(actual_binding, argv, **kwargs):
        seen.append((actual_binding, argv))
        return WorkspacePythonOutcome(
            "finished",
            b"ok",
            b"",
            0,
            True,
            None,
            "published",
            changed_paths=frozenset({"hello.txt"}),
        )

    tool = WorkspaceTerminalRunTool(
        python_executor=SimpleNamespace(
            profile=object(),
            workspace=object(),
            limits=object(),
            max_output_bytes=1000,
            staging_pool=None,
            execute_owner_command=execute,
        )
    )
    command = "touch 'hello.txt'"
    request = replace(
        ToolRequest("workspace_terminal_run", {"command": command, "cwd_mode": "session_root"}),
        workspace_binding=binding,
    )
    # A model cannot get arbitrary execution by adding a JSON field.
    assert not tool.handle(
        replace(request, args={**request.args, "owner_terminal_intent": True})
    ).ok
    assert seen == []
    authorized = replace(
        request,
        owner_terminal_intent=OwnerTerminalIntent("principal", "session", command, lambda: False),
    )
    result = tool.handle(authorized)
    assert result.ok and result.data["publication"] == "published"
    assert result.data["changed_paths"] == ["hello.txt"]
    assert seen == [(binding, ("touch", "hello.txt"))]
    for altered in (
        replace(authorized, args={"command": "touch other.txt"}),
        replace(authorized, workspace_binding=replace(binding, principal_id="other")),
        replace(authorized, workspace_binding=replace(binding, session_id="other")),
    ):
        assert not tool.handle(altered).ok
    for bad in ("pwd; ls", "echo x | cat", "bash -c pwd", "env bash -c pwd", "/bin/rm -rf x"):
        bad_intent = replace(authorized.owner_terminal_intent, command=bad)
        assert not tool.handle(
            replace(request, args={"command": bad}, owner_terminal_intent=bad_intent)
        ).ok
    assert len(seen) == 1


def test_owner_terminal_no_publication_is_successful_if_exit_zero():
    binding = WorkspaceBinding("workspace", "principal", "session", "revision", "environment")
    command = "pwd"
    outcome = WorkspacePythonOutcome(
        "finished", b"/workspace", b"", 0, True, None, "none", changed_paths=frozenset()
    )
    tool = WorkspaceTerminalRunTool(
        python_executor=SimpleNamespace(
            profile=object(),
            workspace=object(),
            limits=object(),
            max_output_bytes=1000,
            staging_pool=None,
            execute_owner_command=lambda *args, **kwargs: outcome,
        )
    )
    request = replace(
        ToolRequest("workspace_terminal_run", {"command": command, "cwd_mode": "session_root"}),
        workspace_binding=binding,
        owner_terminal_intent=OwnerTerminalIntent("principal", "session", command, lambda: False),
    )
    result = tool.handle(request)
    assert result.ok and result.data["publication"] == "none"
    assert result.data["changed_paths"] == []


@pytest.mark.parametrize(
    "stop,remove,expected",
    [(True, True, "finished"), (False, True, "unknown"), (True, False, "unknown")],
)
def test_owner_terminal_cancellation_never_publishes_and_retains_unknown(
    tmp_path, monkeypatch, stop, remove, expected
):
    workspace, profile, pool, _, _, binding = _executor_fixture(tmp_path, monkeypatch)
    executor = RootlessPythonExecutor(
        profile,
        workspace,
        WorkspaceLimits(1024, 4096, 20, 8),
        1024,
        staging_pool=pool,
    )
    events = _stub_lifecycle(monkeypatch, attached=None, stop=stop, remove=remove)
    monkeypatch.setattr(
        "core.workspace_python_execution._collect",
        lambda *args, **kwargs: _AttachedCapture(
            b"started", b"", None, "workspace_process_cancelled"
        ),
    )
    result = executor.execute_owner_command(
        binding, ("sleep", "10"), timeout=60, cancelled=lambda: False
    )
    assert events["calls"] == ["stop", "remove"]
    assert result.state == expected
    assert result.exit_code is None
    assert result.publication == ("none" if expected == "finished" else "retained")
    assert len(pool.released_unpublished) == (1 if expected == "finished" else 0)


@pytest.mark.skipif(_process_e2e_skip_reason() is not None, reason=_process_e2e_skip_reason() or "")
def test_owner_terminal_real_rootless_publication_and_stop(tmp_path: Path):
    try:
        profile, pool = qualified_e2e_state.qualify_run_with_pool()
    except (WorkspaceUnavailable, OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"rootless Podman qualification unavailable: {exc}")
    try:
        parent = tmp_path / "managed"
        parent.mkdir(mode=0o700)
        workspace = ManagedWorkspace.create(parent, principal_id="e2e")
        executor = RootlessPythonExecutor(
            profile,
            workspace,
            WorkspaceLimits(1024, 65536, 50, 8),
            65536,
            staging_pool=pool,
        )

        def bind():
            return WorkspaceAccess(
                workspace, "e2e", "chat-e2e", executor.environment_revision
            ).bind()

        (workspace.root / ".git").mkdir(mode=0o755)
        (workspace.root / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        (workspace.root / ".git" / "HEAD").chmod(0o644)
        (workspace.root / "existing.txt").write_text("untouched")
        (workspace.root / "existing.txt").chmod(0o640)
        initial = workspace.capture(bind(), limits=executor.limits)
        pwd = executor.execute_owner_command(bind(), ("pwd",), timeout=60, cancelled=lambda: False)
        assert pwd.exit_code == 0 and pwd.stdout.strip() == b"/workspace", pwd
        assert pwd.publication == "none" and not pwd.changed_paths, pwd
        assert workspace.capture(bind(), limits=executor.limits) == initial

        result = executor.execute_owner_command(
            bind(),
            ("python", "-c", "open('terminal-file.txt','w').write('verified')"),
            timeout=60,
            cancelled=lambda: False,
        )
        assert (
            result.state == "finished"
            and result.exit_code == 0
            and result.publication == "published"
        ), result
        assert (workspace.root / "terminal-file.txt").read_text() == "verified"
        assert stat.S_IMODE((workspace.root / ".git").stat().st_mode) == 0o755
        assert stat.S_IMODE((workspace.root / ".git" / "HEAD").stat().st_mode) == 0o644
        assert stat.S_IMODE((workspace.root / "existing.txt").stat().st_mode) == 0o640
        assert stat.S_IMODE((workspace.root / "terminal-file.txt").stat().st_mode) == 0o600
        result = executor.execute_owner_command(
            bind(),
            ("cat", "terminal-file.txt"),
            timeout=60,
            cancelled=lambda: False,
        )
        assert result.exit_code == 0 and result.stdout == b"verified", result
        assert result.publication == "none" and not result.changed_paths, result
        result = executor.execute_owner_command(
            bind(),
            ("python", "-c", "open('/terminal-ro-probe.txt','w').write('x')"),
            timeout=60,
            cancelled=lambda: False,
        )
        assert result.execution_started and result.exit_code != 0
        assert b"Read-only file system" in result.stderr
        token = threading.Event()
        timer = threading.Timer(5, token.set)
        timer.start()
        try:
            stopped = executor.execute_owner_command(
                bind(),
                (
                    "python",
                    "-u",
                    "-c",
                    "import time;print('ready');"
                    "open('cancelled.txt','w').write('never publish');time.sleep(30)",
                ),
                timeout=60,
                cancelled=token.is_set,
            )
        finally:
            timer.cancel()
        assert stopped.reason_code == "workspace_process_cancelled", stopped
        assert stopped.state == "finished" and stopped.publication == "none", stopped
        assert b"ready" in stopped.stdout
        assert not (workspace.root / "cancelled.txt").exists()
        assert not pool.principal_blocked("e2e")
    finally:
        try:
            pool.close()
        finally:
            qualified_e2e_state.release_run(profile.state_root)


def test_owner_terminal_confirmed_exit_publishes_staged_file(tmp_path, monkeypatch):
    from tests.test_workspace_process_execution import _fake_create

    workspace, profile, pool, _, _, binding = _executor_fixture(tmp_path, monkeypatch)
    (workspace.root / "sub").chmod(0o700)  # canonical private directory mode
    executor = RootlessPythonExecutor(
        profile,
        workspace,
        WorkspaceLimits(1024, 4096, 20, 8),
        1024,
        staging_pool=pool,
    )
    events = _stub_lifecycle(monkeypatch, attached=None, finished_exit=0)
    staged = []

    def create(*args, **kwargs):
        prepared = _fake_create(*args, **kwargs)
        staged.append(prepared.stage.root)
        return prepared

    def collect(*args, **kwargs):
        (staged[0] / "made.txt").write_text("bounded result")
        return _AttachedCapture(b"created", b"", 0, None)

    monkeypatch.setattr(RootlessPodmanProfile, "create_process_container", create)
    monkeypatch.setattr("core.workspace_python_execution._collect", collect)
    monkeypatch.setattr(type(pool), "release", lambda *args: None, raising=False)
    result = executor.execute_owner_command(
        binding, ("touch", "made.txt"), timeout=60, cancelled=lambda: False
    )
    assert events["calls"] == ["remove"]
    assert result.state == "finished" and result.exit_code == 0
    assert result.publication == "published"
    assert result.changed_paths == frozenset({"made.txt"})
    assert (workspace.root / "made.txt").read_text() == "bounded result"


def test_final_publication_guard_refuses_without_exchange(tmp_path):
    from core.workspace_python_execution import OwnerCommandCancelled

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="owner")
    (workspace.root / "before.txt").write_text("before")
    binding = workspace.bind(principal_id="owner", session_id="session")
    limits = WorkspaceLimits(1024, 4096, 20, 8)
    snapshot = workspace.capture(binding, limits=limits)
    stage = workspace.stage(snapshot)
    stage.begin_process()
    (stage.root / "before.txt").write_text("after")
    stage.mark_settled()

    def cancel():
        raise OwnerCommandCancelled("cancelled just before exchange")

    with pytest.raises(OwnerCommandCancelled):
        workspace.publish_bounded(snapshot, stage, limits=limits, pre_exchange_guard=cancel)
    assert (workspace.root / "before.txt").read_text() == "before"
    assert workspace.capture(binding, limits=limits) == snapshot
    assert stage._state == "settled"
    assert sorted(parent.iterdir()) == sorted([workspace.root, stage.root])


def test_owner_terminal_noop_keeps_source_identity_and_modes(tmp_path, monkeypatch):
    workspace, profile, pool, _, _, binding = _executor_fixture(tmp_path, monkeypatch)
    (workspace.root / "sub").chmod(0o755)
    (workspace.root / "sub" / "mode.txt").write_text("original")
    (workspace.root / "sub" / "mode.txt").chmod(0o640)
    executor = RootlessPythonExecutor(
        profile, workspace, WorkspaceLimits(1024, 4096, 20, 8), 1024, staging_pool=pool
    )
    before = workspace.capture(binding, limits=executor.limits)
    _stub_lifecycle(monkeypatch, attached=None, finished_exit=0)
    monkeypatch.setattr(
        "core.workspace_python_execution._collect",
        lambda *args, **kwargs: _AttachedCapture(b"/workspace", b"", 0, None),
    )
    monkeypatch.setattr(type(pool), "release", lambda *args: None, raising=False)
    result = executor.execute_owner_command(binding, ("pwd",), timeout=60, cancelled=lambda: False)
    assert result.state == "finished" and result.exit_code == 0
    assert result.publication == "none" and not result.changed_paths
    assert workspace.capture(binding, limits=executor.limits) == before


def test_owner_terminal_changed_content_keeps_modes_and_explicit_executable(tmp_path, monkeypatch):
    from tests.test_workspace_process_execution import _fake_create

    workspace, profile, pool, _, _, binding = _executor_fixture(tmp_path, monkeypatch)
    (workspace.root / "sub").chmod(0o755)
    for name in ("unchanged", "changed", "executable"):
        f = workspace.root / "sub" / name
        f.write_text("before")
        f.chmod(0o644)
    executor = RootlessPythonExecutor(
        profile, workspace, WorkspaceLimits(1024, 4096, 20, 8), 1024, staging_pool=pool
    )
    _stub_lifecycle(monkeypatch, attached=None, finished_exit=0)
    staged = []

    def create(*args, **kwargs):
        prepared = _fake_create(*args, **kwargs)
        staged.append(prepared.stage.root)
        return prepared

    def collect(*args, **kwargs):
        (staged[0] / "sub" / "changed").write_text("after")
        (staged[0] / "sub" / "executable").chmod(0o755)
        (staged[0] / "new").write_text("new")
        return _AttachedCapture(b"created", b"", 0, None)

    monkeypatch.setattr(RootlessPodmanProfile, "create_process_container", create)
    monkeypatch.setattr("core.workspace_python_execution._collect", collect)
    monkeypatch.setattr(type(pool), "release", lambda *args: None, raising=False)
    result = executor.execute_owner_command(
        binding, ("python", "-c", "pass"), timeout=60, cancelled=lambda: False
    )
    assert result.publication == "published"
    assert result.changed_paths == frozenset({"sub/changed", "sub/executable", "new"})
    assert (workspace.root / "sub" / "changed").read_text() == "after"
    assert stat.S_IMODE((workspace.root / "sub").stat().st_mode) == 0o755
    assert stat.S_IMODE((workspace.root / "sub" / "unchanged").stat().st_mode) == 0o644
    assert stat.S_IMODE((workspace.root / "sub" / "changed").stat().st_mode) == 0o644
    assert stat.S_IMODE((workspace.root / "sub" / "executable").stat().st_mode) == 0o744
    assert stat.S_IMODE((workspace.root / "new").stat().st_mode) == 0o600
