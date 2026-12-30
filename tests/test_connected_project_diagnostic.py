from types import SimpleNamespace

import pytest

from core.managed_workspace import WorkspaceLimits
from core.workspace_python_execution import WorkspacePythonOutcome
from executor.files import root_identity
from executor.processes import ProjectedWorkspace, QualifiedRunner
from host_bridge.fs import CancelToken
from shared.executor_protocol import ExecutorBinding, Operation

LIMITS = WorkspaceLimits(8192, 65536, 100, 8)


def _runner(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "cli.py").write_text("print('synthetic')")
    (root / "report.py").write_text("print('synthetic')")
    workspace = ProjectedWorkspace(
        root,
        principal_id="owner",
        identity=root_identity(root),
        parent_identity=root_identity(tmp_path),
        for_git=False,
    )
    runner = object.__new__(QualifiedRunner)
    runner.root = root
    runner.principal_id = "owner"
    runner.root_inode = root_identity(root)
    runner.parent_inode = root_identity(tmp_path)
    runner.limits = LIMITS
    runner.max_output_bytes = 4096
    runner.artifact = None
    runner.declared_output = None
    runner.workspace = workspace
    runner.staging_pool = SimpleNamespace(execution_revision="revision")
    calls = []

    def admit(bounded, argv, **kwargs):
        calls.append((argv, kwargs))
        return object()

    runner.profile = SimpleNamespace(create_process_container=admit)
    runner.available = lambda: True

    def simulate(self, binding, *, timeout, capture, admit, publish, validate, cancelled):
        assert timeout == 20 and capture is None and not publish and not cancelled()
        snapshot = workspace.capture(binding, limits=LIMITS)
        try:
            validate(snapshot)
        except ValueError:
            return WorkspacePythonOutcome(
                "unavailable", b"", b"", None, False, "fixture_refusal", "none"
            )
        admit(snapshot, object())
        return WorkspacePythonOutcome("finished", b"synthetic stdout", b"", 0, True, None, "none")

    monkeypatch.setattr("executor.processes._IsolatedRunner._execute_isolated", simulate)
    return runner, calls


def _execute(runner, command):
    binding = ExecutorBinding("owner", "project", "host", "gen", 1, "root")
    return runner.execute(
        Operation(binding, "run", "operation", "workspace_terminal_run", {"command": command}),
        CancelToken(),
    )


@pytest.mark.parametrize(
    "command,argv",
    [
        ("python -m pkg.cli --format json", ("python", "-m", "pkg.cli", "--format", "json")),
        ("python report.py --output=report.json", ("python", "report.py", "--output=report.json")),
    ],
)
def test_project_cli_exact_no_publication(tmp_path, monkeypatch, command, argv):
    runner, calls = _runner(tmp_path, monkeypatch)
    result = _execute(runner, command)
    assert result.ok, result
    assert result.data["publication"] == "none"
    assert result.meta["workspace_changed_paths"] == []
    assert len(calls) == 1
    received, kw = calls[0]
    assert received == argv and kw["engine_timeout_seconds"] == 20
    assert kw["process_profile"].permits(argv)
    assert not kw["process_profile"].permits(("python", "-c", "pass"))


@pytest.mark.parametrize(
    "command",
    [
        "python -c 'print(1)'",
        "python -m pip install thing",
        "python -m os",
        "python -m missing.cli",
        "python -m pkg.cli; touch outside",
        "python -m pkg.cli --file=/etc/passwd",
        "python report.py ../outside",
        "python .hidden.py",
        "python /tmp/report.py",
        "python -m pkg.cli | cat",
        "python -m pkg.cli && cat",
        "python -m pkg.cli --file=~/.ssh",
        "python -I report.py",
        "python pkg/../report.py",
        "python -m pkg",
    ],
)
def test_project_cli_refusals_never_admit(tmp_path, monkeypatch, command):
    runner, calls = _runner(tmp_path, monkeypatch)
    (runner.root / "os.py").write_text("pass")
    (runner.root / "pip.py").write_text("pass")
    result = _execute(runner, command)
    assert not result.ok and result.meta["execution_started"] is False
    assert calls == []


def test_interpreter_compact_flag_never_treated_as_script(tmp_path, monkeypatch):
    runner, calls = _runner(tmp_path, monkeypatch)
    (runner.root / "-cprint.py").write_text("pass")
    assert not _execute(runner, "python -cprint.py").ok
    assert calls == []


def test_project_package_main_and_reserved_script(tmp_path, monkeypatch):
    runner, calls = _runner(tmp_path, monkeypatch)
    (runner.root / "pkg" / "__main__.py").write_text("pass")
    assert _execute(runner, "python -m pkg").ok
    assert _execute(runner, "python -m pkg.__main__").ok
    runner.artifact = SimpleNamespace(script="report.py")
    assert not _execute(runner, "python report.py").ok
    assert not _execute(runner, "python -m report").ok
    (runner.root / "pkg.py").write_text("pass")
    assert not _execute(runner, "python -m pkg").ok
    assert not _execute(runner, "python -m pkg.cli").ok
    assert len(calls) == 2


def test_namespace_without_project_package_init_refused(tmp_path, monkeypatch):
    runner, calls = _runner(tmp_path, monkeypatch)
    (runner.root / "pkg" / "__init__.py").unlink()
    assert not _execute(runner, "python -m pkg.cli").ok
    assert calls == []
