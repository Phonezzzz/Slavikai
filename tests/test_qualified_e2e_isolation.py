"""Two E2E runs never share engine state, and cleanup stays inside one run.

DOT finding on #329: the shared root let a cleanup sweep of
``slavikai-workspace-*`` stop a container of a parallel run. The fix gives
every run its own state root (``tests/qualified_e2e_state.py``); these tests
pin that fact without a real engine, so they run in the default gate.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests import qualified_e2e_state


def _fake_shared(tmp_path: Path) -> Path:
    """A shared image cache; no images, only the cache directory layout."""
    shared = tmp_path / "shared"
    (shared / "storage").mkdir(parents=True)
    (shared / "containers.conf").write_text('[engine]\nruntime = "runc"\n')
    return shared


def test_each_run_gets_its_own_container_state(tmp_path: Path) -> None:
    shared = _fake_shared(tmp_path)

    first = qualified_e2e_state.run_state_root(shared, run_id="run-a")
    second = qualified_e2e_state.run_state_root(shared, run_id="run-b")

    assert first != second
    # Each run owns its engine store: nothing is shared with the cache or
    # with the other run, so a foreign write cannot land in this store.
    assert (first / "storage").is_dir() and (second / "storage").is_dir()
    assert not any((first / "storage").iterdir())
    assert not any((second / "storage").iterdir())
    (first / "storage" / "db.sql").write_text("run-a")
    assert not (second / "storage" / "db.sql").exists()
    # Runtime state is private to the run.
    assert (first / "runroot").is_dir() and (second / "runroot").is_dir()
    assert not any((first / "runroot").iterdir())
    # The profile contract needs a private configuration file per run.
    assert (first / "containers.conf").stat().st_mode & 0o777 == 0o600


def test_cleanup_of_one_run_leaves_another_run_alone(tmp_path: Path, monkeypatch) -> None:
    shared = _fake_shared(tmp_path)
    first = qualified_e2e_state.run_state_root(shared, run_id="run-a")
    second = qualified_e2e_state.run_state_root(shared, run_id="run-b")
    (first / "storage" / "db.sql").write_text("run-a")
    foreign = second / "runroot" / "foreign-live.container"
    foreign.write_text("alive")
    own_marker = first / "runroot" / "own.container"
    own_marker.write_text("alive")

    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):  # noqa: ANN001, ANN003, ARG001
        calls.append(list(argv))
        if "ps" in argv:
            # The engine of run A reports only its own containers.
            return subprocess.CompletedProcess(
                argv, 0, stdout=b"slavikai-workspace-aaa\nother-tool\n", stderr=b""
            )
        return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    qualified_e2e_state.release_run(first)

    # Every engine call of the cleanup used run A's own root.
    assert calls, "cleanup must ask its own engine"
    root_flag = calls[0][calls[0].index("--root") + 1]
    assert Path(root_flag) == first / "storage"
    assert all(str(second) not in " ".join(call) for call in calls)
    # Only run A's own container was removed.
    removals = [call[-1] for call in calls if "rm" in call]
    assert removals == ["slavikai-workspace-aaa"]
    # Run A's state is gone; run B and its live container are untouched.
    assert not first.exists()
    assert foreign.read_text() == "alive"


def test_a_failed_run_setup_leaves_no_state_root(tmp_path: Path, monkeypatch) -> None:
    """A refused profile must not leave a multi-gigabyte root behind."""
    shared = _fake_shared(tmp_path)
    (tmp_path / "shared" / "runs").mkdir()

    def fail_pull(root: Path) -> None:
        raise RuntimeError("pull refused")

    monkeypatch.setattr(qualified_e2e_state, "_pull_pinned_images", fail_pull)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b""),
    )

    with pytest.raises(RuntimeError, match="pull refused"):
        qualified_e2e_state.qualify_run(shared, run_id="run-broken")

    assert list((shared / "runs").iterdir()) == []


def test_a_failed_e2e_setup_releases_its_pool_and_root(tmp_path: Path, monkeypatch) -> None:
    """A failure right after the pair appears must not leak either part.

    No engine: a stub state helper hands over a run root and a pool, and the
    workspace creation (the first step after the pair) fails.
    """
    from types import SimpleNamespace

    from tests import test_tool_qualification_e2e as e2e

    root = tmp_path / "run-root"
    root.mkdir()
    closed: list[bool] = []
    released: list[Path] = []

    class FakePool:
        def close(self) -> None:
            closed.append(True)

    class StubState:
        def qualify_run_with_pool(self, *args, **kwargs):  # noqa: ANN002, ANN003, ARG002
            return SimpleNamespace(state_root=root), FakePool()

        def release_run(self, path: Path) -> None:
            released.append(path)

    def fail_create(*args, **kwargs):  # noqa: ANN002, ANN003, ARG001
        raise OSError("skill write refused")

    monkeypatch.setattr(e2e, "_state_helper", lambda: StubState())
    monkeypatch.setattr(e2e, "ManagedWorkspace", SimpleNamespace(create=fail_create))

    with pytest.raises(OSError, match="skill write refused"):
        e2e.test_registered_workspace_run_through_gateway_follows_the_engine(tmp_path)

    assert closed == [True]
    assert released == [root]


def test_release_reports_a_root_it_could_not_remove(tmp_path: Path, monkeypatch) -> None:
    """A stuck delete is an error, never a silent success."""
    shared = _fake_shared(tmp_path)
    root = qualified_e2e_state.run_state_root(shared, run_id="run-stuck")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b""),
    )
    monkeypatch.setattr(qualified_e2e_state.shutil, "rmtree", lambda *a, **k: None)

    with pytest.raises(RuntimeError, match="was not removed"):
        qualified_e2e_state.release_run(root)

    assert root.exists()
