from __future__ import annotations

import pytest


def test_staging_limits_have_finite_explicit_individual_and_aggregate_bounds():
    from core.rootless_staging import StagingLimits

    limits = StagingLimits(slot_bytes=2097152, slot_inodes=64, slots=2)
    assert limits.total_bytes == 4194304
    assert limits.total_inodes == 128
    for kwargs in (
        {"slot_bytes": 0, "slot_inodes": 64, "slots": 2},
        {"slot_bytes": 4097, "slot_inodes": 64, "slots": 2},
        {"slot_bytes": 4096, "slot_inodes": True, "slots": 2},
        {"slot_bytes": 4096, "slot_inodes": 64, "slots": 0},
    ):
        with pytest.raises(ValueError):
            StagingLimits(**kwargs)


def test_mount_helper_refuses_initial_host_identity_before_mount_syscalls(tmp_path, monkeypatch):
    from core import rootless_stage_helper

    monkeypatch.setattr("os.geteuid", lambda: 1000)

    def forbidden(*args, **kwargs):
        pytest.fail("host namespace must be rejected before any mount syscall")

    monkeypatch.setattr(rootless_stage_helper.ctypes, "CDLL", forbidden)
    with pytest.raises(ValueError, match="rootless namespaces"):
        rootless_stage_helper.run(
            tmp_path, 4096, 32, 2, 1000, 1000, "mnt:[host]", "user:[host]", "n"
        )


@pytest.mark.parametrize("delivery", ["closed", "broken"])
def test_pool_close_requires_confirmed_cleanup_command(tmp_path, delivery):
    import io
    from types import SimpleNamespace
    from unittest.mock import Mock

    from core.rootless_staging import RootlessStagePool, StagingLimits
    from shared.workspace_binding import WorkspaceUnavailable

    pool = RootlessStagePool(SimpleNamespace(state_root=tmp_path), StagingLimits(4096, 32, 1))
    stream = io.BytesIO()
    if delivery == "closed":
        stream.close()
    else:
        stream = Mock(closed=False, write=Mock(side_effect=BrokenPipeError))
    process = Mock(stdin=stream, stdout=io.BytesIO(), stderr=io.BytesIO(), returncode=0)
    pool._process = process
    with pytest.raises(WorkspaceUnavailable, match="cleanup unavailable"):
        pool.close()


def test_pool_close_confirmed_cleanup_is_idempotent(tmp_path):
    import io
    from types import SimpleNamespace
    from unittest.mock import Mock

    from core.rootless_staging import RootlessStagePool, StagingLimits

    pool = RootlessStagePool(SimpleNamespace(state_root=tmp_path), StagingLimits(4096, 32, 1))
    command = Mock(closed=False)
    process = Mock(stdin=command, stdout=io.BytesIO(), stderr=io.BytesIO(), returncode=0)
    pool._process = process
    pool.close()
    pool.close()
    command.write.assert_called_once_with(b"close\n")
    process.wait.assert_called_once_with(timeout=15)


def test_pool_close_retains_live_allocation_without_requesting_unmount(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from core.rootless_staging import RootlessStagePool, StagingLimits

    pool = RootlessStagePool(SimpleNamespace(state_root=tmp_path), StagingLimits(4096, 32, 1))
    process = Mock()
    pool._process = process
    pool._allocations[tmp_path / "retained-operation"] = None
    pool.close()
    process.stdin.write.assert_not_called()
    process.wait.assert_not_called()


def _bounded_stage_at(directory, state):
    """Stage без реального pool: пригоден только для проверки state-gate."""
    from core.managed_workspace import WorkspaceStage
    from core.rootless_staging import BoundedStage
    from shared.workspace_binding import WorkspaceBinding

    directory.mkdir(parents=True)
    root = directory / "stage"
    root.mkdir()
    binding = WorkspaceBinding("workspace", "alice", "chat", "revision", "environment")
    stage = WorkspaceStage(
        root,
        binding,
        (0, 0),
    )
    if state == "running":
        stage.begin_process()
    elif state != "fresh":
        object.__setattr__(stage, "_state", state)
    info = root.stat()
    return BoundedStage(stage, None, root, root, (info.st_dev, info.st_ino))


def test_release_unstarted_settles_fresh_and_running_stages_only(tmp_path, monkeypatch):
    """E04-T03 §6: предзапусковой отказ оставляет stage в ``fresh``.

    ``mark_settled`` требует ``running``, поэтому прежний путь освобождения
    отказывал на fresh stage, и единственный slot principal оставался занят.
    ``release_unstarted`` урегулирует fresh и running-без-процесса, но не
    состояния с неразрешённым исходом процесса.
    """
    from types import SimpleNamespace

    from core.rootless_staging import RootlessStagePool, StagingLimits

    pool = RootlessStagePool(SimpleNamespace(state_root=tmp_path), StagingLimits(4096, 32, 1))
    seen = []
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda self, bounded: None)
    monkeypatch.setattr(
        RootlessStagePool,
        "_release",
        lambda self, bounded, *, expected_states: seen.append(
            (bounded.stage._state, expected_states)
        ),
    )

    fresh = _bounded_stage_at(tmp_path / "fresh", "fresh")
    pool.release_unstarted(fresh)
    running = _bounded_stage_at(tmp_path / "running", "running")
    pool.release_unstarted(running)

    assert seen == [("fresh", ("fresh", "settled")), ("settled", ("fresh", "settled"))]
    assert running.stage._state == "settled"


def test_release_unstarted_refuses_a_stage_with_an_unresolved_outcome(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.rootless_staging import RootlessStagePool, StagingLimits
    from shared.workspace_binding import WorkspaceUnavailable

    pool = RootlessStagePool(SimpleNamespace(state_root=tmp_path), StagingLimits(4096, 32, 1))
    monkeypatch.setattr(RootlessStagePool, "check_stage", lambda self, bounded: None)
    unknown = _bounded_stage_at(tmp_path / "unknown", "unknown")
    with pytest.raises(WorkspaceUnavailable, match="does not authorize"):
        pool.release_unstarted(unknown)
