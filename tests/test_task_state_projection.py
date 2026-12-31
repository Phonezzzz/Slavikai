"""TaskRun projection in durable run state: goal, bounds, stages and revision.

Storage and reading only. Nothing here dispatches tools, replays effects or
changes runtime authority; plan data stays data and never becomes a new user
instruction. The projection keeps a compact summary; the original task stays
in the canonical task revision.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.task_run_storage import (
    RunConflictError,
    TaskRunStore,
    TaskStateContractChangeRefusedError,
    TaskStateStaleRevisionError,
)
from llm.history_compaction import compact_history
from shared.models import LLMMessage
from shared.task_run import (
    RunScope,
    RunStateCorruptError,
    TaskGoalSource,
    TaskRun,
    TaskStage,
    TaskStageStatus,
    TaskStateProjection,
    TaskUpdateSource,
    task_original_ref,
)

SCOPE = RunScope("owner@example.com", "session-1")
FINGERPRINT = "a" * 64
GOAL = "Project task state durably"


def _store(path: Path) -> TaskRunStore:
    return TaskRunStore(path)


def _admit(store: TaskRunStore, *, goal: str = GOAL) -> TaskRun:
    return store.admit(
        SCOPE,
        request_key="request-1",
        goal=goal,
        mode="act",
        request_fingerprint=FINGERPRINT,
    )


def _ref(run: TaskRun) -> str:
    return task_original_ref(run.task_id, run.task_revision)


def _projection(
    revision: int,
    *,
    goal: str = "Short task summary",
    goal_source: TaskGoalSource = TaskGoalSource.TASK_REVISION,
    criteria: tuple[str, ...] = ("projection reads back after reload",),
    constraints: tuple[str, ...] = ("no network",),
    stages: tuple[TaskStage, ...] = (
        TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
        TaskStage("s2", "Run tests", TaskStageStatus.PENDING),
    ),
    original_ref: str = "task:placeholder@1",
) -> TaskStateProjection:
    return TaskStateProjection(
        revision=revision,
        goal=goal,
        goal_source=goal_source,
        criteria=criteria,
        constraints=constraints,
        stages=stages,
        original_ref=original_ref,
    )


def _record(
    store: TaskRunStore,
    run_id: str,
    state: TaskStateProjection,
    *,
    expected_revision: int,
    update_source: TaskUpdateSource = TaskUpdateSource.RUNTIME,
) -> int:
    return store.record_task_state(
        SCOPE,
        run_id,
        state,
        expected_revision=expected_revision,
        update_source=update_source,
    )


def test_projection_survives_reload_and_history_compaction(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    first = _projection(1, original_ref=_ref(run))
    assert _record(store, run.task_run_id, first, expected_revision=0) == 1

    history = [
        LLMMessage(role="system", content="policy " * 20),
        LLMMessage(role="user", content=GOAL),
        LLMMessage(role="assistant", content="work " * 200),
        LLMMessage(role="assistant", content="recent step"),
    ]
    compacted = compact_history(history, budget_chars=400, preserve_indices=[0, 1])
    assert compacted.report.compacted is True
    assert compacted.report.dropped_count >= 1
    assert None in compacted.kept_positions
    assert any(message.content.startswith("work ") for message in compacted.messages) is False

    restarted = _store(path)
    stored = restarted.run_state(SCOPE, run.task_run_id).task_state
    assert stored == first
    assert stored is not None
    assert stored.goal_source is TaskGoalSource.TASK_REVISION
    assert stored.original_ref == _ref(run)

    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 1
        with pytest.raises(sqlite3.DatabaseError, match="immutable run state"):
            conn.execute("UPDATE run_state_records SET payload = '{}' WHERE kind = 'task_state'")


def test_stale_update_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    _record(store, run.task_run_id, _projection(1, original_ref=_ref(run)), expected_revision=0)

    with pytest.raises(TaskStateStaleRevisionError):
        _record(
            store,
            run.task_run_id,
            _projection(2, original_ref=_ref(run)),
            expected_revision=0,
        )

    advanced = _projection(
        2,
        original_ref=_ref(run),
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.IN_PROGRESS),
        ),
    )
    assert _record(store, run.task_run_id, advanced, expected_revision=1) == 2

    # A second writer that read revision 1 loses its compare-and-swap.
    with pytest.raises(TaskStateStaleRevisionError):
        _record(
            store,
            run.task_run_id,
            _projection(2, original_ref=_ref(run)),
            expected_revision=1,
        )

    with pytest.raises(RunConflictError, match="revision must equal"):
        _record(
            store,
            run.task_run_id,
            _projection(4, original_ref=_ref(run)),
            expected_revision=2,
        )

    restarted = _store(path)
    assert restarted.run_state(SCOPE, run.task_run_id).task_state == advanced
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 2


def test_terminal_stages_cannot_be_removed_or_reopened(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    ref = _ref(run)
    _record(store, run.task_run_id, _projection(1, original_ref=ref), expected_revision=0)

    terminal = _projection(
        2,
        original_ref=ref,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.PENDING),
        ),
    )
    assert _record(store, run.task_run_id, terminal, expected_revision=1) == 2

    reopen = _projection(
        3,
        original_ref=ref,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.PENDING),
        ),
    )
    with pytest.raises(RunConflictError, match="terminal stage"):
        _record(store, run.task_run_id, reopen, expected_revision=2)

    remove = _projection(
        3,
        original_ref=ref,
        stages=(TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),),
    )
    with pytest.raises(RunConflictError, match="terminal stage"):
        _record(store, run.task_run_id, remove, expected_revision=2)

    rename = _projection(
        3,
        original_ref=ref,
        stages=(
            TaskStage("s1", "Renamed", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.PENDING),
        ),
    )
    with pytest.raises(RunConflictError, match="terminal stage"):
        _record(store, run.task_run_id, rename, expected_revision=2)

    valid = _projection(
        3,
        original_ref=ref,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.IN_PROGRESS),
            TaskStage("s4", "Follow-up", TaskStageStatus.PENDING),
        ),
    )
    assert _record(store, run.task_run_id, valid, expected_revision=2) == 3
    restarted = _store(path)
    stored = restarted.run_state(SCOPE, run.task_run_id).task_state
    assert stored == valid
    assert [stage.status for stage in stored.stages] == [
        TaskStageStatus.COMPLETED,
        TaskStageStatus.CANCELLED,
        TaskStageStatus.IN_PROGRESS,
        TaskStageStatus.PENDING,
    ]


def test_plan_and_runtime_cannot_change_criteria_constraints_or_source(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    ref = _ref(run)
    first = _projection(1, original_ref=ref)
    _record(store, run.task_run_id, first, expected_revision=0)

    stage_only = (TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),)
    attempts = [
        _projection(2, original_ref=ref, goal="Changed goal", stages=stage_only),
        _projection(2, original_ref=ref, criteria=("changed criterion",), stages=stage_only),
        _projection(2, original_ref=ref, constraints=("changed constraint",), stages=stage_only),
        _projection(
            2,
            original_ref=ref,
            goal_source=TaskGoalSource.CONFIRMED_REVISION,
            stages=stage_only,
        ),
    ]
    for source in (TaskUpdateSource.PLAN, TaskUpdateSource.RUNTIME):
        for attempt in attempts:
            with pytest.raises(TaskStateContractChangeRefusedError):
                _record(
                    store,
                    run.task_run_id,
                    attempt,
                    expected_revision=1,
                    update_source=source,
                )

    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 1

    valid = _projection(2, original_ref=ref, stages=stage_only)
    assert _record(store, run.task_run_id, valid, expected_revision=1) == 2
    assert _store(path).run_state(SCOPE, run.task_run_id).task_state == valid


def test_invalid_source_value_is_refused() -> None:
    with pytest.raises(ValueError):
        TaskGoalSource("owner")
    with pytest.raises(RunStateCorruptError):
        _projection(1, goal_source="owner")  # type: ignore[arg-type]


def test_original_ref_must_bind_the_source_task_revision(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)

    with pytest.raises(TaskStateContractChangeRefusedError, match="original_ref"):
        _record(
            store,
            run.task_run_id,
            _projection(1, original_ref="task:some-other-task@7"),
            expected_revision=0,
        )

    ref = _ref(run)
    _record(store, run.task_run_id, _projection(1, original_ref=ref), expected_revision=0)
    with pytest.raises(TaskStateContractChangeRefusedError, match="original_ref"):
        _record(
            store,
            run.task_run_id,
            _projection(2, original_ref="task:rewritten@1"),
            expected_revision=1,
        )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 1


def test_confirmed_revision_changes_contract_fields(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    ref = _ref(run)
    _record(store, run.task_run_id, _projection(1, original_ref=ref), expected_revision=0)

    changed = _projection(
        2,
        goal="Confirmed goal",
        goal_source=TaskGoalSource.CONFIRMED_REVISION,
        criteria=("confirmed criterion",),
        constraints=("confirmed constraint",),
        original_ref=ref,
    )
    assert (
        store.record_confirmed_task_state(
            SCOPE,
            run.task_run_id,
            changed,
            expected_revision=1,
        )
        == 2
    )

    restarted = _store(path)
    stored = restarted.run_state(SCOPE, run.task_run_id).task_state
    assert stored == changed
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM task_revisions").fetchone()[0] == 1
        assert conn.execute("SELECT goal FROM task_revisions").fetchone()[0] == GOAL

    # A normal update keeps the confirmed contract and can still move stages.
    next_stage = _projection(
        3,
        goal="Confirmed goal",
        goal_source=TaskGoalSource.CONFIRMED_REVISION,
        criteria=("confirmed criterion",),
        constraints=("confirmed constraint",),
        original_ref=ref,
        stages=(TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),),
    )
    assert _record(restarted, run.task_run_id, next_stage, expected_revision=2) == 3

    # A confirmed update without the confirmed source marker is refused.
    unmarked = _projection(
        4,
        original_ref=ref,
        stages=(TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),),
    )
    with pytest.raises(TaskStateContractChangeRefusedError):
        restarted.record_confirmed_task_state(
            SCOPE, run.task_run_id, unmarked, expected_revision=3
        )


def test_plan_data_is_not_a_new_user_task(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    ref = _ref(run)
    _record(store, run.task_run_id, _projection(1, original_ref=ref), expected_revision=0)
    run_before = store.get(SCOPE, run.task_run_id)
    events_before = store.events(SCOPE, run.task_run_id)

    planned = _projection(
        2,
        original_ref=ref,
        stages=(TaskStage("p1", "Plan step", TaskStageStatus.PENDING),),
    )
    assert _record(
        store,
        run.task_run_id,
        planned,
        expected_revision=1,
        update_source=TaskUpdateSource.PLAN,
    ) == 2

    restarted = _store(path)
    assert restarted.get(SCOPE, run.task_run_id) == run_before
    assert restarted.events(SCOPE, run.task_run_id) == events_before
    stored = restarted.run_state(SCOPE, run.task_run_id).task_state
    assert stored == planned
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM task_runs").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM task_revisions").fetchone()[0] == 1
        assert conn.execute("SELECT goal FROM task_revisions").fetchone()[0] == GOAL


def test_long_original_task_uses_a_short_projection_summary(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    long_goal = "long task instruction " * 250
    assert len(long_goal) > 2048
    run = _admit(store, goal=long_goal)
    ref = _ref(run)
    summary = "Compact summary of a long task"
    first = _projection(1, goal=summary, original_ref=ref)
    assert _record(store, run.task_run_id, first, expected_revision=0) == 1

    restarted = _store(path)
    stored = restarted.run_state(SCOPE, run.task_run_id).task_state
    assert stored is not None
    assert stored.goal == summary
    assert len(stored.goal) <= 2048
    assert stored.original_ref == ref
    with sqlite3.connect(path) as conn:
        original = conn.execute("SELECT goal FROM task_revisions").fetchone()[0]
    assert original == long_goal
    assert len(original) > 2048


def test_foreign_scope_cannot_read_or_write_task_state(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    ref = _ref(run)
    _record(store, run.task_run_id, _projection(1, original_ref=ref), expected_revision=0)
    other = RunScope("other@example.com", "session-1")
    with pytest.raises(LookupError):
        store.run_state(other, run.task_run_id)
    with pytest.raises(LookupError):
        store.record_task_state(
            other,
            run.task_run_id,
            _projection(2, original_ref=ref),
            expected_revision=1,
            update_source=TaskUpdateSource.RUNTIME,
        )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 1


def test_corrupted_task_state_record_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    _record(store, run.task_run_id, _projection(1, original_ref=_ref(run)), expected_revision=0)
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TRIGGER immutable_run_state_update")
        conn.execute(
            "UPDATE run_state_records SET payload = '{\"broken\":true}' "
            "WHERE kind = 'task_state'"
        )
        conn.execute(
            "CREATE TRIGGER immutable_run_state_update BEFORE UPDATE ON run_state_records "
            "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
        )
        conn.commit()
    with pytest.raises(RunStateCorruptError):
        _store(path).run_state(SCOPE, run.task_run_id)


def test_projection_validation_refuses_bad_shapes() -> None:
    with pytest.raises(RunStateCorruptError):
        _projection(0)
    with pytest.raises(RunStateCorruptError):
        _projection(1, goal="")
    with pytest.raises(RunStateCorruptError):
        _projection(
            1,
            stages=(
                TaskStage("dup", "One", TaskStageStatus.PENDING),
                TaskStage("dup", "Two", TaskStageStatus.PENDING),
            ),
        )
    with pytest.raises(RunStateCorruptError):
        TaskStage("s1", "Bad status", "done")  # type: ignore[arg-type]
    with pytest.raises(RunStateCorruptError):
        _projection(1, goal="x" * 2049)
    with pytest.raises(RunStateCorruptError):
        _projection(1, original_ref="")


def _downgrade_run_state_to_v11(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TRIGGER immutable_run_state_update")
        conn.execute("DROP TRIGGER immutable_run_state_delete")
        conn.execute("ALTER TABLE run_state_records RENAME TO run_state_records_v12")
        conn.execute(
            """CREATE TABLE run_state_records (
                task_run_id TEXT NOT NULL REFERENCES task_runs(task_run_id),
                kind TEXT NOT NULL CHECK (
                    kind IN (
                        'policy','continuation','postconditions','approvals',
                        'processes','outcome'
                    )
                ),
                version INTEGER NOT NULL CHECK (version >= 1),
                schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
                payload TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (task_run_id, kind, version)
            )"""
        )
        conn.execute(
            "INSERT INTO run_state_records "
            "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
            "SELECT task_run_id, kind, version, schema_version, payload, payload_sha256, "
            "created_at FROM run_state_records_v12"
        )
        conn.execute("DROP TABLE run_state_records_v12")
        conn.execute(
            "CREATE TRIGGER immutable_run_state_update BEFORE UPDATE ON run_state_records "
            "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
        )
        conn.execute(
            "CREATE TRIGGER immutable_run_state_delete BEFORE DELETE ON run_state_records "
            "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
        )
        conn.execute("PRAGMA user_version = 11")
        conn.commit()


def test_v11_store_upgrades_to_v12_and_keeps_records(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admit(store)
    store.record_approvals(SCOPE, run.task_run_id, ())
    _downgrade_run_state_to_v11(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 11

    upgraded = _store(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 12
        assert (
            conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='trigger' "
                "AND name LIKE 'immutable_run_state%'"
            ).fetchone()[0]
            == 2
        )
    assert upgraded.get(SCOPE, run.task_run_id).task_run_id == run.task_run_id
    assert upgraded.run_state(SCOPE, run.task_run_id).task_state is None
    first = _projection(1, original_ref=_ref(run))
    assert _record(upgraded, run.task_run_id, first, expected_revision=0) == 1

    again = _store(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 12
    assert again.run_state(SCOPE, run.task_run_id).task_state == first
