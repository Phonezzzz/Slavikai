"""TaskRun projection in durable run state: goal, bounds, stages and revision.

Storage and reading only. Nothing here dispatches tools, replays effects or
changes runtime authority; plan data stays data and never becomes a new user
instruction.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.task_run_storage import (
    RunConflictError,
    TaskRunStore,
    TaskStateGoalChangeRefusedError,
    TaskStateStaleRevisionError,
)
from llm.history_compaction import compact_history
from shared.models import LLMMessage
from shared.task_run import (
    RunScope,
    RunStateCorruptError,
    TaskGoalSource,
    TaskStage,
    TaskStageStatus,
    TaskStateProjection,
    TaskUpdateSource,
)

SCOPE = RunScope("owner@example.com", "session-1")
FINGERPRINT = "a" * 64
GOAL = "Project task state durably"


def _store(path: Path) -> TaskRunStore:
    return TaskRunStore(path)


def _admit(store: TaskRunStore) -> str:
    run = store.admit(
        SCOPE,
        request_key="request-1",
        goal=GOAL,
        mode="act",
        request_fingerprint=FINGERPRINT,
    )
    return run.task_run_id


def _projection(
    revision: int,
    *,
    goal: str = GOAL,
    goal_source: TaskGoalSource = TaskGoalSource.ADMISSION,
    criteria: tuple[str, ...] = ("projection reads back after reload",),
    constraints: tuple[str, ...] = ("no network",),
    stages: tuple[TaskStage, ...] = (
        TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
        TaskStage("s2", "Run tests", TaskStageStatus.PENDING),
    ),
    original_ref: str = "task:request-1",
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
    run_id = _admit(store)
    first = _projection(1, original_ref=f"task:{run_id}@1")
    assert _record(store, run_id, first, expected_revision=0) == 1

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
    stored = restarted.run_state(SCOPE, run_id).task_state
    assert stored == first
    assert stored is not None
    assert stored.goal == GOAL
    assert stored.goal_source is TaskGoalSource.ADMISSION
    assert stored.original_ref == f"task:{run_id}@1"

    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 1
        with pytest.raises(sqlite3.DatabaseError, match="immutable run state"):
            conn.execute("UPDATE run_state_records SET payload = '{}' WHERE kind = 'task_state'")


def test_stale_update_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    _record(store, run_id, _projection(1), expected_revision=0)

    with pytest.raises(TaskStateStaleRevisionError):
        _record(store, run_id, _projection(2), expected_revision=0)

    advanced = _projection(
        2,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.IN_PROGRESS),
        ),
    )
    assert _record(store, run_id, advanced, expected_revision=1) == 2

    # A second writer that read revision 1 loses its compare-and-swap.
    with pytest.raises(TaskStateStaleRevisionError):
        _record(store, run_id, _projection(2), expected_revision=1)

    with pytest.raises(RunConflictError, match="revision must equal"):
        _record(store, run_id, _projection(4), expected_revision=2)

    restarted = _store(path)
    assert restarted.run_state(SCOPE, run_id).task_state == advanced
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 2


def test_terminal_stages_cannot_be_removed_or_reopened(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    _record(store, run_id, _projection(1), expected_revision=0)

    terminal = _projection(
        2,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.PENDING),
        ),
    )
    assert _record(store, run_id, terminal, expected_revision=1) == 2

    reopen = _projection(
        3,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.PENDING),
        ),
    )
    with pytest.raises(RunConflictError, match="terminal stage"):
        _record(store, run_id, reopen, expected_revision=2)

    remove = _projection(
        3,
        stages=(TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),),
    )
    with pytest.raises(RunConflictError, match="terminal stage"):
        _record(store, run_id, remove, expected_revision=2)

    rename = _projection(
        3,
        stages=(
            TaskStage("s1", "Renamed", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.PENDING),
        ),
    )
    with pytest.raises(RunConflictError, match="terminal stage"):
        _record(store, run_id, rename, expected_revision=2)

    valid = _projection(
        3,
        stages=(
            TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
            TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            TaskStage("s3", "Report", TaskStageStatus.IN_PROGRESS),
            TaskStage("s4", "Follow-up", TaskStageStatus.PENDING),
        ),
    )
    assert _record(store, run_id, valid, expected_revision=2) == 3
    restarted = _store(path)
    stored = restarted.run_state(SCOPE, run_id).task_state
    assert stored == valid
    assert [stage.status for stage in stored.stages] == [
        TaskStageStatus.COMPLETED,
        TaskStageStatus.CANCELLED,
        TaskStageStatus.IN_PROGRESS,
        TaskStageStatus.PENDING,
    ]


def test_only_explicit_owner_update_changes_goal(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    _record(store, run_id, _projection(1), expected_revision=0)

    for source in (TaskUpdateSource.PLAN, TaskUpdateSource.RUNTIME):
        with pytest.raises(TaskStateGoalChangeRefusedError):
            _record(
                store,
                run_id,
                _projection(2, goal="Different goal"),
                expected_revision=1,
                update_source=source,
            )

    with pytest.raises(TaskStateGoalChangeRefusedError):
        _record(
            store,
            run_id,
            _projection(2, goal_source=TaskGoalSource.OWNER),
            expected_revision=1,
            update_source=TaskUpdateSource.PLAN,
        )

    with pytest.raises(TaskStateGoalChangeRefusedError):
        _record(
            store,
            run_id,
            _projection(2, goal="Owner goal without owner source"),
            expected_revision=1,
            update_source=TaskUpdateSource.OWNER,
        )

    changed = _projection(
        2,
        goal="Ship projection only",
        goal_source=TaskGoalSource.OWNER,
    )
    assert _record(
        store,
        run_id,
        changed,
        expected_revision=1,
        update_source=TaskUpdateSource.OWNER,
    ) == 2

    restarted = _store(path)
    stored = restarted.run_state(SCOPE, run_id).task_state
    assert stored is not None
    assert stored.goal == "Ship projection only"
    assert stored.goal_source is TaskGoalSource.OWNER
    assert stored.revision == 2
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM task_revisions").fetchone()[0] == 1
        assert conn.execute("SELECT goal FROM task_revisions").fetchone()[0] == GOAL


def test_plan_data_is_not_a_new_user_task(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    _record(store, run_id, _projection(1), expected_revision=0)
    run_before = store.get(SCOPE, run_id)
    events_before = store.events(SCOPE, run_id)

    with pytest.raises(TaskStateGoalChangeRefusedError):
        _record(
            store,
            run_id,
            _projection(2, goal="Plan invented a new instruction"),
            expected_revision=1,
            update_source=TaskUpdateSource.PLAN,
        )

    planned = _projection(
        2,
        criteria=("plan criterion",),
        constraints=("plan constraint",),
        stages=(TaskStage("p1", "Plan step", TaskStageStatus.PENDING),),
    )
    assert _record(
        store,
        run_id,
        planned,
        expected_revision=1,
        update_source=TaskUpdateSource.PLAN,
    ) == 2

    restarted = _store(path)
    assert restarted.get(SCOPE, run_id) == run_before
    assert restarted.events(SCOPE, run_id) == events_before
    stored = restarted.run_state(SCOPE, run_id).task_state
    assert stored == planned
    assert stored.goal == GOAL
    assert stored.goal_source is TaskGoalSource.ADMISSION
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM task_runs").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM task_revisions").fetchone()[0] == 1
        assert conn.execute("SELECT goal FROM task_revisions").fetchone()[0] == GOAL


def test_initial_projection_must_match_the_admitted_goal(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    with pytest.raises(TaskStateGoalChangeRefusedError):
        _record(
            store,
            run_id,
            _projection(1, goal="Not the admitted goal"),
            expected_revision=0,
            update_source=TaskUpdateSource.PLAN,
        )
    assert _store(path).run_state(SCOPE, run_id).task_state is None


def test_foreign_scope_cannot_read_or_write_task_state(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    _record(store, run_id, _projection(1), expected_revision=0)
    other = RunScope("other@example.com", "session-1")
    with pytest.raises(LookupError):
        store.run_state(other, run_id)
    with pytest.raises(LookupError):
        store.record_task_state(
            other,
            run_id,
            _projection(2),
            expected_revision=1,
            update_source=TaskUpdateSource.RUNTIME,
        )
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 1


def test_corrupted_task_state_record_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run_id = _admit(store)
    _record(store, run_id, _projection(1), expected_revision=0)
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
        _store(path).run_state(SCOPE, run_id)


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
    run_id = _admit(store)
    store.record_approvals(
        SCOPE,
        run_id,
        (),
    )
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
    assert upgraded.get(SCOPE, run_id).task_run_id == run_id
    assert upgraded.run_state(SCOPE, run_id).task_state is None
    first = _projection(1)
    assert _record(upgraded, run_id, first, expected_revision=0) == 1

    again = _store(path)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 12
    assert again.run_state(SCOPE, run_id).task_state == first
