"""TaskRun task_state writer on the Auto path (S1 writer slice).

The writer runs inside the existing RunOperatingStateRecorder on the Auto frame.
Goal text comes only from the scoped canonical task revision, the compact
projection is an honest excerpt, and criteria/constraints stay empty ("not
extracted") until typed admission exists. Stage updates use the existing CAS
and never change contract fields. Nothing here adds model tools or authority.
"""

from __future__ import annotations

import inspect
import sqlite3
from pathlib import Path

import pytest

from core.auto_preset import AutoPresetRunner
from core.run_state_recorder import RunOperatingStateRecorder
from core.task_run_storage import (
    RunConflictError,
    TaskRevisionStaleError,
    TaskRunStore,
    TaskStateContractChangeRefusedError,
    TaskStateStaleRevisionError,
)
from shared.task_run import (
    TASK_STATE_SCHEMA_VERSION,
    RunScope,
    RunState,
    RunStateCorruptError,
    TaskGoalSource,
    TaskStage,
    TaskStageStatus,
    TaskStateProjection,
    TaskStateProjectionStatus,
    TaskUpdateSource,
    TransitionAuthority,
    canonical_json,
    sha256_hex,
    task_original_ref,
)
from tests.test_run_state_product_path import WriteBrain, _agent, _durable_run

SCOPE = RunScope("owner", "auto-session")


def _admitted_auto(path: Path, goal: str) -> tuple[TaskRunStore, object, RunScope]:
    store = TaskRunStore(path)
    scope = SCOPE
    admitted = store.admit(
        scope,
        request_key="writer-request",
        goal=goal,
        mode="auto",
        request_fingerprint="a" * 64,
    )
    running = store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    from shared.tool_capture import CaptureBinding

    return store, CaptureBinding(store, running), scope


def _insert_revision(
    path: Path,
    task_id: str,
    *,
    revision: int = 2,
    scope: RunScope = SCOPE,
    goal: str = "Clarified goal",
) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO task_revisions (task_id, revision, principal_id, session_id, "
            "request_key, goal, mode, request_fingerprint) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                task_id,
                revision,
                scope.principal_id,
                scope.session_id,
                f"clarification-{revision}",
                goal,
                "auto",
                "b" * 64,
            ),
        )


def _recorder(store: TaskRunStore, binding, *, task_revision: int | None = None):
    return RunOperatingStateRecorder(
        store,
        binding.run.scope,
        binding.run.task_run_id,
        task_id=binding.run.task_id,
        task_revision=binding.run.task_revision if task_revision is None else task_revision,
    )


def _task_state_rows(path: Path) -> int:
    with sqlite3.connect(path) as conn:
        return conn.execute(
            "SELECT count(*) FROM run_state_records WHERE kind = 'task_state'"
        ).fetchone()[0]


def test_auto_path_records_projection_and_reloads(tmp_path: Path) -> None:
    agent = _agent(tmp_path, WriteBrain(), makefile=False)
    store, binding, scope = _durable_run(tmp_path)
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run(
        "write a note", capture_binding=binding
    )
    assert outcome is not None

    restarted = TaskRunStore(store.path)
    state = restarted.run_state(scope, binding.run.task_run_id)
    stored = state.task_state
    assert stored is not None
    assert stored.revision == 1
    assert stored.schema_version == TASK_STATE_SCHEMA_VERSION
    assert stored.goal_source is TaskGoalSource.TASK_REVISION
    assert stored.goal == "write a note"
    assert stored.goal_is_excerpt is True
    assert stored.criteria == ()
    assert stored.constraints == ()
    assert stored.stages == ()
    assert stored.original_ref == task_original_ref(binding.run.task_id, 1)
    assert stored.confirmed_ref is None
    assert _task_state_rows(store.path) == 1

    # The canonical revision keeps the full original goal.
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT goal FROM task_revisions").fetchone()[0] == "write a note"

    # A second fresh store instance reads the same projection after reload.
    assert TaskRunStore(store.path).run_state(scope, binding.run.task_run_id) == state


def test_writer_works_on_a_fresh_store_from_scratch(tmp_path: Path) -> None:
    path = tmp_path / "fresh.db"
    store, binding, scope = _admitted_auto(path, "Fresh task goal")
    recorder = _recorder(store, binding)
    assert recorder.record_task_projection() is True
    # A repeated call for the same canonical revision appends nothing.
    assert recorder.record_task_projection() is False
    assert _task_state_rows(path) == 1
    stored = TaskRunStore(path).run_state(scope, binding.run.task_run_id).task_state
    assert stored is not None
    assert stored.goal == "Fresh task goal"
    assert stored.revision == 1


def test_stale_and_foreign_task_revisions_are_typed_refusals_without_a_row(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stale.db"
    store, binding, scope = _admitted_auto(path, "Original goal")
    run = binding.run

    with pytest.raises(TaskRevisionStaleError):
        store.task_revision_goal(scope, run.task_id, 2)
    with pytest.raises(TaskRevisionStaleError):
        store.task_revision_goal(RunScope("other", "auto-session"), run.task_id, run.task_revision)

    stale_recorder = _recorder(store, binding, task_revision=2)
    with pytest.raises(TaskRevisionStaleError):
        stale_recorder.record_task_projection()
    assert _task_state_rows(path) == 0

    # A projection from revision 1 cannot be silently replaced by revision 2.
    assert _recorder(store, binding).record_task_projection() is True
    _insert_revision(path, run.task_id, revision=2)
    with pytest.raises(TaskStateContractChangeRefusedError):
        _recorder(store, binding, task_revision=2).record_task_projection()
    assert _task_state_rows(path) == 1
    stored = store.run_state(scope, run.task_run_id).task_state
    assert stored is not None
    assert stored.original_ref == task_original_ref(run.task_id, 1)


def test_long_goal_is_an_excerpt_and_the_full_original_stays_intact(tmp_path: Path) -> None:
    long_goal = "long task instruction " * 250
    assert len(long_goal) > 2048
    path = tmp_path / "long.db"
    store, binding, scope = _admitted_auto(path, long_goal)
    assert _recorder(store, binding).record_task_projection() is True

    stored = store.run_state(scope, binding.run.task_run_id).task_state
    assert stored is not None
    assert stored.goal_is_excerpt is True
    assert stored.goal == long_goal.strip()[:2048].rstrip()
    assert len(stored.goal) <= 2048
    assert stored.original_ref == task_original_ref(binding.run.task_id, 1)
    with sqlite3.connect(path) as conn:
        original = conn.execute("SELECT goal FROM task_revisions").fetchone()[0]
    assert original == long_goal
    assert len(original) > 2048
    assert original != stored.goal


def test_auto_path_long_goal_writes_excerpt_and_keeps_original(tmp_path: Path) -> None:
    long_goal = "long auto instruction " * 220
    assert len(long_goal) > 2048
    agent = _agent(tmp_path, WriteBrain(), makefile=False)
    path = tmp_path / "long-auto.db"
    store, binding, scope = _admitted_auto(path, long_goal)
    AutoPresetRunner(agent, workspace_root=tmp_path).run(long_goal, capture_binding=binding)
    restarted = TaskRunStore(path)
    stored = restarted.run_state(scope, binding.run.task_run_id).task_state
    assert stored is not None
    assert stored.goal_is_excerpt is True
    assert stored.goal == long_goal[:2048].rstrip()
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT goal FROM task_revisions").fetchone()[0] == long_goal


def test_empty_criteria_and_constraints_mean_not_extracted(tmp_path: Path) -> None:
    path = tmp_path / "empty.db"
    store, binding, scope = _admitted_auto(path, "Task with no structured bounds")
    assert _recorder(store, binding).record_task_projection() is True
    stored = store.run_state(scope, binding.run.task_run_id).task_state
    assert stored is not None
    assert stored.criteria == ()
    assert stored.constraints == ()
    # Empty tuples are stored as empty lists, not invented text.
    with sqlite3.connect(path) as conn:
        payload = conn.execute(
            "SELECT payload FROM run_state_records WHERE kind='task_state'"
        ).fetchone()[0]
    assert '"criteria":[]' in payload
    assert '"constraints":[]' in payload


def test_writer_stage_updates_use_cas_and_keep_terminal_stages_closed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "stages.db"
    store, binding, scope = _admitted_auto(path, "Stage task")
    recorder = _recorder(store, binding)
    assert recorder.record_task_projection() is True
    initial = store.run_state(scope, binding.run.task_run_id).task_state
    assert initial is not None

    assert (
        recorder.record_task_stages(
            (
                TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
                TaskStage("s2", "Run tests", TaskStageStatus.PENDING),
            )
        )
        == 2
    )
    second = store.run_state(scope, binding.run.task_run_id).task_state
    assert second is not None
    assert second.revision == 2
    assert second.stages == (
        TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
        TaskStage("s2", "Run tests", TaskStageStatus.PENDING),
    )

    assert (
        recorder.record_task_stages(
            (
                TaskStage("s1", "Persist projection", TaskStageStatus.COMPLETED),
                TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            )
        )
        == 3
    )
    # Reopening a terminal stage is refused and writes nothing.
    with pytest.raises(RunConflictError, match="terminal stage"):
        recorder.record_task_stages(
            (
                TaskStage("s1", "Persist projection", TaskStageStatus.IN_PROGRESS),
                TaskStage("s2", "Run tests", TaskStageStatus.CANCELLED),
            )
        )
    assert _task_state_rows(path) == 3

    # The storage CAS refuses an update based on a stale projection revision.
    with pytest.raises(TaskStateStaleRevisionError):
        store.record_task_state(
            scope,
            binding.run.task_run_id,
            second.__class__(
                revision=2,
                goal=second.goal,
                goal_source=second.goal_source,
                criteria=second.criteria,
                constraints=second.constraints,
                stages=second.stages,
                original_ref=second.original_ref,
                goal_is_excerpt=second.goal_is_excerpt,
            ),
            expected_revision=1,
            update_source=TaskUpdateSource.RUNTIME,
        )
    assert _task_state_rows(path) == 3


def test_writer_grants_no_contract_or_new_model_rights(tmp_path: Path) -> None:
    path = tmp_path / "rights.db"
    store, binding, scope = _admitted_auto(path, "Contract stays fixed")
    recorder = _recorder(store, binding)
    assert recorder.record_task_projection() is True
    before = store.run_state(scope, binding.run.task_run_id).task_state
    assert before is not None

    # The writer's only stage method accepts stages and nothing else.
    params = list(inspect.signature(RunOperatingStateRecorder.record_task_stages).parameters)
    assert params == ["self", "stages"]
    assert not hasattr(RunOperatingStateRecorder, "record_confirmed_task_state")

    assert (
        recorder.record_task_stages((TaskStage("s1", "Only stages", TaskStageStatus.PENDING),)) == 2
    )
    after = store.run_state(scope, binding.run.task_run_id).task_state
    assert after is not None
    assert after.goal == before.goal
    assert after.goal_source is before.goal_source
    assert after.criteria == before.criteria
    assert after.constraints == before.constraints
    assert after.original_ref == before.original_ref
    assert after.confirmed_ref is None
    assert after.goal_is_excerpt is before.goal_is_excerpt

    # No runtime row records a confirmed contract change.
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT payload FROM run_state_records WHERE kind='task_state'"
        ).fetchall()
    assert len(rows) == 2
    assert all('"goal_source":"task_revision"' in row[0] for row in rows)
    assert all('"confirmed_ref":null' in row[0] for row in rows)


def test_non_auto_admission_and_bare_recorder_do_not_write_task_state(
    tmp_path: Path,
) -> None:
    for mode, request_key in (("ask", "ask-request"), ("plan", "plan-request")):
        path = tmp_path / f"{mode}.db"
        store = TaskRunStore(path)
        admitted = store.admit(
            SCOPE,
            request_key=request_key,
            goal="Non-auto goal",
            mode=mode,
            request_fingerprint="a" * 64,
        )
        running = store.transition(
            SCOPE,
            admitted.task_run_id,
            expected_version=0,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="started",
        )
        from shared.tool_capture import CaptureBinding

        binding = CaptureBinding(store, running)
        recorder = RunOperatingStateRecorder.from_binding(binding)
        assert recorder is not None
        # Constructing the recorder alone records nothing.
        assert store.run_state(SCOPE, running.task_run_id).task_state is None
        assert _task_state_rows(path) == 0


def _insert_pre_writer_v1_row(path: Path, task_run_id: str, original_ref: str) -> tuple[str, str]:
    payload = canonical_json(
        {
            "schema_version": 1,
            "revision": 1,
            "goal": "Legacy goal",
            "goal_source": "task_revision",
            "criteria": ["legacy criterion"],
            "constraints": [],
            "stages": [{"stage_id": "s1", "title": "Legacy stage", "status": "pending"}],
            "original_ref": original_ref,
            "confirmed_ref": None,
        }
    )
    digest = sha256_hex(payload)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO run_state_records "
            "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
            "VALUES (?, 'task_state', 1, 1, ?, ?, '2026-12-01T00:00:00+00:00')",
            (task_run_id, payload, digest),
        )
    return payload, digest


def test_pre_writer_v1_row_reads_back_and_accepts_stage_cas_append(tmp_path: Path) -> None:
    path = tmp_path / "v1.db"
    store, binding, scope = _admitted_auto(path, "Legacy goal")
    original_ref = task_original_ref(binding.run.task_id, 1)
    raw_payload, digest = _insert_pre_writer_v1_row(path, binding.run.task_run_id, original_ref)

    read = TaskRunStore(path).run_state(scope, binding.run.task_run_id).task_state
    assert read is not None
    assert read.schema_version == 1
    assert read.goal_is_excerpt is False
    assert read.goal == "Legacy goal"
    assert read.criteria == ("legacy criterion",)
    assert read.revision == 1
    with sqlite3.connect(path) as conn:
        assert conn.execute(
            "SELECT payload, payload_sha256 FROM run_state_records WHERE kind='task_state'"
        ).fetchone() == (raw_payload, digest)

    recorder = _recorder(store, binding)
    # The existing projection matches the canonical revision and is not rewritten.
    assert recorder.record_task_projection() is False
    assert recorder.task_projection_status is TaskStateProjectionStatus.AVAILABLE
    assert (
        recorder.record_task_stages((TaskStage("s1", "Legacy stage", TaskStageStatus.COMPLETED),))
        == 2
    )

    after = TaskRunStore(path).run_state(scope, binding.run.task_run_id).task_state
    assert after is not None
    assert after.revision == 2
    assert after.schema_version == 1
    assert after.goal == "Legacy goal"
    assert after.goal_is_excerpt is False
    assert after.stages == (TaskStage("s1", "Legacy stage", TaskStageStatus.COMPLETED),)
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT version, payload, payload_sha256 FROM run_state_records "
            "WHERE kind='task_state' ORDER BY version"
        ).fetchall()
    # The original v1 row and its digest stay untouched; the append is a new row.
    assert rows[0] == (1, raw_payload, digest)
    assert rows[1][0] == 2


def test_exact_task_state_parser_refuses_broken_payloads(tmp_path: Path) -> None:
    base: dict[str, object] = {
        "schema_version": 2,
        "revision": 1,
        "goal": "Goal",
        "goal_source": "task_revision",
        "criteria": [],
        "constraints": [],
        "stages": [],
        "original_ref": "task:t@1",
        "confirmed_ref": None,
        "goal_is_excerpt": False,
    }
    missing_flag = {key: value for key, value in base.items() if key != "goal_is_excerpt"}
    with pytest.raises(RunStateCorruptError):
        TaskStateProjection.from_payload(missing_flag)
    v1_extra = {**missing_flag, "schema_version": 1, "goal_is_excerpt": False}
    with pytest.raises(RunStateCorruptError):
        TaskStateProjection.from_payload(v1_extra)
    with pytest.raises(RunStateCorruptError):
        TaskStateProjection.from_payload({**base, "schema_version": 3})
    with pytest.raises(RunStateCorruptError):
        TaskStateProjection.from_payload({**base, "goal_is_excerpt": "yes"})
    with pytest.raises(RunStateCorruptError):
        TaskStateProjection.from_payload([])
    v1_missing = {
        key: value
        for key, value in missing_flag.items()
        if key not in {"schema_version", "original_ref"}
    }
    v1_missing["schema_version"] = 1
    with pytest.raises(RunStateCorruptError):
        TaskStateProjection.from_payload(v1_missing)

    # A v2 row missing the flag fails closed through the store even with a
    # self-consistent digest.
    path = tmp_path / "broken.db"
    store, binding, scope = _admitted_auto(path, "Goal")
    payload = canonical_json(missing_flag)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "INSERT INTO run_state_records "
            "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
            "VALUES (?, 'task_state', 1, 1, ?, ?, '2026-12-01T00:00:00+00:00')",
            (binding.run.task_run_id, payload, sha256_hex(payload)),
        )
    with pytest.raises(RunStateCorruptError):
        TaskRunStore(path).run_state(scope, binding.run.task_run_id)


def test_projection_write_failure_is_typed_unavailable_and_keeps_task_revision(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fail.db"
    store, binding, scope = _admitted_auto(path, "Authoritative goal")

    class FailingStore:
        def __getattr__(self, name: str) -> object:
            return getattr(store, name)

        def record_task_state(self, *args: object, **kwargs: object) -> int:
            raise RunConflictError("simulated write failure")

    recorder = RunOperatingStateRecorder(
        FailingStore(),  # type: ignore[arg-type]
        scope,
        binding.run.task_run_id,
        task_id=binding.run.task_id,
        task_revision=binding.run.task_revision,
    )
    with pytest.raises(RunConflictError):
        recorder.record_task_projection()
    assert recorder.task_projection_status is TaskStateProjectionStatus.UNAVAILABLE
    restarted = TaskRunStore(path)
    state = restarted.run_state(scope, binding.run.task_run_id)
    assert state.task_state is None
    assert (
        restarted.task_revision_goal(scope, binding.run.task_id, binding.run.task_revision)
        == "Authoritative goal"
    )


def test_auto_path_continues_when_projection_write_fails_and_reports_unavailable(
    tmp_path: Path,
) -> None:
    from shared.tool_capture import CaptureBinding

    agent = _agent(tmp_path, WriteBrain(), makefile=False)
    store, binding, scope = _durable_run(tmp_path)
    run = binding.run

    class FailingStore:
        def __getattr__(self, name: str) -> object:
            return getattr(store, name)

        def record_task_state(self, *args: object, **kwargs: object) -> int:
            raise RunConflictError("simulated write failure")

    failing_binding = CaptureBinding(FailingStore(), run)  # type: ignore[arg-type]
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run(
        "write a note", capture_binding=failing_binding
    )
    assert outcome is not None
    assert outcome.canonical_outcome is not None
    assert agent.last_auto_state["task_state"] == {
        "status": "unavailable",
        "reason_code": "task_state_projection_unavailable",
    }
    restarted = TaskRunStore(store.path)
    state = restarted.run_state(scope, run.task_run_id)
    assert state.task_state is None
    assert state.outcome is not None
    assert restarted.task_revision_goal(scope, run.task_id, run.task_revision) == "write a note"


def test_stage_only_cas_keeps_goal_is_excerpt_and_refuses_a_flip(tmp_path: Path) -> None:
    path = tmp_path / "excerpt-cas.db"
    store, binding, scope = _admitted_auto(path, "Excerpt goal")
    run = binding.run
    ref = task_original_ref(run.task_id, run.task_revision)

    def state(revision: int, stages: tuple[TaskStage, ...], excerpt: bool):
        return TaskStateProjection(
            revision=revision,
            goal="Excerpt goal",
            goal_source=TaskGoalSource.TASK_REVISION,
            criteria=(),
            constraints=(),
            stages=stages,
            original_ref=ref,
            goal_is_excerpt=excerpt,
        )

    assert (
        store.record_task_state(
            scope,
            run.task_run_id,
            state(1, (), True),
            expected_revision=0,
            update_source=TaskUpdateSource.RUNTIME,
        )
        == 1
    )
    stages = (TaskStage("s1", "Keep flag", TaskStageStatus.IN_PROGRESS),)
    assert (
        store.record_task_state(
            scope,
            run.task_run_id,
            state(2, stages, True),
            expected_revision=1,
            update_source=TaskUpdateSource.PLAN,
        )
        == 2
    )
    stored = TaskRunStore(path).run_state(scope, run.task_run_id).task_state
    assert stored is not None
    assert stored.goal_is_excerpt is True
    assert stored.stages == stages

    # A stage-only CAS cannot turn an excerpt into a claim of the full goal.
    with pytest.raises(TaskStateContractChangeRefusedError):
        store.record_task_state(
            scope,
            run.task_run_id,
            state(3, stages, False),
            expected_revision=2,
            update_source=TaskUpdateSource.RUNTIME,
        )
    assert _task_state_rows(path) == 2
    after = TaskRunStore(path).run_state(scope, run.task_run_id).task_state
    assert after is not None
    assert after.revision == 2
    assert after.goal_is_excerpt is True
