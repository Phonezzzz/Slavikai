"""K-7. Проверки на настоящем SQLite store, включая запись во время чтения."""

from __future__ import annotations

import sqlite3
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import pytest

from core.postconditions import (
    FileExistsParams,
    Postcondition,
    PostconditionKind,
    ProcessExitParams,
    postcondition_record,
)
from core.run_contract import RunPolicy, run_policy_state
from core.run_state_projection import EvidenceRef, ReportedUsage
from core.task_run_storage import TaskRunStore
from shared.task_run import (
    PausedCallFacts,
    PendingSubject,
    ProducerKind,
    ProducerReport,
    RunApprovalState,
    RunContinuationState,
    RunOutcomeState,
    RunProcessRef,
    RunScope,
    RunState,
    RunStateCorruptError,
    TaskRun,
    TransitionAuthority,
    canonical_json,
    sha256_hex,
)
from shared.tool_capture import ProcessObservation

SCOPE = RunScope("alice", "session-a")
NOW = "2026-12-17T01:00:00+00:00"
SECRET = "PRIVATE_PAYLOAD"


@pytest.fixture
def store(tmp_path: Path) -> TaskRunStore:
    return TaskRunStore(tmp_path / "runs.db")


@pytest.fixture
def run(store: TaskRunStore) -> TaskRun:
    admitted = store.admit(
        SCOPE, request_key="one", goal="проверить файл", mode="auto", request_fingerprint="a" * 64
    )
    return store.transition(
        SCOPE,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )


def _pause(store: TaskRunStore, run_id: str) -> RunContinuationState:
    subject = PendingSubject("approval", SECRET, "b" * 64)
    request = canonical_json({"name": "tool", "args": {"argv": [SECRET]}})
    call = PausedCallFacts(
        "id",
        "tool",
        request,
        sha256_hex(request),
        ("write",),
        SCOPE.session_id,
        "write",
        None,
        prompt_what=SECRET,
    )
    pause = RunContinuationState(
        2,
        subject,
        (),
        (),
        2,
        goal="цель паузы",
        runtime_root=SECRET,
        paused_call=call,
        iteration=2,
        max_iterations=5,
        max_tool_calls=8,
        tool_calls_used=1,
        max_model_tokens=600,
        model_usage=(2, 1, 1, 10, 4, 14),
        deadline_seconds=90,
        postconditions_declared=1,
        touched_paths=(SECRET,),
        file_effects_complete=False,
    )
    store.record_continuation(SCOPE, run_id, pause)
    store.record_approvals(SCOPE, run_id, (RunApprovalState(subject, "pending", NOW),))
    return pause


def _submit(store: TaskRunStore, run: TaskRun) -> None:
    store.submit_result(
        SCOPE,
        run.task_run_id,
        expected_version=run.version,
        report=ProducerReport(ProducerKind.MODEL, SECRET, "error", SECRET),
        reason_code="submitted",
    )


def test_disjoint_immutable_views_without_authority(store, run, monkeypatch):
    rid = run.task_run_id
    before = store.intelligence_projection(SCOPE, rid)
    assert before.run.goal == "проверить файл" and before.budget is None
    assert before.policy is None and before.run.submission_id is None
    policy = run_policy_state(RunPolicy("auto", "sandbox", {"steps": [SECRET]}, None, True))
    store.record_policy(SCOPE, rid, policy)
    pause = _pause(store, rid)
    check = postcondition_record(
        Postcondition(PostconditionKind.FILE_EXISTS, FileExistsParams("artifact"))
    )
    store.record_postconditions(SCOPE, rid, (check,))
    store.record_processes(SCOPE, rid, (RunProcessRef(SECRET, "bridge", NOW),))
    store.record_outcome(
        SCOPE, rid, RunOutcomeState("waiting_approval", None, "none", "unknown", SECRET, True, None)
    )
    queries = []
    connect = store._connect

    def traced():
        conn = connect()
        conn.set_trace_callback(queries.append)
        return conn

    monkeypatch.setattr(store, "_connect", traced)
    ui = store.interaction_projection(SCOPE, rid)
    model = store.intelligence_projection(SCOPE, rid)
    assert queries.count("BEGIN") == queries.count("PRAGMA query_only = ON") == 2
    assert all(sql.startswith(("PRAGMA", "BEGIN", "SELECT", "COMMIT")) for sql in queries)
    assert model.run == ui.run
    assert (ui.run.scope, ui.run.task_run_id, ui.run.attempt_id) == (SCOPE, rid, run.attempt_id)
    assert (ui.run.state, ui.run.version, ui.run.goal) == (RunState.RUNNING, 1, pause.goal)
    assert ui.run.revision != before.run.revision
    assert ui.waiting_for == "approval" and ui.last_approval.decision == "pending"
    assert ui.processes[0].status == "unknown"
    assert ui.outcome.phase == "waiting_approval" and ui.outcome.disposition == "none"
    assert ui.outcome.verification == "unknown"
    assert model.approvals == (ui.last_approval,)
    assert model.policy.mode == "auto" and model.policy.execution_target == "sandbox"
    assert model.policy.has_active_plan and model.policy.enforce_plan_guard
    assert model.budget.model_usage == ReportedUsage(2, 1, 1, 10, 4, 14)
    assert model.budget.tool_calls_used == 1 and model.budget.max_tool_calls == 8
    assert model.budget.files_touched is None and model.budget.deadline_seconds == 90
    assert model.postconditions_declared == 1 and model.postconditions[0].kind == "file_exists"
    assert not hasattr(model, "processes") and not hasattr(ui, "policy")
    for view in (model, ui):
        data = canonical_json(asdict(view))
        for forbidden in (
            SECRET,
            policy.sha256,
            check.revision,
            "b" * 64,
            "request_json",
            "runtime_root",
            "continuation_version",
            "required_categories",
            "argv",
        ):
            assert forbidden not in data
        assert not hasattr(view, "store") and not hasattr(view, "transition")
        with pytest.raises(FrozenInstanceError):
            view.run.version = 100
    with pytest.raises(FrozenInstanceError):
        model.policy.mode = "desktop"
    with pytest.raises(TypeError):
        model.approvals[0] = None
    assert store.run_state(SCOPE, rid).continuation == pause


@pytest.mark.parametrize("scope", [RunScope("bob", SCOPE.session_id), RunScope("alice", "other")])
def test_foreign_reads_indistinguishable_from_missing(store, run, scope):
    for read in (store.interaction_projection, store.intelligence_projection):
        with pytest.raises(LookupError) as missing:
            read(SCOPE, "unknown")
        with pytest.raises(LookupError) as denied:
            read(scope, run.task_run_id)
        assert str(missing.value) == str(denied.value)


def test_cursor_revision_and_untrusted_submission(store, run):
    rid = run.task_run_id
    initial = store.interaction_projection(SCOPE, rid)
    _submit(store, run)
    first = store.interaction_projection(SCOPE, rid, limit=1)
    assert first.next_cursor == 0
    rest = store.interaction_projection(SCOPE, rid, after_version=first.next_cursor)
    assert rest.next_cursor is None
    assert first.transitions + rest.transitions == store.events(SCOPE, rid)
    assert first.run == rest.run == store.intelligence_projection(SCOPE, rid).run
    assert rest.run.version == 2 and rest.run.state is RunState.RESULT_SUBMITTED
    assert rest.run.revision != initial.run.revision
    submission = store.get_submission(SCOPE, rid)
    assert rest.run.submission_id == submission.submission_id and rest.outcome is None
    assert SECRET not in repr(rest) and submission.content_digest not in repr(rest)
    assert TaskRunStore(store.path).interaction_projection(SCOPE, rid) == replace(
        rest, transitions=first.transitions + rest.transitions
    )
    for kwargs in ({"limit": 51}, {"limit": 0}, {"after_version": True}, {"after_version": -2}):
        with pytest.raises(ValueError):
            store.interaction_projection(SCOPE, rid, **kwargs)


def test_revision_changes_at_fixed_lifecycle_version(store, run):
    rid = run.task_run_id
    pause = _pause(store, rid)
    pending = store.interaction_projection(SCOPE, rid)
    store.record_approvals(SCOPE, rid, (RunApprovalState(pause.pending_subject, "rejected", NOW),))
    rejected = store.interaction_projection(SCOPE, rid)
    assert rejected.waiting_for is None and rejected.last_approval.decision == "rejected"
    _pause(store, rid)
    store.record_continuation(SCOPE, rid, replace(pause, claimed=True, paused_call=None))
    claimed = store.interaction_projection(SCOPE, rid)
    assert claimed.waiting_for is None
    op = store.begin_tool_operation(run, model_call_id=SECRET, request_path=SECRET)
    intent = store.intelligence_projection(SCOPE, rid)
    assert intent.run.evidence == (EvidenceRef(op.operation_id, op.tool_attempt_id, None),)
    result = store.record_tool_observation(
        op, ProcessObservation(SECRET.encode(), b"", len(SECRET), 0, True, True, 0, False)
    )
    observed = store.intelligence_projection(SCOPE, rid)
    assert observed.run.evidence[0].result_id == result and SECRET not in repr(observed)
    headers = [v.run for v in (pending, rejected, claimed, intent, observed)]
    assert {h.version for h in headers} == {1}
    assert len({h.revision for h in headers}) == len(headers)


def test_snapshot_is_not_torn_by_concurrent_commit(store, run, monkeypatch):
    rid = run.task_run_id
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    writer = TaskRunStore(store.path)
    before = store.interaction_projection(SCOPE, rid)
    read = store._latest_records

    def interleaved(conn, run_id):
        # Вторая связь делает commit между чтением lifecycle и операционных фактов.
        assert conn.in_transaction
        _pause(writer, run_id)
        _submit(writer, run)
        return read(conn, run_id)

    with monkeypatch.context() as patch:
        patch.setattr(store, "_latest_records", interleaved)
        assert store.interaction_projection(SCOPE, rid) == before
    after = store.interaction_projection(SCOPE, rid)
    assert after.run.state == RunState.RESULT_SUBMITTED
    assert after.run.goal == "цель паузы" and after.run.submission_id is not None
    assert after.run.revision != before.run.revision


@pytest.mark.parametrize(
    "damage", ["payload", "history", "submission", "missing", "usage", "attempt"]
)
def test_damage_refuses_both_views(store, run, damage):
    rid = run.task_run_id
    pause = _pause(store, rid)
    store.begin_tool_operation(run, model_call_id="call", request_path="file")
    _submit(store, run)
    if damage == "usage":
        store.record_continuation(SCOPE, rid, replace(pause, model_usage=(1, 0, 0, 0, 0, 0)))
    else:
        with sqlite3.connect(store.path) as conn:
            conn.executescript(
                {
                    "payload": "DROP TRIGGER immutable_run_state_update; "
                    "UPDATE run_state_records SET payload_sha256='broken';",
                    "history": "UPDATE task_runs SET version=12;",
                    "submission": "DROP TRIGGER immutable_submission_update; "
                    "UPDATE run_submissions SET content_digest='broken';",
                    "missing": "DROP TRIGGER immutable_submission_delete; "
                    "DELETE FROM run_submissions;",
                    "attempt": "DROP TRIGGER immutable_operation_update; "
                    "UPDATE tool_operations SET run_attempt_id='foreign';",
                }[damage]
            )
    for read in (store.interaction_projection, store.intelligence_projection):
        with pytest.raises(RunStateCorruptError):
            read(SCOPE, rid)


def test_policy_revision_and_legacy_pause_do_not_disclose_internals(store, run):
    rid = run.task_run_id
    legacy = {
        "schema_version": 1,
        "pending_subject": None,
        "next_step": 1,
        "observation_ids": [SECRET],
        "operation_ids": [SECRET],
    }
    store._append_run_state(SCOPE, rid, "continuation", legacy)
    policy = RunPolicy("plan", "sandbox", active_plan={"steps": [SECRET]})
    store.record_policy(SCOPE, rid, run_policy_state(policy))
    first = store.intelligence_projection(SCOPE, rid)
    assert first.budget is None and not first.run.evidence and SECRET not in repr(first)
    assert store.interaction_projection(SCOPE, rid).waiting_for is None
    store.record_policy(SCOPE, rid, run_policy_state(replace(policy, active_plan={"steps": []})))
    second = store.intelligence_projection(SCOPE, rid)
    assert second.run.version == first.run.version
    assert second.run.revision != first.run.revision
    assert second.policy.revision != first.policy.revision


def test_verified_digest_does_not_make_impossible_outcome_valid(store, run):
    impossible = RunOutcomeState("terminal", "completed", "none", "passed", "test", True, None)
    store._append_run_state(SCOPE, run.task_run_id, "outcome", impossible.to_payload())
    with pytest.raises(RunStateCorruptError):
        store.interaction_projection(SCOPE, run.task_run_id)


def test_postconditions_retain_safe_expectation_without_raw_subject(store, run):
    record = postcondition_record(
        Postcondition(PostconditionKind.PROCESS_EXIT, ProcessExitParams(SECRET, 42))
    )
    store.record_postconditions(SCOPE, run.task_run_id, (record,))
    view = store.intelligence_projection(SCOPE, run.task_run_id)
    assert view.postconditions[0].params == (("expected_exit_code", 42),)
    assert SECRET not in repr(view) and record.revision not in repr(view)
