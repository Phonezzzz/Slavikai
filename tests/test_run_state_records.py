"""E05-T04: durable operating state of a run reads back after a restart.

The accepted slice is storage and reading only: nothing here replays, rebuilds
or re-evaluates a run (safe replay — E05-T05, approval recovery — E05-T06).
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from core.postconditions import (
    FileExistsParams,
    Postcondition,
    PostconditionKind,
    postcondition_record,
)
from core.run_contract import RunPolicy, run_policy_state
from core.run_outcome import run_outcome_from_state
from core.task_run_storage import RunAlreadyAdmittedError, RunConflictError, TaskRunStore
from shared.task_run import (
    CONTINUATION_SCHEMA_VERSION,
    MAX_RUN_STATE_REFS,
    PendingSubject,
    RunApprovalState,
    RunContinuationState,
    RunOutcomeState,
    RunPostconditionRecord,
    RunProcessRef,
    RunScope,
    RunState,
    RunStateCorruptError,
    canonical_json,
    sha256_hex,
)

SCOPE = RunScope("owner@example.com", "session-1")
FINGERPRINT = "a" * 64


def _store(path: Path) -> TaskRunStore:
    return TaskRunStore(path)


def _record(kind: str, params: dict[str, object]) -> RunPostconditionRecord:
    return RunPostconditionRecord(
        check={"kind": kind, "params": params},
        revision=sha256_hex(canonical_json({"kind": kind, "params": params})),
    )


def _admitted(store: TaskRunStore, scope: RunScope = SCOPE):
    return store.admit(
        scope,
        request_key="request-1",
        goal="persist the run state",
        mode="act",
        request_fingerprint=FINGERPRINT,
    )


def _filled(path: Path) -> tuple[str, RunPolicy]:
    store = _store(path)
    run = _admitted(store)
    policy = RunPolicy(mode="act", execution_target="sandbox")
    store.record_policy(SCOPE, run.task_run_id, run_policy_state(policy))
    store.record_continuation(
        SCOPE,
        run.task_run_id,
        RunContinuationState(
            schema_version=CONTINUATION_SCHEMA_VERSION,
            pending_subject=PendingSubject(kind="tool_operation", subject_id="7", digest="b" * 64),
            operation_ids=("3f2a-capture-op",),
            observation_ids=("b1e4-capture-obs-1", "b1e4-capture-obs-2"),
            next_step=3,
        ),
    )
    store.record_postconditions(
        SCOPE,
        run.task_run_id,
        (
            _record("terminal_checks_pass", {"command": "make test"}),
            _record("no_pending_lint", {"profile": "strict"}),
        ),
    )
    store.record_approvals(
        SCOPE,
        run.task_run_id,
        (
            RunApprovalState(
                subject=PendingSubject(
                    kind="desktop_action", subject_id="close-app", digest="e" * 64
                ),
                decision="pending",
                recorded_at="2026-12-08T13:00:00+00:00",
            ),
        ),
    )
    store.record_processes(
        SCOPE,
        run.task_run_id,
        (
            RunProcessRef(
                process_id="process-42", owner="host_bridge", started_at="2026-12-08T13:00:01+00:00"
            ),
        ),
    )
    store.record_outcome(
        SCOPE,
        run.task_run_id,
        RunOutcomeState(
            phase="terminal",
            terminal_reason="completed",
            disposition="full",
            verification_outcome="unknown",
            verification_source="tool_loop",
            state_changing=True,
            accepted_by=None,
        ),
    )
    return run.task_run_id, policy


def test_operating_state_reads_back_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    run_id, policy = _filled(path)

    restarted = _store(path)
    restarted.get(SCOPE, run_id)
    state = restarted.run_state(SCOPE, run_id)

    assert state.policy is not None
    assert state.policy.sha256 == run_policy_state(policy).sha256
    assert state.policy.projection["mode"] == "act"
    assert state.continuation is not None
    assert state.continuation.next_step == 3
    assert state.continuation.pending_subject == PendingSubject(
        kind="tool_operation", subject_id="7", digest="b" * 64
    )
    assert state.continuation.observation_ids == (
        "b1e4-capture-obs-1",
        "b1e4-capture-obs-2",
    )
    assert [record.check["kind"] for record in state.postconditions] == [
        "terminal_checks_pass",
        "no_pending_lint",
    ]
    assert state.postconditions[0].check["params"] == {"command": "make test"}
    assert state.approvals[0].decision == "pending"
    assert state.processes[0].process_id == "process-42"
    assert state.outcome is not None
    assert run_outcome_from_state(state.outcome).ui_label == "UNVERIFIED"

    # Restart neither created a second run nor rewrote history.
    again = restarted.admit(
        SCOPE,
        request_key="request-1",
        goal="persist the run state",
        mode="act",
        request_fingerprint=FINGERPRINT,
    )
    assert again.task_run_id == run_id
    assert [event.state for event in restarted.events(SCOPE, run_id)] == [RunState.ADMITTED]
    with pytest.raises(RunAlreadyAdmittedError):
        restarted.admit(
            SCOPE,
            request_key="request-1",
            goal="persist the run state",
            mode="act",
            request_fingerprint=FINGERPRINT,
            require_new=True,
        )
    with pytest.raises(RunConflictError):
        restarted.admit(
            SCOPE,
            request_key="request-1",
            goal="a different goal",
            mode="act",
            request_fingerprint="f" * 64,
        )


def test_partial_state_reads_only_what_was_saved(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    store.record_policy(
        SCOPE, run.task_run_id, run_policy_state(RunPolicy(mode="plan", execution_target="sandbox"))
    )

    restarted = _store(path)
    state = restarted.run_state(SCOPE, run.task_run_id)
    assert state.policy is not None
    assert state.continuation is None
    assert state.postconditions == ()
    assert state.approvals == ()
    assert state.processes == ()
    assert state.outcome is None


def test_partial_transition_is_stored_but_not_executed(tmp_path: Path) -> None:
    """A half-done step: operation referenced, no observation yet, nothing replayed."""
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    store.record_continuation(
        SCOPE,
        run.task_run_id,
        RunContinuationState(
            schema_version=CONTINUATION_SCHEMA_VERSION,
            pending_subject=PendingSubject(kind="tool_operation", subject_id="9", digest="9" * 64),
            operation_ids=("late-capture-op",),
            observation_ids=(),
            next_step=1,
        ),
    )

    restarted = _store(path)
    state = restarted.run_state(SCOPE, run.task_run_id)
    assert state.continuation is not None
    assert state.continuation.observation_ids == ()
    assert restarted.get(SCOPE, run.task_run_id).state is RunState.ADMITTED
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM tool_observations").fetchone()[0] == 0


def test_newer_record_wins_and_history_is_append_only(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    first = store.record_approvals(
        SCOPE,
        run.task_run_id,
        (
            RunApprovalState(
                subject=PendingSubject(kind="desktop_action", subject_id="a", digest="1" * 64),
                decision="pending",
                recorded_at="2026-12-08T13:00:00+00:00",
            ),
        ),
    )
    second = store.record_approvals(
        SCOPE,
        run.task_run_id,
        (
            RunApprovalState(
                subject=PendingSubject(kind="desktop_action", subject_id="a", digest="1" * 64),
                decision="approved",
                recorded_at="2026-12-08T13:05:00+00:00",
            ),
        ),
    )
    assert (first, second) == (1, 2)
    assert _store(path).run_state(SCOPE, run.task_run_id).approvals[0].decision == "approved"
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 2
        with pytest.raises(sqlite3.DatabaseError, match="immutable run state"):
            conn.execute("UPDATE run_state_records SET payload = '{}' WHERE kind = 'approvals'")
        with pytest.raises(sqlite3.DatabaseError, match="immutable run state"):
            conn.execute("DELETE FROM run_state_records")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda conn: conn.execute(
            "UPDATE run_state_records SET payload = ? WHERE kind = 'policy'",
            ('{"projection":{"mode":"auto"},"sha256":"' + "0" * 64 + '"}',),
        ),
        lambda conn: conn.execute(
            "UPDATE run_state_records SET payload_sha256 = ? WHERE kind = 'continuation'",
            ("0" * 64,),
        ),
        lambda conn: conn.execute(
            "UPDATE run_state_records SET schema_version = 2 WHERE kind = 'outcome'"
        ),
        lambda conn: conn.execute(
            "UPDATE run_state_records SET payload = 'not json' WHERE kind = 'processes'"
        ),
    ],
)
def test_corrupted_record_fails_closed(tmp_path: Path, mutate) -> None:
    path = tmp_path / "task_runs.db"
    run_id, _ = _filled(path)
    # Simulate an out-of-band edit of the store file: the immutability triggers
    # are lifted for the write and restored, so the schema still validates and
    # only the corrupt record remains.
    with sqlite3.connect(path) as conn:
        for trigger in ("immutable_run_state_update", "immutable_run_state_delete"):
            conn.execute(f"DROP TRIGGER {trigger}")
        mutate(conn)
        conn.execute(
            "CREATE TRIGGER immutable_run_state_update BEFORE UPDATE ON run_state_records "
            "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
        )
        conn.execute(
            "CREATE TRIGGER immutable_run_state_delete BEFORE DELETE ON run_state_records "
            "BEGIN SELECT RAISE(ABORT, 'immutable run state'); END"
        )
        conn.commit()

    with pytest.raises(RunStateCorruptError):
        _store(path).run_state(SCOPE, run_id)


def test_foreign_scope_cannot_read_or_write(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    run_id, policy = _filled(path)
    other = RunScope("other@example.com", "session-1")
    store = _store(path)
    with pytest.raises(LookupError):
        store.run_state(other, run_id)
    with pytest.raises(LookupError):
        store.record_policy(other, run_id, run_policy_state(policy))
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT count(*) FROM run_state_records").fetchone()[0] == 6


def test_outcome_label_is_derived_and_never_blocked(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    store.record_outcome(
        SCOPE,
        run.task_run_id,
        RunOutcomeState(
            phase="terminal",
            terminal_reason="completed",
            disposition="full",
            verification_outcome="unknown",
            verification_source="verifier",
            state_changing=True,
            accepted_by=None,
        ),
    )

    restarted = _store(path)
    state = restarted.run_state(SCOPE, run.task_run_id)
    assert state.outcome is not None
    label = run_outcome_from_state(state.outcome).ui_label
    assert label == "UNVERIFIED"
    assert label != "BLOCKED"
    with sqlite3.connect(path) as conn:
        payload = conn.execute(
            "SELECT payload FROM run_state_records WHERE kind = 'outcome'"
        ).fetchone()[0]
    assert "ui_label" not in payload
    assert "BLOCKED" not in payload
    assert "UNVERIFIED" not in payload


def test_invalid_outcome_combination_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    with pytest.raises(ValueError, match="completed \\+ none"):
        store.record_outcome(
            SCOPE,
            run.task_run_id,
            RunOutcomeState(
                phase="terminal",
                terminal_reason="completed",
                disposition="none",
                verification_outcome="passed",
                verification_source="verifier",
                state_changing=True,
                accepted_by=None,
            ),
        )
    assert _store(path).run_state(SCOPE, run.task_run_id).outcome is None


def test_declared_postcondition_keeps_its_criterion(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    check = Postcondition(
        kind=PostconditionKind.FILE_EXISTS, params=FileExistsParams(path="README.md")
    )
    store.record_postconditions(SCOPE, run.task_run_id, (postcondition_record(check),))

    stored = _store(path).run_state(SCOPE, run.task_run_id).postconditions[0]
    assert stored.check == {"kind": "file_exists", "params": check.params.to_json()}
    assert stored.revision == check.revision()


def test_postcondition_revision_must_bind_the_stored_criterion(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    with pytest.raises(RunStateCorruptError, match="revision"):
        RunPostconditionRecord(
            check={"kind": "file_exists", "params": {"path": "README.md"}},
            revision="0" * 64,
        )
    store.record_postconditions(
        SCOPE, run.task_run_id, (_record("file_exists", {"path": "README.md"}),)
    )
    payload = {
        "refs": [{"check": {"kind": "file_exists", "params": {"path": "x"}}, "revision": "0" * 64}]
    }
    text = canonical_json(payload)
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "INSERT INTO run_state_records"
            " (task_run_id, kind, version, schema_version, payload, payload_sha256, created_at)"
            " SELECT task_run_id, 'postconditions', 2, 1, ?, ?, '2026-12-08T00:00:00Z'"
            " FROM run_state_records WHERE kind = 'postconditions' LIMIT 1",
            (text, hashlib.sha256(text.encode("utf-8")).hexdigest()),
        )
    with pytest.raises(RunStateCorruptError, match="revision"):
        _store(path).run_state(SCOPE, run.task_run_id)


def test_waiting_phase_record_is_not_a_terminal_claim(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    store.record_outcome(
        SCOPE,
        run.task_run_id,
        RunOutcomeState(
            phase="waiting_approval",
            terminal_reason=None,
            disposition="none",
            verification_outcome="unknown",
            verification_source="runtime",
            state_changing=True,
            accepted_by=None,
        ),
    )
    state = _store(path).run_state(SCOPE, run.task_run_id)
    assert state.outcome is not None
    assert run_outcome_from_state(state.outcome).ui_label == "WAITING"


def test_oversized_and_invalid_records_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    too_many = tuple(
        RunProcessRef(
            process_id=f"p-{index}", owner="host_bridge", started_at="2026-12-08T13:00:00+00:00"
        )
        for index in range(MAX_RUN_STATE_REFS + 1)
    )
    with pytest.raises(RunStateCorruptError):
        store.record_processes(SCOPE, run.task_run_id, too_many)
    with pytest.raises(RunStateCorruptError):
        RunApprovalState(
            subject=PendingSubject(kind="desktop_action", subject_id="a", digest="1" * 64),
            decision="maybe",
            recorded_at="2026-12-08T13:00:00+00:00",
        )
    with pytest.raises(RunStateCorruptError):
        RunContinuationState(
            schema_version=CONTINUATION_SCHEMA_VERSION + 1,
            pending_subject=None,
            operation_ids=(),
            observation_ids=(),
            next_step=0,
        )
    with pytest.raises(RunStateCorruptError):
        RunPostconditionRecord(check={"kind": "tests_pass", "params": {}}, revision="")


def test_incompatible_schema_is_refused_not_downgraded(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    _admitted(_store(path))
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version = 99")
        conn.commit()
    with pytest.raises(RuntimeError, match="Unsupported task/run schema"):
        _store(path)


def test_late_records_do_not_rewrite_run_history(tmp_path: Path) -> None:
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    store.record_processes(
        SCOPE,
        run.task_run_id,
        (
            RunProcessRef(
                process_id="process-9", owner="host_bridge", started_at="2026-12-08T13:10:00+00:00"
            ),
        ),
    )
    restarted = _store(path)
    assert [event.state for event in restarted.events(SCOPE, run.task_run_id)] == [
        RunState.ADMITTED,
    ]
    assert restarted.run_state(SCOPE, run.task_run_id).processes[0].process_id == "process-9"


def test_existing_store_upgrades_to_run_state_schema(tmp_path: Path) -> None:
    """A v6 store (before operating state) upgrades in place, keeping its run."""
    path = tmp_path / "task_runs.db"
    run_id, _ = _filled(path)
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE run_desktop_local_settlements")
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("DROP TABLE run_provider_budgets")
        conn.execute("DROP TRIGGER immutable_run_state_update")
        conn.execute("DROP TRIGGER immutable_run_state_delete")
        conn.execute("DROP TABLE run_state_records")
        conn.execute("DROP TRIGGER immutable_run_stop_request_delete")
        conn.execute("DROP TRIGGER immutable_run_stop_record_delete")
        conn.execute("DROP TABLE run_stop_records")
        conn.execute("DROP TABLE run_stop_requests")
        conn.execute("DROP TRIGGER immutable_approval_grant_delete")
        conn.execute("DROP TABLE run_approval_grants")
        conn.execute("DROP TRIGGER immutable_run_target_settlement_delete")
        conn.execute("DROP TRIGGER immutable_run_target_settlement_final")
        conn.execute("DROP TABLE run_target_settlements")
        conn.execute("DROP TRIGGER immutable_run_target_reconciliation_update")
        conn.execute("DROP TRIGGER immutable_run_target_reconciliation_delete")
        conn.execute("DROP TABLE run_target_reconciliations")
        conn.execute("DROP TABLE run_dispatch_evidence")
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'dormant_ui_%'"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DROP TABLE run_ui_goal_origins")
        conn.execute("DROP TABLE run_dialogue_references")
        conn.execute("PRAGMA user_version = 6")
        conn.commit()

    upgraded = _store(path)
    assert upgraded.get(SCOPE, run_id).task_run_id == run_id
    assert upgraded.run_state(SCOPE, run_id).policy is None
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 16
        assert (
            conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='trigger' "
                "AND name LIKE 'immutable_run_state%'"
            ).fetchone()[0]
            == 2
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type='table' "
                "AND name IN ('run_stop_requests', 'run_stop_records')"
            ).fetchone()[0]
            == 2
        )


def test_saved_policy_hash_detects_a_later_policy_change(tmp_path: Path) -> None:
    """T04 saves the hash; detecting the change at resume belongs to E05-T05."""
    path = tmp_path / "task_runs.db"
    store = _store(path)
    run = _admitted(store)
    saved = run_policy_state(RunPolicy(mode="act", execution_target="sandbox"))
    store.record_policy(SCOPE, run.task_run_id, saved)

    read = _store(path).run_state(SCOPE, run.task_run_id)
    assert read.policy is not None
    assert read.policy.sha256 == saved.sha256
    downgraded = run_policy_state(RunPolicy(mode="ask", execution_target="sandbox"))
    assert downgraded.sha256 != read.policy.sha256
    assert downgraded.projection != read.policy.projection


def test_reference_continuation_v3_codec_does_not_store_goal() -> None:
    from dataclasses import replace

    from core.run_state_recovery import DurablePauseRefused, restore_pause
    from shared.task_run import (
        REFERENCE_CONTINUATION_SCHEMA_VERSION,
        AutoGoalReference,
        ResolvedAutoGoal,
        RunOperatingState,
    )

    goal = "synthetic private task text"
    legacy = RunContinuationState(
        schema_version=CONTINUATION_SCHEMA_VERSION,
        pending_subject=None,
        operation_ids=(),
        observation_ids=(),
        next_step=1,
        goal=goal,
        run_id="run",
    )
    legacy_payload = legacy.to_payload()
    assert "goal_reference" not in legacy_payload
    assert RunContinuationState.from_payload(legacy_payload) == legacy
    ref = AutoGoalReference("a" * 64, sha256_hex(goal))
    typed = replace(
        legacy,
        schema_version=REFERENCE_CONTINUATION_SCHEMA_VERSION,
        goal=None,
        goal_reference=ref,
    )
    payload = typed.to_payload()
    assert payload["goal"] is None and goal not in canonical_json(payload)
    assert RunContinuationState.from_payload(payload) == typed
    for malformed in (
        {**payload, "goal": goal},
        {**payload, "goal_reference": None},
        {**payload, "schema_version": CONTINUATION_SCHEMA_VERSION},
        {**payload, "goal_reference": {"source_digest": "bad", "goal_digest": ref.goal_digest}},
    ):
        with pytest.raises(RunStateCorruptError):
            RunContinuationState.from_payload(malformed)
    with pytest.raises(RunStateCorruptError):
        ResolvedAutoGoal(ref, goal + " changed")
    state = RunOperatingState(continuation=typed)
    with pytest.raises(DurablePauseRefused, match="auto_goal_source_unavailable"):
        restore_pause(state)
    wrong_ref = AutoGoalReference("b" * 64, sha256_hex(goal))
    with pytest.raises(DurablePauseRefused, match="auto_goal_source_unavailable"):
        restore_pause(state, goal_proof=ResolvedAutoGoal(wrong_ref, goal))
