"""E05-T06: one-time, expiring, exactly-bound approval grants.

A pause writes one authoritative grant. A resume may consume it only for the
same principal/session, run attempt, call, subject, pause revision, policy and
category scope, before expiry, and exactly once. Every refusal writes nothing.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agent_tools import ChatApprovalUnavailable
from core.auto_preset import ApprovalRejectionRefused, reject_stored_pause
from core.task_run_storage import ApprovalGrantRefusedError, TaskRunStore
from shared.task_run import RunStateCorruptError, sha256_hex
from tests.test_run_state_recovery import _agent as _new_agent
from tests.test_run_state_recovery import _pause, _register_counter
from tests.test_run_state_resume_findings import _grant_expectation, _records
from tests.test_run_state_terminal_paths import PauseCounterBrain


def _version(store: TaskRunStore, scope: object, run_id: str) -> int:
    return store.run_state(scope, run_id).continuation_version


def _expire(store: TaskRunStore, grant_id: str) -> None:
    with sqlite3.connect(store.path) as conn, conn:
        conn.execute(
            "UPDATE run_approval_grants SET expires_at = ? WHERE grant_id = ?",
            ("2020-01-01T00:00:00+00:00", grant_id),
        )


def test_a_pause_writes_one_grant_for_its_exact_subject_version_and_scope(
    tmp_path: Path,
) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    paused_call = state.continuation.paused_call
    subject = state.continuation.pending_subject
    assert paused_call is not None and subject is not None and state.policy is not None

    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)

    assert executed == []
    assert grant is not None and grant.consumed_at is None and grant.revoked_at is None
    assert grant.attempt_id == binding.run.attempt_id
    assert grant.call_id == paused_call.call_id
    assert grant.tool == paused_call.tool
    assert grant.subject_digest == subject.digest
    assert grant.request_sha256 == paused_call.request_sha256
    assert grant.continuation_version == state.continuation_version
    assert grant.policy_sha256 == state.policy.sha256
    assert grant.required_categories == paused_call.required_categories


def test_restart_between_approval_and_execution_consumes_the_grant_once(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store._mark_unfinished_for_recovery()
    grant = store.approval_grant(
        scope,
        run_id,
        continuation_version=_version(store, scope, run_id),
    )
    assert grant is not None

    agent.resume_restarted_auto_run(run_id, store=store)

    assert executed == ["pending_network"]
    consumed = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert consumed is not None and consumed.consumed_at is not None

    with pytest.raises(ChatApprovalUnavailable, match="resume_already_claimed"):
        agent.resume_restarted_auto_run(run_id, store=store)
    assert executed == ["pending_network"]


def test_an_expired_grant_is_refused_before_claim_without_an_effect(
    tmp_path: Path,
) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    _expire(store, grant.grant_id)
    before = (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    )

    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, binding.run.attempt_id),
        )

    assert exc.value.code == "approval_grant_expired"
    assert executed == []
    assert (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    ) == before


def test_a_consumed_grant_cannot_be_spent_again(tmp_path: Path) -> None:
    _agent, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    expectation = _grant_expectation(state, binding.run.attempt_id)
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None

    first = store.claim_pause(
        scope,
        run_id,
        expected_version=state.continuation_version,
        continuation=replace(state.continuation, claimed=True, paused_call=None),
        approval=expectation,
    )
    assert first is True
    after = store.run_state(scope, run_id)
    assert after.continuation is not None
    before = (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    )

    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=after.continuation_version,
            continuation=replace(after.continuation, claimed=True, paused_call=None),
            approval=replace(expectation, continuation_version=after.continuation_version),
            grant_id=grant.grant_id,
        )

    assert exc.value.code == "approval_grant_consumed"
    assert (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    ) == before


def test_an_approval_for_an_older_pause_version_does_not_claim_the_new_one(
    tmp_path: Path,
) -> None:
    _agent, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    old = store.run_state(scope, run_id)
    assert old.continuation is not None
    old_expectation = _grant_expectation(old, binding.run.attempt_id)
    store.record_continuation(
        scope, run_id, replace(old.continuation, started_at="2026-12-16T00:00:00+00:00")
    )
    new = store.run_state(scope, run_id)
    assert new.continuation is not None
    before = (
        store.get(scope, run_id).state,
        new.continuation_version,
        _records(store),
    )

    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=new.continuation_version,
            continuation=replace(new.continuation, claimed=True, paused_call=None),
            approval=old_expectation,
        )

    assert exc.value.code == "approval_grant_mismatch"
    assert (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    ) == before


def test_a_grant_refuses_a_changed_subject_and_then_allows_the_correct_one(
    tmp_path: Path,
) -> None:
    _agent, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    expected = _grant_expectation(state, binding.run.attempt_id)
    changed = replace(expected, subject_digest=sha256_hex("another operation"))

    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=changed,
        )
    assert exc.value.code == "approval_grant_mismatch"
    assert _version(store, scope, run_id) == state.continuation_version

    assert store.claim_pause(
        scope,
        run_id,
        expected_version=state.continuation_version,
        continuation=replace(state.continuation, claimed=True, paused_call=None),
        approval=expected,
    )


def test_a_revoked_grant_never_authorizes_a_resume(tmp_path: Path) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    assert store.revoke_approval_grant(scope, run_id, grant.grant_id) is True
    assert store.revoke_approval_grant(scope, run_id, grant.grant_id) is False
    before = (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    )

    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, binding.run.attempt_id),
        )

    assert exc.value.code == "approval_grant_revoked"
    assert executed == []
    assert (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    ) == before


def test_a_failed_grant_write_rolls_back_the_whole_pause(tmp_path: Path) -> None:
    """A pause that cannot get its grant is not left looking resumable."""
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    before = (_version(store, scope, run_id), _records(store))
    # Reusing the grant id makes the grant INSERT fail after the continuation
    # and approval rows were written in the same transaction.
    bad = replace(grant, continuation_version=1)

    with pytest.raises(sqlite3.IntegrityError):
        store.record_pause_with_grant(
            scope,
            run_id,
            continuation=replace(state.continuation, started_at="2026-12-16T01:00:00+00:00"),
            approval=state.approvals[-1],
            grant=bad,
        )

    assert (_version(store, scope, run_id), _records(store)) == before
    unchanged = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert unchanged is not None and unchanged.revoked_at is None
    assert executed == []


def test_a_failed_atomic_pause_write_has_no_replayable_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic grant write failure")

    monkeypatch.setattr(TaskRunStore, "record_pause_with_grant", broken)
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is None
    assert state.approvals == ()

    store._mark_unfinished_for_recovery()
    with pytest.raises(ChatApprovalUnavailable, match="auto_continuation_unavailable"):
        agent.resume_restarted_auto_run(run_id, store=store)
    assert executed == []


def test_a_new_pause_revokes_the_old_grant_without_a_second_effect(
    tmp_path: Path,
) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    old = store.run_state(scope, run_id)
    assert old.continuation is not None and old.approvals
    old_grant = store.approval_grant(scope, run_id, continuation_version=old.continuation_version)
    assert old_grant is not None

    store.record_pause_with_grant(
        scope,
        run_id,
        continuation=replace(old.continuation, started_at="2026-12-16T02:00:00+00:00"),
        approval=old.approvals[-1],
        grant=replace(old_grant, grant_id="new-pause-grant"),
    )
    new = store.run_state(scope, run_id)
    assert new.continuation is not None
    revoked = store.approval_grant(scope, run_id, grant_id=old_grant.grant_id)
    active = store.approval_grant(scope, run_id, continuation_version=new.continuation_version)
    assert revoked is not None and revoked.revoked_at is not None
    assert active is not None and active.grant_id == "new-pause-grant"
    before = (_version(store, scope, run_id), _records(store))

    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=new.continuation_version,
            continuation=replace(new.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(new, binding.run.attempt_id),
            grant_id=old_grant.grant_id,
        )
    assert exc.value.code == "approval_grant_revoked"
    assert (_version(store, scope, run_id), _records(store)) == before
    assert executed == []

    assert store.claim_pause(
        scope,
        run_id,
        expected_version=new.continuation_version,
        continuation=replace(new.continuation, claimed=True, paused_call=None),
        approval=_grant_expectation(new, binding.run.attempt_id),
    )
    assert executed == []


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("expires_at", "invalid"),
        ("issued_at", "invalid"),
        ("consumed_at", "invalid"),
        ("revoked_at", "invalid"),
        ("required_categories", "not-json"),
    ],
)
def test_a_corrupt_grant_is_a_typed_refusal_without_an_effect(
    tmp_path: Path, column: str, value: str
) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            f"UPDATE run_approval_grants SET {column} = ? "
            "WHERE principal_id = ? AND session_id = ? AND task_run_id = ?",
            (value, scope.principal_id, scope.session_id, run_id),
        )
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    before = (_version(store, scope, run_id), _records(store))
    store._mark_unfinished_for_recovery()

    with pytest.raises(ChatApprovalUnavailable, match="approval_continuation_unavailable"):
        agent.resume_restarted_auto_run(run_id, store=store)
    assert (_version(store, scope, run_id), _records(store)) == before
    assert executed == []


def test_a_wrong_attempt_id_in_the_grant_is_refused_before_any_effect(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE run_approval_grants SET attempt_id = 'wrong-attempt' "
            "WHERE principal_id = ? AND session_id = ? AND task_run_id = ?",
            (scope.principal_id, scope.session_id, run_id),
        )
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    before = (_version(store, scope, run_id), _records(store))
    store._mark_unfinished_for_recovery()

    with pytest.raises(ChatApprovalUnavailable, match="resume_subject_unavailable"):
        agent.resume_restarted_auto_run(run_id, store=store)
    assert (_version(store, scope, run_id), _records(store)) == before
    assert executed == []


def test_a_corrupt_continuation_version_is_corrupt_state_not_unavailable(
    tmp_path: Path,
) -> None:
    _agent, store, binding, scope, _preset, _executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "UPDATE run_approval_grants SET continuation_version = 'abc' "
            "WHERE principal_id = ? AND session_id = ? AND task_run_id = ?",
            (scope.principal_id, scope.session_id, run_id),
        )
    state = store.run_state(scope, run_id)
    assert state.continuation is not None

    with pytest.raises(RunStateCorruptError):
        store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, binding.run.attempt_id),
        )


@pytest.mark.parametrize(("stored", "kind"), [("1.9", "real"), ("abc", "text")])
def test_a_non_integer_continuation_version_in_a_grant_row_is_corrupt_state(
    tmp_path: Path, stored: str, kind: str
) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    with sqlite3.connect(store.path) as conn, conn:
        conn.execute(
            "INSERT INTO run_approval_grants "
            "(grant_id, principal_id, session_id, task_run_id, attempt_id, call_id, tool, "
            "subject_digest, request_sha256, continuation_version, policy_sha256, "
            "required_categories, issued_at, expires_at, consumed_at, revoked_at) "
            "SELECT ?, principal_id, session_id, task_run_id, attempt_id, call_id, tool, "
            "subject_digest, request_sha256, ?, policy_sha256, required_categories, "
            "issued_at, expires_at, NULL, NULL FROM run_approval_grants "
            "WHERE task_run_id = ?",
            ("corrupt-version-grant", stored, run_id),
        )
        stored_kind = conn.execute(
            "SELECT typeof(continuation_version) FROM run_approval_grants "
            "WHERE grant_id = 'corrupt-version-grant'"
        ).fetchone()[0]
    assert stored_kind == kind
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    before = (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    )

    with pytest.raises(RunStateCorruptError):
        store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, binding.run.attempt_id),
        )
    with pytest.raises(RunStateCorruptError):
        store.approval_grant(scope, run_id, grant_id="corrupt-version-grant")
    assert (
        store.get(scope, run_id).state,
        _version(store, scope, run_id),
        _records(store),
    ) == before
    assert executed == []


@pytest.mark.parametrize("refusal", ["expired", "revoked", "mismatched"])
def test_a_live_resume_refuses_an_invalid_grant_without_an_effect(
    tmp_path: Path, refusal: str
) -> None:
    from core.auto_preset import AutoContinuationUnavailable

    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    if refusal == "expired":
        _expire(store, grant.grant_id)
    elif refusal == "revoked":
        assert store.revoke_approval_grant(scope, run_id, grant.grant_id)
    else:
        with sqlite3.connect(store.path) as conn:
            conn.execute(
                "UPDATE run_approval_grants SET subject_digest = ? WHERE grant_id = ?",
                (sha256_hex("another operation"), grant.grant_id),
            )
    before = (_version(store, scope, run_id), _records(store))

    with pytest.raises(AutoContinuationUnavailable):
        preset.resume(agent.last_auto_state["run_id"])
    assert (_version(store, scope, run_id), _records(store)) == before
    assert executed == []


# --- A non-integer stored continuation version is corrupt state, never an int ---


def _insert_corrupt_continuation_version(store: TaskRunStore, run_id: str, value: object) -> None:
    """Store the latest continuation row with a non-integer version column."""
    with sqlite3.connect(store.path) as conn, conn:
        row = conn.execute(
            "SELECT schema_version, payload, payload_sha256, created_at "
            "FROM run_state_records WHERE task_run_id = ? AND kind = 'continuation' "
            "ORDER BY version DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        assert row is not None
        if isinstance(value, str):
            # INTEGER affinity would turn TEXT '1' into an integer; rebuild the
            # table without affinity so the corrupt text stays as it is stored.
            rows = conn.execute("SELECT * FROM run_state_records").fetchall()
            conn.execute("DROP TABLE run_state_records")
            conn.execute(
                "CREATE TABLE run_state_records ("
                "task_run_id TEXT NOT NULL, kind TEXT NOT NULL, version NOT NULL, "
                "schema_version INTEGER NOT NULL, payload TEXT NOT NULL, "
                "payload_sha256 TEXT NOT NULL, created_at TEXT NOT NULL, "
                "PRIMARY KEY (task_run_id, kind, version))"
            )
            conn.executemany("INSERT INTO run_state_records VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        conn.execute(
            "INSERT INTO run_state_records "
            "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
            "VALUES (?, 'continuation', ?, ?, ?, ?, ?)",
            (run_id, value, row[0], row[1], row[2], row[3]),
        )


def _raw_state(store: TaskRunStore, run_id: str) -> tuple[object, ...]:
    with sqlite3.connect(store.path) as conn:
        records = conn.execute(
            "SELECT task_run_id, kind, version, schema_version, payload, "
            "payload_sha256, created_at "
            "FROM run_state_records WHERE task_run_id = ? ORDER BY kind, version",
            (run_id,),
        ).fetchall()
        transitions = conn.execute(
            "SELECT * FROM run_transitions WHERE task_run_id = ? ORDER BY version",
            (run_id,),
        ).fetchall()
        run = conn.execute(
            "SELECT state, version, terminal_at FROM task_runs WHERE task_run_id = ?",
            (run_id,),
        ).fetchone()
    return (records, transitions, run)


@pytest.mark.parametrize("value", [1.9, "1"])
def test_a_non_integer_continuation_version_refuses_a_claim_without_an_effect(
    tmp_path: Path, value: object
) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    expectation = _grant_expectation(state, binding.run.attempt_id)
    version = state.continuation_version
    # The corrupt row becomes the current continuation row: the claim must
    # refuse on its stored type before any comparison or write.
    _insert_corrupt_continuation_version(store, run_id, value)
    before = _raw_state(store, run_id)

    with pytest.raises(RunStateCorruptError, match="continuation.version"):
        store.claim_pause(
            scope,
            run_id,
            expected_version=version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=expectation,
            grant_id=grant.grant_id,
        )

    assert executed == []
    # State, version and history are untouched, and the grant was not consumed.
    assert _raw_state(store, run_id) == before
    still = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert still is not None and still.consumed_at is None and still.revoked_at is None


@pytest.mark.parametrize("value", [1.9, "1"])
def test_a_non_integer_continuation_version_refuses_a_new_pause(
    tmp_path: Path, value: object
) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    _insert_corrupt_continuation_version(store, run_id, value)
    before = _raw_state(store, run_id)

    with pytest.raises(RunStateCorruptError, match="continuation.version"):
        store.record_pause_with_grant(
            scope,
            run_id,
            continuation=replace(state.continuation, started_at="2026-12-17T01:00:00+00:00"),
            approval=state.approvals[-1],
        )

    assert executed == []
    # Nothing was appended: the write refused before it inserted anything.
    assert _raw_state(store, run_id) == before


def test_a_valid_next_version_is_still_written(tmp_path: Path) -> None:
    """The strict check must not reject a correct integer record."""
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    next_version = _version(store, scope, run_id) + 1

    written = store.record_pause_with_grant(
        scope,
        run_id,
        continuation=replace(state.continuation, started_at="2026-12-17T02:00:00+00:00"),
        approval=state.approvals[-1],
    )

    assert written == next_version
    assert _version(store, scope, run_id) == next_version
    assert executed == []


def test_a_valid_pause_writes_the_pause_and_approval(tmp_path: Path) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    before_count = _records(store)

    written = store.record_pause_with_grant(
        scope,
        run_id,
        continuation=replace(state.continuation, started_at="2026-12-17T03:00:00+00:00"),
        approval=state.approvals[-1],
    )

    assert written == _version(store, scope, run_id)
    # One continuation row and one approval entry, in the same transaction.
    assert _records(store) == before_count + 2
    after = store.run_state(scope, run_id)
    assert after.continuation is not None
    assert after.continuation.started_at == "2026-12-17T03:00:00+00:00"
    assert after.approvals and after.approvals[-1].decision == "pending"
    assert executed == []


def test_cancel_revokes_the_grant_and_records_the_approval_rejected(tmp_path: Path) -> None:
    """AutoPresetRunner.cancel is a rejection: revoke the grant, record the fact."""
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None
    fact = replace(
        state.approvals[-1],
        decision="rejected",
        recorded_at="2026-12-17T04:00:00+00:00",
    )

    cancelled = preset.cancel(auto_run_id, reason="rejected_by_user", reject_fact=fact)

    assert cancelled is not None and cancelled["status"] == "cancelled"
    after = store.run_state(scope, run_id)
    assert after.continuation is not None
    assert after.approvals and after.approvals[-1].decision == "rejected"
    revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert revoked is not None and revoked.revoked_at is not None
    assert revoked.consumed_at is None
    assert executed == []
    # The revoked grant cannot authorize a resume claim.
    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=after.continuation_version,
            continuation=replace(after.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(after, binding.run.attempt_id),
        )
    assert exc.value.code == "approval_grant_revoked"
    assert executed == []


def test_cancel_without_explicit_fact_revokes_grant_and_marks_approval_rejected(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None

    cancelled = preset.cancel(auto_run_id, reason="cancelled_by_user")

    assert cancelled is not None and cancelled["status"] == "cancelled"
    after = store.run_state(scope, run_id)
    assert after.approvals and after.approvals[-1].decision == "rejected"
    revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert revoked is not None and revoked.revoked_at is not None
    assert revoked.consumed_at is None
    assert executed == []
    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=after.continuation_version,
            continuation=replace(after.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(after, binding.run.attempt_id),
        )
    assert exc.value.code == "approval_grant_revoked"


def test_cancel_after_a_claimed_pause_returns_already_claimed_without_terminal_outcome(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    assert store.claim_pause(
        scope,
        run_id,
        expected_version=state.continuation_version,
        continuation=replace(state.continuation, claimed=True, paused_call=None),
        approval=_grant_expectation(state, binding.run.attempt_id),
    )

    cancelled = preset.cancel(auto_run_id, reason="cancelled_by_user")

    # The pause is already claimed by the active Run: cancel clears only the
    # stale local state and returns an explicit refusal, never a false CANCELLED.
    assert cancelled is not None
    assert cancelled["status"] == "already_claimed"
    assert cancelled["error_code"] == "resume_already_claimed"
    assert cancelled["status"] != "cancelled"
    assert auto_run_id not in preset._paused_runs
    after = store.run_state(scope, run_id)
    assert after.continuation is not None and after.continuation.claimed is True
    # No durable terminal outcome is written for the active Run: its completion
    # is owned by the execution path/STOP, not by this stale local cancel.
    assert after.outcome is None
    # The claim already consumed the grant atomically; cancel has no active
    # grant to revoke and must not raise DurablePauseRefused.
    spent = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert spent is not None and spent.consumed_at is not None and spent.revoked_at is None
    assert after.approvals and after.approvals[-1].decision == "pending"
    assert executed == []


@pytest.mark.parametrize("failure", ["raise", "false"])
def test_cancel_does_not_hide_a_failed_grant_revoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None
    fact = replace(
        state.approvals[-1],
        decision="rejected",
        recorded_at="2026-12-18T00:00:00+00:00",
    )
    original = store.revoke_approval_grant

    def fail_revoke(*args: object, **kwargs: object) -> bool:
        if failure == "raise":
            raise RuntimeError("approval store unavailable")
        return False

    monkeypatch.setattr(store, "revoke_approval_grant", fail_revoke)

    with pytest.raises(ApprovalRejectionRefused) as exc:
        preset.cancel(auto_run_id, reason="rejected_by_user", reject_fact=fact)

    assert exc.value.code == "approval_grant_revoke_failed"
    # Cancel revokes first: a failed revoke leaves the pause and approval as
    # they were, reports the failure, and keeps the pause for a retry.
    after = store.run_state(scope, run_id)
    assert after.approvals and after.approvals[-1].decision == "pending"
    assert after.outcome is None
    active = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert active is not None and active.revoked_at is None and active.consumed_at is None
    assert auto_run_id in preset._paused_runs
    assert executed == []

    monkeypatch.setattr(store, "revoke_approval_grant", original)
    retried = preset.cancel(auto_run_id, reason="rejected_by_user")
    assert retried is not None and retried["status"] == "cancelled"
    after_retry = store.run_state(scope, run_id)
    assert after_retry.approvals and after_retry.approvals[-1].decision == "rejected"
    assert after_retry.outcome is not None
    revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert revoked is not None and revoked.revoked_at is not None
    assert executed == []


def test_cancel_does_not_hide_a_failed_rejection_fact_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None
    original = store.record_approvals

    def fail_records(*args: object, **kwargs: object) -> int:
        raise RuntimeError("approval fact store unavailable")

    monkeypatch.setattr(store, "record_approvals", fail_records)

    with pytest.raises(ApprovalRejectionRefused) as exc:
        preset.cancel(auto_run_id, reason="cancelled_by_user")

    assert exc.value.code == "approval_rejection_not_recorded"
    after = store.run_state(scope, run_id)
    assert after.approvals and after.approvals[-1].decision == "pending"
    assert after.outcome is None
    revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert revoked is not None and revoked.revoked_at is not None
    assert auto_run_id in preset._paused_runs
    assert executed == []

    monkeypatch.setattr(store, "record_approvals", original)
    retried = preset.cancel(auto_run_id, reason="cancelled_by_user")
    assert retried is not None and retried["status"] == "cancelled"
    after_retry = store.run_state(scope, run_id)
    assert after_retry.approvals and after_retry.approvals[-1].decision == "rejected"
    assert after_retry.outcome is not None
    assert executed == []


def test_cancel_loses_a_claim_race_without_writing_terminal_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claim wins between cancel's pause read and its grant revoke.

    The revoke transaction checks the pause claim state and revokes in one
    step. Here the claim commits just before the revoke transaction, so
    revoke sees claimed, cancel returns already_claimed and writes neither a
    rejected approval fact nor a durable terminal outcome.
    """
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None
    original = store.revoke_approval_grant
    raced = {"claimed": False}

    def claim_then_revoke(*args: object, **kwargs: object) -> bool:
        assert store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, binding.run.attempt_id),
        )
        raced["claimed"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "revoke_approval_grant", claim_then_revoke)

    result = preset.cancel(auto_run_id, reason="cancelled_by_user")

    assert raced["claimed"] is True
    assert result is not None
    assert result["status"] == "already_claimed"
    assert result["error_code"] == "resume_already_claimed"
    assert auto_run_id not in preset._paused_runs
    after = store.run_state(scope, run_id)
    assert after.continuation is not None and after.continuation.claimed is True
    assert after.outcome is None
    assert after.approvals and after.approvals[-1].decision == "pending"
    spent = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert spent is not None and spent.consumed_at is not None and spent.revoked_at is None
    assert executed == []


def test_reject_stored_pause_marks_approval_rejected_and_revokes_grant(tmp_path: Path) -> None:
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None

    result = reject_stored_pause(store, scope, run_id)

    assert result == "revoked"
    after = store.run_state(scope, run_id)
    assert after.approvals and after.approvals[-1].decision == "rejected"
    spent = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert spent is not None and spent.revoked_at is not None
    assert spent.consumed_at is None
    assert executed == []
    with pytest.raises(ApprovalGrantRefusedError) as exc:
        store.claim_pause(
            scope,
            run_id,
            expected_version=after.continuation_version,
            continuation=replace(after.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(after, binding.run.attempt_id),
        )
    assert exc.value.code == "approval_grant_revoked"


def test_agent_close_keeps_grant_for_restart_but_cancel_revokes_it(tmp_path: Path) -> None:
    """Agent.close is not a rejection: E05-T06 keeps the grant for restart.

    A real cancel rejects the approval and revokes the grant, so after close
    the preserved grant is the only path back and is consumed once on resume.
    """
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    auto_run_id = agent.last_auto_state["run_id"]
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None
    agent._pending_chat_approval = SimpleNamespace(auto_run_id=auto_run_id, desktop_once_rules=())
    agent.auto_preset = preset

    agent.close()

    assert auto_run_id not in preset._paused_runs
    after = store.run_state(scope, run_id)
    assert after.outcome is None
    assert after.approvals and after.approvals[-1].decision == "pending"
    preserved = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert preserved is not None and preserved.revoked_at is None and preserved.consumed_at is None
    assert executed == []

    # Same durable state after restart: the grant is still valid and consumed once.
    restarted = TaskRunStore(store.path)
    store._mark_unfinished_for_recovery()
    fresh = _new_agent(tmp_path, PauseCounterBrain())
    try:
        fresh_executed = _register_counter(fresh)
        fresh.resume_restarted_auto_run(run_id, store=restarted)
        assert fresh_executed == ["pending_network"]
        consumed = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert consumed is not None and consumed.consumed_at is not None
        assert consumed.revoked_at is None
        with pytest.raises(ChatApprovalUnavailable, match="resume_already_claimed"):
            fresh.resume_restarted_auto_run(run_id, store=restarted)
        assert fresh_executed == ["pending_network"]
    finally:
        fresh.close()


def test_reject_stored_pause_claim_race_writes_no_rejected_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same revoke-first order protects HTTP reject from a claim race."""
    _agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.approvals
    grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
    assert grant is not None and grant.revoked_at is None and grant.consumed_at is None
    original = store.revoke_approval_grant
    raced = {"claimed": False}

    def claim_then_revoke(*args: object, **kwargs: object) -> bool:
        assert store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, binding.run.attempt_id),
        )
        raced["claimed"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "revoke_approval_grant", claim_then_revoke)

    result = reject_stored_pause(store, scope, run_id)

    assert raced["claimed"] is True
    assert result == "claimed"
    after = store.run_state(scope, run_id)
    assert after.continuation is not None and after.continuation.claimed is True
    assert after.outcome is None
    assert after.approvals and after.approvals[-1].decision == "pending"
    spent = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
    assert spent is not None and spent.consumed_at is not None and spent.revoked_at is None
    assert executed == []
