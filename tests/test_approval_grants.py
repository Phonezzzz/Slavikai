"""E05-T06: one-time, expiring, exactly-bound approval grants.

A pause writes one authoritative grant. A resume may consume it only for the
same principal/session, run attempt, call, subject, pause revision, policy and
category scope, before expiry, and exactly once. Every refusal writes nothing.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from core.agent_tools import ChatApprovalUnavailable
from core.task_run_storage import ApprovalGrantRefusedError, TaskRunStore
from shared.task_run import RunStateCorruptError, sha256_hex
from tests.test_run_state_recovery import _pause
from tests.test_run_state_resume_findings import _grant_expectation, _records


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
