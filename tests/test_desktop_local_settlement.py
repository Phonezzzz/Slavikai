"""Owner-scoped local Desktop lifecycle facts are not generic STOP settlement."""

from dataclasses import replace

import pytest

from core.desktop_runtime import DesktopCleanupReceipt
from core.task_run_storage import RunConflictError, TaskRunStore
from shared.task_run import ProducerKind, ProducerReport, RunScope, RunState, TransitionAuthority

SCOPE = RunScope("owner", "session")
INCARNATION = "incarnation-1"


def _claim(store):  # noqa: ANN001, ANN202
    admitted = store.admit(
        SCOPE, request_key="fixture", goal="synthetic", mode="desktop", request_fingerprint="a" * 64
    )
    return store.claim_desktop_run(admitted, session_incarnation=INCARNATION)


def test_local_desktop_cleanup_is_exact_and_sticky_unknown(tmp_path):  # noqa: ANN001
    store = TaskRunStore(tmp_path / "runs.db")
    claimed = _claim(store)
    assert claimed.state == RunState.RUNNING
    assert store.desktop_live_run_ready(claimed, session_incarnation=INCARNATION)
    assert not store.run_targets_reconciled(SCOPE, claimed.task_run_id)
    with pytest.raises(RunConflictError, match="cleanup unresolved"):
        store.submit_result(
            SCOPE,
            claimed.task_run_id,
            expected_version=claimed.version,
            report=ProducerReport(ProducerKind.DESKTOP, "synthetic"),
            reason_code="fixture",
        )
    with pytest.raises(RunConflictError, match="cleanup unresolved"):
        store.transition(
            SCOPE,
            claimed.task_run_id,
            expected_version=claimed.version,
            state=RunState.ABORTED,
            authority=TransitionAuthority.USER,
            reason_code="fixture",
        )
    assert (
        store.desktop_local_settlement(claimed, session_incarnation=INCARNATION).state == "pending"
    )
    with pytest.raises((LookupError, RunConflictError)):
        store.record_desktop_local_cleanup(
            replace(claimed, attempt_id="foreign"),
            session_incarnation=INCARNATION,
            receipt=DesktopCleanupReceipt(resources="confirmed"),
        )
    with pytest.raises((LookupError, RunConflictError)):
        store.record_desktop_local_cleanup(
            claimed,
            session_incarnation="other",
            receipt=DesktopCleanupReceipt(resources="confirmed"),
        )
    unknown = store.record_desktop_local_cleanup(
        claimed, session_incarnation=INCARNATION, receipt=DesktopCleanupReceipt(resources="unknown")
    )
    assert unknown.state == "unknown"
    assert not store.desktop_live_run_ready(claimed, session_incarnation=INCARNATION)
    assert not store.run_targets_reconciled(SCOPE, claimed.task_run_id)
    with pytest.raises(RunConflictError):
        store.record_desktop_local_cleanup(
            claimed,
            session_incarnation=INCARNATION,
            receipt=DesktopCleanupReceipt(resources="confirmed"),
        )
    assert store.desktop_local_settlement(claimed, session_incarnation=INCARNATION) == unknown
    assert not store.run_stop_requested(SCOPE.principal_id, claimed.task_run_id)


def test_desktop_unresolved_restart_never_fabricates_cleanup(tmp_path):  # noqa: ANN001
    store = TaskRunStore(tmp_path / "runs.db")
    claimed = _claim(store)
    store._mark_unfinished_for_recovery()
    reopened = TaskRunStore(store.path)
    assert (
        reopened.desktop_local_settlement(claimed, session_incarnation=INCARNATION).state
        == "pending"
    )
    with pytest.raises(RunConflictError):
        reopened.record_desktop_local_cleanup(
            claimed,
            session_incarnation=INCARNATION,
            receipt=DesktopCleanupReceipt(resources="confirmed"),
        )


def test_v15_upgrade_preserves_legacy_rows_and_never_backfills_receipts(tmp_path, monkeypatch):  # noqa: ANN001
    import sqlite3

    store = TaskRunStore(tmp_path / "runs.db")
    existing = store.admit(
        SCOPE, request_key="legacy", goal="synthetic", mode="desktop", request_fingerprint="a" * 64
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TABLE run_desktop_local_settlements")
        conn.execute("PRAGMA user_version=15")
        tables = [
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        baseline = {name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in tables}
    previous = store.path.read_bytes()
    upgrade = TaskRunStore._upgrade_desktop_local_settlement

    def interrupted(conn):  # noqa: ANN001, ANN202
        upgrade(conn)
        raise OSError("synthetic migration interruption")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_desktop_local_settlement", staticmethod(interrupted))
        with pytest.raises(OSError, match="synthetic migration interruption"):
            TaskRunStore(store.path)
    assert previous == store.path.read_bytes()
    reopened = TaskRunStore(store.path)
    assert reopened.get(SCOPE, existing.task_run_id) == existing
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (16,)
        assert baseline == {
            name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in tables
        }
        assert conn.execute("SELECT count(*) FROM run_desktop_local_settlements").fetchone() == (0,)
        conn.execute("DROP TRIGGER immutable_desktop_local_settlement_update")
    corrupted = store.path.read_bytes()
    with pytest.raises(RuntimeError, match="v16"):
        TaskRunStore(store.path)
    assert corrupted == store.path.read_bytes()


def test_desktop_decision_cas_repause_and_terminal_receipt_preserve_exact_identity(tmp_path):  # noqa: ANN001
    store = TaskRunStore(tmp_path / "runs.db")
    claimed = _claim(store)
    first = store.bind_desktop_decision(
        claimed,
        session_incarnation=INCARNATION,
        identity="first",
        expected_previous=None,
        expected_version=0,
    )
    assert first.decision_identity == "first" and first.decision_version == 1
    with pytest.raises(RunConflictError):
        store.bind_desktop_decision(
            claimed,
            session_incarnation=INCARNATION,
            identity="stale",
            expected_previous=None,
            expected_version=0,
        )
    second = store.bind_desktop_decision(
        claimed,
        session_incarnation=INCARNATION,
        identity="second",
        expected_previous="first",
        expected_version=1,
    )
    assert second.decision_version == 2 and second.decision_identity == "second"
    with pytest.raises(RunConflictError):
        store.bind_desktop_decision(
            claimed,
            session_incarnation=INCARNATION,
            identity="stale",
            expected_previous="first",
            expected_version=1,
        )
    final = store.record_desktop_local_cleanup(
        claimed,
        session_incarnation=INCARNATION,
        receipt=DesktopCleanupReceipt(resources="confirmed"),
    )
    assert (
        final.state == "confirmed"
        and final.decision_identity == "second"
        and final.decision_version == 2
    )
    with pytest.raises(RunConflictError):
        store.bind_desktop_decision(
            claimed,
            session_incarnation=INCARNATION,
            identity="third",
            expected_previous="second",
            expected_version=2,
        )


def test_desktop_not_started_is_terminal_only_before_live_decision(tmp_path):  # noqa: ANN001
    store = TaskRunStore(tmp_path / "runs.db")
    claimed = _claim(store)
    with pytest.raises(RunConflictError):
        store.record_desktop_not_started(claimed, session_incarnation="foreign")
    fact = store.record_desktop_not_started(claimed, session_incarnation=INCARNATION)
    assert fact.state == "not_started" and fact.receipt == DesktopCleanupReceipt()
    assert store.get(SCOPE, claimed.task_run_id).state == RunState.ABORTED
    assert not store.desktop_live_run_ready(claimed, session_incarnation=INCARNATION)
    with pytest.raises(RunConflictError):
        store.record_desktop_local_cleanup(
            claimed,
            session_incarnation=INCARNATION,
            receipt=DesktopCleanupReceipt(resources="confirmed"),
        )
    other = TaskRunStore(tmp_path / "other.db")
    pending = _claim(other)
    other.bind_desktop_decision(
        pending,
        session_incarnation=INCARNATION,
        identity="live-decision",
        expected_previous=None,
        expected_version=0,
    )
    with pytest.raises(RunConflictError):
        other.record_desktop_not_started(pending, session_incarnation=INCARNATION)
    other._mark_unfinished_for_recovery()
    with pytest.raises(RunConflictError):
        other.record_desktop_not_started(pending, session_incarnation=INCARNATION)


@pytest.mark.parametrize("observed", [False, True])
def test_desktop_not_started_refuses_any_dispatch_evidence(tmp_path, observed):  # noqa: ANN001
    store = TaskRunStore(tmp_path / "runs.db")
    claimed = _claim(store)
    permit = store.admit_tool_dispatch(
        SCOPE.principal_id, claimed.task_run_id, "fixture", "a" * 64, session_id=SCOPE.session_id
    )
    assert permit is not None
    if observed:
        store.finish_tool_dispatch(SCOPE.principal_id, claimed.task_run_id, permit, "b" * 64)
    with pytest.raises(RunConflictError):
        store.record_desktop_not_started(claimed, session_incarnation=INCARNATION)
    assert (
        store.desktop_local_settlement(claimed, session_incarnation=INCARNATION).state == "pending"
    )
