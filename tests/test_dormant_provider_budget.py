"""Synthetic SQLite-only budget ledger tests. No provider, wire, or real command."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

from core.run_state_stop import (
    RunStopCorruptError,
    RunStopError,
    StopTargetReport,
    StopTargetState,
    UnifiedStop,
)
from core.task_run_storage import RunConflictError, TaskRunStore, UIReferenceAdmission
from shared.dialogue_references import InputReference, UIGoalReference
from shared.provider_budget import (
    ProviderAttemptOutcome,
    ProviderBudgetEnvelope,
    ProviderBudgetUnit,
)
from shared.task_run import (
    ProducerKind,
    ProducerReport,
    RunScope,
    RunState,
    TransitionAuthority,
    sha256_hex,
)

SCOPE = RunScope("owner", "session")
ROUTE = "a" * 64
RAW = "synthetic private wire material should never be copied into ledger"


def _fresh(path: Path, *, cap=1000, attempts=4, unit=ProviderBudgetUnit.TOKENS):
    store = TaskRunStore(path)
    run = store.admit(
        SCOPE,
        request_key=uuid4().hex,
        goal="synthetic legacy goal",
        mode="auto",
        request_fingerprint="b" * 64,
    )
    env = ProviderBudgetEnvelope(
        SCOPE,
        run.task_run_id,
        run.attempt_id,
        ROUTE,
        unit,
        cap,
        attempts,
        (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
    )
    return store, run, env


def _start(store, run, env):
    store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    return store.transition(
        SCOPE,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )


def _reserve(store, run, env, *, nonce=None, amount=100, **kw):
    nonce = nonce or str(uuid4())
    params = dict(
        run_attempt_id=run.attempt_id,
        route_digest=env.route_digest,
        unit=env.unit,
        request_nonce=nonce,
        request_digest=sha256_hex(RAW),
        reserved_amount=amount,
    )
    params.update(kw)
    return store.reserve_provider_attempt(run.scope, run.task_run_id, **params), nonce


def _finish(
    store,
    run,
    env,
    permit,
    nonce,
    *,
    receipt=None,
    outcome=ProviderAttemptOutcome.OBSERVED,
    amount=30,
    **kw,
):
    params = dict(
        run_attempt_id=run.attempt_id,
        route_digest=env.route_digest,
        unit=env.unit,
        request_nonce=nonce,
        request_digest=sha256_hex(RAW),
        receipt_digest=receipt or sha256_hex(permit),
        outcome=outcome,
        reported_amount=amount,
    )
    params.update(kw)
    store.finish_provider_attempt(run.scope, run.task_run_id, permit, **params)


def test_exact_enrollment_and_conservative_units_count_idempotent_receipt(tmp_path):
    store, run, env = _fresh(
        tmp_path / "runs.db", cap=200, attempts=2, unit=ProviderBudgetUnit.EUR_MICROS
    )
    store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    with pytest.raises(RunStopError, match="envelope_changed"):
        store.enroll_provider_budget(
            SCOPE, run.task_run_id, expected_version=0, envelope=replace(env, amount_cap=201)
        )
    running = _start(store, run, env)
    with pytest.raises(RunStopError, match="fresh_admission"):
        store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    a, n = _reserve(store, running, env, amount=100)
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["remaining_amount"] == 100
    _finish(store, running, env, a, n, amount=30)
    _finish(store, running, env, a, n, amount=30)
    with pytest.raises(RunStopError, match="attempt_mismatch"):
        _finish(store, running, env, a, n, amount=31)
    with pytest.raises(RunStopError, match="already_reserved"):
        _reserve(store, running, env, nonce=n)
    b, m = _reserve(store, running, env, amount=170)
    # Known refusal charges its full reserved integer amount, not a guessed refund.
    _finish(store, running, env, b, m, outcome=ProviderAttemptOutcome.REFUSED, amount=None)
    status = TaskRunStore(store.path).run_provider_budget_status(SCOPE, run.task_run_id)
    assert status == {
        "status": "observed",
        "unit": "eur_micros",
        "amount_cap": 200,
        "max_attempts": 2,
        "attempt_count": 2,
        "pending_attempts": 0,
        "deadline_at": env.deadline_at,
        "reserved_amount": 0,
        "observed_amount": 30,
        "conservatively_charged_amount": 170,
        "remaining_amount": 0,
    }
    with pytest.raises(RunStopError, match="exhausted"):
        _reserve(store, running, env, amount=1)
    with sqlite3.connect(store.path) as conn:
        assert RAW not in "\n".join(conn.iterdump())
        for statement in (
            "DELETE FROM run_provider_budgets",
            "DELETE FROM run_provider_attempts",
            "UPDATE run_provider_budgets SET amount_cap=999",
            "UPDATE run_provider_attempts SET charged_amount=0",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                conn.execute(statement)


def test_pending_unknown_blocks_retry_result_tool_stop_and_recovery(tmp_path):
    store, run, env = _fresh(tmp_path / "runs.db")
    run = _start(store, run, env)
    a, n = _reserve(store, run, env)
    store = TaskRunStore(store.path)
    status = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert status["pending_attempts"] == 1 and status["reserved_amount"] == 100
    with pytest.raises(RunStopError, match="usage_unknown"):
        _reserve(store, run, env)
    with pytest.raises(RunStopError, match="usage_unknown"):
        store.admit_tool_dispatch(SCOPE.principal_id, run.task_run_id, "probe_read", "c" * 64)
    with pytest.raises(RunConflictError, match="unresolved"):
        store.submit_result(
            SCOPE,
            run.task_run_id,
            expected_version=run.version,
            report=ProducerReport(ProducerKind.MODEL, "synthetic"),
            reason_code="done",
        )
    assert not store.run_targets_reconciled(SCOPE, run.task_run_id)
    store._mark_unfinished_for_recovery()
    recovered = store.get(SCOPE, run.task_run_id)
    with pytest.raises(RunConflictError, match="unresolved"):
        store.transition(
            SCOPE,
            run.task_run_id,
            expected_version=recovered.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RECOVERY,
            reason_code="resume",
        )
    report = StopTargetReport("target", StopTargetState.CONFIRMED, "synthetic proof")
    result = UnifiedStop(store).stop(
        SCOPE.principal_id, run.task_run_id, (report,), expected_targets=("target",)
    )
    assert result.requested and result.unconfirmed and not result.stopped
    assert result.pending_dispatches == 0 and result.pending_provider_attempts == 1
    assert result.to_payload()["pending_provider_attempts"] == 1
    # Invalid or untrusted receipt leaves pending and STOP unconfirmed.
    with pytest.raises(RunStopError, match="usage_unknown"):
        _finish(store, run, env, a, n, amount=101)
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["pending_attempts"] == 1
    with pytest.raises(RunStopError, match="attempt_mismatch"):
        _finish(store, run, env, a, n, request_digest="d" * 64)
    _finish(store, run, env, a, n, amount=50)
    final = UnifiedStop(store).status(SCOPE.principal_id, run.task_run_id)
    assert final.pending_provider_attempts == 0 and final.stopped
    assert (
        store.admit_tool_dispatch(SCOPE.principal_id, run.task_run_id, "probe_read", "c" * 64)
        is None
    )


def test_exact_scope_route_unit_receipt_and_nonce(tmp_path):
    store, run, env = _fresh(tmp_path / "runs.db")
    run = _start(store, run, env)
    with pytest.raises(LookupError):
        store.run_provider_budget_status(RunScope("foreign", SCOPE.session_id), run.task_run_id)
    for kw in (
        {"route_digest": "d" * 64},
        {"unit": ProviderBudgetUnit.USD_MICROS},
        {"run_attempt_id": str(uuid4())},
    ):
        with pytest.raises(RunStopError):
            _reserve(store, run, env, **kw)
    a, n = _reserve(store, run, env)
    for kw in (
        {"route_digest": "d" * 64},
        {"unit": ProviderBudgetUnit.USD_MICROS},
        {"run_attempt_id": str(uuid4())},
        {"request_nonce": str(uuid4())},
        {"request_digest": "d" * 64},
    ):
        with pytest.raises(RunStopError):
            _finish(store, run, env, a, n, **kw)
    with pytest.raises(LookupError):
        _finish(store, replace(run, scope=RunScope("foreign", SCOPE.session_id)), env, a, n)
    _finish(store, run, env, a, n)
    b, m = _reserve(store, run, env)
    with pytest.raises(RunStopError, match="receipt_reused"):
        _finish(store, run, env, b, m, receipt=sha256_hex(a))
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["pending_attempts"] == 1
    _finish(store, run, env, b, m)


def test_no_enrollment_pending_tool_deadline_and_request_unit(tmp_path, monkeypatch):
    store, run, env = _fresh(
        tmp_path / "runs.db", cap=10, attempts=2, unit=ProviderBudgetUnit.REQUESTS
    )
    run = _start(store, run, env)
    with pytest.raises(RunStopError, match="exhausted"):
        _reserve(store, run, env, amount=2)
    dispatch = store.admit_tool_dispatch(
        SCOPE.principal_id, run.task_run_id, "probe_read", "d" * 64, session_id=SCOPE.session_id
    )
    with pytest.raises(RunStopError, match="dispatch_unresolved"):
        _reserve(store, run, env, amount=1)
    store.finish_tool_dispatch(SCOPE.principal_id, run.task_run_id, dispatch, "e" * 64)
    a, n = _reserve(store, run, env, amount=1)
    with pytest.raises(RunStopError, match="usage_unknown"):
        _finish(store, run, env, a, n, amount=0)

    class Future(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(env.deadline_at) + timedelta(seconds=1)

    monkeypatch.setattr("core.task_run_storage.datetime", Future)
    # Late authoritative receipt remains truthful but cannot grant a new wire attempt.
    _finish(store, run, env, a, n, amount=1)
    with pytest.raises(RunStopError, match="deadline_exhausted"):
        _reserve(store, run, env, amount=1)
    other = store.admit(
        SCOPE, request_key="not-enrolled", mode="ask", goal="new", request_fingerprint="a" * 64
    )
    other = store.transition(
        SCOPE,
        other.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    with pytest.raises(RunStopError, match="not_enrolled"):
        _reserve(store, other, env, amount=1)
    status = UnifiedStop(store).status(SCOPE.principal_id, other.task_run_id)
    assert status.pending_provider_attempts == 0 and not status.requested


def test_concurrent_budget_and_stop_linearize(tmp_path):
    store, run, env = _fresh(tmp_path / "runs.db", cap=100)
    run = _start(store, run, env)

    def reserve(_):
        try:
            return _reserve(store, run, env, amount=100)
        except RunStopError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, range(2)))
    assert sum(x is not None for x in results) == 1
    status = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert status["attempt_count"] == 1 and status["remaining_amount"] == 0
    store2, run2, env2 = _fresh(tmp_path / "race.db")
    run2 = _start(store2, run2, env2)

    def reserve_race():
        try:
            return _reserve(store2, run2, env2)
        except RunStopError:
            return None

    def stop_race():
        return UnifiedStop(store2).stop(SCOPE.principal_id, run2.task_run_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempt = pool.submit(reserve_race)
        stop = pool.submit(stop_race)
        accepted = attempt.result()
        stop.result()
    status = store2.run_provider_budget_status(SCOPE, run2.task_run_id)
    assert status["attempt_count"] == int(accepted is not None)
    stopped = UnifiedStop(store2).status(SCOPE.principal_id, run2.task_run_id)
    assert stopped.requested and stopped.pending_provider_attempts == int(accepted is not None)
    with pytest.raises(RunStopError, match="fence_active"):
        _reserve(store2, run2, env2)


def test_dormant_ui_run_cannot_enroll_or_reserve(tmp_path):
    store, _, env = _fresh(tmp_path / "runs.db")
    source = InputReference(uuid4().hex, "chat", "user", None, 1, "b" * 64)
    proof = UIReferenceAdmission(
        SCOPE,
        f"lineage:{uuid4().hex}",
        f"rev:{uuid4().hex}",
        (source,),
        UIGoalReference(source.message_id, source.digest),
    )
    run = store.admit_ui_reference(
        SCOPE,
        request_key="d" * 64,
        mode="ask",
        request_fingerprint="e" * 64,
        proof=proof,
        expected_transcript_revision=proof.admission_transcript_cas,
        expected_session_lineage_id=proof.session_lineage_id,
        expected_ui_goal=proof.ui_goal,
    )
    env = replace(env, task_run_id=run.task_run_id, run_attempt_id=run.attempt_id)
    with pytest.raises(RunStopError, match="ui_reference_dormant"):
        store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    with pytest.raises(RunStopError, match="ui_reference_dormant"):
        _reserve(store, run, env)
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["status"] == "not_enrolled"


def test_v14_upgrade_rollback_preserves_existing_rows_and_no_backfill(tmp_path, monkeypatch):
    store, run, env = _fresh(tmp_path / "runs.db")
    with sqlite3.connect(store.path) as conn:
        from tests.ordinary_ask_schema_fixture import empty_v16_to_v15_fixture

        empty_v16_to_v15_fixture(conn)
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("DROP TABLE run_provider_budgets")
        conn.execute("PRAGMA user_version=14")
        table_names = [
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        baseline = {name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in table_names}
    previous = store.path.read_bytes()
    upgrade = TaskRunStore._upgrade_provider_budget

    def interrupted(conn):
        upgrade(conn)
        raise OSError("synthetic migration interruption")

    with monkeypatch.context() as patch:
        patch.setattr(TaskRunStore, "_upgrade_provider_budget", staticmethod(interrupted))
        with pytest.raises(OSError, match="synthetic migration interruption"):
            TaskRunStore(store.path)
    assert store.path.read_bytes() == previous
    store = TaskRunStore(store.path)
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (17,)
        assert baseline == {
            name: conn.execute(f"SELECT * FROM {name}").fetchall() for name in table_names
        }
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["status"] == "not_enrolled"
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER immutable_provider_budget_update")
    old = store.path.read_bytes()
    with pytest.raises(RuntimeError, match="v15"):
        TaskRunStore(store.path)
    assert store.path.read_bytes() == old


def test_exact_legacy_empty_workspace_stop_and_pending_provider_projection(tmp_path):
    import asyncio

    from core.workspace_process_registry import WorkspaceProcessRegistry
    from server.http.common.run_stop import RunStopCaller
    from tests.test_workspace_process_tools import FakeProcessBackend

    for pending in (False, True):
        root = tmp_path / str(pending)
        store, run, env = _fresh(root / "runs.db")
        run = _start(store, run, env)
        if pending:
            _reserve(store, run, env)
        backend = FakeProcessBackend()
        registry = WorkspaceProcessRegistry(root / "processes.sqlite3", backend=backend)
        caller = RunStopCaller(None, task_run_store=store, process_registry=registry)
        outcome = asyncio.run(caller.stop(principal_id=SCOPE.principal_id, run_id=run.task_run_id))
        assert outcome.settled is not pending
        assert outcome.unconfirmed is pending
        projection = outcome.to_payload()["workspace_processes"]
        assert projection["pending_provider_attempts"] == int(pending)
        assert projection["pending_dispatches"] == 0
        assert projection["expected_targets"] == []
        assert backend.spawn_calls == [] and backend.kill_calls == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("amount_cap", True),
        ("amount_cap", 0),
        ("amount_cap", 2**53),
        ("max_attempts", False),
        ("max_attempts", 4097),
        ("unit", "tokens"),
        ("route_digest", "not digest"),
        ("deadline_at", "2027-01-01T00:00:00Z"),
        ("run_attempt_id", uuid4().hex),
    ],
)
def test_strict_envelope_types(tmp_path, field, value):
    _, _, env = _fresh(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        replace(env, **{field: value})


def test_attempt_count_cap_independent_of_resource_amount(tmp_path):
    store, run, env = _fresh(tmp_path / "runs.db", cap=1000, attempts=1)
    run = _start(store, run, env)
    a, n = _reserve(store, run, env, amount=1)
    _finish(store, run, env, a, n, amount=0)
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["remaining_amount"] == 1000
    with pytest.raises(RunStopError, match="exhausted"):
        _reserve(store, run, env, amount=1)


def test_provider_enrollment_refuses_stop_or_expired_admission(tmp_path):
    store, run, env = _fresh(tmp_path / "runs.db")
    past = replace(env, deadline_at=(datetime.now(UTC) - timedelta(seconds=1)).isoformat())
    with pytest.raises(RunStopError, match="deadline_exhausted"):
        store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=past)
    store.request_run_stop(SCOPE.principal_id, run.task_run_id)
    with pytest.raises(RunStopError, match="fence_active"):
        store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["status"] == "not_enrolled"


def test_unknown_or_corrupt_accounting_refuses_not_estimates(tmp_path):
    store, run, env = _fresh(tmp_path / "runs.db")
    run = _start(store, run, env)
    a, n = _reserve(store, run, env)
    with pytest.raises(ValueError):
        _finish(store, run, env, a, n, outcome="unknown", amount=None)
    with sqlite3.connect(store.path) as conn:
        conn.execute("DROP TRIGGER immutable_provider_attempt_update")
        conn.execute("UPDATE run_provider_attempts SET request_digest=?", ("x" * 64,))
    with pytest.raises(RunStopCorruptError):
        store.run_provider_budget_status(SCOPE, run.task_run_id)
    with pytest.raises(RunStopCorruptError):
        store.admit_tool_dispatch(SCOPE.principal_id, run.task_run_id, "probe_read", "c" * 64)
    store.request_run_stop(SCOPE.principal_id, run.task_run_id)
    with pytest.raises(RunStopCorruptError):
        store.run_stop_status(SCOPE.principal_id, run.task_run_id)
