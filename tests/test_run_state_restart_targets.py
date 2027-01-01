"""E05-T05 / K-7: restart reconciliation of run targets without duplicates.

A worker restart must not trust a live handle list for ownership. The durable
RunState ``processes`` record of the run is the only authority for
``(principal_id, run_id)``; the broker is an observation. Each target gets a
separate settlement, and a run with an unreconciled target cannot be resumed.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from core.auto_preset import AutoContinuationUnavailable, AutoPresetRunner
from core.run_state_targets import (
    ReconcileAction,
    RunTargetError,
    RunTargetSettlementConflictError,
    TargetResolution,
    plan_restart_targets,
)
from core.task_run_storage import RunTargetsUnreconciledError, TaskRunStore
from shared.task_run import (
    RunProcessRef,
    RunScope,
    RunState,
    RunStateCorruptError,
    TransitionAuthority,
)
from shared.tool_capture import CaptureBinding
from tests.test_run_state_resume_findings import _grant_expectation, _pause

NOW = "2026-12-17T10:00:00+00:00"


def _store(tmp_path: Path) -> TaskRunStore:
    return TaskRunStore(tmp_path / "runs.db")


def _run(store: TaskRunStore, *, scope: RunScope | None = None) -> str:
    if scope is None:
        scope = RunScope("owner", "session")
    admitted = store.admit(
        scope,
        request_key="restart-targets",
        goal="restart reconciliation",
        mode="auto",
        request_fingerprint="a" * 64,
    )
    store.transition(
        scope,
        admitted.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    return admitted.task_run_id


def _ref(handle_id: str = "handle-1", generation: int = 1) -> RunProcessRef:
    return RunProcessRef(
        process_id="process-1",
        owner="host_bridge",
        started_at=NOW,
        handle_id=handle_id,
        generation=generation,
    )


def _settlement_count(store: TaskRunStore) -> int:
    with sqlite3.connect(store.path) as conn:
        return conn.execute("SELECT COUNT(*) FROM run_target_settlements").fetchone()[0]


def test_restart_restores_binding_only_from_authoritative_run_state(tmp_path: Path) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 2),))

    bindings = store.process_bindings()
    assert [(b.scope, b.task_run_id, b.ref.process_id) for b in bindings] == [
        (scope, run_id, "process-1")
    ]

    # The broker reports no owner at all: the binding alone comes from RunState.
    settled = store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 2}])

    assert len(settled) == 1
    row = settled[0]
    assert row.action is ReconcileAction.RESTORE
    assert row.resolution is TargetResolution.RESTORED
    assert (row.process_id, row.principal_id, row.session_id, row.task_run_id) == (
        "process-1",
        "owner",
        "session",
        run_id,
    )
    assert row.evidence == ""
    assert store.run_targets_reconciled(scope, run_id) is True
    assert store.unresolved_target_settlements() == ()


def test_generation_alone_does_not_restore_owner_from_live_observation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)

    settled = store.reconcile_restart_targets(
        [
            {
                "handle_id": "unknown-handle",
                "generation": 1,
                # Broker fields are not an authority; they must not restore owner.
                "principal_id": "owner",
                "run_id": run_id,
            }
        ]
    )

    assert settled[0].action is ReconcileAction.TERMINATE
    assert settled[0].resolution is TargetResolution.UNCONFIRMED
    assert settled[0].principal_id is None and settled[0].task_run_id is None
    assert [item.handle_id for item in store.unresolved_target_settlements()] == ["unknown-handle"]
    assert store.run_targets_reconciled(scope, run_id) is True

    confirmed = store.reconcile_restart_targets(
        [{"handle_id": "unknown-handle", "generation": 1}],
        {("unknown-handle", 1): "cgroup empty and scope exited"},
    )
    assert confirmed[0].resolution is TargetResolution.TERMINATED_CONFIRMED
    assert confirmed[0].evidence == "cgroup empty and scope exited"
    assert store.unresolved_target_settlements() == ()


def test_stale_generation_is_terminated_and_missing_target_blocks_until_confirmed(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 2),))

    # A live handle of an older generation never restores the new binding; the
    # durable generation 2 target is absent and also needs confirmation.
    settled = store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])
    actions = {(row.handle_id, row.generation): row for row in settled}
    assert actions[("handle-1", 1)].action is ReconcileAction.TERMINATE
    assert actions[("handle-1", 2)].action is ReconcileAction.TERMINATE
    assert all(row.resolution is TargetResolution.UNCONFIRMED for row in settled)
    assert store.run_targets_reconciled(scope, run_id) is False

    # Confirming only the stale handle still leaves the recorded target open.
    store.reconcile_restart_targets(
        [{"handle_id": "handle-1", "generation": 1}],
        {("handle-1", 1): "old scope gone"},
    )
    assert store.run_targets_reconciled(scope, run_id) is False

    store.reconcile_restart_targets(
        [],
        {("handle-1", 2): "recorded scope gone"},
    )
    assert store.run_targets_reconciled(scope, run_id) is True

    # Idempotent repeat without new evidence keeps the confirmed settlement.
    repeated = store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])
    assert {row.resolution for row in repeated} == {TargetResolution.TERMINATED_CONFIRMED}
    assert store.run_targets_reconciled(scope, run_id) is True
    assert _settlement_count(store) == 2


def test_reported_binding_conflict_terminates_with_durable_identity(tmp_path: Path) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))

    settled = store.reconcile_restart_targets(
        [
            {
                "handle_id": "handle-1",
                "generation": 1,
                "principal_id": "mallory",
                "run_id": "another-run",
            }
        ]
    )

    row = settled[0]
    assert row.action is ReconcileAction.TERMINATE
    assert row.resolution is TargetResolution.UNCONFIRMED
    # The owner stored with the settlement is the durable one, not the report.
    assert (row.principal_id, row.session_id, row.task_run_id, row.process_id) == (
        "owner",
        "session",
        run_id,
        "process-1",
    )
    assert store.run_targets_reconciled(scope, run_id) is False

    confirmed = store.reconcile_restart_targets(
        [{"handle_id": "handle-1", "generation": 1, "principal_id": "mallory"}],
        {("handle-1", 1): "conflicting child terminated"},
    )
    assert confirmed[0].resolution is TargetResolution.TERMINATED_CONFIRMED
    assert store.run_targets_reconciled(scope, run_id) is True


def test_absent_durable_target_requires_separate_confirmation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-7", 1),))

    actions = plan_restart_targets([], store.process_bindings())
    assert [(a.handle_id, a.generation, a.action, a.reason) for a in actions] == [
        ("handle-7", 1, ReconcileAction.TERMINATE, "no_live_handle")
    ]
    settled = store.reconcile_restart_targets([])
    assert settled[0].resolution is TargetResolution.UNCONFIRMED
    assert store.run_targets_reconciled(scope, run_id) is False

    confirmed = store.reconcile_restart_targets(
        [], {("handle-7", 1): "scope gone and cgroup empty"}
    )
    assert confirmed[0].resolution is TargetResolution.TERMINATED_CONFIRMED
    assert store.run_targets_reconciled(scope, run_id) is True


@pytest.mark.parametrize(
    "live",
    [
        ["not-an-object"],
        [{"generation": 1}],
        [{"handle_id": "handle-1"}],
        [{"handle_id": "", "generation": 1}],
        [{"handle_id": "handle-1", "generation": 0}],
        [{"handle_id": "handle-1", "generation": True}],
        [{"handle_id": "handle-1", "generation": 1, "argv": ["/bin/sh"]}],
        [{"handle_id": "handle-1", "generation": 1, "principal_id": 5}],
        [
            {"handle_id": "handle-1", "generation": 1},
            {"handle_id": "handle-1", "generation": 2},
        ],
        [{"handle_id": "x" * 200, "generation": 1}],
    ],
)
def test_malformed_or_duplicate_handles_are_typed_refusals(tmp_path: Path, live: object) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))

    with pytest.raises(RunTargetError, match="malformed_handle"):
        store.reconcile_restart_targets(live)

    assert _settlement_count(store) == 0
    assert store.run_targets_reconciled(scope, run_id) is False


def test_settlement_is_monotone_final_and_conflicts_are_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)

    first = store.reconcile_restart_targets([{"handle_id": "handle-9", "generation": 1}])
    assert first[0].resolution is TargetResolution.UNCONFIRMED

    repeated = store.reconcile_restart_targets([{"handle_id": "handle-9", "generation": 1}])
    assert repeated[0].resolution is TargetResolution.UNCONFIRMED
    assert _settlement_count(store) == 1

    confirmed = store.reconcile_restart_targets(
        [{"handle_id": "handle-9", "generation": 1}],
        {("handle-9", 1): "terminated confirmed"},
    )
    assert confirmed[0].resolution is TargetResolution.TERMINATED_CONFIRMED

    with pytest.raises(RunTargetSettlementConflictError, match="target_settlement_conflict"):
        store.reconcile_restart_targets(
            [{"handle_id": "handle-9", "generation": 1}],
            {("handle-9", 1): "different evidence"},
        )

    with sqlite3.connect(store.path) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="final target settlement"):
            conn.execute(
                "UPDATE run_target_settlements SET evidence = 'changed' "
                "WHERE handle_id = 'handle-9'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="immutable target settlement"):
            conn.execute("DELETE FROM run_target_settlements")

    with pytest.raises(RunTargetError, match="unknown_confirmation"):
        store.reconcile_restart_targets([], {("handle-9", 1): "ok"})
    with pytest.raises(RunTargetError, match="invalid_confirmations"):
        store.reconcile_restart_targets([], {"handle-9": "ok"})  # type: ignore[dict-item]
    with pytest.raises(RunTargetError, match="target_settlement_invalid_evidence"):
        store.reconcile_restart_targets(
            [{"handle_id": "handle-8", "generation": 1}],
            {("handle-8", 1): " bad "},
        )


def test_historical_restored_settlement_does_not_allow_resume_after_unconfirmed_recheck(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))

    restored = store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])
    assert restored[0].resolution is TargetResolution.RESTORED
    assert store.run_targets_reconciled(scope, run_id) is True

    # The target is gone and the new reconciliation has no confirmation yet.
    unchecked = store.reconcile_restart_targets([])
    assert unchecked[0].resolution is TargetResolution.UNCONFIRMED
    assert store.run_targets_reconciled(scope, run_id) is False

    # The historical restored settlement is kept and readable; history is append-only.
    current = store.target_settlement("handle-1", 1)
    assert current is not None and current.resolution is TargetResolution.RESTORED
    history = store.target_reconciliation_history()
    assert [(row.handle_id, row.generation, row.resolution) for row in history] == [
        ("handle-1", 1, TargetResolution.RESTORED),
        ("handle-1", 1, TargetResolution.UNCONFIRMED),
    ]
    assert [row.handle_id for row in store.unresolved_target_settlements()] == ["handle-1"]

    with pytest.raises(AutoContinuationUnavailable, match="resume_targets_unreconciled"):
        preset.resume(agent.last_auto_state["run_id"])
    assert executed == []

    # A fresh reconciliation that again matches the durable binding is current,
    # so the gate opens without any historical row being erased.
    again = store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])
    assert again[0].resolution is TargetResolution.RESTORED
    assert store.run_targets_reconciled(scope, run_id) is True
    assert [row.resolution for row in store.target_reconciliation_history()] == [
        TargetResolution.RESTORED,
        TargetResolution.UNCONFIRMED,
        TargetResolution.RESTORED,
    ]
    with sqlite3.connect(store.path) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="immutable target reconciliation"):
            conn.execute("DELETE FROM run_target_reconciliations")


def test_terminated_confirmed_final_stays_allowed_after_unconfirmed_recheck(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))
    assert store.reconcile_restart_targets([])[0].resolution is TargetResolution.UNCONFIRMED
    confirmed = store.reconcile_restart_targets([], {("handle-1", 1): "scope gone and confirmed"})
    assert confirmed[0].resolution is TargetResolution.TERMINATED_CONFIRMED
    assert store.run_targets_reconciled(scope, run_id) is True

    # Later observation without evidence keeps the confirmed final settlement:
    # the invariant accepts confirmed termination even if the latest check is open.
    repeated = store.reconcile_restart_targets([])
    assert repeated[0].resolution is TargetResolution.TERMINATED_CONFIRMED
    assert store.run_targets_reconciled(scope, run_id) is True
    assert store.unresolved_target_settlements() == ()
    assert [row.resolution for row in store.target_reconciliation_history()] == [
        TargetResolution.UNCONFIRMED,
        TargetResolution.TERMINATED_CONFIRMED,
        TargetResolution.UNCONFIRMED,
    ]
    final = store.target_settlement("handle-1", 1)
    assert final is not None and final.resolution is TargetResolution.TERMINATED_CONFIRMED


def test_v10_settlement_is_backfilled_into_reconciliation_history(tmp_path: Path) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))
    store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])

    # Simulate a v10 store: only the settlement table exists.
    with sqlite3.connect(store.path) as conn:
        from tests.ordinary_ask_schema_fixture import empty_v16_to_v15_fixture

        empty_v16_to_v15_fixture(conn)
        conn.execute("DROP TABLE run_provider_attempts")
        conn.execute("DROP TABLE run_provider_budgets")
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
        conn.execute("PRAGMA user_version = 10")
        conn.commit()

    upgraded = TaskRunStore(store.path)
    assert upgraded.run_targets_reconciled(scope, run_id) is True
    assert [row.resolution for row in upgraded.target_reconciliation_history()] == [
        TargetResolution.RESTORED
    ]


def test_reconciliation_is_separate_from_stop_request_and_fence(tmp_path: Path) -> None:
    store = _store(tmp_path)
    scope = RunScope("owner", "session")
    run_id = _run(store, scope=scope)
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))
    stop = store.request_run_stop(scope.principal_id, run_id, expected_targets=("handle-1",))
    with sqlite3.connect(store.path) as conn:
        before = (
            conn.execute("SELECT * FROM run_stop_requests").fetchall(),
            conn.execute("SELECT * FROM run_stop_records").fetchall(),
        )

    restored = store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])
    assert restored[0].resolution is TargetResolution.RESTORED
    # Termination settlement is a later, separate fact and never a STOP record.
    confirmed = store.reconcile_restart_targets([], {("handle-1", 1): "scope gone after restore"})
    assert confirmed[0].resolution is TargetResolution.TERMINATED_CONFIRMED

    with sqlite3.connect(store.path) as conn:
        after = (
            conn.execute("SELECT * FROM run_stop_requests").fetchall(),
            conn.execute("SELECT * FROM run_stop_records").fetchall(),
        )
    assert after == before
    assert stop is True
    assert store.run_targets_reconciled(scope, run_id) is True


def test_run_state_process_ref_roundtrips_handle_binding_and_legacy_shape() -> None:
    ref = _ref("handle-1", 3)
    assert RunProcessRef.from_payload(ref.to_payload()) == ref
    legacy = RunProcessRef("process-2", "host_bridge", NOW)
    assert legacy.handle_id is None and legacy.generation is None
    assert RunProcessRef.from_payload(legacy.to_payload()) == legacy
    with pytest.raises(RunStateCorruptError, match="handle_id и generation"):
        RunProcessRef("process-2", "host_bridge", NOW, handle_id="handle-1")
    with pytest.raises(RunStateCorruptError, match="generation"):
        RunProcessRef("process-2", "host_bridge", NOW, handle_id="handle-1", generation=0)
    with pytest.raises(RunStateCorruptError, match="ожидались ключи"):
        RunProcessRef.from_payload(
            {
                "process_id": "process-2",
                "owner": "host_bridge",
                "started_at": NOW,
                "argv": ["/bin/sh"],
            }
        )


def test_live_resume_is_refused_until_targets_are_reconciled_and_executes_once(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))

    live_run_id = agent.last_auto_state["run_id"]
    with pytest.raises(AutoContinuationUnavailable, match="resume_targets_unreconciled"):
        preset.resume(live_run_id)
    assert executed == []

    store.reconcile_restart_targets([{"handle_id": "handle-1", "generation": 1}])
    assert executed == []

    preset.resume(live_run_id)
    assert executed == ["pending_network"]


def test_restart_resume_is_refused_until_confirmed_termination_then_executes_once(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store.record_processes(scope, run_id, (_ref("handle-1", 1),))
    restart_binding = CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
    store._mark_unfinished_for_recovery()
    restarted = AutoPresetRunner(agent, workspace_root=tmp_path)

    with pytest.raises(AutoContinuationUnavailable, match="resume_targets_unreconciled"):
        restarted.resume_durable(restart_binding)
    assert executed == []
    state = store.run_state(scope, run_id)
    assert state.continuation is not None and state.continuation.claimed is False

    # The provider gives no confirmation yet: the permanent block stays.
    store.reconcile_restart_targets([])
    with pytest.raises(AutoContinuationUnavailable, match="resume_targets_unreconciled"):
        restarted.resume_durable(restart_binding)
    assert executed == []

    # Confirmed termination is recorded separately, then the pause resumes once.
    store.reconcile_restart_targets([], {("handle-1", 1): "scope gone"})
    claimed = restarted.resume_durable(restart_binding)
    assert claimed.status.value != "failed_internal"
    assert executed == ["pending_network"]

    with pytest.raises(AutoContinuationUnavailable, match="resume_already_claimed"):
        restarted.resume_durable(restart_binding)
    assert executed == ["pending_network"]


def test_resume_claim_transaction_refuses_unreconciled_targets(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    store._mark_unfinished_for_recovery()
    run = store.get(scope, run_id)
    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    from dataclasses import replace

    expectation = _grant_expectation(state, run.attempt_id)
    claimed = replace(state.continuation, claimed=True, paused_call=None)
    store.record_processes(scope, run_id, (_ref("handle-2", 1),))

    with pytest.raises(RunTargetsUnreconciledError, match="resume_targets_unreconciled"):
        store.resume_and_claim(
            scope,
            run_id,
            expected_version=run.version,
            expected_continuation_version=state.continuation_version,
            continuation=claimed,
            approval=expectation,
        )
    after = store.run_state(scope, run_id)
    assert after.continuation is not None and after.continuation.claimed is False
    assert store.get(scope, run_id).state is RunState.RECOVERY_REQUIRED
    assert executed == []
