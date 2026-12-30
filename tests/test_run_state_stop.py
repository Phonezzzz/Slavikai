"""E05-T07 (K-12): durable STOP fence, typed settlement and ToolGateway fence."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from core.run_state_stop import (
    RUN_STOP_FENCE_ACTIVE,
    RUN_STOP_FENCE_SCOPE_MISSING,
    RUN_STOP_FENCE_UNAVAILABLE,
    RunStopCapacityError,
    RunStopCensusConflictError,
    RunStopCorruptError,
    RunStopError,
    RunStopForeignScopeError,
    RunStopResult,
    StopSettlement,
    StopTargetRecord,
    StopTargetReport,
    StopTargetState,
    UnifiedStop,
    build_run_stop_result,
    stop_fence_for,
)
from core.task_run_storage import TaskRunStore
from core.tool_gateway import ToolGateway
from shared.models import ToolRequest, ToolResult
from shared.task_run import RunScope
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry

SCOPE = RunScope("alice", "session-1")
FINGERPRINT = "a" * 64


def _store(path: Path, *, max_stop_records: int = 256) -> TaskRunStore:
    return TaskRunStore(path, max_stop_records=max_stop_records)


def _admitted(store: TaskRunStore, scope: RunScope = SCOPE):
    return store.admit(
        scope,
        request_key="request-1",
        goal="stop fencing",
        mode="auto",
        request_fingerprint=FINGERPRINT,
    )


def _registry(tmp_path: Path) -> tuple[ToolRegistry, list[str]]:
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    dispatched: list[str] = []

    def handler(request: ToolRequest) -> ToolResult:
        dispatched.append(request.name)
        return ToolResult.success({"ok": True})

    registry.register("probe_read", handler, capability="read")
    registry.register("probe_write", handler, capability="write")
    return registry, dispatched


def _gateway(
    registry: ToolRegistry,
    stop: UnifiedStop,
    *,
    principal_id: str | None = "alice",
    run_id: str | None,
) -> ToolGateway:
    return ToolGateway(
        registry=registry,
        stop_fence=stop,
        stop_principal_id=principal_id,
        stop_run_id=run_id,
    )


def test_unconfirmed_stop_survives_restart_and_refuses_every_tool(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = _store(path)
    run = _admitted(store)
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)
    gateway = _gateway(registry, stop, run_id=run.task_run_id)

    assert gateway.call(ToolRequest("probe_read")).ok
    dispatched.clear()

    result = stop.stop(
        "alice",
        run.task_run_id,
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout"),),
        expected_targets=("process",),
    )
    assert result.expected_targets == ("process",)
    assert result.requested is True
    assert result.stopped is False
    assert result.unconfirmed is True
    assert result.reason_code == "unconfirmed"
    assert result.targets[0].state == StopTargetState.UNCONFIRMED

    for tool_name in ("probe_read", "probe_write"):
        refusal = gateway.call(ToolRequest(tool_name))
        assert not refusal.ok
        assert refusal.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
        assert refusal.meta["execution_started"] is False
        assert refusal.meta["run_id"] == run.task_run_id
    # A retry of the same call is refused by the same typed gate.
    retry = gateway.call(ToolRequest("probe_read"))
    assert not retry.ok
    assert retry.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []

    # Restart: the record and the dispatch ban are durable and unconfirmed.
    restarted_store = _store(path)
    restarted_stop = UnifiedStop(restarted_store)
    status = restarted_stop.status("alice", run.task_run_id)
    assert status.requested is True
    assert status.stopped is False
    assert status.unconfirmed is True
    assert status.targets[0].state == StopTargetState.UNCONFIRMED
    restarted_gateway = _gateway(registry, restarted_stop, run_id=run.task_run_id)
    after_restart = restarted_gateway.call(ToolRequest("probe_read"))
    assert not after_restart.ok
    assert after_restart.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []

    # Re-probe on the same run confirms settlement only with evidence.
    settled = restarted_stop.stop(
        "alice",
        run.task_run_id,
        (StopTargetReport("process", StopTargetState.CONFIRMED, "host_bridge:all_final"),),
    )
    assert settled.stopped is True
    assert settled.unconfirmed is False
    assert settled.reason_code == "settled"
    assert settled.expected_targets == ("process",)
    assert settled.targets[0].state == StopTargetState.CONFIRMED
    assert settled.targets[0].evidence == "host_bridge:all_final"
    # Settlement confirms completion but never lifts the permanent dispatch ban.
    assert restarted_stop.dispatch_denied("alice", run.task_run_id) is True
    after_settlement = restarted_gateway.call(ToolRequest("probe_read"))
    assert not after_settlement.ok
    assert after_settlement.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert after_settlement.meta["execution_started"] is False
    assert dispatched == []
    final_stop = UnifiedStop(_store(path))
    final_gateway = _gateway(registry, final_stop, run_id=run.task_run_id)
    assert final_stop.status("alice", run.task_run_id) == settled
    final_refusal = final_gateway.call(ToolRequest("probe_write"))
    assert not final_refusal.ok
    assert final_refusal.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []


def test_invalid_input_is_rejected_before_store_or_skipped_not_silently(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path / "runs.db")
    stop = UnifiedStop(store)
    with pytest.raises(RunStopError):
        StopTargetReport("process", StopTargetState.UNCONFIRMED, "bad\nline")
    assert stop.status("alice", "run-1").requested is False
    with pytest.raises(TypeError):
        stop_fence_for(object())
    with pytest.raises(RunStopCorruptError) as bad_record:
        StopTargetRecord(
            "bad target", StopTargetState.UNCONFIRMED, "evidence", 1, "2026-12-16T00:00:00Z"
        )
    assert bad_record.value.code == "run_stop_corrupt"
    with pytest.raises(RunStopCorruptError):
        StopTargetRecord(
            "process", StopTargetState.UNCONFIRMED, "bad\nline", 1, "2026-12-16T00:00:00Z"
        )
    with pytest.raises(RunStopError) as duplicate:
        stop.stop(
            "alice",
            "dup-run",
            (
                StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),
                StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout"),
            ),
        )
    assert duplicate.value.code == "run_stop_duplicate_target"
    assert stop.status("alice", "dup-run").requested is False


def test_stop_without_census_never_settles_even_with_confirmed_reports(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    store = _store(path)
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)
    gateway = _gateway(registry, stop, run_id="run-no-census")

    result = stop.stop(
        "alice",
        "run-no-census",
        (
            StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),
            StopTargetReport("desktop", StopTargetState.CONFIRMED, "closed"),
        ),
    )
    assert result.requested is True
    assert result.stopped is False
    assert result.unconfirmed is True
    assert result.reason_code == "no_targets"
    assert result.expected_targets == ()
    assert result.targets == ()
    refusal = gateway.call(ToolRequest("probe_read"))
    assert not refusal.ok
    assert refusal.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []

    restarted = UnifiedStop(_store(path))
    assert restarted.status("alice", "run-no-census") == result
    assert restarted.dispatch_denied("alice", "run-no-census") is True


def test_conflicting_census_is_refused_and_restart_keeps_fence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    store = _store(path)
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)
    gateway = _gateway(registry, stop, run_id="run-census")

    first = stop.stop(
        "alice",
        "run-census",
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout"),),
        expected_targets=("process",),
    )
    assert first.stopped is False
    assert first.expected_targets == ("process",)

    # Restart between STOPs keeps the unconfirmed census and the dispatch ban.
    restarted = UnifiedStop(_store(path))
    assert restarted.status("alice", "run-census") == first
    with pytest.raises(RunStopCensusConflictError) as conflict:
        restarted.stop(
            "alice",
            "run-census",
            (
                StopTargetReport("desktop", StopTargetState.CONFIRMED, "closed"),
                StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),
            ),
            expected_targets=("desktop", "process"),
        )
    assert conflict.value.code == "run_stop_census_conflict"
    assert restarted.status("alice", "run-census") == first
    refused = gateway.call(ToolRequest("probe_read"))
    assert not refused.ok
    assert refused.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []

    # The same census and real evidence settle the run; the ban remains.
    settled = restarted.stop(
        "alice",
        "run-census",
        (StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),),
    )
    assert settled.stopped is True
    assert settled.unconfirmed is False
    assert settled.expected_targets == ("process",)
    assert restarted.dispatch_denied("alice", "run-census") is True
    after_settlement = gateway.call(ToolRequest("probe_read"))
    assert not after_settlement.ok
    assert after_settlement.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []


def test_missing_evidence_and_no_targets_never_claim_stopped(tmp_path: Path) -> None:
    store = _store(tmp_path / "runs.db")
    stop = UnifiedStop(store)

    empty = stop.stop("alice", "opaque-run")
    assert empty.requested is True
    assert empty.stopped is False
    assert empty.unconfirmed is True
    assert empty.reason_code == "no_targets"
    assert empty.targets == ()
    assert stop.dispatch_denied("alice", "opaque-run") is True

    no_evidence = stop.stop(
        "alice",
        "opaque-run",
        (StopTargetReport("desktop", StopTargetState.CONFIRMED, None),),
        expected_targets=("desktop",),
    )
    assert no_evidence.expected_targets == ("desktop",)
    assert no_evidence.stopped is False
    assert no_evidence.unconfirmed is True
    assert no_evidence.outcome is StopSettlement.UNCONFIRMED
    assert no_evidence.target_outcomes["desktop"] is StopSettlement.UNCONFIRMED
    assert no_evidence.targets[0].state == StopTargetState.UNCONFIRMED
    assert no_evidence.targets[0].evidence == "confirmation_without_evidence"
    assert stop.dispatch_denied("alice", "opaque-run") is True

    with pytest.raises(RunStopError) as unexpected:
        stop.stop(
            "alice",
            "opaque-run",
            (StopTargetReport("browser", StopTargetState.CONFIRMED, "closed"),),
        )
    assert unexpected.value.code == "run_stop_unexpected_target"
    blank_evidence = stop.stop(
        "alice",
        "opaque-run",
        (StopTargetReport("desktop", StopTargetState.CONFIRMED, "   "),),
    )
    assert blank_evidence.expected_targets == ("desktop",)
    assert blank_evidence.stopped is False
    assert blank_evidence.unconfirmed is True

    # Unexpected target in a repeat STOP without census rejects the whole call
    # before any record write: the earlier valid target is not partially applied.
    with pytest.raises(RunStopError) as unexpected_repeat:
        stop.stop(
            "alice",
            "opaque-run",
            (
                StopTargetReport("desktop", StopTargetState.CONFIRMED, "late-proof"),
                StopTargetReport("browser", StopTargetState.CONFIRMED, "closed"),
            ),
        )
    assert unexpected_repeat.value.code == "run_stop_unexpected_target"
    assert stop.status("alice", "opaque-run") == blank_evidence


def test_repeat_stop_is_idempotent_and_confirmed_proof_is_sticky(tmp_path: Path) -> None:
    store = _store(tmp_path / "runs.db")
    stop = UnifiedStop(store)
    reports = (
        StopTargetReport("desktop", StopTargetState.CONFIRMED, "host_bridge:closed"),
        StopTargetReport("process", StopTargetState.CONFIRMED, "host_bridge:all_final"),
    )

    first = stop.stop("alice", "run-1", reports, expected_targets=("desktop", "process"))
    assert first.stopped is True
    assert {(row.target, row.version) for row in first.targets} == {
        ("desktop", 1),
        ("process", 1),
    }
    second = stop.stop("alice", "run-1", reports)
    assert second == first
    assert {(row.target, row.version) for row in second.targets} == {
        ("desktop", 1),
        ("process", 1),
    }

    downgrade = stop.stop(
        "alice",
        "run-1",
        (
            StopTargetReport("desktop", StopTargetState.UNCONFIRMED, "lost-proof"),
            StopTargetReport("process", StopTargetState.CONFIRMED, "other-evidence"),
        ),
    )
    assert downgrade == first

    unconfirmed = stop.stop(
        "alice",
        "run-2",
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout"),),
        expected_targets=("process",),
    )
    repeated = stop.stop(
        "alice",
        "run-2",
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout-again"),),
    )
    assert repeated == unconfirmed


def test_foreign_principal_cannot_stop_confirm_or_read_another_run(tmp_path: Path) -> None:
    store = _store(tmp_path / "runs.db")
    run = _admitted(store)
    stop = UnifiedStop(store)

    with pytest.raises(RunStopForeignScopeError) as foreign_stop:
        stop.stop(
            "bob",
            run.task_run_id,
            (StopTargetReport("process", StopTargetState.CONFIRMED, "forged"),),
        )
    assert foreign_stop.value.code == "run_stop_foreign_scope"
    assert stop.status("alice", run.task_run_id).requested is False

    stop.stop(
        "alice",
        run.task_run_id,
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout"),),
    )
    with pytest.raises(RunStopForeignScopeError):
        stop.stop(
            "bob",
            run.task_run_id,
            (StopTargetReport("process", StopTargetState.CONFIRMED, "forged"),),
        )
    with pytest.raises(RunStopForeignScopeError):
        stop.status("bob", run.task_run_id)
    with pytest.raises(RunStopForeignScopeError):
        stop.dispatch_denied("bob", run.task_run_id)
    still_open = stop.status("alice", run.task_run_id)
    assert still_open.unconfirmed is True
    assert still_open.stopped is False

    settled = stop.stop(
        "alice",
        run.task_run_id,
        (StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),),
        expected_targets=("process",),
    )
    assert settled.stopped is True
    with pytest.raises(RunStopForeignScopeError):
        stop.stop(
            "bob",
            run.task_run_id,
            (StopTargetReport("process", StopTargetState.CONFIRMED, "forged"),),
        )
    assert stop.status("alice", run.task_run_id) == settled

    # Bob's own run fence under his principal is independent and cannot affect Alice.
    bob = stop.stop(
        "bob",
        "bob-run",
        (StopTargetReport("process", StopTargetState.CONFIRMED, "bob-confirmed"),),
        expected_targets=("process",),
    )
    assert bob.stopped is True
    assert stop.status("alice", run.task_run_id) == settled


def test_run_settlement_covers_the_census_without_inventing_records(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = _store(path)
    run_id = _admitted(store).task_run_id
    stop = UnifiedStop(store)
    before = stop.status("alice", run_id)
    assert before.outcome is None
    assert before.to_payload()["outcome"] is None
    assert before.reason_code == "not_requested"
    assert not before.stopped and not before.unconfirmed

    proof = StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0")
    unknown = stop.stop("alice", run_id, (proof,))
    assert unknown.outcome is StopSettlement.UNCONFIRMED
    assert unknown.target_outcomes == {}
    assert unknown.to_payload()["outcome"] == "unconfirmed"
    assert unknown.reason_code == "no_targets"
    assert not unknown.stopped

    census = ("process", "browser", "desktop")
    reports = (proof, StopTargetReport("desktop", StopTargetState.UNCONFIRMED, "timeout"))
    partial = stop.stop("alice", run_id, reports, expected_targets=census)
    assert partial.outcome is StopSettlement.UNCONFIRMED
    assert partial.target_outcomes["process"] is StopSettlement.SETTLED
    assert partial.target_outcomes["browser"] is StopSettlement.UNCONFIRMED
    assert partial.target_outcomes["desktop"] is StopSettlement.UNCONFIRMED
    assert partial.to_payload()["target_outcomes"] == {
        "browser": "unconfirmed",
        "desktop": "unconfirmed",
        "process": "settled",
    }
    assert partial.to_payload()["outcome"] == "unconfirmed"
    assert not partial.stopped and partial.unconfirmed
    assert [record.target for record in store.run_stop_records("alice", run_id)] == [
        "desktop",
        "process",
    ]

    restarted = UnifiedStop(_store(path))
    assert restarted.stop("alice", run_id, reports, expected_targets=census) == partial
    assert restarted.status("alice", run_id).to_payload() == partial.to_payload()
    desktop = StopTargetReport("desktop", StopTargetState.CONFIRMED, "closed")
    missing = restarted.stop("alice", run_id, (desktop,))
    assert missing.outcome is StopSettlement.UNCONFIRMED
    assert missing.target_outcomes["desktop"] is StopSettlement.SETTLED
    assert not missing.stopped

    browser = StopTargetReport("browser", StopTargetState.CONFIRMED, "closed")
    settled = restarted.stop("alice", run_id, (browser,))
    assert settled.outcome is StopSettlement.SETTLED
    assert settled.stopped and not settled.unconfirmed
    assert settled.to_payload()["outcome"] == "settled"
    assert settled.to_payload()["target_outcomes"] == dict.fromkeys(census, "settled")
    assert restarted.stop("alice", run_id, reports) == settled
    assert restarted.dispatch_denied("alice", run_id)


def test_run_settlement_rejects_contradictory_evidence(tmp_path: Path) -> None:
    stop = UnifiedStop(_store(tmp_path / "runs.db"))
    partial = stop.stop(
        "alice",
        "run-1",
        (StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),),
        expected_targets=("process", "browser"),
    )
    with pytest.raises(RunStopCorruptError):
        replace(partial, stopped=True, unconfirmed=False, reason_code="settled")
    proof = partial.targets[0]
    with pytest.raises(RunStopCorruptError):
        build_run_stop_result(
            "alice",
            "run-1",
            requested=True,
            expected_targets=("process",),
            records=(proof, replace(proof, state=StopTargetState.UNCONFIRMED)),
        )


def test_partial_target_records_are_not_settlement(tmp_path: Path) -> None:
    store = _store(tmp_path / "runs.db")
    stop = UnifiedStop(store)

    partial = stop.stop(
        "alice",
        "run-1",
        (StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),),
        expected_targets=("desktop", "process"),
    )
    assert partial.requested is True
    assert partial.stopped is False
    assert partial.unconfirmed is True
    assert partial.reason_code == "unconfirmed"
    assert partial.expected_targets == ("desktop", "process")
    assert [(row.target, row.state) for row in partial.targets] == [
        ("process", StopTargetState.CONFIRMED),
    ]
    assert stop.dispatch_denied("alice", "run-1") is True

    # Simulate a crash between expected-set creation and the second target write.
    store.request_run_stop("alice", "run-2", ("desktop", "process"))
    store.record_run_stop(
        "alice", "run-2", "desktop", StopTargetState.CONFIRMED, "host_bridge:closed"
    )
    after_crash = stop.status("alice", "run-2")
    assert after_crash.requested is True
    assert after_crash.stopped is False
    assert after_crash.unconfirmed is True
    assert after_crash.expected_targets == ("desktop", "process")
    assert [row.target for row in after_crash.targets] == ["desktop"]

    # Re-probe the missing target; settlement only after every expected target.
    settled = stop.stop(
        "alice",
        "run-2",
        (StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),),
    )
    assert settled.stopped is True
    assert settled.unconfirmed is False
    assert settled.reason_code == "settled"
    assert settled.expected_targets == ("desktop", "process")
    assert [row.target for row in settled.targets] == ["desktop", "process"]
    assert stop.dispatch_denied("alice", "run-2") is True


def test_capacity_is_bounded_per_run_fail_closed_and_never_evicts_risk(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runs.db"
    store = _store(path, max_stop_records=1)
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)

    first = stop.stop(
        "alice",
        "run-1",
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout"),),
        expected_targets=("desktop", "process"),
    )
    assert first.requested is True
    assert first.stopped is False
    assert first.unconfirmed is True
    assert first.expected_targets == ("desktop", "process")
    assert [row.target for row in first.targets] == ["process"]
    assert stop.dispatch_denied("alice", "run-1") is True

    # Capacity is exhausted for this run's second target. The refusal leaves
    # the fence marker in place, so admission stays closed fail-closed.
    with pytest.raises(RunStopCapacityError) as overflow:
        stop.stop(
            "alice",
            "run-1",
            (StopTargetReport("desktop", StopTargetState.CONFIRMED, "closed"),),
        )
    assert overflow.value.code == "run_stop_capacity_exceeded"
    after_overflow = stop.status("alice", "run-1")
    assert after_overflow.outcome is StopSettlement.UNCONFIRMED
    assert after_overflow.target_outcomes["desktop"] is StopSettlement.UNCONFIRMED
    assert after_overflow.requested is True
    assert after_overflow.stopped is False
    assert after_overflow.unconfirmed is True
    assert after_overflow.expected_targets == ("desktop", "process")
    assert [row.target for row in after_overflow.targets] == ["process"]
    assert stop.dispatch_denied("alice", "run-1") is True
    gateway = _gateway(registry, stop, run_id="run-1")
    refused = gateway.call(ToolRequest("probe_read"))
    assert not refused.ok
    assert refused.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert refused.meta["execution_started"] is False
    assert dispatched == []

    # Existing risk record is preserved; nothing was evicted or confirmed.
    assert stop.status("alice", "run-1") == after_overflow
    # Repeating the same expected target at capacity updates it without a new row.
    retried = stop.stop(
        "alice",
        "run-1",
        (StopTargetReport("process", StopTargetState.UNCONFIRMED, "timeout-again"),),
    )
    assert retried == after_overflow

    # A fresh process reads the same durable fence and still refuses dispatch.
    restarted = UnifiedStop(_store(path, max_stop_records=1))
    assert restarted.status("alice", "run-1") == after_overflow
    restarted_gateway = _gateway(registry, restarted, run_id="run-1")
    after_restart = restarted_gateway.call(ToolRequest("probe_read"))
    assert not after_restart.ok
    assert after_restart.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert dispatched == []

    # Per-run capacity does not block a new run from opening its own fence.
    other = stop.stop(
        "bob",
        "run-2",
        (StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0"),),
        expected_targets=("process",),
    )
    assert other.stopped is True
    assert other.unconfirmed is False
    assert other.expected_targets == ("process",)
    assert stop.dispatch_denied("alice", "run-1") is True
    assert stop.dispatch_denied("bob", "run-2") is True


def test_gateway_fails_closed_when_fence_is_unavailable_or_scope_missing(tmp_path: Path) -> None:
    registry, dispatched = _registry(tmp_path)

    class _BrokenStore:
        def request_run_stop(
            self, principal_id: str, run_id: str, expected_targets: object = ()
        ) -> bool:
            raise RuntimeError("unavailable")

        def record_run_stop(
            self, principal_id: str, run_id: str, target: str, state: object, evidence: str
        ) -> object:
            raise RuntimeError("unavailable")

        def run_stop_requested(self, principal_id: str, run_id: str) -> bool:
            raise RuntimeError("unavailable")

        def run_stop_records(self, principal_id: str, run_id: str) -> tuple[object, ...]:
            raise RuntimeError("unavailable")

        def run_stop_status(self, principal_id: str, run_id: str) -> RunStopResult:
            raise RuntimeError("unavailable")

    broken_gateway = ToolGateway(
        registry=registry,
        stop_fence=UnifiedStop(_BrokenStore()),  # type: ignore[arg-type]
        stop_principal_id="alice",
        stop_run_id="run-1",
    )
    unavailable = broken_gateway.call(ToolRequest("probe_read"))
    assert not unavailable.ok
    assert unavailable.meta["reason_code"] == RUN_STOP_FENCE_UNAVAILABLE
    assert unavailable.meta["execution_started"] is False
    assert dispatched == []

    stop = UnifiedStop(_store(tmp_path / "runs.db"))
    missing_scope = _gateway(registry, stop, run_id=None).call(ToolRequest("probe_read"))
    assert not missing_scope.ok
    assert missing_scope.meta["reason_code"] == RUN_STOP_FENCE_SCOPE_MISSING
    assert missing_scope.meta["execution_started"] is False
    assert dispatched == []


def test_agent_gateway_uses_durable_stop_fence(tmp_path: Path) -> None:
    from core.agent import Agent
    from llm.brain_base import Brain
    from llm.types import LLMResult, ModelConfig
    from shared.models import LLMMessage

    class _StaticBrain(Brain):
        def generate(
            self, messages: list[LLMMessage], config: ModelConfig | None = None
        ) -> LLMResult:
            del messages, config
            return LLMResult(text="ok")

    agent = Agent(
        brain=_StaticBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    store = _store(tmp_path / "runs.db")
    run = store.admit(
        RunScope(agent.user_id, "session-1"),
        request_key="request-1",
        goal="stop fencing",
        mode="auto",
        request_fingerprint=FINGERPRINT,
    )
    dispatched: list[str] = []

    def handler(request: ToolRequest) -> ToolResult:
        dispatched.append(request.name)
        return ToolResult.success({"ok": True})

    agent.tool_registry.register("synthetic_probe", handler, capability="read")
    agent._run_stop_store = store
    unscoped_gateway = agent._build_tool_gateway()
    assert unscoped_gateway.stop_fence is None
    assert unscoped_gateway.call(ToolRequest("synthetic_probe")).ok
    dispatched.clear()
    agent._active_desktop_run_id = run.task_run_id
    gateway = agent._build_tool_gateway()

    assert gateway.call(ToolRequest("synthetic_probe")).ok
    dispatched.clear()
    stop = UnifiedStop(store)
    stop.stop(
        agent.user_id,
        run.task_run_id,
        (StopTargetReport("desktop", StopTargetState.UNCONFIRMED, "kill-unconfirmed"),),
    )
    refused = gateway.call(ToolRequest("synthetic_probe"))
    assert not refused.ok
    assert refused.meta["reason_code"] == RUN_STOP_FENCE_ACTIVE
    assert refused.meta["execution_started"] is False
    assert dispatched == []


def test_stop_after_initial_gateway_check_refuses_handler(tmp_path: Path) -> None:
    store = _store(tmp_path / "runs.db")
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)
    run = _admitted(store)

    def stop_after_policy(request: ToolRequest) -> None:
        stop.stop("alice", run.task_run_id)

    gateway = replace(_gateway(registry, stop, run_id=run.task_run_id), pre_call=stop_after_policy)
    result = gateway.call(ToolRequest("probe_read"))
    assert not result.ok
    assert result.meta == {
        "reason_code": RUN_STOP_FENCE_ACTIVE,
        "execution_started": False,
        "run_id": run.task_run_id,
    }
    assert dispatched == []


def test_stop_cannot_settle_while_admitted_handler_is_in_flight(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "runs.db"
    store = _store(path)
    run = _admitted(store)
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)
    entered, finish = Event(), Event()

    def handler(request: ToolRequest) -> ToolResult:
        entered.set()
        assert finish.wait(5)
        dispatched.append(request.name)
        return ToolResult.success()

    registry.register("slow_read", handler, capability="read")
    gateway = _gateway(registry, stop, run_id=run.task_run_id)
    report = StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0")
    with ThreadPoolExecutor(max_workers=2) as workers:
        call = workers.submit(gateway.call, ToolRequest("slow_read"))
        try:
            assert entered.wait(5)
            restarted = UnifiedStop(_store(path))
            stop_call = workers.submit(
                restarted.stop, "alice", run.task_run_id, (report,), expected_targets=("process",)
            )
            status = stop_call.result(timeout=3)
            assert status.requested and status.unconfirmed and not status.stopped
            assert not gateway.call(ToolRequest("probe_read")).ok
            assert dispatched == []
        finally:
            finish.set()
        assert call.result(timeout=5).ok
    assert dispatched == ["slow_read"]
    assert not stop.status("alice", run.task_run_id).stopped
    assert stop.stop("alice", run.task_run_id, (report,), expected_targets=("process",)).stopped
    assert not gateway.call(ToolRequest("probe_read")).ok


def test_unknown_dispatch_blocks_retry_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = _store(path)
    run = _admitted(store)
    stop = UnifiedStop(store)
    registry, dispatched = _registry(tmp_path)

    def handler(request: ToolRequest) -> ToolResult:
        dispatched.append(request.name)
        return ToolResult.failure(
            "lost authenticated receipt",
            meta={
                "reason_code": "executor_result_unknown",
                "execution_started": None,
                "execution_review_required": True,
            },
        )

    registry.register("remote_write", handler, capability="exec")
    gateway = _gateway(registry, stop, run_id=run.task_run_id)
    assert not gateway.call(ToolRequest("remote_write")).ok
    restarted = UnifiedStop(_store(path))
    retry = _gateway(registry, restarted, run_id=run.task_run_id)
    denied = retry.call(ToolRequest("remote_write"))
    assert not denied.ok
    assert denied.meta["execution_started"] is False
    assert denied.meta["execution_review_required"] is True
    assert denied.meta["reason_code"] == "run_dispatch_unresolved"
    assert dispatched == ["remote_write"]
    report = StopTargetReport("process", StopTargetState.CONFIRMED, "exit:0")
    result = restarted.stop("alice", run.task_run_id, (report,), expected_targets=("process",))
    assert result.requested and result.unconfirmed and not result.stopped


def test_exact_dispatch_receipt_survives_restart_without_raw_payload(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = _store(path)
    run = _admitted(store)
    registry, dispatched = _registry(tmp_path)
    request = ToolRequest("probe_read", {"private": "do not persist this text"})
    gateway = _gateway(registry, UnifiedStop(store), run_id=run.task_run_id)
    assert gateway.call(request).ok
    evidence = _store(path).run_dispatch_evidence(SCOPE, run.task_run_id)
    assert len(evidence) == 1
    event = evidence[0]
    assert event["tool"] == "probe_read"
    assert event["status"] == "observed"
    assert len(event["subject_digest"]) == len(event["result_digest"]) == 64
    assert "do not persist this text" not in repr(evidence)
    assert dispatched == ["probe_read"]
    with pytest.raises(LookupError):
        store.run_dispatch_evidence(RunScope("bob", "session-1"), run.task_run_id)


def test_connected_tool_losing_support_never_falls_back_to_backend(tmp_path: Path) -> None:
    from core.approval_policy import ApprovalContext
    from shared.workspace_binding import WorkspaceBinding

    store = _store(tmp_path / "runs.db")
    run = _admitted(store)
    registry, dispatched = _registry(tmp_path)

    class Adapter:
        calls = 0

        def supports(self, name: str) -> bool:
            self.calls += 1
            return self.calls == 1

        def allows_local(self, name: str) -> bool:
            return False

        def workspace_binding(self, session_id: str) -> WorkspaceBinding:
            return WorkspaceBinding("remote-id", "alice", session_id, "rev")

        def dispatch(self, request: ToolRequest, *, run_id: str, operation_id: str) -> ToolResult:
            raise AssertionError("remote capability is no longer available")

    gateway = replace(
        _gateway(registry, UnifiedStop(store), run_id=run.task_run_id),
        approval_context=ApprovalContext(False, "session-1", set()),
        connected_dispatch=Adapter(),
    )
    result = gateway.call(ToolRequest("probe_read"))
    assert not result.ok
    assert result.meta["execution_started"] is False
    assert dispatched == []
