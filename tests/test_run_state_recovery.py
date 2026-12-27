"""E05-T05 edge: a pause is only resumed from a pause that proves itself.

The durable record is read on the product resume entry before the frame is taken
from memory: a foreign, corrupt or policy-mismatched record refuses with no
effect, and a process that lost its in-memory pause refuses instead of guessing.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from time import monotonic

import pytest

from core.approval_policy import ApprovalRequired
from core.auto_preset import AutoContinuationUnavailable, AutoPresetRunner
from core.run_outcome import run_outcome_from_state
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult
from shared.tool_capture import CaptureBinding
from tests.test_run_state_product_path import _agent, _durable_run
from tests.test_run_state_terminal_paths import PauseCounterBrain


def _register_counter(agent) -> list[str]:
    executed: list[str] = []
    agent.tool_registry.register(
        "pending_network",
        lambda request: executed.append(request.name) or ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    return executed


def _pause(tmp_path: Path):
    agent = _agent(tmp_path, PauseCounterBrain())
    executed = _register_counter(agent)
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    assert executed == []
    return agent, store, binding, scope, preset, executed


def test_resume_with_an_unchanged_policy_completes_and_records(tmp_path: Path) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)

    preset.resume(agent.last_auto_state["run_id"])

    assert executed == ["pending_network"]
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.policy is not None
    assert state.continuation is not None
    assert state.approvals and state.approvals[-1].decision == "pending"
    assert state.outcome is not None
    assert run_outcome_from_state(state.outcome).ui_label in {"DONE", "UNVERIFIED"}


def test_a_fresh_process_refuses_to_resume_and_runs_nothing(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = agent.last_auto_state["run_id"]

    # A new runner is a new process: no in-memory pause to continue from.
    fresh = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(AutoContinuationUnavailable):
        fresh.resume(run_id)

    assert executed == []
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.continuation is not None and state.policy is not None


def test_a_corrupt_pause_is_refused_before_execution(tmp_path: Path) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    run_id = agent.last_auto_state["run_id"]

    payload = (
        '{"schema_version":99,"pending_subject":null,'
        '"operation_ids":[],"observation_ids":[],"next_step":0}'
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "INSERT INTO run_state_records"
            " (task_run_id, kind, version, schema_version, payload, payload_sha256, created_at)"
            " SELECT task_run_id, 'continuation', version + 1, 1, ?, ?,"
            " '2026-12-08T00:00:00Z' FROM run_state_records WHERE kind = 'continuation'"
            " ORDER BY version DESC LIMIT 1",
            (payload, digest),
        )

    with pytest.raises(AutoContinuationUnavailable, match="run_state_corrupt"):
        preset.resume(run_id)

    assert executed == []
    assert run_id in preset._paused_runs


def test_a_refused_resume_leaves_the_record_and_the_pause_untouched(tmp_path: Path) -> None:
    agent, store, binding, scope, preset, executed = _pause(tmp_path)
    run_id = agent.last_auto_state["run_id"]

    def record_count() -> int:
        with sqlite3.connect(store.path) as conn:
            return conn.execute("SELECT COUNT(*) FROM run_state_records").fetchone()[0]

    before = record_count()
    agent.set_runtime_state(
        mode="auto",
        active_plan={"id": "plan-1"},
        active_task=None,
        enforce_plan_guard=False,
    )
    with pytest.raises(AutoContinuationUnavailable, match="policy_mismatch"):
        preset.resume(run_id)

    assert record_count() == before
    assert executed == []
    assert run_id in preset._paused_runs


class _NoPolicyStore:
    """A store whose policy write fails, as a full disk or a lock would."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def record_policy(self, *args, **kwargs):
        raise OSError("policy record write failed")


def test_a_pause_without_its_recorded_policy_refuses_to_resume(tmp_path: Path) -> None:
    agent = _agent(tmp_path, PauseCounterBrain())
    executed = _register_counter(agent)
    store, binding, scope = _durable_run(tmp_path)
    guarded = binding.__class__(_NoPolicyStore(store), binding.run)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)

    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=guarded)
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.policy is None and state.continuation is not None

    # Nothing proves which policy this pause belongs to: a resume under any
    # other policy would silently run tools, so it is refused before execution.
    with pytest.raises(AutoContinuationUnavailable, match="policy_unrecorded"):
        preset.resume(agent.last_auto_state["run_id"])

    assert executed == []


class PrefixThenPauseBrain(Brain):
    """One call that runs, then one that needs approval."""

    supports_native_tools = True

    def __init__(self, *, prefix_tool="first_step", prefix_arguments=None) -> None:
        super().__init__()
        self.calls = 0
        self.prefix_tool = prefix_tool
        self.prefix_arguments = prefix_arguments or {}

    def generate(self, messages, config=None, tools=None):
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="batch",
                tool_calls=[
                    ToolCall(id="first", name=self.prefix_tool, arguments=self.prefix_arguments),
                    ToolCall(id="net-1", name="pending_network", arguments={}),
                ],
            )
        return LLMResult(usage=LLMUsage(0, 0, 0), text="done")


def test_a_resumed_run_stopped_by_budget_reports_a_read_only_prefix_as_clean(
    tmp_path: Path,
) -> None:
    agent = _agent(tmp_path, PrefixThenPauseBrain())
    ran: list[str] = []
    for name, risks in (("first_step", []), ("pending_network", ["network"])):
        agent.tool_registry.register(
            name,
            lambda request: ran.append(request.name) or ToolResult.success({"output": "ok"}),
            enabled=True,
            capability="read",
            risk_classes=risks,
            description="Diagnostic read",
            parameters_schema={"type": "object"},
        )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)

    with pytest.raises(ApprovalRequired):
        preset.run("two steps", capture_binding=binding)
    assert ran == ["first_step"]
    run_id = agent.last_auto_state["run_id"]

    frame = preset._paused_runs[run_id].frame
    frame.started_monotonic -= frame.budgets.max_runtime_seconds + 1
    outcome = preset.resume(run_id)

    assert outcome.stop_reason_code.value == "BUDGET_EXHAUSTED"
    assert ran == ["first_step"]
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.outcome is not None
    # The executed prefix was read-only, so the stopped outcome must not claim a
    # state change it cannot prove happened.
    assert state.outcome.state_changing is False


def test_a_restarted_runner_resumes_the_paused_run(tmp_path: Path) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = agent.last_auto_state["run_id"]

    # A new runner in the same workspace, with nothing paused in memory.
    fresh = AutoPresetRunner(agent, workspace_root=tmp_path)
    assert run_id not in fresh._paused_runs

    fresh.resume_durable(CaptureBinding(TaskRunStore(store.path), binding.run))

    assert executed == ["pending_network"]
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.outcome is not None
    assert run_outcome_from_state(state.outcome).ui_label in {"DONE", "UNVERIFIED"}


def test_the_restored_continuation_carries_the_call_its_budget_and_the_answer(
    tmp_path: Path,
) -> None:
    """The loop answers pending_calls[0]; the restored transcript must hold that call."""
    from core.approval_policy import ApprovalPrompt, ApprovalRequest
    from core.auto_preset import _restored_continuation
    from core.response_preferences import ResponsePreferences
    from core.run_state_recovery import RestoredPause

    approval = ApprovalRequest(
        category="NETWORK_RISK",
        required_categories=["NETWORK_RISK"],
        prompt=ApprovalPrompt(what="read", why="risk", risk="network", changes=[]),
        tool="pending_network",
        details={"arguments": {"url": "https://example.test"}},
        session_id="auto-session",
    )
    restored = RestoredPause(
        goal="touch the network",
        run_id="run-1",
        runtime_root=None,
        started_at="2026-12-08T10:00:00+00:00",
        call_id="call-7",
        tool="pending_network",
        arguments={"url": "https://example.test"},
        approval=approval,
        iteration=2,
        max_iterations=5,
        max_tool_calls=6,
        max_model_tokens=None,
        model_usage=None,
        prior_effects=False,
        verifier_criterion_sha256=None,
        repo_verification_required=False,
        verifier_criterion_rejected=False,
        tool_calls_used=3,
        touched_paths=("app.py",),
        file_effects_complete=False,
        max_files_touched=120,
        deadline_seconds=900,
        prior_state_changing=False,
        prior_tool_failure=False,
        postconditions=(),
    )
    continuation = _restored_continuation(
        restored,
        system_prompt="system",
        preferences=ResponsePreferences("technical", "ORIGINAL_PRIVATE"),
        tools=[],
        config=None,
        capture_binding=None,
    )
    assert continuation.calls_used == 3
    assert continuation.pending_calls[0].id == "call-7"
    assistant = continuation.history[-1]
    assert assistant.role == "assistant"
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0]["id"] == "call-7"
    assert assistant.tool_calls[0]["function"]["name"] == "pending_network"


def test_a_pause_whose_bar_was_not_stored_is_refused(tmp_path: Path) -> None:
    """A declared postcondition with no record means its bar would silently shrink."""
    from core.run_state_recovery import DurablePauseRefused, restore_pause
    from shared.task_run import (
        CONTINUATION_SCHEMA_VERSION,
        RunContinuationState,
        RunOperatingState,
    )

    continuation = RunContinuationState(
        schema_version=CONTINUATION_SCHEMA_VERSION,
        pending_subject=None,
        operation_ids=(),
        observation_ids=(),
        next_step=1,
        goal="touch the network",
        run_id="auto-1",
        postconditions_declared=2,
    )
    with pytest.raises(DurablePauseRefused) as refused:
        restore_pause(RunOperatingState(continuation=continuation))
    assert refused.value.code == "resume_postconditions_unavailable"


def test_the_restarted_run_keeps_the_deadline_it_started_with() -> None:
    """The runtime budget is wall-clock: a restart does not extend it."""
    from datetime import UTC, datetime, timedelta

    from core.auto_preset import _original_start_monotonic

    started = (datetime.now(UTC) - timedelta(seconds=100)).isoformat()
    elapsed = monotonic() - _original_start_monotonic(started)
    assert 95 <= elapsed <= 115


@pytest.mark.parametrize("prefix_capability", ["read", "write", "unknown"])
def test_a_restarted_run_cannot_hide_prefix_effect_behind_passing_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix_capability: str
) -> None:
    from core.mwv.models import VerificationStatus
    from core.run_outcome import VerificationOutcome
    from shared.workspace_binding import WorkspaceBinding
    from tests.test_postconditions import _FakeCommandExecutor

    unknown = prefix_capability == "unknown"
    # Synthetic registration deliberately differs from the static browser
    # contract. The registry's authoritative operation classifier, not
    # the descriptor's coarse "read" label, must control the durable fact.
    prefix_tool = "desktop_browser" if unknown else "first_step"
    prefix_arguments = {"operation": "future_unknown"} if unknown else {}
    agent = _agent(
        tmp_path, PrefixThenPauseBrain(prefix_tool=prefix_tool, prefix_arguments=prefix_arguments)
    )
    executed = _register_counter(agent)
    prefix_path = tmp_path / "effect.txt"

    def prefix(request):
        executed.append(request.name)
        if prefix_capability != "read":
            prefix_path.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok"})

    agent.tool_registry.register(
        prefix_tool,
        prefix,
        enabled=True,
        capability="read" if unknown else prefix_capability,
        parameters_schema={"type": "object"},
    )
    assert agent.tool_registry.classify_call(prefix_tool, prefix_arguments) == (
        "unknown" if unknown else "read_only" if prefix_capability == "read" else "state_changing"
    )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("two steps", capture_binding=binding)
    assert executed == [prefix_tool]
    assert prefix_path.exists() == (prefix_capability != "read")
    state = store.run_state(scope, binding.run.task_run_id)
    assert state.continuation is not None
    pinned = state.continuation.verifier_criterion_sha256
    assert pinned is not None

    # Fresh runner cannot recover the prefix's exact tool results. The
    # sandbox process verifier succeeding on the repository is not proof
    # of the specific earlier mutation; the read-only prefix is a control.
    fake_cmd = _FakeCommandExecutor()
    workspace_binding = WorkspaceBinding(
        workspace_id="ws-1",
        principal_id=scope.principal_id,
        session_id=scope.session_id,
        revision="r1",
        environment_revision=fake_cmd.environment_revision,
    )
    fresh = AutoPresetRunner(agent, workspace_root=tmp_path)
    monkeypatch.setattr(
        fresh, "_verifier_command_executor", lambda *args, **kwargs: (fake_cmd, workspace_binding)
    )
    outcome = fresh.resume_durable(CaptureBinding(TaskRunStore(store.path), binding.run))
    assert executed == [prefix_tool, "pending_network"]
    assert outcome.verifier is not None and outcome.verifier.status is VerificationStatus.PASSED
    assert fake_cmd.calls == [(("make", "-B", "-r", "-f", "Makefile", "check"), pinned)]
    assert outcome.canonical_outcome is not None
    final = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert final.outcome is not None
    derived = run_outcome_from_state(final.outcome)
    if prefix_capability != "read":
        assert outcome.canonical_outcome.verification.outcome is VerificationOutcome.UNKNOWN
        assert not outcome.canonical_outcome.is_full_done
        assert derived.ui_label == "UNVERIFIED"
    else:
        assert outcome.canonical_outcome.is_full_done
        assert derived.ui_label == "DONE"
    assert state.continuation.prior_state_changing == (prefix_capability != "read")


@pytest.mark.parametrize(
    "finish", ["live", "live_without_store", "live_twice", "durable_after_second_pause"]
)
def test_unknown_prefix_cannot_be_downgraded_by_registry_reclassification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: str
) -> None:
    from core.mwv.models import VerificationStatus
    from core.run_outcome import VerificationOutcome
    from shared.workspace_binding import WorkspaceBinding
    from tests.test_postconditions import _FakeCommandExecutor

    phase = "unknown"
    executed: list[str] = []
    effect = tmp_path / "effect.txt"

    class NestedBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            observed = [m.tool_call_id for m in messages if m.role == "tool"]
            if not observed:
                return LLMResult(
                    text="batch",
                    usage=LLMUsage(0, 0, 0),
                    tool_calls=[
                        ToolCall(id="first", name="first_step", arguments={}),
                        ToolCall(id="approval-1", name="pending_network", arguments={}),
                    ],
                )
            if finish not in {"live", "live_without_store"} and "approval-2" not in observed:
                return LLMResult(
                    text="batch",
                    usage=LLMUsage(0, 0, 0),
                    tool_calls=[ToolCall(id="approval-2", name="pending_network", arguments={})],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    agent = _agent(tmp_path, NestedBrain())

    def prefix(request):
        executed.append(request.name)
        effect.write_text("before pause", encoding="utf-8")
        return ToolResult.success({"output": "unknown operation"})

    agent.tool_registry.register(
        "first_step",
        prefix,
        enabled=True,
        capability="read",
        parameters_schema={"type": "object"},
    )
    agent.tool_registry.register(
        "pending_network",
        lambda request: executed.append(request.name) or ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Read",
        parameters_schema={"type": "object"},
    )
    classify = agent.tool_registry.classify_call
    monkeypatch.setattr(
        agent.tool_registry,
        "classify_call",
        lambda name, args: phase if name == "first_step" else classify(name, args),
    )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    fake_cmd = _FakeCommandExecutor()
    workspace_binding = WorkspaceBinding(
        workspace_id="ws-1",
        principal_id=scope.principal_id,
        session_id=scope.session_id,
        revision="r1",
        environment_revision=fake_cmd.environment_revision,
    )
    monkeypatch.setattr(
        preset, "_verifier_command_executor", lambda *args, **kwargs: (fake_cmd, workspace_binding)
    )
    with pytest.raises(ApprovalRequired):
        preset.run(
            "unknown operation and read",
            capture_binding=None if finish == "live_without_store" else binding,
        )
    run_id = agent.last_auto_state["run_id"]
    assert effect.read_text() == "before pause"
    pinned = preset._paused_runs[run_id].frame.verifier_criterion_sha256
    assert pinned is not None
    if finish != "live_without_store":
        first_pause = store.run_state(scope, binding.run.task_run_id)
        assert first_pause.continuation is not None
        assert first_pause.continuation.prior_state_changing
        assert first_pause.continuation.verifier_criterion_sha256 == pinned

    # Synthetic classifier change after the actual effect. Evidence about an
    # already-executed unknown operation cannot be retroactively downgraded.
    phase = "read_only"
    if finish in {"live", "live_without_store"}:
        outcome = preset.resume(run_id)
    else:
        with pytest.raises(ApprovalRequired):
            preset.resume(run_id)
        second_pause = store.run_state(scope, binding.run.task_run_id)
        assert second_pause.continuation is not None
        if finish == "live_twice":
            outcome = preset.resume(run_id)
        else:
            fresh = AutoPresetRunner(agent, workspace_root=tmp_path)
            monkeypatch.setattr(
                fresh,
                "_verifier_command_executor",
                lambda *args, **kwargs: (fake_cmd, workspace_binding),
            )
            outcome = fresh.resume_durable(CaptureBinding(TaskRunStore(store.path), binding.run))
        # A second pause must not discard the first pause's facts.
        assert second_pause.continuation.prior_state_changing
    assert executed == ["first_step", "pending_network"] + (
        [] if finish in {"live", "live_without_store"} else ["pending_network"]
    )
    assert outcome.verifier is not None and outcome.verifier.status is VerificationStatus.PASSED
    assert fake_cmd.calls == [(("make", "-B", "-r", "-f", "Makefile", "check"), pinned)]
    assert outcome.canonical_outcome is not None
    assert outcome.canonical_outcome.state_changing
    assert outcome.canonical_outcome.verification.outcome is VerificationOutcome.UNKNOWN
    assert not outcome.canonical_outcome.is_full_done
    if finish != "live_without_store":
        final = store.run_state(scope, binding.run.task_run_id)
        assert final.outcome is not None
        assert run_outcome_from_state(final.outcome).ui_label == "UNVERIFIED"
