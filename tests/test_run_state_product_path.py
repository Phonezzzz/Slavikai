"""E05-T04: the real run path writes durable operating state (P1 of #267).

These tests start a run through the product entry (``AutoPresetRunner.run`` on a
durable ``CaptureBinding``), then open a NEW store instance — the process after
a restart — and read what the run itself recorded. No writer is called directly.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest

from core.agent import Agent
from core.approval_policy import ApprovalRequired
from core.auto_preset import AutoContinuationUnavailable, AutoPresetRunner
from core.desktop_policy import DesktopPolicyStore
from core.response_preferences import ResponsePreferences
from core.run_outcome import run_outcome_from_state
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult
from shared.task_run import RunScope, RunState, RunStateCorruptError, TransitionAuthority
from shared.tool_capture import CaptureBinding


class PauseBrain(Brain):
    """One tool call that needs approval, so the run pauses for a human."""

    supports_native_tools = True

    def generate(self, messages, config=None, tools=None):
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="batch",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


class WriteBrain(Brain):
    """One state-changing tool call, then a final answer without a check."""

    supports_native_tools = True

    def generate(self, messages, config=None, tools=None):
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="written")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="write",
            tool_calls=[ToolCall(id="w-1", name="write_note", arguments={})],
        )


def _agent(tmp_path: Path, brain: Brain, *, makefile: bool = True) -> Agent:
    agent = Agent(
        brain=brain,
        enable_tools={"safe_mode": True},
        user_id="owner",
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        desktop_policy_store=DesktopPolicyStore(tmp_path / "desktop.json"),
    )
    agent.set_session_context("auto-session", set())
    agent.set_runtime_state(
        mode="auto", active_plan=None, active_task=None, enforce_plan_guard=False
    )
    agent.apply_runtime_workspace_root(str(tmp_path))
    if makefile:
        (tmp_path / "Makefile").write_text("check:\n\t@true\n")
    agent.tool_registry.register(
        "pending_network",
        lambda request: ToolResult.success({"output": request.name}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    agent.tool_registry.register(
        "write_note",
        lambda request: ToolResult.success({"output": request.name}),
        enabled=True,
        capability="write",
        risk_classes=[],
        description="Write a note",
        parameters_schema={"type": "object"},
    )
    agent.response_preferences = ResponsePreferences("technical", "ORIGINAL_PRIVATE")
    return agent


def _durable_run(tmp_path: Path) -> tuple[TaskRunStore, CaptureBinding, RunScope]:
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("owner", "auto-session")
    admitted = store.admit(
        scope,
        request_key="product-path",
        goal="write a note",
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
    return store, CaptureBinding(store, running), scope


def test_paused_run_records_policy_continuation_and_approval(tmp_path: Path) -> None:
    agent = _agent(tmp_path, PauseBrain())
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)

    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)

    # A new instance is the process after a restart: it only reads the database.
    restarted = TaskRunStore(store.path)
    state = restarted.run_state(scope, binding.run.task_run_id)

    assert state.policy is not None
    assert state.policy.projection["mode"] == "auto"
    assert state.policy.projection["execution_target"] == "sandbox"
    assert len(state.policy.sha256) == 64

    assert state.continuation is not None
    assert state.continuation.next_step >= 0
    assert state.continuation.pending_subject is not None
    assert state.continuation.pending_subject.kind == "approval"
    assert state.continuation.pending_subject.subject_id == "pending_network"

    assert len(state.approvals) == 1
    assert state.approvals[0].decision == "pending"
    assert state.approvals[0].subject == state.continuation.pending_subject
    # A pause is not a terminal claim, so no outcome fact was written.
    assert state.outcome is None


def test_completed_run_records_outcome_and_ui_label_is_derived_on_read(tmp_path: Path) -> None:
    agent = _agent(tmp_path, WriteBrain(), makefile=False)
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)

    outcome = preset.run("write a note", capture_binding=binding)

    restarted = TaskRunStore(store.path)
    state = restarted.run_state(scope, binding.run.task_run_id)
    assert state.outcome is not None
    assert state.outcome.phase == "terminal"
    assert state.outcome.terminal_reason == "completed"

    derived = run_outcome_from_state(state.outcome)
    # The label is a projection of the facts: an unconfirmed state-changing run
    # is UNVERIFIED, never DONE and never BLOCKED.
    assert derived.ui_label == "UNVERIFIED"
    assert derived.ui_label != "BLOCKED"
    assert derived.ui_label == outcome.canonical_outcome.ui_label
    assert state.policy is not None


def test_foreign_and_corrupt_records_are_rejected_on_the_same_path(tmp_path: Path) -> None:
    agent = _agent(tmp_path, WriteBrain(), makefile=False)
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    preset.run("write a note", capture_binding=binding)

    restarted = TaskRunStore(store.path)
    with pytest.raises(LookupError):
        restarted.run_state(RunScope("mallory", "auto-session"), binding.run.task_run_id)

    payload = (
        '{"phase":"finished","terminal_reason":"completed","disposition":"full",'
        '"verification":{"outcome":"passed","source":"verifier"},"state_changing":true,'
        '"accepted_by":null}'
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "INSERT INTO run_state_records"
            " (task_run_id, kind, version, schema_version, payload, payload_sha256, created_at)"
            " SELECT task_run_id, 'outcome', version + 1, 1, ?, ?, '2026-12-08T00:00:00Z'"
            " FROM run_state_records WHERE kind = 'outcome' ORDER BY version DESC LIMIT 1",
            (payload, digest),
        )
    with pytest.raises(RunStateCorruptError):
        restarted.run_state(scope, binding.run.task_run_id)


def test_a_failing_store_degrades_the_record_and_not_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, PauseBrain())
    store, binding, scope = _durable_run(tmp_path)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk is on fire")

    for name in (
        "record_policy",
        "record_postconditions",
        "record_continuation",
        "record_approvals",
        "record_pause_with_grant",
    ):
        monkeypatch.setattr(store, name, broken)

    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired) as stopped:
        preset.run("touch the network", capture_binding=binding)

    # The run paused exactly as it would with a healthy store.
    assert stopped.value.continuation is not None
    assert agent.last_auto_state["status"] == "waiting_approval"
    restarted = TaskRunStore(store.path)
    state = restarted.run_state(scope, binding.run.task_run_id)
    assert state.policy is None and state.continuation is None


def test_a_run_without_a_durable_binding_records_nothing(tmp_path: Path) -> None:
    from core.run_state_recorder import RunOperatingStateRecorder

    assert RunOperatingStateRecorder.from_binding(None) is None
    agent = _agent(tmp_path, WriteBrain(), makefile=False)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)

    # No binding, no store: the run keeps working and nothing is recorded.
    outcome = preset.run("write a note")
    assert outcome.canonical_outcome is not None


class ArgumentPauseBrain(PauseBrain):
    """A pause on the same tool with different arguments."""

    def __init__(self, content: str) -> None:
        self.content = content

    def generate(self, messages, config=None, tools=None):
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="batch",
            tool_calls=[
                ToolCall(
                    id="net-1",
                    name="pending_network",
                    arguments={"path": "note.txt", "content": self.content},
                )
            ],
        )


def _paused_subject(tmp_path: Path, content: str):
    agent = _agent(tmp_path, ArgumentPauseBrain(content))
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("write a note", capture_binding=binding)
    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert state.continuation is not None
    return state.continuation.pending_subject


def test_pause_digest_binds_the_tool_arguments(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    third = tmp_path / "third"
    for directory in (first, second, third):
        directory.mkdir()

    subject_a = _paused_subject(first, "alpha")
    subject_b = _paused_subject(second, "beta")
    subject_again = _paused_subject(third, "alpha")

    # Same tool and path, different content: different pauses, different digests.
    assert subject_a is not None and subject_b is not None and subject_again is not None
    assert subject_a.digest != subject_b.digest
    assert subject_a.digest == subject_again.digest


def test_resume_is_refused_when_the_policy_changed_since_the_start(tmp_path: Path) -> None:
    agent = _agent(tmp_path, PauseBrain())
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)

    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)
    run_id = agent.last_auto_state["run_id"]

    # The runtime moves on between the pause and the resume.
    agent.set_runtime_state(
        mode="auto",
        active_plan={"id": "plan-1"},
        active_task={"id": "task-1"},
        enforce_plan_guard=False,
    )
    with pytest.raises(AutoContinuationUnavailable, match="policy_mismatch"):
        preset.resume(run_id)

    # Refused before execution: the pause is still there and nothing ran.
    assert run_id in preset._paused_runs
    restarted = TaskRunStore(store.path)
    state = restarted.run_state(scope, binding.run.task_run_id)
    assert state.policy is not None
    assert state.policy.projection["active_plan"] is None
    with sqlite3.connect(store.path) as conn:
        versions = conn.execute(
            "SELECT COUNT(*) FROM run_state_records WHERE kind = 'policy'"
        ).fetchone()[0]
    assert versions == 1
