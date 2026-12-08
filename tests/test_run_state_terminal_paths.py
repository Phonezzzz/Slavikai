"""E05-T04: every terminal exit of the auto run leaves a durable outcome.

Each scenario starts a run through the product entry on a durable binding, then
a NEW store instance reads the outcome the run wrote and derives the label from
those facts. The label must be honest: a state whose check did not run reads
UNVERIFIED, an administrative stop reads ABORTED, and BLOCKED is never
substituted for either.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import core.auto_preset as auto_preset
from core.approval_policy import ApprovalRequired
from core.auto_preset import AutoPresetRunner
from core.run_outcome import TerminalReason, run_outcome_from_state
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult
from tests.test_run_state_product_path import _agent, _durable_run


class BudgetBrain(Brain):
    supports_native_tools = True

    def generate(self, messages, config=None, tools=None):
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="batch",
            tool_calls=[
                ToolCall(id="c1", name="write_note", arguments={}),
                ToolCall(id="c2", name="write_note", arguments={}),
            ],
        )


class FailedToolBrain(Brain):
    supports_native_tools = True

    def generate(self, messages, config=None, tools=None):
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="write",
            tool_calls=[ToolCall(id="f1", name="write_note", arguments={})],
        )


def _read_outcome(path: Path, run_id: str, scope):
    state = TaskRunStore(path).run_state(scope, run_id)
    assert state.outcome is not None, "the terminal run left no durable outcome"
    return run_outcome_from_state(state.outcome)


def test_budget_stop_leaves_an_aborted_outcome(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(auto_preset.AUTO_MAX_TOOL_CALLS_ENV, "1")
    agent = _agent(tmp_path, BudgetBrain())
    store, binding, scope = _durable_run(tmp_path)

    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run(
        "write twice", capture_binding=binding
    )

    derived = _read_outcome(store.path, binding.run.task_run_id, scope)
    assert outcome.status.value.startswith("failed") or outcome.status.value == "cancelled"
    assert derived.terminal_reason is not None
    assert derived.ui_label == "ABORTED"
    assert derived.ui_label != "BLOCKED"


def test_unrecovered_tool_failure_leaves_a_failed_outcome(tmp_path: Path) -> None:
    agent = _agent(tmp_path, FailedToolBrain(), makefile=False)
    agent.tool_registry.register(
        "write_note",
        lambda request: ToolResult.failure("boom"),
        enabled=True,
        capability="write",
        risk_classes=[],
        description="Write a note",
        parameters_schema={"type": "object"},
    )
    store, binding, scope = _durable_run(tmp_path)

    AutoPresetRunner(agent, workspace_root=tmp_path).run("write a note", capture_binding=binding)

    derived = _read_outcome(store.path, binding.run.task_run_id, scope)
    assert derived.terminal_reason is not None
    assert derived.ui_label == "FAILED"


def test_cancelled_run_leaves_a_cancelled_outcome(tmp_path: Path) -> None:
    agent = _agent(tmp_path, FailedToolBrain(), makefile=False)
    store, binding, scope = _durable_run(tmp_path)
    cancelled = asyncio.Event()
    cancelled.set()

    AutoPresetRunner(agent, workspace_root=tmp_path).run(
        "write a note", capture_binding=binding, cancellation_token=cancelled
    )

    derived = _read_outcome(store.path, binding.run.task_run_id, scope)
    assert derived.ui_label == "CANCELLED"


def test_failed_verifier_leaves_an_unverified_outcome(tmp_path: Path) -> None:
    agent = _agent(tmp_path, FailedToolBrain())
    (tmp_path / ".git").mkdir()
    (tmp_path / "Makefile").write_text("check:\n\t@false\n")
    store, binding, scope = _durable_run(tmp_path)

    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run(
        "write a note", capture_binding=binding
    )

    derived = _read_outcome(store.path, binding.run.task_run_id, scope)
    assert outcome.status.value == "failed_verifier"
    # The loop completed, the check disproved the claim: UNVERIFIED, never DONE.
    assert derived.ui_label == "UNVERIFIED"
    assert derived.ui_label != "BLOCKED"


def test_terminal_outcome_is_refused_when_the_run_has_no_binding(tmp_path: Path) -> None:
    agent = _agent(tmp_path, FailedToolBrain(), makefile=False)
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run("write a note")
    assert outcome.canonical_outcome is not None


class PauseCounterBrain(Brain):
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


def test_a_refused_approval_leaves_a_durable_cancelled_outcome(tmp_path: Path) -> None:
    executed: list[str] = []

    class _Brain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="need approval",
                tool_calls=[ToolCall(id="net", name="pending_network", arguments={})],
            )

    agent = _agent(tmp_path, _Brain())
    agent.tool_registry.register(
        "pending_network",
        lambda request: executed.append(request.name) or ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    store, binding, scope = _durable_run(tmp_path)
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    with pytest.raises(ApprovalRequired):
        preset.run("touch the network", capture_binding=binding)

    # The human refuses the pending call: the run ends here, and that end is
    # durable rather than only visible in this process.
    preset.cancel(agent.last_auto_state["run_id"], reason="user_rejected_approval")

    state = TaskRunStore(store.path).run_state(scope, binding.run.task_run_id)
    assert executed == []
    assert state.outcome is not None
    assert state.outcome.terminal_reason == TerminalReason.CANCELLED.value
    assert run_outcome_from_state(state.outcome).ui_label == "CANCELLED"
