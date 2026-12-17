"""Slice 9: аллокация полного бюджета prompt assembly на фикстурах."""

from __future__ import annotations

import pytest

from llm.prompt_assembly import (
    PromptAssemblyPlan,
    assemble_context,
    plan_from_texts,
    plan_prompt_assembly,
)
from shared.models import LLMMessage


def test_history_budget_is_total_minus_fixed_and_reserve() -> None:
    plan = plan_prompt_assembly(
        total_budget_chars=10000,
        system_chars=1000,
        memory_slots_chars=2000,
        tool_schemas_chars=1500,
        policy_chars=500,
        output_reserve_chars=1000,
    )
    assert plan.feasible
    assert plan.fixed_chars == 6000
    assert plan.history_budget_chars == 4000
    assert plan.shortfall_chars == 0
    assert plan.breakdown()["history_budget_chars"] == 4000


def test_infeasible_plan_reports_shortfall_without_inventing_budget() -> None:
    plan = plan_prompt_assembly(
        total_budget_chars=1000,
        system_chars=800,
        tool_schemas_chars=300,
    )
    assert not plan.feasible
    assert plan.history_budget_chars is None
    # Fixed надо уменьшить на 101, чтобы истории остался 1 символ.
    assert plan.shortfall_chars == 101


def test_exact_fit_leaves_no_history_budget() -> None:
    plan = plan_prompt_assembly(total_budget_chars=500, system_chars=500)
    assert not plan.feasible
    assert plan.history_budget_chars is None
    assert plan.shortfall_chars == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_budget_chars": 0},
        {"total_budget_chars": -1},
        {"total_budget_chars": True},
        {"total_budget_chars": 100, "system_chars": -1},
        {"total_budget_chars": 100, "output_reserve_chars": True},
    ],
)
def test_invalid_inputs_raise(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        plan_prompt_assembly(**kwargs)  # type: ignore[arg-type]


def test_plan_from_texts_measures_actual_texts() -> None:
    plan = plan_from_texts(
        total_budget_chars=1000,
        system_texts=["sys", "tem"],
        memory_slot_texts=["[[SLOT:x]]\nabc\n[[/SLOT]]"],
        policy_texts=["policy"],
        output_reserve_chars=100,
    )
    assert plan.system_chars == 6
    assert plan.memory_slots_chars == len("[[SLOT:x]]\nabc\n[[/SLOT]]")
    assert plan.policy_chars == 6
    assert plan.tool_schemas_chars == 0
    assert plan.history_budget_chars == 1000 - plan.fixed_chars


def test_plan_from_texts_rejects_non_str() -> None:
    with pytest.raises(ValueError):
        plan_from_texts(total_budget_chars=100, system_texts=[123])  # type: ignore[list-item]


def _history() -> list[LLMMessage]:
    history = [
        LLMMessage(role="system", content="SYSTEM POLICY"),
        LLMMessage(role="user", content="goal: fix the bug"),
    ]
    for index in range(10):
        history.append(LLMMessage(role="user", content=f"filler {index} " + "x" * 200))
        history.append(LLMMessage(role="assistant", content="y" * 200))
    history.append(LLMMessage(role="user", content="APPROVAL: deploy allowed"))
    return history


def test_assemble_context_runs_pipeline_under_history_budget() -> None:
    history = _history()
    plan = plan_prompt_assembly(
        total_budget_chars=3000,
        system_chars=1000,
        tool_schemas_chars=500,
        output_reserve_chars=500,
    )
    assert plan.history_budget_chars == 1000
    result = assemble_context(history, plan=plan, preserve_indices=[len(history) - 1])
    assert result.pipeline is not None
    contents = [message.content for message in result.pipeline.messages]
    assert "SYSTEM POLICY" in contents
    assert "goal: fix the bug" in contents
    assert "APPROVAL: deploy allowed" in contents
    # Полный запрос по измеренным компонентам не выходит за total,
    # если pipeline уложился в history budget.
    if not result.pipeline.over_budget:
        assert plan.fixed_chars + result.pipeline.budget_report.total_chars <= 3000


def test_assemble_context_infeasible_plan_does_not_touch_history() -> None:
    history = _history()
    plan = plan_prompt_assembly(total_budget_chars=100, system_chars=200)
    result = assemble_context(history, plan=plan)
    assert result.pipeline is None
    assert not result.plan.feasible
    assert result.plan.shortfall_chars == 101


def test_plan_is_deterministic() -> None:
    kwargs = {"total_budget_chars": 5000, "system_chars": 100, "policy_chars": 50}
    assert plan_prompt_assembly(**kwargs) == plan_prompt_assembly(**kwargs)


def test_plan_from_texts_measures_tool_schemas() -> None:
    from llm.prompt_budget import tool_schemas_chars
    from llm.types import ToolSpec

    tools = [ToolSpec(name="read_file", description="Read a file")]
    plan = plan_from_texts(total_budget_chars=10000, tools=tools)
    assert plan.tool_schemas_chars == tool_schemas_chars(tools)
    assert plan.tool_schemas_chars > 0


def test_hand_built_inconsistent_plan_rejected() -> None:
    """Slice 42: план в обход plan_prompt_assembly не расширяет бюджет."""
    with pytest.raises(ValueError):
        PromptAssemblyPlan(
            version=1,
            total_budget_chars=100,
            system_chars=90,
            memory_slots_chars=0,
            tool_schemas_chars=0,
            policy_chars=0,
            output_reserve_chars=0,
            fixed_chars=0,
            history_budget_chars=10000,
            feasible=True,
            shortfall_chars=0,
        )
    with pytest.raises(ValueError):
        PromptAssemblyPlan(
            version=99,
            total_budget_chars=100,
            system_chars=0,
            memory_slots_chars=0,
            tool_schemas_chars=0,
            policy_chars=0,
            output_reserve_chars=0,
            fixed_chars=0,
            history_budget_chars=100,
            feasible=True,
            shortfall_chars=0,
        )
