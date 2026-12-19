from __future__ import annotations

from dataclasses import dataclass

import pytest

from llm.generation_observer import GenerationObserver
from llm.types import ToolSpec
from shared.models import LLMMessage


@dataclass(frozen=True)
class FakeView:
    iteration: int
    stream: bool
    messages: tuple[LLMMessage, ...]
    tools: tuple[ToolSpec, ...] | None = None


def _view(iteration: int, *contents: str, tools=None) -> FakeView:
    messages = tuple(
        LLMMessage(role="system" if index == 0 else "user", content=content)
        for index, content in enumerate(contents)
    )
    return FakeView(iteration=iteration, stream=False, messages=messages, tools=tools)


def test_first_observation_has_no_prefix_or_budget_verdict() -> None:
    observer = GenerationObserver()
    observation = observer(_view(0, "system prompt", "hello"))

    assert observation.message_count == 2
    assert observation.system_chars > 0
    assert observation.history_chars > 0
    assert observation.tool_schema_chars == 0
    assert observation.total_chars == (observation.system_chars + observation.history_chars)
    assert observation.prefix is None
    assert observation.over_budget is None


def test_append_only_iteration_reuses_full_previous_prefix() -> None:
    observer = GenerationObserver()
    first = observer(_view(0, "system prompt", "hello"))
    second = observer(_view(1, "system prompt", "hello", "tool result"))

    assert second.prefix is not None
    assert second.prefix.cause == "append_only"
    # Prefix unit is serialized text; budget total_chars is transform unit.
    assert second.prefix.common_prefix_chars == second.prefix.previous_total_chars
    summary = observer.summary()
    assert summary.observations == 2
    assert summary.max_total_chars == second.total_chars
    assert summary.last is second


def test_tool_order_change_is_named_divergence() -> None:
    alpha = ToolSpec(name="alpha", description="A")
    beta = ToolSpec(name="beta", description="B")
    observer = GenerationObserver()
    observer(_view(0, "system", "hi", tools=(alpha, beta)))
    second = observer(_view(1, "system", "hi", tools=(beta, alpha)))

    assert second.tool_count == 2
    assert second.tool_schema_chars > 0
    assert second.prefix is not None
    assert second.prefix.cause == "tool_order_changed"


def test_explicit_budget_verdict_and_aggregate() -> None:
    observer = GenerationObserver(budget_chars=10)
    observation = observer(_view(0, "system prompt", "hello"))

    assert observation.over_budget is True
    assert observer.summary().over_budget_iterations == 1

    with pytest.raises(ValueError, match="budget_chars"):
        GenerationObserver(budget_chars=0)


def test_observer_accepts_real_tool_loop_view() -> None:
    from core.tool_loop import GenerationRequestView

    observer = GenerationObserver()
    observation = observer(
        GenerationRequestView(
            iteration=3,
            stream=True,
            messages=(LLMMessage(role="user", content="hi"),),
            tools=None,
        )
    )
    assert observation.iteration == 3
    assert observation.stream is True
    assert observation.message_count == 1


def test_responses_items_are_measured() -> None:
    observer = GenerationObserver(budget_chars=1000)
    small = LLMMessage(
        role="assistant",
        content="ok",
        responses_items=({"encrypted_content": "x" * 10},),
    )
    large = LLMMessage(
        role="assistant",
        content="ok",
        responses_items=({"encrypted_content": "x" * 10000},),
    )
    first = observer(FakeView(iteration=0, stream=False, messages=(small,)))
    second = observer(FakeView(iteration=1, stream=False, messages=(large,)))

    assert second.total_chars > first.total_chars + 9000
    assert second.over_budget is True
    assert second.prefix is not None
    assert second.prefix.cause != "identical"
