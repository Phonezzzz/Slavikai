"""Slice 84: Intelligence consumer for the K-9 transform seam."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop, GenerationTransformResult
from llm.context_checkpoint import MemoryProvenanceRef
from llm.context_transform import ContextTransform, ContextTransformError
from llm.preserved_manifest import PreservedManifest
from llm.route_limits import RouteContextBudget
from llm.types import LLMResult, ModelConfig, ToolSpec
from shared.models import LLMMessage, ToolResult
from tools.tool_registry import ToolRegistry


@dataclass(frozen=True)
class _View:
    iteration: int
    stream: bool
    messages: tuple[LLMMessage, ...]
    tools: tuple[ToolSpec, ...] | None = None


def _budget(input_budget_chars: int | None) -> RouteContextBudget:
    return RouteContextBudget(
        version=1,
        provider="deepseek",
        model="test-model",
        context_limit_tokens=100_000 if input_budget_chars is not None else None,
        input_budget_chars=input_budget_chars,
        limit_source="route_configuration" if input_budget_chars is not None else None,
        output_reserve_tokens=1_000 if input_budget_chars is not None else None,
        output_reserve_sent=True if input_budget_chars is not None else None,
    )


def _long_history() -> list[LLMMessage]:
    history = [
        LLMMessage(role="system", content="SYSTEM POLICY"),
        LLMMessage(role="user", content="goal: fix the bug"),
    ]
    for index in range(10):
        history.append(LLMMessage(role="user", content=f"filler {index} " + "x" * 200))
        history.append(LLMMessage(role="assistant", content="y" * 200))
    history.append(LLMMessage(role="user", content="APPROVAL: deploy allowed"))
    history.append(
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        )
    )
    history.append(
        LLMMessage(role="tool", content="tool result " + "z" * 300, tool_call_id="call-1")
    )
    history.append(LLMMessage(role="assistant", content="done"))
    return history


def _transform(**kwargs: Any) -> ContextTransform[GenerationTransformResult]:
    return ContextTransform(result_factory=GenerationTransformResult, **kwargs)


def test_unknown_budget_is_observe_only() -> None:
    for route_budget in (None, _budget(None)):
        transform = _transform(route_budget=route_budget)
        result = transform(_View(1, False, tuple(_long_history())))
        assert result is None
        summary = transform.summary()
        assert summary.observe_only == 1
        assert summary.transformed == 0
        assert summary.last is not None
        assert summary.last.state == "observe_only"
        assert summary.last.budget_state == "unknown"
        assert summary.last.over_budget is None
        assert transform.last_checkpoint_payload is None


def test_token_only_budget_stays_partial_and_observe_only() -> None:
    budget = RouteContextBudget(
        version=1,
        provider="deepseek",
        model="test-model",
        context_limit_tokens=100_000,
        input_budget_chars=None,
        limit_source="verified_capability",
        output_reserve_tokens=1_000,
        output_reserve_sent=True,
    )
    transform = _transform(route_budget=budget)
    assert transform(_View(1, False, tuple(_long_history()))) is None
    last = transform.summary().last
    assert last is not None
    assert last.state == "observe_only"
    assert last.budget_state == "partial"
    assert last.input_budget_chars is None


def test_known_budget_compacts_and_preserves() -> None:
    manifest = PreservedManifest.build(
        [
            ("goal", "goal", "goal: fix the bug"),
            ("approval", "deploy", "APPROVAL: deploy allowed"),
        ]
    )
    transform = _transform(route_budget=_budget(1_200), preserved_manifest=manifest)
    history = _long_history()
    result = transform(_View(1, False, tuple(history)))
    assert isinstance(result, GenerationTransformResult)
    contents = [message.content for message in result.messages]
    assert "SYSTEM POLICY" in contents
    assert "goal: fix the bug" in contents
    assert "APPROVAL: deploy allowed" in contents
    # Tool pair stays adjacent with its id.
    call_position = next(i for i, m in enumerate(result.messages) if m.tool_calls)
    assert result.messages[call_position + 1].role == "tool"
    assert result.messages[call_position + 1].tool_call_id == "call-1"
    summary = transform.summary()
    assert summary.transformed == 1
    assert summary.last is not None
    assert summary.last.state == "transformed"
    assert summary.last.over_budget is False
    assert summary.last.final_chars is not None
    assert summary.last.final_chars <= 1_200
    assert summary.last.checkpoint_digest
    assert transform.last_checkpoint_payload is not None
    # Canonical history untouched: transform only replaces one call.
    assert len(history) > len(result.messages)


def test_within_budget_history_is_not_replaced() -> None:
    transform = _transform(route_budget=_budget(10_000))
    history = (
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
        LLMMessage(role="assistant", content="ok"),
    )
    assert transform(_View(1, False, history)) is None
    last = transform.summary().last
    assert last is not None
    assert last.state == "within_budget_no_change"
    assert last.over_budget is False


def test_tool_schemas_and_fixed_chars_count_before_generation() -> None:
    registry = ToolRegistry()
    registry.register(
        "lookup",
        lambda request: ToolResult.success({"echo": request.name}),
        capability="read",
    )
    tools = tuple(registry.list_tool_specs())
    # Budget barely above the tool schemas: history cannot fit.
    transform = _transform(route_budget=_budget(50))
    with pytest.raises(ContextTransformError, match="infeasible"):
        transform(_View(1, False, tuple(_long_history()), tools))
    last = transform.summary().last
    assert last is not None
    assert last.state == "infeasible"
    assert last.tool_schema_chars > 0
    assert transform.summary().failed == 1

    fixed = _transform(route_budget=_budget(1_200), fixed_chars=1_200)
    with pytest.raises(ContextTransformError, match="infeasible"):
        fixed(_View(1, False, tuple(_long_history())))


def test_preserved_set_over_known_budget_fails_closed() -> None:
    history = (
        LLMMessage(role="system", content="S" * 500),
        LLMMessage(role="user", content="goal " + "g" * 500),
        LLMMessage(role="assistant", content="x" * 500),
    )
    transform = _transform(route_budget=_budget(200))
    with pytest.raises(ContextTransformError, match="cannot fit preserved"):
        transform(_View(1, False, history))
    last = transform.summary().last
    assert last is not None
    assert last.state == "over_budget"
    assert last.over_budget is True


def test_optional_observation_pressure_does_not_fail_known_budget_transform() -> None:
    history = (
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "early",
                    "type": "function",
                    "function": {"name": "workspace_read", "arguments": "{}"},
                }
            ],
        ),
        LLMMessage(role="tool", content="fact " + "x" * 3000, tool_call_id="early"),
        LLMMessage(role="assistant", content="tail"),
    )
    transform = _transform(route_budget=_budget(500))
    result = transform(_View(1, False, history))
    assert isinstance(result, GenerationTransformResult)
    assert result.messages[:2] == history[:2]
    assert result.messages[-1] == history[-1]
    last = transform.summary().last
    assert last is not None
    assert last.state == "transformed"
    assert last.over_budget is False
    assert last.final_chars is not None and last.final_chars <= 500


def test_missing_preserved_manifest_entry_fails_closed() -> None:
    manifest = PreservedManifest.build([("postcondition", "tests", "tests must pass")])
    transform = _transform(route_budget=_budget(10_000), preserved_manifest=manifest)
    history = (
        LLMMessage(role="system", content="policy"),
        LLMMessage(role="user", content="goal"),
    )
    with pytest.raises(ContextTransformError, match="lost preserved"):
        transform(_View(1, False, history))
    last = transform.summary().last
    assert last is not None
    assert last.state == "preserved_missing"
    assert last.preserved_missing == ("postcondition/tests",)


def test_responses_items_history_is_not_transformed() -> None:
    history = (
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="",
            responses_items=({"type": "reasoning", "id": "r1"},),
        ),
    )
    transform = _transform(route_budget=_budget(10_000))
    assert transform(_View(1, True, history)) is None
    last = transform.summary().last
    assert last is not None
    assert last.state == "unsupported_history"
    assert last.over_budget is False


class _Brain:
    supports_native_tools = True

    def __init__(self) -> None:
        self.seen: list[list[LLMMessage]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        del config, tools
        self.seen.append(list(messages))
        return LLMResult(text="done")


def test_consumer_drives_real_tool_loop_seam() -> None:
    registry = ToolRegistry()
    registry.register(
        "lookup",
        lambda request: ToolResult.success({"echo": request.name}),
        capability="read",
    )
    registry.set_execution_policy(mode="auto")
    brain = _Brain()
    transform = _transform(route_budget=_budget(1_200))
    history = _long_history()
    result = AgentToolLoop(max_iterations=2).run(
        brain=brain,  # type: ignore[arg-type]
        gateway=ToolGateway(registry),
        messages=history,
        tools=registry.list_tool_specs(),
        transform_generation_request=transform,
    )
    assert result.error is None
    assert len(brain.seen) == 1
    sent = [message.content for message in brain.seen[0]]
    assert "goal: fix the bug" in sent
    assert len(brain.seen[0]) < len(history)
    # Canonical loop history keeps the full original.
    assert len(result.messages) >= len(history)
    assert transform.summary().transformed == 1


def test_known_budget_failure_fails_closed_in_real_loop() -> None:
    registry = ToolRegistry()
    registry.set_execution_policy(mode="auto")
    brain = _Brain()
    transform = _transform(route_budget=_budget(50))
    result = AgentToolLoop(max_iterations=2).run(
        brain=brain,  # type: ignore[arg-type]
        gateway=ToolGateway(registry),
        messages=_long_history(),
        tools=[],
        transform_generation_request=transform,
    )
    assert result.error == "generation_transform_failed"
    assert brain.seen == []


def _responses_history(blob_chars: int) -> tuple[LLMMessage, ...]:
    return (
        LLMMessage(role="user", content="goal"),
        LLMMessage(
            role="assistant",
            content="",
            responses_items=({"type": "reasoning", "blob": "r" * blob_chars},),
        ),
    )


def test_responses_items_over_known_budget_fails_closed() -> None:
    transform = _transform(route_budget=_budget(100))
    with pytest.raises(ContextTransformError, match="responses_items"):
        transform(_View(1, True, _responses_history(5_000)))
    last = transform.summary().last
    assert last is not None
    assert last.state == "over_budget"
    assert last.over_budget is True
    assert last.original_chars > 5_000
    assert transform.summary().failed == 1


def test_responses_items_within_known_budget_passes_measured() -> None:
    transform = _transform(route_budget=_budget(10_000))
    assert transform(_View(1, True, _responses_history(100))) is None
    last = transform.summary().last
    assert last is not None
    assert last.state == "unsupported_history"
    assert last.over_budget is False
    assert last.history_budget_chars == 10_000
    assert last.original_chars > 100


def test_responses_items_infeasible_tools_fail_closed() -> None:
    registry = ToolRegistry()
    registry.register(
        "lookup",
        lambda request: ToolResult.success({"echo": request.name}),
        capability="read",
    )
    transform = _transform(route_budget=_budget(50))
    with pytest.raises(ContextTransformError, match="infeasible"):
        transform(_View(1, True, _responses_history(10), tuple(registry.list_tool_specs())))


def test_responses_items_unknown_budget_measured_honestly() -> None:
    transform = _transform(route_budget=None)
    assert transform(_View(1, True, _responses_history(5_000))) is None
    last = transform.summary().last
    assert last is not None
    assert last.state == "unsupported_history"
    assert last.over_budget is None
    assert last.original_chars > 5_000


def test_checkpoint_not_exposed_after_failed_checks() -> None:
    history = (
        LLMMessage(role="system", content="S" * 500),
        LLMMessage(role="user", content="goal " + "g" * 500),
        LLMMessage(role="assistant", content="x" * 500),
    )
    transform = _transform(route_budget=_budget(200))
    with pytest.raises(ContextTransformError):
        transform(_View(1, False, history))
    assert transform.last_checkpoint_payload is None


def test_preserve_indices_and_memory_refs_reach_pipeline() -> None:
    history = _long_history()
    preserved_index = len(history) - 4  # APPROVAL user message
    assert history[preserved_index].content == "APPROVAL: deploy allowed"
    transform = _transform(
        route_budget=_budget(1_200),
        preserve_indices=(preserved_index,),
        memory_refs=(MemoryProvenanceRef("fact:a", "rev-1"),),
    )
    result = transform(_View(1, False, tuple(history)))
    assert isinstance(result, GenerationTransformResult)
    assert "APPROVAL: deploy allowed" in [m.content for m in result.messages]
    payload = transform.last_checkpoint_payload
    assert payload is not None
    assert "fact:a" in str(payload)
    last = transform.summary().last
    assert last is not None
    assert last.history_budget_chars == 1_200


def test_factory_failure_counts_as_failure() -> None:
    def broken_factory(*, messages: tuple[LLMMessage, ...]) -> GenerationTransformResult:
        raise RuntimeError("factory boom")

    transform = ContextTransform(
        result_factory=broken_factory,
        route_budget=_budget(1_200),
    )
    with pytest.raises(RuntimeError, match="factory boom"):
        transform(_View(1, False, tuple(_long_history())))
    summary = transform.summary()
    assert summary.transformed == 0
    assert summary.failed == 1
    assert summary.last is not None
    assert summary.last.state == "error"


def test_min_stub_chars_validated() -> None:
    with pytest.raises(ValueError, match="min_stub_chars"):
        _transform(route_budget=None, min_stub_chars=0)
