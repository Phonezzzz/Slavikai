"""K-9 transform seam: the loop can replace context before generation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from core.tool_gateway import ToolGateway
from core.tool_loop import (
    AgentToolLoop,
    AgentToolLoopResult,
    GenerationRequestView,
    GenerationTransformResult,
)
from llm.stream_model import Done, Error, StreamEvent, TextDelta, ToolCallCompleted
from llm.types import LLMResult, ModelConfig, ToolCall, ToolSpec
from shared.models import LLMMessage, ToolResult
from tools.tool_registry import ToolRegistry


class _SyncBrain:
    supports_native_tools = True

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.seen: list[tuple[list[LLMMessage], list[Any] | None]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        del config
        self.seen.append((list(messages), list(tools) if tools is not None else None))
        return self.results.pop(0)


class _StreamBrain:
    supports_native_tools = True

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.seen: list[tuple[list[LLMMessage], list[Any] | None]] = []

    def generate_stream_events(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        **_kwargs: object,
    ) -> Iterator[StreamEvent]:
        del config
        self.seen.append((list(messages), list(tools) if tools is not None else None))
        result = self.results.pop(0)
        if result.tool_calls:
            for call in result.tool_calls:
                yield ToolCallCompleted(call=call)
            yield Done()
            return
        yield TextDelta(text=result.text)
        yield Done()


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "lookup",
        lambda request: ToolResult.success({"echo": request.name}),
        capability="read",
    )
    registry.set_execution_policy(mode="auto")
    return registry


def _tools(registry: ToolRegistry) -> list[ToolSpec]:
    return registry.list_tool_specs()


def _consume_stream(loop: AgentToolLoop, **kwargs: Any) -> tuple[list[object], AgentToolLoopResult]:
    events: list[object] = []
    generator = loop.run_stream_events(**kwargs)
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            return events, stop.value


@pytest.mark.parametrize("streaming", [False, True])
def test_transform_replaces_provider_messages_without_touching_loop_history(
    streaming: bool,
) -> None:
    registry = _registry()
    results = [
        LLMResult(text="", tool_calls=[ToolCall(id="c1", name="lookup", arguments={})]),
        LLMResult(text="done"),
    ]
    brain: Any = _StreamBrain(results) if streaming else _SyncBrain(results)
    seen_views: list[GenerationRequestView] = []
    observer_views: list[GenerationRequestView] = []

    def compact(view: GenerationRequestView) -> GenerationTransformResult:
        seen_views.append(view)
        assert view.messages[0].content == "go"
        return GenerationTransformResult(
            messages=(
                LLMMessage(role="system", content="summary"),
                LLMMessage(role="user", content=f"iteration-{view.iteration}"),
            )
        )

    loop = AgentToolLoop(max_iterations=3)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": [LLMMessage(role="user", content="go")],
        "tools": _tools(registry),
        "on_generation_request": observer_views.append,
        "transform_generation_request": compact,
    }
    if streaming:
        _events, result = _consume_stream(loop, **kwargs)
    else:
        result = loop.run(**kwargs)

    assert len(brain.seen) == 2
    assert [message.content for message in brain.seen[0][0]] == ["summary", "iteration-1"]
    assert [message.content for message in brain.seen[1][0]] == ["summary", "iteration-2"]
    assert [tool.name for tool in brain.seen[0][1] or ()] == ["lookup"]
    assert [tool.name for tool in brain.seen[1][1] or ()] == ["lookup"]
    assert [view.iteration for view in seen_views] == [1, 2]
    assert [view.iteration for view in observer_views] == [1, 2]
    assert [message.content for message in observer_views[0].messages] == [
        "summary",
        "iteration-1",
    ]

    # The canonical loop history keeps the original goal and the tool result.
    assert result.messages[0].content == "go"
    assert any(message.role == "tool" for message in result.messages)
    assert all(message.content != "summary" for message in result.messages)
    assert len(result.tool_calls) == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_none_transform_result_keeps_the_request_identical(streaming: bool) -> None:
    registry = _registry()
    history = [LLMMessage(role="user", content="go")]
    tools = _tools(registry)
    brain: Any = (
        _StreamBrain([LLMResult(text="done")])
        if streaming
        else _SyncBrain([LLMResult(text="done")])
    )
    loop = AgentToolLoop(max_iterations=2)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": history,
        "tools": tools,
        "transform_generation_request": lambda _view: None,
    }
    if streaming:
        _consume_stream(loop, **kwargs)
    else:
        loop.run(**kwargs)

    assert [message.content for message in brain.seen[0][0]] == ["go"]
    assert [tool.name for tool in brain.seen[0][1] or ()] == ["lookup"]


@pytest.mark.parametrize("streaming", [False, True])
def test_transform_view_copies_cannot_change_provider_input(streaming: bool) -> None:
    registry = _registry()
    history = [
        LLMMessage(role="user", content="go"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[{"id": "call-1", "name": "lookup", "arguments": {}}],
        ),
    ]
    brain: Any = (
        _StreamBrain([LLMResult(text="done")])
        if streaming
        else _SyncBrain([LLMResult(text="done")])
    )

    def mutate(view: GenerationRequestView) -> None:
        view.messages[1].tool_calls[0]["id"] = "hijacked"  # type: ignore[index]
        assert view.tools is not None
        view.tools[0].parameters_schema["injected"] = True
        return None

    loop = AgentToolLoop(max_iterations=2)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": history,
        "tools": _tools(registry),
        "transform_generation_request": mutate,
    }
    if streaming:
        _consume_stream(loop, **kwargs)
    else:
        loop.run(**kwargs)

    provider_messages, provider_tools = brain.seen[0]
    assert provider_messages[1].tool_calls is not None
    assert provider_messages[1].tool_calls[0]["id"] == "call-1"
    assert provider_tools is not None
    assert "injected" not in provider_tools[0].parameters_schema


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("fault", ["raise", "invalid", "empty"])
def test_transform_fault_fails_closed_before_provider(streaming: bool, fault: str) -> None:
    registry = _registry()

    def broken(_view: GenerationRequestView) -> object:
        if fault == "raise":
            raise RuntimeError("transform failed")
        if fault == "invalid":
            return ["not", "a", "result"]
        return GenerationTransformResult(messages=())

    brain: Any = (
        _StreamBrain([LLMResult(text="done")])
        if streaming
        else _SyncBrain([LLMResult(text="done")])
    )
    loop = AgentToolLoop(max_iterations=2)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": [LLMMessage(role="user", content="go")],
        "tools": _tools(registry),
        "transform_generation_request": broken,
    }
    if streaming:
        events, result = _consume_stream(loop, **kwargs)
        assert any(
            isinstance(event, Error) and event.code == "generation_transform_failed"
            for event in events
        )
        done = events[-1]
        assert isinstance(done, Done) and done.finish_reason == "error"
    else:
        result = loop.run(**kwargs)

    assert result.error == "generation_transform_failed"
    assert result.iterations == 0
    assert brain.seen == []
    assert result.tool_calls == []


def test_transform_result_rejects_empty_or_wrong_messages() -> None:
    with pytest.raises(ValueError):
        GenerationTransformResult(messages=())
    with pytest.raises(ValueError):
        GenerationTransformResult(messages=[LLMMessage(role="user", content="go")])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GenerationTransformResult(messages=("not-a-message",))  # type: ignore[arg-type]
