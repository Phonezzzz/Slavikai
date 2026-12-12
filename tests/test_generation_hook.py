"""Muse-2 seam: the loop shows each provider request, read-only."""

from __future__ import annotations

from typing import Any

import pytest

from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop, GenerationRequestView
from llm.stream_model import Done, TextDelta
from llm.types import LLMResult, LLMUsage, ToolCall, ToolSpec
from shared.models import LLMMessage, ToolResult
from tools.tool_registry import ToolRegistry


class _SyncBrain:
    supports_native_tools = True

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.seen: list[tuple[list[LLMMessage], list[Any] | None]] = []

    def generate(self, messages, config=None, tools=None):  # type: ignore[override]
        del config
        self.seen.append((list(messages), list(tools) if tools is not None else None))
        return self.results.pop(0)


class _StreamBrain:
    supports_native_tools = True

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.seen: list[tuple[list[LLMMessage], list[Any] | None]] = []

    def generate_stream_events(self, messages, config=None, tools=None, **_kwargs):  # type: ignore[override]
        del config
        self.seen.append((list(messages), list(tools) if tools is not None else None))
        result = self.results.pop(0)
        if result.tool_calls:
            from llm.stream_model import ToolCallCompleted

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


@pytest.mark.parametrize("streaming", [False, True])
def test_the_hook_sees_each_iteration_once(streaming: bool) -> None:
    registry = _registry()
    brain = (
        _StreamBrain(
            [
                LLMResult(text="", tool_calls=[ToolCall(id="c1", name="lookup", arguments={})]),
                LLMResult(text="done"),
            ]
        )
        if streaming
        else _SyncBrain(
            [
                LLMResult(text="", tool_calls=[ToolCall(id="c1", name="lookup", arguments={})]),
                LLMResult(text="done"),
            ]
        )
    )
    seen: list[GenerationRequestView] = []
    loop = AgentToolLoop(max_iterations=3)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": [LLMMessage(role="user", content="go")],
        "tools": _tools(registry),
        "on_generation_request": seen.append,
    }
    if streaming:
        list(loop.run_stream_events(**kwargs))
    else:
        loop.run(**kwargs)

    assert [view.iteration for view in seen] == [1, 2]
    assert all(view.stream is streaming for view in seen)
    assert len(brain.seen) == 2


class _AdapterBrain:
    """Adapter-shaped brain: records its input, then builds a different body.

    The provider body adds a system instruction and serializes the tool
    schemas, like ``llm/deepseek_brain.py`` does. The hook must show the input,
    never that body.
    """

    supports_native_tools = True

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.adapter_input: list[tuple[list[LLMMessage], list[ToolSpec] | None]] = []
        self.provider_body: list[dict[str, Any]] = []

    def _body(self, messages, tools) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "system", "content": "ADAPTER SYSTEM"},
                *[message.to_provider_dict() for message in messages],
            ],
            "tools": [
                {"name": tool.name, "schema": tool.parameters_schema} for tool in tools or ()
            ],
            "max_tokens": 99,
        }

    def _record(self, messages, tools):
        self.adapter_input.append((list(messages), list(tools) if tools is not None else None))
        self.provider_body.append(self._body(messages, tools))
        return self.results.pop(0)

    def generate(self, messages, config=None, tools=None):  # type: ignore[override]
        del config
        return self._record(messages, tools)

    def generate_stream_events(self, messages, config=None, tools=None, **_kwargs):  # type: ignore[override]
        del config
        self._record(messages, tools)
        yield TextDelta(text="done")
        yield Done()


@pytest.mark.parametrize("streaming", [False, True])
def test_the_hook_sees_the_adapter_input_not_the_provider_body(streaming: bool) -> None:
    registry = _registry()
    brain = _AdapterBrain([LLMResult(text="done")])
    seen: list[GenerationRequestView] = []
    loop = AgentToolLoop(max_iterations=2)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": [LLMMessage(role="user", content="go")],
        "tools": _tools(registry),
        "on_generation_request": seen.append,
    }
    if streaming:
        list(loop.run_stream_events(**kwargs))
    else:
        loop.run(**kwargs)

    adapter_messages, adapter_tools = brain.adapter_input[0]
    view = seen[0]
    assert [message.content for message in view.messages] == [
        message.content for message in adapter_messages
    ]
    assert [tool.name for tool in view.tools or ()] == [tool.name for tool in adapter_tools or ()]
    assert view.tools is not None and view.tools[0].parameters_schema == (
        adapter_tools[0].parameters_schema
    )

    # The adapter changed the body; the hook must not have shown that body.
    body = brain.provider_body[0]
    assert body["messages"][0]["content"] == "ADAPTER SYSTEM"
    assert body["max_tokens"] == 99
    assert len(view.messages) == len(adapter_messages)
    assert [message.role for message in view.messages] == [
        message.role for message in adapter_messages
    ]


@pytest.mark.parametrize("streaming", [False, True])
def test_mutating_the_view_does_not_change_the_request(streaming: bool) -> None:
    """The view holds copies, including the nested mutable parts."""
    registry = _registry()
    brain = (
        _StreamBrain([LLMResult(text="done")])
        if streaming
        else _SyncBrain([LLMResult(text="done")])
    )
    history = [
        LLMMessage(role="user", content="go"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[{"id": "call-1", "name": "lookup", "arguments": {"q": "x"}}],
        ),
    ]
    reached = {"message": False, "schema": False}

    def mutate(view: GenerationRequestView) -> None:
        # ``LLMMessage`` is frozen, so the nested list is the mutable part a
        # caller can reach; a shallow copy would leak this change.
        view.messages[1].tool_calls[0]["id"] = "hijacked"
        reached["message"] = view.messages[1].tool_calls[0]["id"] == "hijacked"
        assert view.tools is not None
        # ``ToolSpec`` is frozen too; its schema dict is the reachable part.
        view.tools[0].parameters_schema["injected"] = True
        reached["schema"] = "injected" in view.tools[0].parameters_schema

    loop = AgentToolLoop(max_iterations=2)
    kwargs = {
        "brain": brain,
        "gateway": ToolGateway(registry),
        "messages": history,
        "tools": _tools(registry),
        "on_generation_request": mutate,
    }
    if streaming:
        list(loop.run_stream_events(**kwargs))
    else:
        loop.run(**kwargs)

    # The hook really changed its copies; that is what makes the check below
    # meaningful.
    assert reached == {"message": True, "schema": True}

    provider_messages, provider_tools = brain.seen[0]
    assert provider_messages[1].tool_calls[0]["id"] == "call-1"
    assert provider_messages[0].content == "go"
    assert provider_tools is not None
    assert provider_tools[0].name == "lookup"
    assert "injected" not in provider_tools[0].parameters_schema


@pytest.mark.parametrize("streaming", [False, True])
def test_a_hook_fault_does_not_change_the_run(streaming: bool) -> None:
    def boom(_view: GenerationRequestView) -> None:
        raise RuntimeError("hook is broken")

    def _run(hook: object) -> object:
        registry = _registry()
        brain = (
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
            "on_generation_request": hook,
        }
        if streaming:
            list(loop.run_stream_events(**kwargs))
            return brain
        return loop.run(**kwargs)

    without = _run(None)
    with_hook = _run(boom)

    if streaming:
        assert [m.content for m in with_hook.seen[0][0]] == [m.content for m in without.seen[0][0]]
    else:
        assert with_hook.text == without.text
        assert with_hook.error is None
        assert with_hook.iterations == without.iterations


def test_no_hook_keeps_the_result_identical() -> None:
    def _run(hook: object) -> object:
        registry = _registry()
        brain = _SyncBrain(
            [
                LLMResult(text="", tool_calls=[ToolCall(id="c1", name="lookup", arguments={})]),
                LLMResult(text="done", usage=LLMUsage(1, 1, 2)),
            ]
        )
        return AgentToolLoop(max_iterations=3).run(
            brain=brain,
            gateway=ToolGateway(registry),
            messages=[LLMMessage(role="user", content="go")],
            tools=_tools(registry),
            on_generation_request=hook,
        )

    baseline = _run(None)
    with_hook = _run(lambda _view: None)

    assert with_hook.text == baseline.text
    assert with_hook.iterations == baseline.iterations
    assert [call.call.id for call in with_hook.tool_calls] == [
        call.call.id for call in baseline.tool_calls
    ]
