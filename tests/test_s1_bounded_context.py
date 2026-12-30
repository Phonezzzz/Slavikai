"""Model path tests: large source material should be usable without giant prompts."""

from __future__ import annotations

import json

import pytest

from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from llm.types import LLMResult, ModelConfig, ToolCall
from shared.models import LLMMessage, ToolRequest, ToolResult
from tests.test_chat_computer_e2e import (
    _MANAGED_WORKSPACE,
    _approval_context,
    _managed_access,
    _ScriptedBrain,
)
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import ReadFileTool, SearchFilesTool, workspace_root_context


def test_read_range_and_continuation(tmp_path):
    text = "first\n€abcdef\nthird\nfourth\n"
    (tmp_path / "source.py").write_text(text, encoding="utf-8")
    tool = ReadFileTool()
    with workspace_root_context(tmp_path):
        first = tool.handle(
            ToolRequest(
                "workspace_read",
                {
                    "path": "source.py",
                    "start_line": 2,
                    "max_lines": 2,
                    "max_bytes": 4,
                },
            )
        )
        assert first.ok
        assert first.data["output"] == "€a"
        assert first.data["offset"] == len(b"first\n")
        assert first.data["next_offset"] == len("first\n€a".encode())
        assert first.data["truncated"] is True
        next_page = tool.handle(
            ToolRequest(
                "workspace_read",
                {
                    "path": "source.py",
                    "offset": first.data["next_offset"],
                    "expected_version": first.data["version"],
                    "max_bytes": 100,
                    "max_lines": 2,
                },
            )
        )
        assert next_page.ok
        assert next_page.data["output"] == "bcdef\nthird\n"
        assert next_page.data["next_offset"] == len("first\n€abcdef\nthird\n".encode())
        final = tool.handle(
            ToolRequest(
                "workspace_read",
                {
                    "path": "source.py",
                    "offset": next_page.data["next_offset"],
                    "expected_version": first.data["version"],
                    "max_bytes": 100,
                },
            )
        )
        assert final.ok
        assert final.data["output"] == "fourth\n"
        assert final.data["next_offset"] is None
        assert final.data["truncated"] is False
        (tmp_path / "source.py").write_text("different\n", encoding="utf-8")
        stale = tool.handle(
            ToolRequest(
                "workspace_read",
                {
                    "path": "source.py",
                    "offset": 1,
                    "expected_version": first.data["version"],
                },
            )
        )
        assert not stale.ok and stale.meta["reason_code"] == "workspace_file_changed"


@pytest.mark.parametrize(
    "args",
    [
        {"offset": -1},
        {"offset": True},
        {"offset": 2, "start_line": 1},
        {"start_line": 0},
        {"max_lines": 0},
        {"offset": 2},
        {"max_bytes": 1},
        {"offset": 50},
    ],
)
def test_read_rejects_bad_continuations(tmp_path, args):
    (tmp_path / "a.txt").write_text("€abcdef", encoding="utf-8")
    with workspace_root_context(tmp_path):
        result = ReadFileTool().handle(ToolRequest("workspace_read", {"path": "a.txt", **args}))
    assert not result.ok


def _loop_result(handler, args, *, tool_name="workspace_read", stream=False, config=None):
    registry = ToolRegistry()
    registry.register(tool_name, handler, enabled=True, capability="read")
    gateway = ToolGateway(
        registry=registry, approval_context=_approval_context(), workspace_access=_managed_access()
    )
    brain = _ScriptedBrain(
        [
            LLMResult(text="", tool_calls=[ToolCall("read", tool_name, args)]),
            LLMResult(text="done"),
        ]
    )
    kwargs = dict(
        brain=brain,
        gateway=gateway,
        messages=[LLMMessage(role="user", content="Inspect the project")],
        tools=registry.list_tool_specs(),
        config=config,
        prompt_budget_chars=40_000 if config is None else None,
    )
    if not stream:
        return AgentToolLoop().run(**kwargs), brain
    events = AgentToolLoop().run_stream_events(**kwargs)
    while True:
        try:
            next(events)
        except StopIteration as finished:
            return finished.value, brain


@pytest.mark.parametrize("stream", [False, True])
def test_actual_model_loop_large_file_has_small_retrievable_page(stream):
    # 138KB exactly resembles the observed failed qualification; no real user data.
    source = "class Unit:\n" * 11_500
    (_MANAGED_WORKSPACE.root / "s1_large.py").write_text(source, encoding="utf-8")
    with workspace_root_context(_MANAGED_WORKSPACE.root):
        result, brain = _loop_result(
            ReadFileTool().handle, {"path": "s1_large.py", "max_bytes": 138_000}, stream=stream
        )
    assert result.text == "done"
    wire = next(m.content for m in brain._calls[1] if m.role == "tool")
    assert len(wire) <= 8_000
    response = json.loads(wire)
    assert response["data"]["truncated"] is True
    assert 0 < response["data"]["next_offset"] < len(source)
    assert response["data"]["version"]
    assert response["data"]["output"] == source[: response["data"]["next_offset"]]
    # The model went through actual gateway → registry → pinned read.


def test_generic_oversize_model_result_never_returns_invalid_json():
    (_MANAGED_WORKSPACE.root / "s1_large.py").write_text("sample", encoding="utf-8")
    data = {"output": "\x00" * 138_000, "effect_id": "test-effect"}
    with workspace_root_context(_MANAGED_WORKSPACE.root):
        result, brain = _loop_result(lambda req: ToolResult.success(data), {"path": "s1_large.py"})
    wire = next(m.content for m in brain._calls[1] if m.role == "tool")
    assert len(wire) <= 8_000
    projected = json.loads(wire)
    assert projected["trust"] == "untrusted_observation"
    assert projected["ok"] is True, wire
    assert projected["projection"]["truncated"] is True
    assert result.tool_calls[0].result.data == data


def test_search_reports_line_and_model_limit(tmp_path):
    (tmp_path / "x.py").write_text("target\n" * 60, encoding="utf-8")
    with workspace_root_context(tmp_path):
        result = SearchFilesTool().handle(
            ToolRequest(
                "workspace_search",
                {
                    "query": "target",
                    "max_matches": 3,
                },
            )
        )
    assert result.ok
    assert [m["line"] for m in result.data["matches"]] == [1, 2, 3]
    assert result.data["truncated"]


def test_escaped_page_preserves_exact_utf8_cursor_under_actual_route_config():
    source = "\x00€" * 10_000
    (_MANAGED_WORKSPACE.root / "s1_control.py").write_text(source, encoding="utf-8")
    config = ModelConfig(
        provider="local",
        model="test",
        input_budget_chars=10_000,
        context_limit_source="route_configuration",
    )
    with workspace_root_context(_MANAGED_WORKSPACE.root):
        result, brain = _loop_result(
            ReadFileTool().handle, {"path": "s1_control.py"}, config=config
        )
    wire = next(m.content for m in brain._calls[1] if m.role == "tool")
    assert len(wire) <= 2000
    response = json.loads(wire)
    assert response["projection"]["kind"] == "versioned_page"
    page = response["data"]
    assert page["next_offset"] == len(page["output"].encode())
    assert page["next_offset"] < result.tool_calls[0].result.data["bytes_read"]
    assert page["output"].encode() == source.encode()[: page["next_offset"]]
    with workspace_root_context(_MANAGED_WORKSPACE.root):
        next_page = ReadFileTool().handle(
            ToolRequest(
                "workspace_read",
                {
                    "path": "s1_control.py",
                    "offset": page["next_offset"],
                    "expected_version": page["version"],
                    "max_bytes": 20,
                },
            )
        )
    assert next_page.ok
    assert (
        next_page.data["output"].encode()
        == source.encode()[page["next_offset"] : next_page.data["next_offset"]]
    )


def test_search_model_cap_and_line_numbers_match_read():
    root = _MANAGED_WORKSPACE.root
    directory = root / "s1-search"
    directory.mkdir(exist_ok=True)
    (directory / "facts.txt").write_text("unrelated\rcontinued\nneedle\n" + "needle\n" * 60)
    with workspace_root_context(root):
        result, brain = _loop_result(
            SearchFilesTool().handle,
            {"path": "s1-search", "query": "needle", "max_matches": 200},
            tool_name="workspace_search",
        )
        found = result.tool_calls[0].result
        assert found.ok
        assert len(found.data["matches"]) == 61
        first = found.data["matches"][0]
        assert first["line"] == 2
        read = ReadFileTool().handle(
            ToolRequest(
                "workspace_read",
                {
                    "path": first["path"],
                    "start_line": first["line"],
                    "max_lines": 1,
                },
            )
        )
        assert read.data["output"] == "needle\n"
    wire = next(m.content for m in brain._calls[1] if m.role == "tool")
    assert len(wire) <= 8000
    projected = json.loads(wire)["data"]
    assert len(projected["matches"]) == 20
    assert projected["truncated"]


def test_projection_respects_schema_and_protected_system_headroom():
    from llm.tool_result_projection import project_result_for_generation
    from llm.types import ToolSpec

    config = ModelConfig(
        provider="local",
        model="test",
        input_budget_chars=10_000,
        context_limit_source="route_configuration",
        system_prompt="A" * 1000,
    )
    history = [
        LLMMessage(role="system", content="S" * 6000),
        LLMMessage(role="user", content="Must preserve this."),
    ]
    tools = [ToolSpec(name="test", description="D" * 1500, parameters_schema={})]
    result = ToolResult.success({"output": "x" * 10_000})
    wire = project_result_for_generation(result, config=config, history=history, tools=tools)
    assert 0 < len(wire) < 1500
    assert json.loads(wire)["projection"]["truncated"]


def test_model_dispatch_preserves_exact_plan_arguments():
    from core.tool_loop import _captured_tool_request

    call = ToolCall("read", "workspace_read", {"path": "notes.md"})
    assert _captured_tool_request(call, None).args == call.arguments


def test_read_projection_has_hard_byte_cap_even_with_default_budget():
    source = "x" * 5000
    (_MANAGED_WORKSPACE.root / "s1_medium.py").write_text(source, encoding="utf-8")
    with workspace_root_context(_MANAGED_WORKSPACE.root):
        result, brain = _loop_result(ReadFileTool().handle, {"path": "s1_medium.py"})
    wire = next(m.content for m in brain._calls[1] if m.role == "tool")
    data = json.loads(wire)["data"]
    assert data["bytes_read"] == data["next_offset"] == 4096
    assert result.tool_calls[0].result.data["bytes_read"] == 5000
