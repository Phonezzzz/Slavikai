from __future__ import annotations

from pathlib import Path

import pytest

from shared.models import ToolRequest
from tests.test_capability_catalog import _write_catalog
from tools.capability_lookup_tool import CapabilityLookupTool


def test_lookup_during_task_uses_existing_catalog_and_stable_pages(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path)
    tool = CapabilityLookupTool(catalog_root=root)
    first = tool.handle(
        ToolRequest(
            "capability_lookup",
            {
                "query": "workspace_read",
                "max_chars": 12,
            },
        )
    )
    assert first.ok
    assert first.data["capability_id"] == "workspace-files"
    assert first.data["authority"] == "reference_only"
    assert first.data["related_tools"] == ["workspace_read"]
    assert first.data["next_offset"] == 12
    second = tool.handle(
        ToolRequest(
            "capability_lookup",
            {
                "query": "workspace-files",
                "offset": first.data["next_offset"],
                "expected_sha256": first.data["sha256"],
            },
        )
    )
    assert second.ok
    assert second.data["next_offset"] is None
    original = (root / "capabilities/workspace-files.md").read_text()
    assert first.data["text"] + second.data["text"] == original
    (root / "capabilities/workspace-files.md").write_text(original + "updated")
    changed = tool.handle(
        ToolRequest(
            "capability_lookup",
            {
                "query": "workspace-files",
                "offset": 12,
                "expected_sha256": first.data["sha256"],
            },
        )
    )
    assert not changed.ok
    assert changed.meta["reason_code"] == "capability_version_changed"


def test_lookup_stale_source_never_exposes_old_document(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path)
    (tmp_path / "core/agent_memory.py").write_text("# source changed")
    result = CapabilityLookupTool(catalog_root=root).handle(
        ToolRequest(
            "capability_lookup",
            {
                "query": "workspace-files",
            },
        )
    )
    assert not result.ok
    assert result.data["state"] == "stale_only"
    assert "text" not in result.data


@pytest.mark.parametrize(
    "args",
    [
        {"query": "../../private.txt"},
        {"query": "workspace-files", "offset": 1},
        {"query": "workspace_read", "offset": 1, "expected_sha256": "a" * 64},
        {"query": "workspace-files", "max_chars": True},
        {"query": "workspace-files", "offset": -1},
        {"query": "workspace-files", "max_chars": 0},
        {"query": "workspace-files", "root": "/etc"},
    ],
)
def test_lookup_rejects_bad_requests(tmp_path: Path, args: dict) -> None:
    root = _write_catalog(tmp_path)
    result = CapabilityLookupTool(catalog_root=root).handle(ToolRequest("capability_lookup", args))
    assert not result.ok
    assert "text" not in result.data


def test_lookup_paginated_reference_reaches_model_mid_task(tmp_path: Path) -> None:
    import json

    from core.tool_gateway import ToolGateway
    from core.tool_loop import AgentToolLoop
    from llm.types import LLMResult, ModelConfig, ToolCall
    from shared.models import LLMMessage
    from tests.test_chat_computer_e2e import _approval_context, _ScriptedBrain
    from tools.tool_registry import ToolRegistry

    raw = "---\nid: workspace-files\n---\n" + "read only; observe before editing.\n" * 100
    root = _write_catalog(
        tmp_path,
        docs={
            "workspace-files": raw,
            "approvals": "---\nid: approvals\n---\nExact grants only.\n",
        },
    )
    registry = ToolRegistry()
    registry.register(
        "capability_lookup",
        CapabilityLookupTool(catalog_root=root).handle,
        enabled=True,
        capability="read",
    )
    gateway = ToolGateway(registry=registry, approval_context=_approval_context())
    brain = _ScriptedBrain(
        [
            LLMResult(
                text="I need a capability guide.",
                tool_calls=[
                    ToolCall("mid-task", "capability_lookup", {"query": "workspace_read"}),
                ],
            ),
            LLMResult(text="done"),
        ]
    )
    result = AgentToolLoop().run(
        brain=brain,
        gateway=gateway,
        messages=[LLMMessage(role="user", content="Inspect task and use useful tools.")],
        tools=registry.list_tool_specs(),
        config=ModelConfig(
            provider="local",
            model="test",
            input_budget_chars=10_000,
            context_limit_source="route_configuration",
        ),
    )
    wire = next(m.content for m in brain._calls[1] if m.role == "tool")
    assert len(wire) <= 2000
    page = json.loads(wire)["data"]
    assert page["authority"] == "reference_only"
    assert page["next_offset"] == len(page["text"])
    assert page["text"] == raw[: page["next_offset"]]
    assert result.tool_calls[0].result.data["text"] == raw
    rest = CapabilityLookupTool(catalog_root=root).handle(
        ToolRequest(
            "capability_lookup",
            {
                "query": page["capability_id"],
                "expected_sha256": page["sha256"],
                "offset": page["next_offset"],
            },
        )
    )
    assert rest.ok
    assert page["text"] + rest.data["text"] == raw
