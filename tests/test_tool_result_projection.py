from __future__ import annotations

import json

import pytest

from llm.tool_result_projection import project_tool_result
from shared.models import ToolResult


@pytest.mark.parametrize("budget", [100, 5000, 40_000, None])
def test_generic_projection_is_bounded_even_for_large_control_bytes(budget):
    result = ToolResult.failure(
        "too many " + "x" * 10_000,
        data={
            "stdout": "\x00" * 140_000,
            "capture": {"result_id": "result-1", "operation_id": "operation-1"},
            "exit_code": 1,
        },
        meta={
            "execution_started": True,
            "execution_review_required": True,
            "reason_code": "workspace_execution_review_required",
            "details": "x" * 10_000,
        },
    )
    serialized = project_tool_result(result, budget_chars=budget, tool_name="workspace_run")
    limit = min(8000, max(512, budget // 5)) if budget else 8000
    assert len(serialized) <= limit
    projected = json.loads(serialized)
    assert projected["trust"] == "untrusted_observation"
    assert projected["ok"] is False
    assert projected["projection"]["truncated"] is True
    assert result.data["stdout"] == "\x00" * 140_000
    if limit >= 1000:
        assert projected["reference"]["capture"]["result_id"] == "result-1"
        assert projected["reference"]["exit_code"] == 1
        assert projected["meta"]["execution_started"] is True
        assert projected["meta"]["execution_review_required"] is True
        assert projected["meta"]["reason_code"] == "workspace_execution_review_required"


def test_complete_list_page_preserves_wire_cursor():
    result = ToolResult.success(
        {
            "tree": [
                {
                    "name": "folder",
                    "path": "folder",
                    "type": "dir",
                    "children": [],
                    "children_truncated": True,
                    "next_cursor": "child-end",
                }
            ],
            "next_cursor": "root-end",
            "tree_meta": {"max_children_per_dir": 20, "truncated": True},
        }
    )
    value = json.loads(project_tool_result(result, budget_chars=40_000, tool_name="workspace_list"))
    assert value["data"] == result.data


@pytest.mark.parametrize("budget", [512, 5000, 40_000])
def test_partial_list_page_has_no_cursor_that_skips_unseen_entries(budget):
    result = ToolResult.success(
        {
            "path": "repo",
            "tree": [
                {
                    "name": "folder",
                    "path": "repo/folder",
                    "type": "dir",
                    "children": [
                        {"name": "long" * 1000, "path": "x" * 1000, "type": "file"}
                        for _ in range(50)
                    ],
                    "children_truncated": True,
                    "next_cursor": "hidden-child-cursor",
                },
                {"name": "rest", "path": "repo/rest", "type": "file"},
            ],
            "next_cursor": "hidden-root-cursor",
            "tree_meta": {"max_children_per_dir": 20, "truncated": True},
        }
    )
    wire = project_tool_result(result, budget_chars=budget, tool_name="workspace_list")
    limit = min(8000, max(512, budget // 5))
    assert len(wire) <= limit
    projected = json.loads(wire)
    assert projected["projection"]["kind"] == "list_page_omitted"
    assert projected["projection"]["truncated"]
    assert projected["data"]["truncated"]
    assert projected["data"]["next_cursor"] is None
    assert "hidden-child-cursor" not in wire and "hidden-root-cursor" not in wire
    assert projected["data"]["retry_limit"] == 10
    assert "same input cursor" in projected["projection"]["guidance"]
    assert result.data["next_cursor"] == "hidden-root-cursor"
