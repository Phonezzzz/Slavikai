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
