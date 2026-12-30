"""Git approvals must remain exact and one-use in connected Auto, including YOLO."""

from dataclasses import replace

import pytest

from core.approval_policy import ApprovalContext, ApprovalRequired
from core.tool_gateway import AutoFileEffects, ToolGateway
from shared.models import ToolRequest, ToolResult
from shared.workspace_binding import WorkspaceBinding
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry


class Connected:
    def supports(self, name):
        return name in {"workspace_git_stage", "workspace_git_commit"}

    def allows_local(self, name):
        return False

    def workspace_binding(self, session_id):
        return WorkspaceBinding("remote-root", "alice", session_id, "1")


def test_connected_git_requires_exact_approval_even_if_categories_preapproved(tmp_path):
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "calls.jsonl"))
    registry.register(
        "workspace_git_commit",
        lambda _: pytest.fail("local fallback"),
        capability="write",
        enabled=True,
    )
    gateway = ToolGateway(
        registry,
        approval_context=ApprovalContext(False, "session", {"FS_DELETE_OVERWRITE"}),
        stop_principal_id="alice",
        connected_dispatch=Connected(),
    )
    request = ToolRequest(
        "workspace_git_commit",
        {"paths": ["a.py"], "message": "Fix", "expected_snapshot_sha256": "a" * 64},
    )
    with pytest.raises(ApprovalRequired) as exc:
        gateway.call(request)
    approval = exc.value.request
    assert approval.required_categories == ["FS_DELETE_OVERWRITE"]
    assert "a.py" in str(approval.prompt.changes)
    assert "Fix" in str(approval.prompt.changes)
    with pytest.raises(ValueError, match="approval_subject_mismatch"):
        gateway.call_approved_once(
            replace(request, args={**request.args, "message": "Different"}), approval
        )
    # Even a valid approval cannot proceed without a durable admission fence.
    assert not gateway.call_approved_once(request, approval).ok
    with pytest.raises(ApprovalRequired):
        gateway.call(request)


def test_git_accounting_only_trusted_receipt():
    result = ToolResult.success(
        {"publication": "git_metadata_only"},
        meta={"execution_started": True, "workspace_changed_paths": []},
    )
    trusted = AutoFileEffects(2)
    trusted.observe("workspace_git_commit", result, connected_receipt=True)
    assert trusted.count == 0
    untrusted = AutoFileEffects(2)
    untrusted.observe("workspace_git_commit", result)
    assert untrusted.count is None
