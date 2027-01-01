"""Correctable tool errors stay typed observations the model can fix.

Real path: scripted brain -> AgentToolLoop -> ToolGateway -> ToolRegistry
-> ReadFileTool on a managed workspace. Only the model is scripted.
"""

from __future__ import annotations

import json
from pathlib import Path

from core.approval_policy import ApprovalContext
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import LLMMessage
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import ReadFileTool, workspace_root_context


class _CorrectingBrain(Brain):
    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0
        self.observations: list[dict] = []

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        self.calls += 1
        if messages[-1].role == "tool":
            self.observations.append(json.loads(messages[-1].content))
        script = [
            ToolCall(id="r1", name="workspace_read", arguments={"path": "missing.txt"}),
            ToolCall(id="r2", name="workspace_read", arguments={"path": "source.txt"}),
            ToolCall(
                id="r3",
                name="workspace_read",
                arguments={"path": "source.txt", "max_bytes": "lots"},
            ),
            ToolCall(
                id="r4",
                name="workspace_read",
                arguments={"path": "source.txt", "max_bytes": 64},
            ),
        ]
        if self.calls <= len(script):
            return LLMResult(usage=LLMUsage(0, 0, 0), text="", tool_calls=[script[self.calls - 1]])
        return LLMResult(usage=LLMUsage(0, 0, 0), text="Готово")


def _run(tmp_path: Path, brain: Brain, *, max_tool_calls: int):
    workspace = ManagedWorkspace.create(tmp_path, principal_id="test-principal")
    (workspace.root / "source.txt").write_text("данные\n", encoding="utf-8")
    (workspace.root / "payload.exe").write_bytes(b"MZ")
    registry = ToolRegistry()
    registry.register(
        "workspace_read",
        ReadFileTool().handle,
        description="Read a workspace file",
        parameters_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}, "max_bytes": {"type": "integer"}},
            "required": ["path"],
        },
        capability="read",
    )
    gateway = ToolGateway(
        registry,
        approval_context=ApprovalContext(False, "session-test", set()),
        workspace_access=WorkspaceAccess(workspace, "test-principal", "session-test"),
    )
    with workspace_root_context(workspace.root):
        return AgentToolLoop(max_iterations=8, max_tool_calls=max_tool_calls).run(
            brain=brain,
            gateway=gateway,
            messages=[LLMMessage(role="user", content="прочитай source.txt")],
            tools=registry.list_tool_specs(policy=gateway.run_policy),
            config=None,
        )


def test_correctable_errors_are_typed_and_fixed_within_same_budget(tmp_path) -> None:
    brain = _CorrectingBrain()
    result = _run(tmp_path, brain, max_tool_calls=4)

    assert result.error is None
    assert result.text == "Готово"
    # Errors spend the same budget as successes: no refund, no expansion.
    assert len(result.tool_calls) == 4
    assert [call.result.ok for call in result.tool_calls] == [False, True, False, True]

    missing, _ok1, invalid, _ok2 = brain.observations
    assert missing["ok"] is False
    assert missing["meta"]["reason_code"] == "path_not_found"
    assert missing["meta"]["correctable"] is True
    assert missing["meta"]["execution_started"] is False

    assert invalid["ok"] is False
    assert invalid["meta"]["reason_code"] == "invalid_argument"
    assert invalid["meta"]["correctable"] is True
    assert invalid["meta"]["execution_started"] is False


class _DeniedBrain(Brain):
    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0
        self.observation: dict | None = None

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="",
                tool_calls=[
                    ToolCall(id="d1", name="workspace_read", arguments={"path": "payload.exe"})
                ],
            )
        self.observation = json.loads(messages[-1].content)
        return LLMResult(usage=LLMUsage(0, 0, 0), text="нельзя")


def test_permission_denial_stays_typed_and_not_correctable(tmp_path) -> None:
    brain = _DeniedBrain()
    result = _run(tmp_path, brain, max_tool_calls=2)

    assert result.error is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].result.ok is False
    assert brain.observation is not None
    assert brain.observation["meta"]["reason_code"] == "extension_not_allowed"
    assert brain.observation["meta"]["correctable"] is False
