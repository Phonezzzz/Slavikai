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


class _ScriptedBrain(Brain):
    supports_native_tools = True

    def __init__(self, script):
        self.script = script
        self.calls = 0
        self.observations: list[dict] = []

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        self.calls += 1
        if messages[-1].role == "tool":
            self.observations.append(json.loads(messages[-1].content))
        if self.calls <= len(self.script):
            return LLMResult(
                usage=LLMUsage(0, 0, 0), text="", tool_calls=[self.script[self.calls - 1]]
            )
        return LLMResult(usage=LLMUsage(0, 0, 0), text="Готово")


def _run_tools(tmp_path: Path, brain: Brain, *, max_tool_calls: int):
    from tools.workspace_tools import ApplyPatchTool, SearchFilesTool, WriteFileTool

    workspace = ManagedWorkspace.create(tmp_path, principal_id="test-principal")
    (workspace.root / "source.txt").write_text("hello\nworld\n", encoding="utf-8")
    (workspace.root / "subdir").mkdir()
    (workspace.root / "binary.txt").write_bytes(b"\xff\xfe\x00bad")
    (workspace.root / "large.txt").write_bytes(b"x" * 2_000_001)
    registry = ToolRegistry()
    for name, tool, capability in (
        ("workspace_read", ReadFileTool(), "read"),
        ("workspace_search", SearchFilesTool(), "read"),
        ("workspace_write", WriteFileTool(), "write"),
        ("workspace_patch", ApplyPatchTool(), "write"),
    ):
        registry.register(
            name,
            tool.handle,
            description=name,
            parameters_schema={"type": "object", "properties": {}},
            capability=capability,
        )
    gateway = ToolGateway(
        registry,
        approval_context=ApprovalContext(
            False, "session-test", {"workspace_write", "workspace_patch"}
        ),
        workspace_access=WorkspaceAccess(workspace, "test-principal", "session-test"),
    )
    with workspace_root_context(workspace.root):
        result = AgentToolLoop(max_iterations=12, max_tool_calls=max_tool_calls).run(
            brain=brain,
            gateway=gateway,
            messages=[LLMMessage(role="user", content="исправь ошибки")],
            tools=registry.list_tool_specs(policy=gateway.run_policy),
            config=None,
        )
    return workspace, result


def test_search_write_patch_correctable_within_same_budget(tmp_path) -> None:
    brain = _ScriptedBrain(
        [
            ToolCall(
                id="s1",
                name="workspace_search",
                arguments={"query": "hello", "max_matches": "many"},
            ),
            ToolCall(id="s2", name="workspace_search", arguments={"query": "hello"}),
            ToolCall(
                id="w1",
                name="workspace_write",
                arguments={"path": "out.txt", "content": 42},
            ),
            ToolCall(
                id="w2",
                name="workspace_write",
                arguments={"path": "out.txt", "content": "ok\n"},
            ),
            ToolCall(
                id="p1",
                name="workspace_patch",
                arguments={
                    "path": "source.txt",
                    "patch": "@@ -1,2 +1,2 @@\n-stale\n+STALE\n world\n",
                },
            ),
            ToolCall(
                id="p2",
                name="workspace_patch",
                arguments={
                    "path": "source.txt",
                    "patch": "@@ -1,2 +1,2 @@\n-hello\n+HELLO\n world\n",
                },
            ),
        ]
    )
    workspace, result = _run_tools(tmp_path, brain, max_tool_calls=6)

    assert result.error is None
    assert len(result.tool_calls) == 6
    assert [call.result.ok for call in result.tool_calls] == [
        False,
        True,
        False,
        True,
        False,
        True,
    ]
    errors = [brain.observations[i] for i in (0, 2, 4)]
    assert [e["meta"]["reason_code"] for e in errors] == [
        "invalid_argument",
        "invalid_argument",
        "patch_not_applicable",
    ]
    assert all(e["meta"]["correctable"] is True for e in errors)
    assert all(e["meta"]["execution_started"] is False for e in errors)
    assert (workspace.root / "out.txt").read_text(encoding="utf-8") == "ok\n"
    assert (workspace.root / "source.txt").read_text(encoding="utf-8") == "HELLO\nworld\n"


def test_write_denial_not_correctable(tmp_path) -> None:
    brain = _ScriptedBrain(
        [
            ToolCall(
                id="w1",
                name="workspace_write",
                arguments={"path": "payload.exe", "content": "MZ"},
            )
        ]
    )
    _workspace, result = _run_tools(tmp_path, brain, max_tool_calls=1)
    assert result.tool_calls[0].result.ok is False
    assert brain.observations[0]["meta"]["reason_code"] == "extension_not_allowed"
    assert brain.observations[0]["meta"]["correctable"] is False


def test_read_classification_stages(tmp_path) -> None:
    brain = _ScriptedBrain(
        [
            ToolCall(
                id="r1",
                name="workspace_read",
                arguments={"path": "source.txt", "max_bytes": 0},
            ),
            ToolCall(
                id="r2",
                name="workspace_read",
                arguments={"path": "source.txt", "max_bytes": 99_000_000},
            ),
            ToolCall(id="r3", name="workspace_read", arguments={"path": "subdir"}),
            ToolCall(id="r4", name="workspace_read", arguments={"path": "binary.txt"}),
            ToolCall(id="r5", name="workspace_read", arguments={"path": "large.txt"}),
            ToolCall(id="r6", name="workspace_read", arguments={"path": "../outside.txt"}),
        ]
    )
    workspace, result = _run_tools(tmp_path, brain, max_tool_calls=6)
    assert [call.result.ok for call in result.tool_calls] == [False] * 6
    obs = brain.observations
    assert [o["meta"]["reason_code"] for o in obs] == [
        "invalid_argument",
        "invalid_argument",
        "path_is_directory",
        "content_not_utf8",
        "file_too_large",
        "path_not_allowed",
    ]
    assert [o["meta"]["category"] for o in obs] == [
        "preexecution_validation",
        "preexecution_validation",
        "preexecution_validation",
        "content",
        "size",
        "policy_refusal",
    ]
    assert [o["meta"]["correctable"] for o in obs] == [True, True, True, False, False, False]
    assert [o["meta"]["execution_started"] for o in obs] == [
        False,
        False,
        False,
        True,
        True,
        False,
    ]
    # Static safe messages: no raw exception text or host paths.
    assert all(str(workspace.root) not in o["error"] for o in obs)
    assert all("outside" not in o["error"] for o in obs)


def _direct_write_patch(tmp_path, monkeypatch, exc, *, tool_name):
    """Handler-level stage check: mutation raises ``exc`` mid-write."""
    import tools.workspace_tools as workspace_tools_module
    from shared.models import ToolRequest
    from tools.workspace_tools import ApplyPatchTool, WriteFileTool

    workspace = ManagedWorkspace.create(tmp_path, principal_id="test-principal")
    (workspace.root / "source.txt").write_text("hello\nworld\n", encoding="utf-8")

    def _boom(path, content, *, create, exclusive=False):  # noqa: ANN001, ARG001
        raise exc

    monkeypatch.setattr(workspace_tools_module, "_write_text_file", _boom)
    with workspace_root_context(workspace.root):
        if tool_name == "workspace_write":
            return WriteFileTool().handle(
                ToolRequest(name=tool_name, args={"path": "out.txt", "content": "ok\n"})
            )
        return ApplyPatchTool().handle(
            ToolRequest(
                name=tool_name,
                args={
                    "path": "source.txt",
                    "patch": "@@ -1,2 +1,2 @@\n-hello\n+HELLO\n world\n",
                },
            )
        )


def test_write_execution_stage_errors_never_claim_not_started(tmp_path, monkeypatch) -> None:
    # Once the mutation call has begun, an error may mean the file was
    # created/truncated/partially written: never execution_started=False,
    # never correctable, never raw exception text or host paths.
    for exc in (
        PermissionError("/secret/host/path denied"),
        ValueError("/secret/host/path invalid"),
        FileNotFoundError("/secret/host/path gone"),
        OSError("/secret/host/path io"),
        RuntimeError("/secret/host/path boom"),
    ):
        result = _direct_write_patch(tmp_path, monkeypatch, exc, tool_name="workspace_write")
        assert result.ok is False
        assert result.meta is not None
        assert result.meta["correctable"] is False
        assert result.meta["execution_started"] is None
        assert result.meta["category"] in {"post_execution", "unknown"}
        assert "/secret" not in (result.error or "")


def test_patch_execution_stage_errors_never_claim_not_started(tmp_path, monkeypatch) -> None:
    for exc in (
        PermissionError("/secret/host/path denied"),
        FileNotFoundError("/secret/host/path gone"),
        OSError("/secret/host/path io"),
    ):
        result = _direct_write_patch(tmp_path, monkeypatch, exc, tool_name="workspace_patch")
        assert result.ok is False
        assert result.meta is not None
        assert result.meta["correctable"] is False
        assert result.meta["execution_started"] is None
        assert result.meta["category"] in {"post_execution", "unknown"}
        assert "/secret" not in (result.error or "")


def test_partial_write_reports_started_with_static_message(tmp_path, monkeypatch) -> None:
    import tools.workspace_tools as workspace_tools_module

    exc = workspace_tools_module._PartialWriteError(
        "out.txt", "Запись частично выполнена: out.txt (/secret/host/path full)"
    )
    result = _direct_write_patch(tmp_path, monkeypatch, exc, tool_name="workspace_write")
    assert result.ok is False
    assert result.meta is not None
    assert result.meta["reason_code"] == "partial_write"
    assert result.meta["category"] == "post_execution"
    assert result.meta["correctable"] is False
    assert result.meta["execution_started"] is True
    assert result.meta["workspace_changed_paths"] == ["out.txt"]
    assert result.data["partial_effect"] == "write"
    assert "/secret" not in (result.error or "")


def test_patch_missing_file_stays_preexecution_correctable(tmp_path) -> None:
    from shared.models import ToolRequest
    from tools.workspace_tools import ApplyPatchTool

    workspace = ManagedWorkspace.create(tmp_path, principal_id="test-principal")
    with workspace_root_context(workspace.root):
        result = ApplyPatchTool().handle(
            ToolRequest(
                name="workspace_patch",
                args={
                    "path": "missing.txt",
                    "patch": "@@ -1,1 +1,1 @@\n-a\n+b\n",
                },
            )
        )
    assert result.ok is False
    assert result.meta is not None
    assert result.meta["reason_code"] == "path_not_found"
    assert result.meta["correctable"] is True
    assert result.meta["execution_started"] is False


def test_patch_read_content_refusal_has_exhaustive_zero_effects(tmp_path, monkeypatch) -> None:
    import tools.workspace_tools as workspace_tools_module
    from core.tool_gateway import AutoFileEffects
    from shared.models import ToolRequest
    from tools.workspace_tools import ApplyPatchTool

    workspace = ManagedWorkspace.create(tmp_path, principal_id="test-principal")
    path = workspace.root / "source.txt"
    monkeypatch.setattr(workspace_tools_module, "MAX_FILE_BYTES", 16)
    for original, reason in ((b"\xff", "content_not_utf8"), (b"a" * 17, "file_too_large")):
        path.write_bytes(original)
        with workspace_root_context(workspace.root):
            result = ApplyPatchTool().handle(
                ToolRequest(
                    name="workspace_patch",
                    args={"path": "source.txt", "patch": "@@ -1,1 +1,1 @@\n-a\n+b\n"},
                )
            )
        assert not result.ok
        assert result.meta is not None
        assert result.meta["reason_code"] == reason
        assert result.meta["correctable"] is False
        assert result.meta["execution_started"] is True
        effects = AutoFileEffects(limit=1)
        effects.observe("workspace_patch", result)
        assert effects.count == 0
        assert result.meta["workspace_changed_paths"] == []
        assert path.read_bytes() == original


def test_patch_unclassified_read_failure_remains_unknown(tmp_path, monkeypatch) -> None:
    import tools.workspace_tools as workspace_tools_module
    from core.tool_gateway import AutoFileEffects
    from shared.models import ToolRequest
    from tools.workspace_tools import ApplyPatchTool

    workspace = ManagedWorkspace.create(tmp_path, principal_id="test-principal")
    path = workspace.root / "source.txt"
    path.write_text("a\n", encoding="utf-8")

    def unexpected_read(*args, **kwargs):
        raise ValueError("opaque read failure")

    monkeypatch.setattr(workspace_tools_module, "_read_fd_content", unexpected_read)
    with workspace_root_context(workspace.root):
        result = ApplyPatchTool().handle(
            ToolRequest(
                name="workspace_patch",
                args={"path": "source.txt", "patch": "@@ -1,1 +1,1 @@\n-a\n+b\n"},
            )
        )
    assert not result.ok
    assert result.meta is not None
    assert result.meta["reason_code"] == "unknown"
    assert result.meta["correctable"] is False
    assert result.meta["execution_started"] is None
    effects = AutoFileEffects(limit=1)
    effects.observe("workspace_patch", result)
    assert effects.count is None
    assert path.read_text(encoding="utf-8") == "a\n"
