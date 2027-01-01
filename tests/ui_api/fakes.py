from __future__ import annotations

# ruff: noqa: F401
import asyncio
import io
import json
import tempfile
import uuid
import zipfile
from pathlib import Path

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from config.memory_config import (
    load_memory_config as load_memory_config_from_path,
)
from config.memory_config import (
    save_memory_config as save_memory_config_to_path,
)
from config.tools_config import (
    load_tools_config as load_tools_config_from_path,
)
from config.tools_config import (
    save_tools_config as save_tools_config_to_path,
)
from core.agent_response import AgentResponse, ResponseProduced
from core.approval_policy import (
    ApprovalContext,
    ApprovalPrompt,
    ApprovalRequest,
    ApprovalRequired,
)
from core.desktop_policy import DesktopPolicyStore
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
from core.run_contract import build_run_spec
from core.tool_gateway import ToolGateway
from core.tracer import Tracer
from llm.stream_model import Done, TextDelta
from llm.types import LLMResult, ToolCall
from memory.categorized_memory_store import CategorizedMemoryStore
from server.http.common.auth import UI_AUTH_COOKIE, _principal_id_from_token, _ui_auth_cookie_value
from server.http_api import _resolve_workspace_root_candidate, create_app
from server.ui_hub import UIHub
from server.ui_session_storage import (
    InMemoryUISessionStorage,
    PersistedSession,
    SQLiteUISessionStorage,
)
from shared.memory_category_models import MemoryCategory
from shared.models import JSONValue, ToolRequest, ToolResult
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import workspace_root_context

TEST_API_TOKEN = "test-ui-api-token"
TEST_AUTH_HEADERS = {"Cookie": f"{UI_AUTH_COOKIE}={_ui_auth_cookie_value(TEST_API_TOKEN)}"}


class _DummyPlanBrain:
    """Scripted brain для DummyAgent: workspace_list, затем финальный текст."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages, config=None, tools=None):
        del messages, config, tools
        self.calls += 1
        if self.calls % 2 == 1:
            return LLMResult(
                text="",
                tool_calls=[
                    ToolCall(
                        id=f"call-{self.calls}",
                        name="workspace_list",
                        arguments={"path": "."},
                    )
                ],
            )
        return LLMResult(text="Список файлов получен")


class DummyAgent:
    def __init__(self) -> None:
        self._session_id: str | None = None
        self._approved_categories: set[str] = set()
        self.tools_enabled: dict[str, bool] = {}
        self.tool_registry = ToolRegistry()
        self.tool_registry.register(
            "workspace_list",
            lambda request: ToolResult.success({"files": ["a.py"]}),
            capability="read",
            description="Тестовый список файлов",
            parameters_schema={"type": "object"},
        )
        self.main_config = None
        self._plan_brain = _DummyPlanBrain()
        self.runtime_plan_guard_enabled = False
        self.runtime_workspace_root: str | None = None
        self._managed_tmp = tempfile.TemporaryDirectory(prefix="dummy-agent-workspace-")
        _managed_parent = Path(self._managed_tmp.name) / "managed"
        _managed_parent.mkdir(mode=0o700)
        self._managed_workspace = ManagedWorkspace.create(_managed_parent, principal_id="local")
        self._active_desktop_run_id: str | None = None
        self._generation_run_sink: object | None = None

    def attach_generation_run_sink(self, sink: object) -> None:
        """Mirror Agent.attach_generation_run_sink for STOP binding tests."""
        self._generation_run_sink = sink

    def detach_generation_run_sink(self) -> None:
        self._generation_run_sink = None

    def bind_generation_run(self, run_id: str | None) -> None:
        """Mirror Agent._bind_generation_run: write the run into the binding."""
        bind = getattr(self._generation_run_sink, "bind", None)
        if callable(bind):
            bind(run_id)

    def set_runtime_state(
        self, *, mode, active_plan=None, active_task=None, auto_state=None, enforce_plan_guard=False
    ):
        self.runtime_mode = mode
        self.runtime_active_plan = active_plan
        self.runtime_active_task = active_task
        self.runtime_auto_state = auto_state
        self.runtime_plan_guard_enabled = enforce_plan_guard

    def _build_tool_gateway(self, *, budget=None):
        spec = build_run_spec(
            mode=getattr(self, "runtime_mode", "ask"),
            active_plan=getattr(self, "runtime_active_plan", None),
            active_task=getattr(self, "runtime_active_task", None),
            enforce_plan_guard=bool(getattr(self, "runtime_plan_guard_enabled", False)),
            budget=budget,
        )
        access = (
            WorkspaceAccess(self._managed_workspace, "local", self._session_id)
            if self._session_id is not None
            else None
        )
        return ToolGateway(
            self.tool_registry,
            approval_context=ApprovalContext(
                safe_mode=bool(self.tools_enabled.get("safe_mode", False)),
                session_id=self._session_id,
                approved_categories=set(self._approved_categories),
                execution_target="sandbox",
            ),
            workspace_access=access,
            run_policy=spec.policy,
        )

    def _get_main_brain(self):
        return self._plan_brain

    def set_session_context(self, session_id: str | None, approved_categories: set[str]) -> None:
        self._session_id = session_id
        self._approved_categories = set(approved_categories)

    def bind_chat_approval_run(
        self, identity, run, *, security_fingerprint, approved_categories, session_incarnation=None
    ):
        self.validate_chat_approval(identity)

    def validate_chat_approval_security(self, identity, security_fingerprint, approved_categories):
        self.validate_chat_approval(identity)

    def validate_chat_approval_model(self, identity, main_config, main_api_key):
        self.validate_chat_approval(identity)

    def chat_approval_run(self, identity, *, expected_incarnation=None):
        self.validate_chat_approval(identity)

    def validate_chat_approval(self, identity):
        from core.agent_tools import ChatApprovalUnavailable

        raise ChatApprovalUnavailable("approval_continuation_unavailable")

    def cancel_chat_approval(self, identity):
        pass

    def resume_chat_approval(self, identity, *, cancellation_token=None):
        from core.agent_tools import ChatApprovalUnavailable

        raise ChatApprovalUnavailable("approval_continuation_unavailable")

    def respond(self, messages, *, auto_capture=None) -> AgentResponse:
        return AgentResponse("ok")

    def reconfigure_models(
        self, main_config, main_api_key=None, *, persist=True, main_api_key_provider=None
    ) -> None:
        del main_config, main_api_key, persist

    def update_tools_enabled(self, state: dict[str, bool]) -> None:
        self.tools_enabled.update(state)

    def apply_runtime_tools_enabled(self, state: dict[str, bool]) -> None:
        self.tools_enabled = dict(state)

    def apply_runtime_workspace_root(self, workspace_root: str | None) -> None:
        del workspace_root
        self.runtime_workspace_root = str(self._managed_workspace.root)

    def compile_plan_steps(
        self,
        goal: str,
        audit_log: list[dict[str, JSONValue]],
    ) -> list[dict[str, JSONValue]]:
        del goal, audit_log
        return [
            {
                "step_id": "step-1",
                "title": "Проверить workspace",
                "description": "Получить список файлов через runtime tool.",
                "allowed_tool_kinds": ["workspace_list"],
                "inputs": {"operation": "workspace_list", "tool_args": {"path": "."}},
                "expected_outputs": ["Список файлов получен"],
                "acceptance_checks": ["Tool call завершился успешно"],
                "status": "todo",
                "evidence": None,
            }
        ]

    def call_tool(
        self,
        name: str,
        args: dict[str, JSONValue] | None = None,
        raw_input: str | None = None,
        *,
        confirmed_decision: bool = False,
        run_mode: str | None = None,
    ) -> ToolResult:
        del args, raw_input, confirmed_decision, run_mode
        return ToolResult.failure(f"Инструмент {name} не поддерживается в тестовом агенте")


class TtsAgent(DummyAgent):
    def __init__(
        self,
        *,
        audio_path: Path | None = None,
        fail_message: str | None = None,
    ) -> None:
        super().__init__()
        self.audio_path = audio_path
        self.fail_message = fail_message
        self.last_tts_args: dict[str, JSONValue] | None = None
        self.last_tts_run_mode: str | None = None

    def fake_manual_speech(self, args: dict[str, JSONValue]) -> ToolResult:
        self.last_tts_args = dict(args)
        if self.fail_message is not None:
            return ToolResult.failure(self.fail_message)
        if self.audio_path is None:
            return ToolResult.failure("missing test audio")
        return ToolResult.success(
            {"file_path": str(self.audio_path), "format": str(args.get("format") or "mp3")}
        )

    def call_tool(
        self,
        name: str,
        args: dict[str, JSONValue] | None = None,
        raw_input: str | None = None,
        *,
        confirmed_decision: bool = False,
        run_mode: str | None = None,
    ) -> ToolResult:
        del confirmed_decision
        self.last_tts_run_mode = run_mode
        if name != "tts":
            return super().call_tool(name, args=args, raw_input=raw_input)
        self.last_tts_args = dict(args or {})
        if self.fail_message is not None:
            return ToolResult.failure(self.fail_message)
        if self.audio_path is None:
            return ToolResult.failure("missing test audio")
        format_value = str((args or {}).get("format") or "mp3")
        return ToolResult.success(
            {
                "file_path": str(self.audio_path),
                "format": format_value,
                "voice": "test-voice",
                "voice_id": "test-voice",
            }
        )


class FakeTtsTool:
    """Заменяет TtsTool в app['tts_tool'] для UI-тестов."""

    def __init__(
        self,
        *,
        audio_path: Path | None = None,
        fail_message: str | None = None,
    ) -> None:
        self.audio_path = audio_path
        self.fail_message = fail_message
        self.last_args: dict[str, JSONValue] | None = None

    def handle(self, request: ToolRequest) -> ToolResult:
        args = dict(request.args or {})
        self.last_args = args
        if self.fail_message is not None:
            return ToolResult.failure(self.fail_message)
        if self.audio_path is None:
            return ToolResult.failure("missing test audio")
        format_value = str(args.get("format") or "mp3")
        return ToolResult.success(
            {
                "file_path": str(self.audio_path),
                "format": format_value,
                "voice": "test-voice",
                "voice_id": "test-voice",
            }
        )


class WorkspaceDecisionAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.tool_calls: list[tuple[str, dict[str, JSONValue]]] = []

    def call_tool(
        self,
        name: str,
        args: dict[str, JSONValue] | None = None,
        raw_input: str | None = None,
    ) -> ToolResult:
        del raw_input
        if name == "workspace_list":
            return ToolResult.success({"tree": []})
        if name == "workspace_read":
            path_raw = args.get("path") if isinstance(args, dict) else ""
            path = path_raw if isinstance(path_raw, str) else "main.py"
            return ToolResult.success({"output": f"# file: {path}\n"})
        if name in {
            "workspace_write",
            "workspace_create",
            "workspace_rename",
            "workspace_move",
            "workspace_delete",
            "workspace_patch",
            "workspace_run",
            "workspace_terminal_run",
        }:
            if "EXEC_ARBITRARY" not in self._approved_categories:
                request = ApprovalRequest(
                    category="EXEC_ARBITRARY",
                    required_categories=["EXEC_ARBITRARY"],
                    prompt=ApprovalPrompt(
                        what=f"Разрешить {name} в workspace.",
                        why="Нужно выполнить потенциально рискованное действие.",
                        risk="Выполнение/запись может изменить проект.",
                        changes=["workspace files"],
                    ),
                    tool=name,
                    details={"args": dict(args or {})},
                    session_id=self._session_id,
                )
                raise ApprovalRequired(request)
            call_args = dict(args or {})
            self.tool_calls.append((name, call_args))
            if name in {"workspace_write", "workspace_create"}:
                path_raw = call_args.get("path")
                path = path_raw if isinstance(path_raw, str) else "main.py"
                return ToolResult.success({"output": "saved", "path": path})
            if name == "workspace_terminal_run":
                return ToolResult.success(
                    {
                        "output": "ok",
                        "stderr": "",
                        "exit_code": 0,
                        "cwd": "/tmp",
                        "cwd_mode": "session_root",
                    }
                )
            return ToolResult.success({"output": "ran", "stderr": "", "exit_code": 0})
        return ToolResult.failure(f"unsupported tool {name}")


class RealWorkspaceAgent(DummyAgent):
    """UI test agent wired to the REAL workspace tools through the REAL gateway.

    Unlike DummyAgent/WorkspaceDecisionAgent (canned tool results), this one
    registers the real workspace handlers and dispatches through
    _build_tool_gateway (no auto_file_effects — the manual UI path), so an
    HTTP file_put exercises binding/policy/approval/guard/revision for real.
    The managed workspace is the DummyAgent one; set the hub session root to
    agent._managed_workspace.root for a valid binding, or elsewhere for an
    invalid one.
    """

    def __init__(self) -> None:
        super().__init__()
        from tools.workspace_tools import (
            ApplyPatchTool,
            CreateFileTool,
            DeleteFileTool,
            ListFilesTool,
            MoveFileTool,
            ReadFileTool,
            RenameFileTool,
            SearchFilesTool,
            WriteFileTool,
        )

        self.tool_registry = ToolRegistry()
        self.tool_registry.register("workspace_list", ListFilesTool(), capability="read")
        self.tool_registry.register("workspace_read", ReadFileTool(), capability="read")
        self.tool_registry.register("workspace_write", WriteFileTool(), capability="write")
        self.tool_registry.register("workspace_create", CreateFileTool(), capability="write")
        self.tool_registry.register("workspace_rename", RenameFileTool(), capability="write")
        self.tool_registry.register("workspace_move", MoveFileTool(), capability="write")
        self.tool_registry.register(
            "workspace_delete",
            DeleteFileTool(),
            capability="write",
            risk_classes=["write", "destructive"],
        )
        self.tool_registry.register("workspace_patch", ApplyPatchTool(), capability="write")
        self.tool_registry.register("workspace_search", SearchFilesTool(), capability="read")
        self.tool_registry.set_execution_policy(mode="auto")

    def call_tool(
        self,
        name: str,
        args: dict[str, JSONValue] | None = None,
        raw_input: str | None = None,
    ) -> ToolResult:
        # Mirror Agent._call_tool_logged minus logging/diff hooks: a fresh
        # gateway per call, built without auto_file_effects (manual UI path).
        del raw_input
        gateway = self._build_tool_gateway()
        return gateway.call(ToolRequest(name=name, args=args or {}))


class LongCodeAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        del messages
        lines = [f"def step_{idx}() -> int:\n    return {idx}" for idx in range(1, 26)]
        return AgentResponse("```python\n" + "\n\n".join(lines) + "\n```")


class ShortCodeAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        del messages
        lines = [f"const item{idx} = {idx};" for idx in range(1, 16)]
        return AgentResponse("```ts\n" + "\n".join(lines) + "\n```")


class TracedStreamingAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self._counter = 0
        self.last_chat_interaction_id: str | None = None

    def _next_trace_id(self) -> str:
        self._counter += 1
        trace_id = f"stream-trace-{self._counter}"
        self.last_chat_interaction_id = trace_id
        return trace_id

    def respond_stream(self, messages, cancellation_token=None):
        del messages, cancellation_token
        self._next_trace_id()
        yield TextDelta(text="Hello")
        yield TextDelta(text=" ")
        yield TextDelta(text="stream")
        yield ResponseProduced(AgentResponse("Hello stream"))
        yield Done()

    def respond(self, messages) -> AgentResponse:
        del messages
        self._next_trace_id()
        return AgentResponse("Hello stream")


class NamedFileArtifactsAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        del messages
        return AgentResponse(
            "Код (`clock.py`):\n"
            "```python\n"
            "import time\n"
            "print(time.strftime('%H:%M:%S'))\n"
            "```\n\n"
            "Скрипт (`clock.sh`):\n"
            "```sh\n"
            "#!/bin/bash\n"
            "date '+%H:%M:%S'\n"
            "```\n"
        )


class StreamNamedFileArtifactsAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.last_stream_response_raw: str | None = None

    def respond_stream(self, messages, cancellation_token=None):
        del messages, cancellation_token
        parts = [
            "Вот мини-приложение.\n\n",
            "Код (`clock.py`):\n```python\nimport time\nprint(time.time())\n```\n",
        ]
        for part in parts:
            yield TextDelta(text=part)
        self.last_stream_response_raw = "".join(parts)
        yield ResponseProduced(AgentResponse(self.last_stream_response_raw))
        yield Done()

    def respond(self, messages) -> AgentResponse:
        del messages
        return AgentResponse(
            "Вот мини-приложение.\n\n"
            "Код (`clock.py`):\n```python\nimport time\nprint(time.time())\n```\n"
        )


class LateNamedFileStreamAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.last_stream_response_raw: str | None = None

    def respond_stream(self, messages, cancellation_token=None):
        del messages, cancellation_token
        intro = "Это подготовка результата для пользователя. " * 8
        tail = "\nКод (`clock.py`):\n```python\nimport time\nprint(time.time())\n```\n"
        yield TextDelta(text=intro)
        yield TextDelta(text=tail)
        self.last_stream_response_raw = f"{intro}{tail}"
        yield ResponseProduced(AgentResponse(self.last_stream_response_raw))
        yield Done()

    def respond(self, messages) -> AgentResponse:
        del messages
        intro = "Это подготовка результата для пользователя. " * 8
        tail = "\nКод (`clock.py`):\n```python\nimport time\nprint(time.time())\n```\n"
        return AgentResponse(f"{intro}{tail}")


class EscapedFenceNamedFileAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        del messages
        return AgentResponse(
            "Код (`clock.py`):\\n```python\\nimport time\\nprint(time.time())\\n```\\n"
        )


class CaptureConfigAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.last_provider: str | None = None
        self.last_model: str | None = None
        self.last_api_key: str | None = None
        self.last_web_search_enabled: bool | None = None

    def reconfigure_models(
        self, main_config, main_api_key=None, *, persist=True, main_api_key_provider=None
    ) -> None:
        del persist
        self.last_provider = getattr(main_config, "provider", None)
        self.last_model = getattr(main_config, "model", None)
        # Bounded handle, not raw key: resolve to prove the grant.
        self.last_api_key = (
            main_api_key_provider() if main_api_key_provider is not None else main_api_key
        )
        self.last_web_search_enabled = getattr(main_config, "web_search_enabled", None)


class ProjectCommandAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        if not messages:
            return AgentResponse("empty")
        last = messages[-1]
        content = getattr(last, "content", "")
        if isinstance(content, str) and content.startswith("/project "):
            return AgentResponse(f"Командный режим (без MWV)\n{content}")
        return AgentResponse("ok")


class LiveToolsAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.tools_enabled = {"web": False, "safe_mode": True}
        self.update_calls: list[dict[str, bool]] = []

    def update_tools_enabled(self, state: dict[str, bool]) -> None:
        self.update_calls.append(dict(state))
        super().update_tools_enabled(state)

    def respond(self, messages) -> AgentResponse:
        if not messages:
            return AgentResponse("ok")
        last = messages[-1]
        content = getattr(last, "content", "")
        if isinstance(content, str) and content.startswith("/web "):
            if not self.tools_enabled.get("web", False):
                return AgentResponse("Инструмент web отключён")
            return AgentResponse("WEB_OK")
        return AgentResponse("ok")


class LiveEmbeddingsAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings_provider = "local"
        self.embeddings_local_model = "all-MiniLM-L6-v2"
        self.embeddings_openai_model = "text-embedding-3-small"
        self.set_calls: list[dict[str, str | None]] = []

    def set_embeddings_model(self, model_name: str) -> None:
        self.embeddings_provider = "local"
        self.embeddings_local_model = model_name
        self.set_calls.append(
            {
                "provider": "local",
                "local_model": model_name,
                "openai_model": self.embeddings_openai_model,
                "openai_api_key": None,
            }
        )

    def set_embeddings_config(
        self,
        *,
        provider: str,
        local_model: str,
        openai_model: str,
        openai_api_key: str | None,
    ) -> None:
        self.embeddings_provider = provider
        self.embeddings_local_model = local_model
        self.embeddings_openai_model = openai_model
        self.set_calls.append(
            {
                "provider": provider,
                "local_model": local_model,
                "openai_model": openai_model,
                "openai_api_key": openai_api_key,
            }
        )


class MemoryConflictAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self._conflicts: dict[str, dict[str, JSONValue]] = {
            "policy:avoid_emoji": {
                "atom_id": "atom-1",
                "stable_key": "policy:avoid_emoji",
                "claim_type": "policy",
                "value_json": {"rule": "avoid emoji"},
                "confidence": 0.7,
                "support_count": 1,
                "contradict_count": 2,
                "last_seen_at": "2026-01-01T00:00:00+00:00",
                "status": "conflict",
                "summary_text": 'policy:avoid_emoji={"rule":"avoid emoji"}',
            }
        }

    def list_memory_conflicts(self, limit: int = 50) -> list[dict[str, JSONValue]]:
        items = list(self._conflicts.values())
        return [dict(item) for item in items[:limit]]

    def resolve_memory_conflict(
        self,
        *,
        stable_key: str,
        action: str,
        value_json: JSONValue | None = None,
    ) -> dict[str, JSONValue] | None:
        current = self._conflicts.get(stable_key)
        if current is None:
            return None
        next_item = dict(current)
        if action == "activate":
            next_item["status"] = "active"
        elif action == "deprecate":
            next_item["status"] = "deprecated"
        elif action == "set_value":
            next_item["status"] = "active"
            next_item["value_json"] = value_json
        else:
            raise ValueError("invalid action")
        self._conflicts[stable_key] = next_item
        return dict(next_item)


class MemoryPinnedAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self._atoms: dict[str, dict[str, JSONValue]] = {
            "preference:response_format": {
                "atom_id": "atom-pin",
                "stable_key": "preference:response_format",
                "claim_type": "preference",
                "value_json": {"value": "markdown"},
                "confidence": 0.9,
                "support_count": 1,
                "contradict_count": 0,
                "last_seen_at": "2026-01-01T00:00:00+00:00",
                "status": "active",
                "summary_text": "preference:response_format=markdown",
                "pinned": False,
            }
        }

    def list_pinned_memory_atoms(self, limit: int = 20) -> list[dict[str, JSONValue]]:
        items = [item for item in self._atoms.values() if item.get("pinned") is True]
        return [dict(item) for item in items[:limit]]

    def pin_memory_atom(self, stable_key: str) -> dict[str, JSONValue] | None:
        atom = self._atoms.get(stable_key)
        if atom is None:
            return None
        atom["pinned"] = True
        return dict(atom)

    def unpin_memory_atom(self, stable_key: str) -> dict[str, JSONValue] | None:
        atom = self._atoms.get(stable_key)
        if atom is None:
            return None
        atom["pinned"] = False
        return dict(atom)


class MemoryTriageAgent(DummyAgent):
    def __init__(self, db_path: Path) -> None:
        super().__init__()
        self._memory_inbox_store = CategorizedMemoryStore(str(db_path))
        self._memory_inbox_store.add_item(
            MemoryCategory.INBOX,
            "rule: always answer shortly",
            "user",
            tags=["policy"],
        )
        self._memory_inbox_store.add_item(
            MemoryCategory.INBOX,
            "note: keep project stable",
            "user",
            tags=["note"],
        )


class UIReportAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        del messages
        return AgentResponse(
            'ok\nMWV_REPORT_JSON={"route":"chat","trace_id":null,"attempts":{"current":1,"max":1}}'
        )


class UIReportOnlyAgent(DummyAgent):
    def respond(self, messages) -> AgentResponse:
        del messages
        return AgentResponse(
            'MWV_REPORT_JSON={"route":"chat","trace_id":null,"attempts":{"current":1,"max":1}}'
        )


class ToolCallCaptureAgent(DummyAgent):
    def __init__(self, trace_log: Path, tool_log: Path) -> None:
        super().__init__()
        # Mirror the scoped factory: the Agent user_id is the request
        # principal (here the token-derived UI principal) and its
        # trace/tool-call loggers stamp that same principal.
        self.user_id = _principal_id_from_token(TEST_API_TOKEN)
        self.trace_instance_id = "fake-agent-instance"
        self._tracer = Tracer(
            path=trace_log, principal_id=self.user_id, instance_id=self.trace_instance_id
        )
        self._tool_logger = ToolCallLogger(
            path=tool_log, principal_id=self.user_id, instance_id=self.trace_instance_id
        )
        self._counter = 0
        self.last_chat_interaction_id: str | None = None

    def respond(self, messages) -> AgentResponse:
        del messages
        self._counter += 1
        interaction_id = f"interaction-{self._counter}"
        self._tracer.log("user_input", "tool call capture")
        self._tool_logger.log(
            "workspace_write",
            ok=True,
            args={"path": "src/generated/demo.py", "content": "print('ok')"},
        )
        self._tracer.log(
            "interaction_logged",
            "tool call capture done",
            {"interaction_id": interaction_id},
        )
        self.last_chat_interaction_id = interaction_id
        return AgentResponse("print('ok')")


class StaleTraceIdAgent(DummyAgent):
    def __init__(self, trace_id: str) -> None:
        super().__init__()
        self.last_chat_interaction_id = trace_id

    def respond(self, messages) -> AgentResponse:
        del messages
        return AgentResponse("plain short answer")


class DecisionEchoAgent:
    def __init__(self) -> None:
        self._session_id: str | None = None

    def set_session_context(self, session_id: str | None, approved_categories: set[str]) -> None:
        del approved_categories
        self._session_id = session_id

    def respond(self, messages) -> AgentResponse:
        del messages
        session_id = self._session_id or "missing-session"
        return AgentResponse(
            json.dumps(
                {
                    "id": f"decision-{session_id}",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "reason": "need_user_input",
                    "summary": f"Decision for {session_id}",
                    "context": {"session_id": session_id},
                    "options": [
                        {
                            "id": "ask_user",
                            "title": "Ask user",
                            "action": "ask_user",
                            "payload": {},
                            "risk": "low",
                        },
                        {
                            "id": "proceed_safe",
                            "title": "Proceed safely",
                            "action": "proceed_safe",
                            "payload": {},
                            "risk": "low",
                        },
                        {
                            "id": "abort",
                            "title": "Abort",
                            "action": "abort",
                            "payload": {},
                            "risk": "low",
                        },
                    ],
                    "default_option_id": "ask_user",
                    "ttl_seconds": 600,
                    "policy": {"require_user_choice": True},
                },
            )
        )

    def reconfigure_models(
        self, main_config, main_api_key=None, *, persist=True, main_api_key_provider=None
    ) -> None:
        del main_config, main_api_key, persist


class DecisionOnlyForSessionAAgent:
    def __init__(self) -> None:
        self._session_id: str | None = None

    def set_session_context(self, session_id: str | None, approved_categories: set[str]) -> None:
        del approved_categories
        self._session_id = session_id

    def respond(self, messages) -> AgentResponse:
        del messages
        session_id = self._session_id or "missing-session"
        if session_id != "session-a":
            return AgentResponse("plain text response")
        return AgentResponse(
            json.dumps(
                {
                    "id": "decision-session-a",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "reason": "need_user_input",
                    "summary": "Decision for session-a",
                    "context": {"session_id": "session-a"},
                    "options": [
                        {
                            "id": "ask_user",
                            "title": "Ask user",
                            "action": "ask_user",
                            "payload": {},
                            "risk": "low",
                        },
                        {
                            "id": "proceed_safe",
                            "title": "Proceed safely",
                            "action": "proceed_safe",
                            "payload": {},
                            "risk": "low",
                        },
                        {
                            "id": "abort",
                            "title": "Abort",
                            "action": "abort",
                            "payload": {},
                            "risk": "low",
                        },
                    ],
                    "default_option_id": "ask_user",
                    "ttl_seconds": 600,
                    "policy": {"require_user_choice": True},
                },
            )
        )

    def reconfigure_models(
        self, main_config, main_api_key=None, *, persist=True, main_api_key_provider=None
    ) -> None:
        del main_config, main_api_key, persist


class DelayedFirstUserMessageHub(UIHub):
    def __init__(self, delayed_session_id: str) -> None:
        super().__init__()
        self._delayed_session_id = delayed_session_id
        self._delay_done = False

    async def append_message(
        self,
        session_id: str,
        message: dict[str, JSONValue],
        *,
        lane: str = "chat",
    ) -> dict[str, JSONValue]:
        role_raw = message.get("role")
        role = role_raw if isinstance(role_raw, str) else ""
        if not self._delay_done and session_id == self._delayed_session_id and role == "user":
            self._delay_done = True
            await asyncio.sleep(0.05)
        return await super().append_message(session_id, dict(message), lane=lane)


class FakeSttResponse:
    def __init__(
        self,
        status_code: int,
        payload: object = None,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self._body = body
        self.headers = headers or {}

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def iter_content(self, chunk_size: int = 65536):
        import json as _json

        if self._body is not None:
            yield self._body
            return
        if isinstance(self._payload, Exception):
            yield b"not-json"
            return
        yield _json.dumps(self._payload).encode("utf-8")

    def close(self) -> None:
        pass


async def _create_client(
    agent: DummyAgent,
    *,
    desktop_policy_store: DesktopPolicyStore | None = None,
) -> TestClient:
    # Fixture использует identity production scoped factory вместо чужого default principal.
    from core.agent import Agent
    from server.http.common.auth import _principal_id_from_token

    if isinstance(agent, Agent):
        agent.user_id = _principal_id_from_token(TEST_API_TOKEN)
    app = create_app(
        agent=agent,
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        desktop_policy_store=desktop_policy_store,
    )
    server = TestServer(app)
    client = TestClient(server, headers=TEST_AUTH_HEADERS)
    await client.start_server()
    return client


async def _set_session_policy_via_api(
    client: TestClient,
    *,
    session_id: str,
    policy_profile: str,
    confirm_yolo: bool | None = None,
) -> tuple[int, dict[str, JSONValue]]:
    policy: dict[str, JSONValue] = {"profile": policy_profile}
    if policy_profile == "yolo" and confirm_yolo is True:
        policy["yolo_confirm"] = True
        policy["yolo_confirm_text"] = "YOLO"
    payload: dict[str, JSONValue] = {"policy": policy}
    response = await client.post(
        "/ui/api/session/security",
        headers=await _session_security_headers(client, {"X-Slavik-Session": session_id}),
        json=payload,
    )
    body = await response.json()
    return response.status, body if isinstance(body, dict) else {}


async def _read_first_sse_event(response) -> dict[str, object]:
    while True:
        line = await response.content.readline()
        if not line:
            raise AssertionError("SSE stream closed before first event")
        if line.startswith(b"data: "):
            raw = line.removeprefix(b"data: ").decode("utf-8").strip()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise AssertionError("SSE event payload is not an object")
            return parsed


async def _read_sse_event_types(response, *, max_events: int = 20) -> list[str]:
    types: list[str] = []
    while len(types) < max_events:
        try:
            line = await asyncio.wait_for(response.content.readline(), timeout=2)
        except TimeoutError:
            break
        if not line:
            break
        if not line.startswith(b"data: "):
            continue
        raw = line.removeprefix(b"data: ").decode("utf-8").strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            continue
        event_type = parsed.get("type")
        if isinstance(event_type, str):
            types.append(event_type)
    return types


async def _read_sse_events(response, *, max_events: int = 20) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    while len(events) < max_events:
        try:
            line = await asyncio.wait_for(response.content.readline(), timeout=2)
        except TimeoutError:
            break
        if not line:
            break
        if not line.startswith(b"data: "):
            continue
        raw = line.removeprefix(b"data: ").decode("utf-8").strip()
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


async def _select_local_model(client: TestClient, session_id: str) -> str:
    models_response = await client.get("/ui/api/models?provider=local")
    assert models_response.status == 200
    models_payload = await models_response.json()
    providers_raw = models_payload.get("providers")
    assert isinstance(providers_raw, list)
    assert providers_raw
    first_provider = providers_raw[0]
    assert isinstance(first_provider, dict)
    models_raw = first_provider.get("models")
    assert isinstance(models_raw, list)
    model_id = next((item for item in models_raw if isinstance(item, str) and item.strip()), None)
    assert isinstance(model_id, str)

    response = await client.post(
        "/ui/api/session-model",
        headers={"X-Slavik-Session": session_id},
        json={"provider": "local", "model": model_id},
    )
    assert response.status == 200
    return model_id


async def _enter_act_mode(client: TestClient, session_id: str, *, goal: str = "test run") -> None:
    to_plan = await client.post(
        "/ui/api/mode",
        headers={"X-Slavik-Session": session_id},
        json={"mode": "plan"},
    )
    assert to_plan.status == 200

    draft_resp = await client.post(
        "/ui/api/plan/draft",
        headers={"X-Slavik-Session": session_id},
        json={"goal": goal},
    )
    assert draft_resp.status == 200
    draft_payload = await draft_resp.json()
    draft_plan = draft_payload.get("active_plan")
    assert isinstance(draft_plan, dict)
    plan_revision = draft_plan.get("plan_revision")
    assert isinstance(plan_revision, int)
    assert plan_revision > 0

    approve_resp = await client.post(
        "/ui/api/plan/approve",
        headers={"X-Slavik-Session": session_id},
        json=_plan_binding(draft_plan),
    )
    assert approve_resp.status == 200
    approve_payload = await approve_resp.json()
    approved_plan = approve_payload.get("active_plan")
    assert isinstance(approved_plan, dict)
    approved_revision = approved_plan.get("plan_revision")
    assert isinstance(approved_revision, int)

    execute_resp = await client.post(
        "/ui/api/plan/execute",
        headers={
            "X-Slavik-Session": session_id,
            "Idempotency-Key": str(uuid.uuid4()),
        },
        json=_plan_binding(approved_plan),
    )
    assert execute_resp.status == 409
    execute_payload = await execute_resp.json()
    decision = execute_payload.get("decision")
    assert isinstance(decision, dict)
    decision_id = decision.get("id")
    assert isinstance(decision_id, str)
    respond_resp = await client.post(
        "/ui/api/decision/respond",
        headers={"X-Slavik-Session": session_id},
        json={
            "session_id": session_id,
            "decision_id": decision_id,
            "choice": "approve_once",
        },
    )
    assert respond_resp.status == 200
    respond_payload = await respond_resp.json()
    assert respond_payload.get("mode") == "act"


def _plan_binding(plan: dict[str, JSONValue]) -> dict[str, JSONValue]:
    return {key: plan[key] for key in ("plan_id", "plan_hash", "plan_revision")}


__all__ = [name for name in globals() if not name.startswith("__")]


async def _session_security_headers(client: TestClient, headers: dict[str, str]) -> dict[str, str]:
    response = await client.get("/ui/api/session/security", headers=headers)
    assert response.status == 200
    return {**headers, "If-Match": response.headers["ETag"]}


async def enable_manual_speech(client, headers=None) -> None:
    snapshot_response = await client.get("/ui/api/settings", headers=headers)
    snapshot = (await snapshot_response.json())["settings"]
    response = await client.post(
        "/ui/api/settings",
        headers={**(headers or {}), "If-Match": snapshot["preferences_etag"]},
        json={"manual_speech": {"listen_enabled": True}},
    )
    assert response.status == 200, await response.text()


def fake_manual_speech_service(request, agent, args):
    del request
    return agent.fake_manual_speech(args)
