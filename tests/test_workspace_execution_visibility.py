"""E04-T04: a missing isolated execution explains itself.

Three facts must be visible without guessing:

1. a startup refusal names the step that failed (profile, pool, configuration),
   not only a log line;
2. a hidden tool answers with a typed reason and a message instead of looking
   like a tool that was never registered;
3. a degraded environment (it worked, then stopped) reads differently from one
   that was never qualified.
"""

from __future__ import annotations

from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from core.agent import Agent
from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig, ToolCall
from server.http.handlers.health import handle_health
from shared.models import LLMMessage, ToolRequest, ToolResult
from shared.tool_availability import ToolAvailability
from tools.tool_registry import ToolRegistry


class _SimpleBrain(Brain):
    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        return LLMResult(text="ok")


def _agent(tmp_path: Path) -> Agent:
    return Agent(
        brain=_SimpleBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )


def _ok(_: ToolRequest) -> ToolResult:
    return ToolResult.success({"output": "ok"})


def _hidden_registry(note: str) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        _ok,
        availability=lambda: ToolAvailability.UNAVAILABLE,
        availability_note=lambda: note,
    )
    return registry


def test_a_hidden_tool_names_its_reason_and_message() -> None:
    registry = _hidden_registry("Среда изолированного исполнения деградировала.")
    reason_code, message = registry.hidden_reason("workspace_run") or ("", "")
    assert reason_code == "sandbox_execution_unavailable"
    assert "деградировала" in message


def test_a_published_tool_has_no_hidden_reason() -> None:
    registry = ToolRegistry()
    registry.register("workspace_run", _ok, availability=lambda: ToolAvailability.AVAILABLE)
    assert registry.hidden_reason("workspace_run") is None
    assert registry.hidden_reason("unknown_tool") is None


def test_a_call_to_a_hidden_tool_is_not_reported_as_an_unknown_tool() -> None:
    from core.tool_gateway import ToolGateway
    from core.tool_loop import _dispatch_model_tool_call

    registry = _hidden_registry("Среда изолированного исполнения не подтверждена.")
    gateway = ToolGateway(registry=registry)
    result = _dispatch_model_tool_call(
        gateway=gateway,
        tool_call=ToolCall("call-1", "workspace_run", {"path": "scripts/run.py"}),
        allowed_tool_names=set(),
    )

    assert result.ok is False
    assert result.meta["reason_code"] == "sandbox_execution_unavailable"
    assert result.meta["execution_started"] is False
    assert "скрыт" in result.error
    assert "не подтверждена" in result.error
    assert "не зарегистрирован" not in result.error


class _UnavailableBackend:
    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
        del principal_id
        return ToolAvailability.UNAVAILABLE

    def execute_python(self, binding: object, script: str, **kwargs: object) -> object:
        raise AssertionError("a hidden tool must not run")


def test_the_agent_says_whether_the_environment_degraded(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent._python_backend = _UnavailableBackend()
    never = agent._workspace_run_hidden_note()
    assert "не подтверждена" in never
    assert "деградировала" not in never

    agent._workspace_run_was_available = True
    degraded = agent._workspace_run_hidden_note()
    assert "деградировала" in degraded
    assert "Автоматическое восстановление не выполняется" in degraded


def test_the_agent_distinguishes_a_missing_backend(tmp_path: Path) -> None:
    note = _agent(tmp_path)._workspace_run_hidden_note()
    assert "квалифицированный backend" in note


def _health_app(**state: object) -> web.Application:
    app = web.Application()
    app["ui_dist_path"] = Path("/nonexistent")
    for key, value in state.items():
        app[key] = value
    return app


async def _health_body(app: web.Application) -> dict[str, object]:
    request = make_mocked_request("GET", "/health", app=app)
    response = await handle_health(request)
    import json

    return json.loads(response.body)


def test_health_reports_a_startup_refusal_with_its_step() -> None:
    import asyncio

    body = asyncio.run(
        _health_body(
            _health_app(
                workspace_execution_startup={
                    "state": "unavailable",
                    "step": "staging_pool_open",
                    "reason_code": "sandbox_execution_unavailable",
                    "message": "bounded rootless staging unavailable",
                }
            )
        )
    )
    assert body["workspace_execution"]["step"] == "staging_pool_open"
    assert body["workspace_execution"]["reason_code"] == "sandbox_execution_unavailable"


def test_health_says_when_execution_is_not_configured() -> None:
    import asyncio

    body = asyncio.run(_health_body(_health_app()))
    assert body["workspace_execution"] == {"state": "not_configured"}
