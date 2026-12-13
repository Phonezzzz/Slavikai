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


def _hidden_registry(
    message: str,
    *,
    reason_code: str = "sandbox_execution_unavailable",
    review_required: bool = False,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        _ok,
        availability=lambda: ToolAvailability.UNAVAILABLE,
        unavailable_detail=lambda _availability: (reason_code, message, review_required),
    )
    return registry


def test_a_hidden_tool_names_its_reason_and_message() -> None:
    registry = _hidden_registry("Среда изолированного исполнения деградировала.")
    reason_code, message, review_required = registry.list_tool_specs_snapshot().hidden[
        "workspace_run"
    ]
    assert reason_code == "sandbox_execution_unavailable"
    assert "деградировала" in message
    assert review_required is False


def test_a_blocked_principal_keeps_its_own_reason_over_the_probe() -> None:
    """A retained stage is not a broken environment (Codex P2 on #338)."""
    registry = _hidden_registry(
        "У principal есть активный или удержанный stage.",
        reason_code="workspace_principal_stage_busy",
        review_required=True,
    )
    reason_code, message, review_required = registry.list_tool_specs_snapshot().hidden[
        "workspace_run"
    ]
    assert reason_code == "workspace_principal_stage_busy"
    assert review_required is True
    assert "удержанный stage" in message


def test_a_published_tool_has_no_hidden_reason() -> None:
    registry = ToolRegistry()
    registry.register("workspace_run", _ok, availability=lambda: ToolAvailability.AVAILABLE)
    snapshot = registry.list_tool_specs_snapshot()
    assert [spec.name for spec in snapshot.specs] == ["workspace_run"]
    assert "workspace_run" not in snapshot.hidden
    assert "unknown_tool" not in snapshot.hidden


def test_a_policy_hidden_tool_is_not_reported_as_a_broken_environment() -> None:
    """Policy and health are separate facts (DOT P2 on #338)."""
    from core.run_contract import RunPolicy

    registry = _hidden_registry("Среда изолированного исполнения недоступна.")
    registry.register(
        "workspace_write",
        _ok,
        capability="write",
        availability=lambda: ToolAvailability.UNAVAILABLE,
    )
    snapshot = registry.list_tool_specs_snapshot(
        policy=RunPolicy(mode="ask", execution_target="sandbox")
    )

    reason_code, message, review_required = snapshot.hidden["workspace_write"]
    assert reason_code == "model_tool_not_exposed"
    assert "политик" in message
    assert "недоступна" not in message
    assert review_required is False

    health = _hidden_registry("Проба не подтвердила запуск.").list_tool_specs_snapshot()
    assert health.hidden["workspace_run"][0] == "sandbox_execution_unavailable"


def test_the_refusal_uses_the_list_snapshot_and_not_a_fresh_probe() -> None:
    """A second probe could disagree with the list the model saw."""
    from core.tool_gateway import ToolGateway
    from core.tool_loop import _dispatch_model_tool_call

    probes: list[str] = []

    def _probe() -> ToolAvailability:
        probes.append("probe")
        return ToolAvailability.UNAVAILABLE if len(probes) == 1 else ToolAvailability.UNKNOWN

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        _ok,
        availability=_probe,
        unavailable_detail=lambda: (
            "sandbox_execution_unavailable",
            "Проба при выдаче списка не подтвердила запуск.",
            False,
        ),
    )
    # The first probe answered the list; a later probe would now say UNKNOWN,
    # but the refusal must not probe again.
    snapshot = registry.list_tool_specs_snapshot()

    result = _dispatch_model_tool_call(
        gateway=ToolGateway(registry=registry),
        tool_call=ToolCall("call-1", "workspace_run", {"path": "scripts/run.py"}),
        allowed_tool_names=set(),
        hidden_tools=snapshot.hidden,
    )

    assert result.ok is False
    assert result.meta["reason_code"] == "sandbox_execution_unavailable"
    assert len(probes) == 1


def test_a_call_to_a_hidden_tool_is_not_reported_as_an_unknown_tool() -> None:
    from core.tool_gateway import ToolGateway
    from core.tool_loop import _dispatch_model_tool_call

    registry = _hidden_registry("Среда изолированного исполнения не подтверждена.")
    gateway = ToolGateway(registry=registry)
    result = _dispatch_model_tool_call(
        gateway=gateway,
        tool_call=ToolCall("call-1", "workspace_run", {"path": "scripts/run.py"}),
        allowed_tool_names=set(),
        hidden_tools=registry.list_tool_specs_snapshot().hidden,
    )

    assert result.ok is False
    assert result.meta["reason_code"] == "sandbox_execution_unavailable"
    assert result.meta["execution_started"] is False
    assert "скрыт" in result.error
    assert "не подтверждена" in result.error
    assert "не зарегистрирован" not in result.error
    assert result.meta["execution_review_required"] is False


class _UnavailableBackend:
    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
        del principal_id
        return ToolAvailability.UNAVAILABLE


class _UnknownBackend:
    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
        del principal_id
        return ToolAvailability.UNKNOWN

    def execute_python(self, binding: object, script: str, **kwargs: object) -> object:
        raise AssertionError("a hidden tool must not run")


def test_a_proven_unavailable_first_probe_keeps_the_unavailable_code(tmp_path: Path) -> None:
    """The code follows the current probe, not history (DOT P2 on #338)."""
    agent = _agent(tmp_path)
    agent._python_backend = _UnavailableBackend()
    first = agent._workspace_run_hidden_detail(ToolAvailability.UNAVAILABLE)
    assert first is not None
    assert first[0] == "sandbox_execution_unavailable"
    assert "деградировала" not in first[1]


def test_degraded_wording_keeps_the_same_unavailable_code(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent._python_backend = _UnavailableBackend()
    agent._workspace_run_was_available = True
    degraded = agent._workspace_run_hidden_detail(ToolAvailability.UNAVAILABLE)
    assert degraded is not None
    assert degraded[0] == "sandbox_execution_unavailable"
    assert "деградировала" in degraded[1]
    assert "Автоматическое восстановление не выполняется" in degraded[1]


def test_unknown_after_available_is_not_a_proven_loss(tmp_path: Path) -> None:
    """A failed probe is UNKNOWN even after the environment worked."""
    agent = _agent(tmp_path)
    agent._python_backend = _UnknownBackend()
    agent._workspace_run_was_available = True
    detail = agent._workspace_run_hidden_detail(ToolAvailability.UNKNOWN)
    assert detail is not None
    assert detail[0] == "sandbox_execution_unverified"
    assert detail[0] != "sandbox_execution_unavailable"
    assert "не потеряна" not in detail[1]


def _stage_backend(tmp_path: Path, *, stage: dict[str, bool], reads: list[str]) -> object:
    """A real container backend whose stage answer is counted."""
    from types import SimpleNamespace

    from core.container_computer_backend import ContainerComputerBackend
    from core.rootless_podman import QUALIFIED_PYTHON_IMAGE

    profile = SimpleNamespace()

    class _Pool:
        def principal_blocked(self, principal_id: str) -> bool:
            del principal_id
            reads.append("stage")
            return stage["blocked"]

    executor = SimpleNamespace(
        profile=profile,
        workspace=SimpleNamespace(root=tmp_path),
        is_available=lambda: True,
        staging_pool=SimpleNamespace(
            profile=profile,
            check_current=lambda: None,
            principal_blocked=_Pool().principal_blocked,
        ),
        execute_python=lambda *_a, **_k: None,
    )
    return ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE,
        project_root=tmp_path,
        runtime="podman",
        python_executor=executor,
    )


def test_the_agent_reports_a_blocked_principal_as_its_own_case(tmp_path: Path) -> None:
    reads: list[str] = []
    backend = _stage_backend(tmp_path, stage={"blocked": True}, reads=reads)
    agent = _agent(tmp_path)
    agent._python_backend = backend  # type: ignore[assignment]

    observed = agent._workspace_run_availability()
    detail = agent._workspace_run_hidden_detail(observed)

    assert reads == ["stage"], "one stage reading per pass"
    assert observed is ToolAvailability.UNAVAILABLE
    assert detail is not None
    assert detail[0] == "workspace_principal_stage_busy"
    assert detail[2] is True
    assert "удержанный stage" in detail[1]
    assert "недоступна" not in detail[1]


def test_the_stage_and_the_probe_are_read_once_per_pass(tmp_path: Path) -> None:
    """DOT on #342: the backend reads the stage once and the reason uses it."""
    reads: list[str] = []
    stage = {"blocked": False}
    backend = _stage_backend(tmp_path, stage=stage, reads=reads)
    agent = _agent(tmp_path)
    agent._python_backend = backend  # type: ignore[assignment]

    observed = agent._workspace_run_availability()
    # The stage becomes busy after the probe: the pass must not change its mind.
    stage["blocked"] = True
    detail = agent._workspace_run_hidden_detail(observed)

    assert reads == ["stage"]
    assert observed is ToolAvailability.AVAILABLE
    assert detail is None


def test_the_reason_comes_from_the_probe_that_hid_the_tool(tmp_path: Path) -> None:
    """UNKNOWN then UNAVAILABLE must not become a proven loss (DOT P2)."""
    calls: list[ToolAvailability] = []

    class _FlappingBackend:
        def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
            del principal_id
            calls.append(ToolAvailability.UNKNOWN)
            return ToolAvailability.UNKNOWN

    agent = _agent(tmp_path)
    agent._python_backend = _FlappingBackend()  # type: ignore[assignment]
    recorded = agent._workspace_run_availability()
    detail = agent._workspace_run_hidden_detail(recorded)

    assert len(calls) == 1
    assert recorded is ToolAvailability.UNKNOWN
    assert detail is not None
    assert detail[0] == "sandbox_execution_unverified"


def test_the_agent_distinguishes_a_missing_backend(tmp_path: Path) -> None:
    detail = _agent(tmp_path)._workspace_run_hidden_detail(ToolAvailability.UNAVAILABLE)
    assert detail is not None
    assert detail[0] == "sandbox_execution_unavailable"
    assert "квалифицированный backend" in detail[1]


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
    assert body["workspace_execution"] == {
        "state": "unavailable",
        "scope": "startup",
        "step": "staging_pool_open",
        "reason_code": "sandbox_execution_unavailable",
    }


def test_health_never_returns_the_raw_error_text() -> None:
    """The route needs no app auth, so exception text stays in the log."""
    import asyncio
    import json

    body = asyncio.run(
        _health_body(
            _health_app(
                workspace_execution_startup={
                    "state": "unavailable",
                    "step": "profile_qualification",
                    "reason_code": "sandbox_execution_unavailable",
                    "message": "OSError: permission denied at /home/alice/.local/state",
                    "path": "/home/alice/.local/state",
                }
            )
        )
    )
    text = json.dumps(body)
    assert "permission denied" not in text
    assert "/home/alice" not in text
    assert body["workspace_execution"]["reason_code"] == "sandbox_execution_unavailable"


def test_health_says_when_execution_is_not_configured() -> None:
    import asyncio

    body = asyncio.run(_health_body(_health_app()))
    assert body["workspace_execution"] == {"state": "not_configured", "scope": "startup"}
