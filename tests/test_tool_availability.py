"""E04-T04: the model tool list follows real backend health.

The published list is a claim about what the run can do. These tests pin the
mechanism, not only the outcome:

- the same criterion decides listing and dispatch (`python_availability`);
- a tool whose probe fails or answers ``UNKNOWN`` is not published;
- the user's ``enabled`` flag is never overridden by health;
- `workspace_terminal_run`, which can only answer "unavailable", is never
  published while it stays callable for the internal backend lane;
- a direct call with no proven backend stays fail-closed.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from core.agent import Agent
from core.computer_backend import LocalComputerBackend, python_execution_availability
from core.container_computer_backend import ContainerComputerBackend
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE
from core.run_contract import RunPolicy
from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig
from shared.models import LLMMessage, ToolRequest, ToolResult
from shared.sandbox_execution import SandboxExecutionReason
from shared.tool_availability import ToolAvailability
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import RunCodeTool, workspace_root_context


def _ok(_: ToolRequest) -> ToolResult:
    return ToolResult.success({"output": "ok"})


def _registry(probe: object = None, *, enabled: bool = True) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        _ok,
        enabled=enabled,
        capability="exec",
        availability=probe,  # type: ignore[arg-type]
    )
    return registry


def _names(registry: ToolRegistry, policy: RunPolicy | None = None) -> set[str]:
    return {spec.name for spec in registry.list_tool_specs(policy=policy)}


def _executor(root: Path, *, available: bool = True) -> SimpleNamespace:
    """Stand-in for ``RootlessPythonExecutor``: one health fact, one gate.

    The real executor refuses inside ``execute_python`` when the profile is
    stale (``is_available`` False), so the double must refuse the same way or
    the "listing and dispatch agree" check would test a fiction.
    """

    def execute_python(*_args: object, **_kwargs: object) -> object:
        from core.workspace_python_execution import unavailable_python_execution

        if not available:
            return unavailable_python_execution()
        raise AssertionError("dispatch must not run through the fake executor")

    return SimpleNamespace(
        workspace=SimpleNamespace(root=root),
        is_available=lambda: available,
        execute_python=execute_python,
    )


def _qualified_backend(root: Path, *, available: bool = True) -> ContainerComputerBackend:
    return ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE,
        project_root=root,
        runtime="podman",
        python_executor=_executor(root, available=available),
    )


# ── the registry publishes only a proven backend ──────────────────────────────


def test_unavailable_backend_hides_workspace_run() -> None:
    registry = _registry(lambda: ToolAvailability.UNAVAILABLE)
    assert "workspace_run" not in _names(registry)


def test_available_backend_publishes_workspace_run() -> None:
    registry = _registry(lambda: ToolAvailability.AVAILABLE)
    assert "workspace_run" in _names(registry)


def test_unknown_probe_never_publishes() -> None:
    registry = _registry(lambda: ToolAvailability.UNKNOWN)
    assert "workspace_run" not in _names(registry)


def test_failed_probe_never_publishes() -> None:
    def broken() -> ToolAvailability:
        raise RuntimeError("probe failed")

    assert "workspace_run" not in _names(_registry(broken))


def test_non_typed_probe_answer_never_publishes() -> None:
    assert "workspace_run" not in _names(_registry(lambda: "available"))


def test_health_never_overrides_the_user_choice() -> None:
    registry = _registry(lambda: ToolAvailability.AVAILABLE, enabled=False)
    assert "workspace_run" not in _names(registry)


def test_policy_listing_uses_the_same_health_gate() -> None:
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    assert "workspace_run" not in _names(_registry(lambda: ToolAvailability.UNAVAILABLE), policy)
    assert "workspace_run" in _names(_registry(lambda: ToolAvailability.AVAILABLE), policy)


def test_tool_without_probe_is_published() -> None:
    """Tools with no backend to qualify keep their previous behaviour."""
    registry = _registry(None)
    assert "workspace_run" in _names(registry)


# ── the production criterion: one gate for listing and dispatch ───────────────


def test_container_backend_availability_follows_the_dispatch_gate(tmp_path: Path) -> None:
    healthy = _qualified_backend(tmp_path, available=True)
    stale = _qualified_backend(tmp_path, available=False)
    assert healthy.python_availability() is ToolAvailability.AVAILABLE
    assert stale.python_availability() is ToolAvailability.UNAVAILABLE

    # The dispatch gate reads the same qualification: a stale profile refuses
    # before any process, so the published claim and the call agree.
    outcome = stale.execute_python(
        SimpleNamespace(),  # type: ignore[arg-type]
        "script.py",
        timeout=1.0,
    )
    assert outcome.reason_code == SandboxExecutionReason.UNAVAILABLE.value


def test_container_backend_with_wrong_shape_is_unavailable(tmp_path: Path) -> None:
    backend = ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE,
        project_root=tmp_path,
        runtime="docker",
        python_executor=_executor(tmp_path),
    )
    assert backend.python_availability() is ToolAvailability.UNAVAILABLE


def test_container_backend_without_executor_is_unavailable(tmp_path: Path) -> None:
    backend = ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE, project_root=tmp_path, runtime="podman"
    )
    assert backend.python_availability() is ToolAvailability.UNAVAILABLE


def test_availability_helper_is_fail_closed() -> None:
    assert python_execution_availability(None) is ToolAvailability.UNAVAILABLE
    # A backend that cannot answer is unknown, not available.
    assert (
        python_execution_availability(SimpleNamespace())  # type: ignore[arg-type]
        is ToolAvailability.UNKNOWN
    )

    class Exploding:
        def python_availability(self) -> ToolAvailability:
            raise RuntimeError("boom")

    assert python_execution_availability(Exploding()) is ToolAvailability.UNKNOWN  # type: ignore[arg-type]


def test_local_backend_reports_unavailable(tmp_path: Path) -> None:
    backend = LocalComputerBackend(gateway=SimpleNamespace())  # type: ignore[arg-type]
    assert python_execution_availability(backend) is ToolAvailability.UNAVAILABLE


def test_direct_call_without_backend_stays_fail_closed(tmp_path: Path) -> None:
    script = tmp_path / "scripts" / "run.py"
    script.parent.mkdir()
    script.write_text("print('x')\n", encoding="utf-8")

    with workspace_root_context(tmp_path):
        result = RunCodeTool(backend=None).handle(
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert not result.ok
    assert result.meta["reason_code"] == SandboxExecutionReason.UNAVAILABLE.value
    assert result.meta["execution_started"] is False


# ── the Agent publishes the real list ────────────────────────────────────────


class _SimpleBrain(Brain):
    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        return LLMResult(text="ok")


def _agent(tmp_path: Path) -> Agent:
    return Agent(
        brain=_SimpleBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )


def test_agent_without_python_backend_hides_workspace_run(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    assert agent._python_backend is None
    names = {spec.name for spec in agent.tool_registry.list_tool_specs()}
    assert "workspace_run" not in names


def test_agent_never_publishes_the_always_unavailable_terminal_tool(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    names = {spec.name for spec in agent.tool_registry.list_tool_specs()}
    assert "workspace_terminal_run" not in names
    # It stays registered for the internal LocalComputerBackend lane; only the
    # model-facing list is closed.
    assert agent.tool_registry.is_enabled("workspace_terminal_run")


def test_agent_publishes_workspace_run_when_the_backend_proves_it(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent._python_backend = _qualified_backend(tmp_path, available=True)  # noqa: SLF001

    names = {spec.name for spec in agent.tool_registry.list_tool_specs()}
    assert "workspace_run" in names


def test_agent_hides_workspace_run_when_the_backend_goes_stale(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent._python_backend = _qualified_backend(tmp_path, available=False)  # noqa: SLF001

    names = {spec.name for spec in agent.tool_registry.list_tool_specs()}
    assert "workspace_run" not in names
