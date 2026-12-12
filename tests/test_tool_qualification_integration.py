"""E04-T04 acceptance: one health fact governs listing, call and the verifier.

The unit tests pin the mechanism of each gate. These integration checks pin the
contract between them:

- one Agent, one backend: healthy -> published and executable; lost -> hidden
  *and* a direct call answers the typed refusal, never a "sandbox unavailable"
  surprise after the model planned on it; restored -> published again;
- one staging fact (the helper) -> the command verifier is unavailable and the
  model tool is hidden, so the two paths cannot disagree about the environment.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from core.agent import Agent
from core.computer_backend import python_execution_availability
from core.container_computer_backend import ContainerComputerBackend
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE
from core.workspace_python_execution import (
    RootlessCommandExecutor,
    WorkspaceLimits,
    unavailable_python_execution,
)
from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig
from shared.models import LLMMessage, ToolRequest, ToolResult
from shared.sandbox_execution import SandboxExecutionReason
from shared.tool_availability import ToolAvailability
from shared.workspace_binding import WorkspaceUnavailable


class _HealthBackend:
    """Backend whose one health fact drives listing and execution together."""

    def __init__(self, root: Path) -> None:
        self.health = ToolAvailability.AVAILABLE
        self._root = root
        self.executed: list[ToolRequest] = []

    def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
        del principal_id
        return self.health

    def execute_python(self, binding: object, script: str, **kwargs: object) -> object:
        if self.health is not ToolAvailability.AVAILABLE:
            return unavailable_python_execution()
        from core.workspace_python_execution import WorkspacePythonOutcome

        self.executed.append(ToolRequest(name="workspace_run", args={"path": script}))
        return WorkspacePythonOutcome("finished", b"done\n", b"", 0, True, None, "published")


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


def _published(agent: Agent) -> set[str]:
    return {spec.name for spec in agent.tool_registry.list_tool_specs()}


def _call_workspace_run(backend: _HealthBackend, tmp_path: Path) -> ToolResult:
    """Dispatch through the same backend object the listing probes.

    Production registers ``RunCodeTool(backend=...)`` with the backend the
    Agent qualifies, so the call and the listing read one fact.
    """
    from core.managed_workspace import ManagedWorkspace
    from tools.workspace_tools import RunCodeTool, workspace_root_context

    workspace_dir = tmp_path / "project"
    (workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "scripts" / "run.py").write_text("print('x')\n", encoding="utf-8")
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700, exist_ok=True)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    binding = owner.bind(principal_id="alice", session_id="chat")
    with workspace_root_context(workspace_dir):
        return RunCodeTool(backend=backend).handle(  # type: ignore[arg-type]
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/run.py"},
                workspace_binding=binding,
            )
        )


def test_one_agent_follows_healthy_lost_restored(tmp_path: Path) -> None:
    """healthy -> lost -> restored changes the published list, not the config."""
    agent = _agent(tmp_path)
    backend = _HealthBackend(tmp_path)
    agent._python_backend = backend  # noqa: SLF001

    assert "workspace_run" in _published(agent)

    # 1. Healthy: the call runs through the same backend object.
    first = _call_workspace_run(backend, tmp_path)
    assert first.ok is True, first.error
    assert len(backend.executed) == 1

    # 2. Lost: the list hides it and the same call is refused before a process.
    backend.health = ToolAvailability.UNAVAILABLE
    published = _published(agent)
    assert "workspace_run" not in published
    # The user's own switch is not rewritten by health.
    assert agent.tool_registry.is_enabled("workspace_run") is True

    # The dispatch half reads the same fact: refused while lost, runs when
    # healthy, and the refusal is typed with "nothing started".
    refused = _call_workspace_run(backend, tmp_path)
    assert refused.ok is False
    assert refused.meta["reason_code"] == SandboxExecutionReason.UNAVAILABLE.value
    assert refused.meta["execution_started"] is False
    assert len(backend.executed) == 1, "the backend refused before it ran anything"

    # 3. Restored: published again and the same call runs.
    backend.health = ToolAvailability.AVAILABLE
    assert "workspace_run" in _published(agent)
    again = _call_workspace_run(backend, tmp_path)
    assert again.ok is True, again.error
    assert len(backend.executed) == 2


def test_a_dead_staging_helper_hides_the_tool_and_the_verifier_refuses(
    tmp_path: Path,
) -> None:
    """The tool path and the command verifier read the same staging fact."""
    profile = SimpleNamespace(
        check_current=lambda: None,
        command_revision="rev-1",
        state_root=tmp_path,
    )
    workspace = SimpleNamespace(root=tmp_path)

    def dead_helper() -> None:
        raise WorkspaceUnavailable("staging helper is unavailable")

    pool = SimpleNamespace(profile=profile, check_current=dead_helper)
    command = RootlessCommandExecutor(
        profile=profile,  # type: ignore[arg-type]
        workspace=workspace,  # type: ignore[arg-type]
        limits=WorkspaceLimits(1024, 4096, 20, 8),
        max_output_bytes=1024,
        staging_pool=pool,  # type: ignore[arg-type]
    )
    python_backend = ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE,
        project_root=tmp_path,
        runtime="podman",
        python_executor=SimpleNamespace(
            profile=profile,
            workspace=workspace,
            staging_pool=pool,
            is_available=lambda: True,
        ),  # type: ignore[arg-type]
    )

    # The profile itself is fine: only the staging fact is dead, and both
    # paths read that one fact.
    assert command.is_available() is False
    assert python_execution_availability(python_backend) is ToolAvailability.UNAVAILABLE
    assert python_execution_availability(None) is ToolAvailability.UNAVAILABLE


def test_a_call_without_a_binding_is_not_reported_as_an_unavailable_sandbox(
    tmp_path: Path,
) -> None:
    """A caller-side gap is not an environment loss.

    Reporting `sandbox_execution_unavailable` for a missing scoped binding
    claims the backend is broken and re-qualifies the running list as lost.
    """
    from tools.workspace_tools import RunCodeTool, workspace_root_context

    workspace_dir = tmp_path / "project"
    (workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "scripts" / "run.py").write_text("print('x')\n", encoding="utf-8")
    backend = _HealthBackend(tmp_path)

    with workspace_root_context(workspace_dir):
        result = RunCodeTool(backend=backend).handle(  # type: ignore[arg-type]
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert result.ok is False
    assert result.meta["reason_code"] == "workspace_binding_required"
    assert result.meta["execution_started"] is False
    assert backend.executed == []


def test_the_missing_binding_refusal_is_not_a_proven_availability_loss() -> None:
    from core.tool_loop import _availability_lost

    assert (
        _availability_lost(
            ToolResult.failure(
                "x",
                meta={"reason_code": "workspace_binding_required", "execution_started": False},
            )
        )
        is False
    )


def test_a_failed_probe_without_a_binding_is_not_a_proven_loss(tmp_path: Path) -> None:
    """UNKNOWN: no execution and no claim that the environment is gone.

    A failed health probe answers ``sandbox_execution_unverified``. The
    ``sandbox_execution_unavailable`` code is the loop's proven-loss signal,
    so it must stay reserved for a backend that answered UNAVAILABLE.
    """
    from core.tool_loop import _availability_lost
    from tools.workspace_tools import RunCodeTool, workspace_root_context

    workspace_dir = tmp_path / "project"
    (workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "scripts" / "run.py").write_text("print('x')\n", encoding="utf-8")
    backend = _HealthBackend(tmp_path)
    backend.health = ToolAvailability.UNKNOWN

    with workspace_root_context(workspace_dir):
        result = RunCodeTool(backend=backend).handle(  # type: ignore[arg-type]
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert result.ok is False
    assert result.meta["reason_code"] == "sandbox_execution_unverified"
    assert result.meta["execution_started"] is False
    assert backend.executed == []
    assert _availability_lost(result) is False


def test_a_proven_unavailable_backend_keeps_the_sandbox_code(tmp_path: Path) -> None:
    """UNAVAILABLE: the fence keeps its proven-loss answer."""
    from core.tool_loop import _availability_lost
    from tools.workspace_tools import RunCodeTool, workspace_root_context

    workspace_dir = tmp_path / "project"
    (workspace_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (workspace_dir / "scripts" / "run.py").write_text("print('x')\n", encoding="utf-8")
    backend = _HealthBackend(tmp_path)
    backend.health = ToolAvailability.UNAVAILABLE

    with workspace_root_context(workspace_dir):
        result = RunCodeTool(backend=backend).handle(  # type: ignore[arg-type]
            ToolRequest(name="workspace_run", args={"path": "scripts/run.py"})
        )

    assert result.ok is False
    assert result.meta["reason_code"] == SandboxExecutionReason.UNAVAILABLE.value
    assert result.meta["execution_started"] is False
    assert backend.executed == []
    assert _availability_lost(result) is True


def test_a_blocked_principal_gets_its_own_reason_and_message(tmp_path: Path) -> None:
    """The tool says "principal already holds a stage", not "nothing published"."""
    from core.managed_workspace import ManagedWorkspace
    from core.workspace_python_execution import WorkspacePythonOutcome
    from tools.workspace_tools import RunCodeTool, workspace_root_context

    class _BusyBackend:
        def python_availability(self, *, principal_id: str | None = None) -> ToolAvailability:
            del principal_id
            return ToolAvailability.UNAVAILABLE

        def execute_python(self, binding: object, script: str, **kwargs: object) -> object:
            del binding, script, kwargs
            return WorkspacePythonOutcome(
                "conflict", b"", b"", None, False, "workspace_principal_stage_busy", "none"
            )

    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    owner = ManagedWorkspace.create(parent, principal_id="alice")
    (owner.root / "scripts").mkdir(exist_ok=True)
    (owner.root / "scripts" / "run.py").write_text("print('x')\n", encoding="utf-8")
    binding = owner.bind(principal_id="alice", session_id="chat")

    with workspace_root_context(owner.root):
        result = RunCodeTool(backend=_BusyBackend()).handle(  # type: ignore[arg-type]
            ToolRequest(
                name="workspace_run",
                args={"path": "scripts/run.py"},
                workspace_binding=binding,
            )
        )

    assert result.ok is False
    assert result.meta["reason_code"] == "workspace_principal_stage_busy"
    assert result.meta["execution_started"] is False
    assert result.meta["execution_review_required"] is True
    assert "удержанный" in result.error
    assert "Изменения среды не опубликованы" not in result.error
