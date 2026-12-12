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

import pytest

from core.agent import Agent
from core.computer_backend import LocalComputerBackend, python_execution_availability
from core.container_computer_backend import ContainerComputerBackend
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE
from core.run_contract import RunPolicy
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ModelConfig, ToolCall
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


def _executor(
    root: Path,
    *,
    available: bool = True,
    staging: bool = True,
    staging_error: Exception | None = None,
    blocked_principals: frozenset[str] = frozenset(),
) -> SimpleNamespace:
    """Stand-in for ``RootlessPythonExecutor``: one health fact, one gate.

    The real executor refuses inside ``execute_python`` when the profile or the
    staging helper is stale, so the double must refuse the same way or the
    "listing and dispatch agree" check would test a fiction.
    """

    def execute_python(*_args: object, **_kwargs: object) -> object:
        from core.workspace_python_execution import unavailable_python_execution

        if not available or not staging:
            return unavailable_python_execution()
        raise AssertionError("dispatch must not run through the fake executor")

    profile = SimpleNamespace()

    def check_current() -> None:
        if staging_error is not None:
            raise staging_error

    return SimpleNamespace(
        profile=profile,
        workspace=SimpleNamespace(root=root),
        is_available=lambda: available,
        staging_pool=(
            SimpleNamespace(
                profile=profile,
                check_current=check_current,
                principal_blocked=lambda principal_id: principal_id in blocked_principals,
            )
            if staging
            else None
        ),
        execute_python=execute_python,
    )


def _qualified_backend(
    root: Path,
    *,
    available: bool = True,
    staging: bool = True,
    staging_error: Exception | None = None,
    blocked_principals: frozenset[str] = frozenset(),
) -> ContainerComputerBackend:
    return ContainerComputerBackend(
        image=QUALIFIED_PYTHON_IMAGE,
        project_root=root,
        runtime="podman",
        python_executor=_executor(
            root,
            available=available,
            staging=staging,
            staging_error=staging_error,
            blocked_principals=blocked_principals,
        ),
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


def test_container_backend_without_staging_pool_is_unavailable(tmp_path: Path) -> None:
    """A run needs a staging slot: profile health alone is not enough."""
    backend = _qualified_backend(tmp_path, staging=False)
    assert backend.python_availability() is ToolAvailability.UNAVAILABLE


def test_container_backend_with_dead_staging_helper_is_unavailable(tmp_path: Path) -> None:
    from shared.workspace_binding import WorkspaceUnavailable

    backend = _qualified_backend(
        tmp_path, staging_error=WorkspaceUnavailable("staging helper is unavailable")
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
    """An Agent whose every store lives in this test's ``tmp_path``.

    The constructor opens memory, vector and canonical-atom stores; leaving
    any path at its default would write into the repository's local data.
    """
    return Agent(
        brain=_SimpleBrain(),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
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


# ── re-qualification on resume (E04-T04 §9, positive 5) ─────────────────────


def test_resume_publishes_the_current_health_not_the_paused_snapshot(
    tmp_path: Path, monkeypatch: object
) -> None:
    """A resumed run re-qualifies its tools; the pause snapshot is not a claim.

    The loop restores ``continuation.tools`` when it continues a pause, so a
    backend that lost qualification while the user was deciding would still be
    advertised to the model. The run must publish the health it has now.
    """
    import asyncio
    import sqlite3

    from core.approval_policy import ApprovalRequired
    from core.auto_preset import AutoPresetRunner
    from core.desktop_policy import DesktopPolicyStore
    from core.response_preferences import ResponsePreferences
    from core.skills.index import SkillIndex
    from llm.types import LLMUsage, ToolCall

    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    original_connect = sqlite3.connect

    def isolated_connect(database: str, *args: object, **kwargs: object) -> object:
        assert Path(database).resolve().is_relative_to(tmp_path)
        return original_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", isolated_connect)  # type: ignore[attr-defined]

    health = {"state": ToolAvailability.AVAILABLE}
    seen_tools: list[list[str]] = []
    executed: list[str] = []

    class RecordingBrain(Brain):
        supports_native_tools = True

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            seen_tools.append([getattr(spec, "name", "") for spec in tools or []])
            if messages[-1].role == "tool":
                return LLMResult(usage=LLMUsage(0, 0, 0), text="done")
            # One response with a batch: the second call must still run after
            # the pause, even though the fresh list no longer publishes the
            # tool (E04-T04, restored-batch allowlist).
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="run",
                tool_calls=[
                    ToolCall(id="pending", name="pending_network", arguments={"n": "1"}),
                    ToolCall(id="pending-2", name="pending_network", arguments={"n": "2"}),
                ],
            )

    brain = RecordingBrain()
    agent = Agent(
        brain=brain,
        enable_tools={"safe_mode": True},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        desktop_policy_store=DesktopPolicyStore(tmp_path / "desktop.json"),
    )
    agent.set_session_context("auto-session", set())
    agent.set_runtime_state(
        mode="auto", active_plan=None, active_task=None, enforce_plan_guard=False
    )
    agent.apply_runtime_workspace_root(str(tmp_path))
    (tmp_path / "Makefile").write_text("check:\n\t@true\n")
    agent.tool_registry.register(
        "pending_network",
        lambda request: executed.append(str(request.args.get("n")))
        or ToolResult.success({"output": request.name}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
        availability=lambda: health["state"],
    )
    agent.response_preferences = ResponsePreferences("technical", "PRIVATE")
    preset = AutoPresetRunner(agent, workspace_root=tmp_path)
    try:
        with pytest.raises(ApprovalRequired):
            skill = SkillIndex.load_default(dev_mode=False).resolve("workspace-files")
            preset.run("use the network", skill_resolution=skill)

        assert "pending_network" in seen_tools[0]
        # The backend loses its qualification while the user is deciding.
        health["state"] = ToolAvailability.UNAVAILABLE

        run_id = agent.last_auto_state["run_id"]
        agent.set_session_context("auto-session", {"NETWORK_RISK"})
        preset.resume(run_id)

        assert executed == ["1", "2"]
        assert "pending_network" not in seen_tools[-1]
    finally:
        agent.close()
        asyncio.set_event_loop(asyncio.new_event_loop())


def test_runtime_loss_requalifies_the_list_for_the_next_model_request() -> None:
    """E04-T04 §9: a proven loss mid-run shrinks the list, not just new runs.

    The loop holds the list it was given. Without a refresh hook a tool that
    just answered ``sandbox_execution_unavailable`` stays advertised, so the
    model keeps planning on a capability the backend already denied.
    """
    from core.approval_policy import ApprovalContext
    from core.tool_gateway import ToolGateway
    from core.tool_loop import AgentToolLoop, _availability_lost

    health = {"state": ToolAvailability.AVAILABLE}
    seen: list[list[str]] = []

    def handler(request: ToolRequest) -> ToolResult:
        health["state"] = ToolAvailability.UNAVAILABLE  # the backend just died
        return ToolResult.failure(
            "Запуск недоступен",
            meta={"reason_code": "sandbox_execution_unavailable", "execution_started": False},
        )

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        handler,
        enabled=True,
        capability="exec",
        availability=lambda: health["state"],
    )
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    gateway = ToolGateway(registry, approval_context=ApprovalContext(False, "s1", set()))

    class _ToolCallingBrain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            seen.append([getattr(spec, "name", "") for spec in tools or []])
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="run",
                    tool_calls=[
                        ToolCall(id="run-1", name="workspace_run", arguments={"path": "x.py"})
                    ],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    initial = registry.list_tool_specs(policy=policy)
    AgentToolLoop(max_iterations=3).run(
        brain=_ToolCallingBrain(),
        gateway=gateway,
        messages=[LLMMessage(role="user", content="go")],
        tools=initial,
        tool_specs_provider=lambda: registry.list_tool_specs(policy=policy),
    )

    assert "workspace_run" in seen[0]
    assert "workspace_run" not in seen[1]
    # Negative control: only a typed pre-launch refusal is a proven loss.
    assert (
        _availability_lost(
            ToolResult.failure("x", meta={"reason_code": "sandbox_execution_unavailable"})
        )
        is False
    )
    assert _availability_lost(ToolResult.failure("x", meta={"execution_started": False})) is False
    # A dead staging helper refuses before the run under its own code.
    assert (
        _availability_lost(
            ToolResult.failure(
                "x", meta={"reason_code": "workspace_unavailable", "execution_started": False}
            )
        )
        is True
    )


def test_loss_in_a_batch_does_not_reject_the_rest_of_the_batch() -> None:
    """Codex P2: refresh the list, not the allowlist of the current batch.

    Both calls came from one model response. Shrinking the allowlist inside
    the batch would answer the second call with MODEL_TOOL_NOT_EXPOSED and
    abort the run as a policy denial instead of letting the model adapt.
    """
    from core.approval_policy import ApprovalContext
    from core.tool_gateway import ToolGateway
    from core.tool_loop import AgentToolLoop

    seen: list[list[str]] = []
    dispatched: list[str] = []
    health = {"state": ToolAvailability.AVAILABLE}

    def handler(request: ToolRequest) -> ToolResult:
        dispatched.append(str(request.args.get("path", "")))
        health["state"] = ToolAvailability.UNAVAILABLE
        return ToolResult.failure(
            "Запуск недоступен",
            meta={"reason_code": "sandbox_execution_unavailable", "execution_started": False},
        )

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        handler,
        enabled=True,
        capability="exec",
        availability=lambda: health["state"],
    )
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    gateway = ToolGateway(registry, approval_context=ApprovalContext(False, "s1", set()))

    class _BatchBrain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            seen.append([getattr(spec, "name", "") for spec in tools or []])
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="run both",
                    tool_calls=[
                        ToolCall(id="run-1", name="workspace_run", arguments={"path": "a.py"}),
                        ToolCall(id="run-2", name="workspace_run", arguments={"path": "b.py"}),
                    ],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    result = AgentToolLoop(max_iterations=3).run(
        brain=_BatchBrain(),
        gateway=gateway,
        messages=[LLMMessage(role="user", content="go")],
        tools=registry.list_tool_specs(policy=policy),
        tool_specs_provider=lambda: registry.list_tool_specs(policy=policy),
    )

    assert dispatched == ["a.py", "b.py"]
    assert result.error is None
    assert "workspace_run" not in seen[-1]


def test_a_restored_batch_that_pauses_again_keeps_its_original_catalog() -> None:
    """Codex P2: two approvals in one batch must not lose the catalog.

    The first call proves the backend is gone (the list narrows), the second
    pauses for approval. The saved continuation must record the catalog the
    batch was generated with, or the rest of the batch is rejected after the
    next resume.
    """
    from core.approval_policy import ApprovalPrompt, ApprovalRequest, ApprovalRequired
    from core.tool_loop import AgentToolLoop

    health = {"state": ToolAvailability.AVAILABLE}

    def unavailable(request: ToolRequest) -> ToolResult:
        health["state"] = ToolAvailability.UNAVAILABLE
        return ToolResult.failure(
            "Запуск недоступен",
            meta={"reason_code": "sandbox_execution_unavailable", "execution_started": False},
        )

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        unavailable,
        enabled=True,
        capability="exec",
        availability=lambda: health["state"],
    )
    registry.register(
        "net_lookup",
        lambda request: ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Network read",
        parameters_schema={"type": "object"},
    )
    policy = RunPolicy(mode="auto", execution_target="sandbox")

    class _PausingGateway:
        """Real dispatch for the exec call, an approval pause for the read."""

        run_policy = policy

        def call(self, request: ToolRequest, **_kwargs: object) -> ToolResult:
            if request.name == "net_lookup":
                raise ApprovalRequired(
                    ApprovalRequest(
                        category="NETWORK_RISK",
                        required_categories=["NETWORK_RISK"],
                        prompt=ApprovalPrompt(
                            what="lookup", why="test", risk="network", changes=[]
                        ),
                        tool="net_lookup",
                        details={},
                        session_id="s1",
                    )
                )
            return unavailable(request)

    class _TwoStepBrain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="both",
                    tool_calls=[
                        ToolCall(id="run-1", name="workspace_run", arguments={"path": "a.py"}),
                        ToolCall(id="net-1", name="net_lookup", arguments={"q": "x"}),
                    ],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    with pytest.raises(ApprovalRequired) as paused:
        AgentToolLoop(max_iterations=3).run(
            brain=_TwoStepBrain(),
            gateway=_PausingGateway(),
            messages=[LLMMessage(role="user", content="go")],
            tools=registry.list_tool_specs(policy=policy),
            tool_specs_provider=lambda: registry.list_tool_specs(policy=policy),
        )

    recorded = {spec.name for spec in paused.value.continuation.tools}
    assert {"workspace_run", "net_lookup"} <= recorded


def test_chat_catalog_keeps_the_chat_exposed_filter(tmp_path: Path) -> None:
    """The chat resume uses this catalog: it must stay the Chat one.

    Passing the run catalog on resume widened the list to every model tool,
    including read tools that are not chat_exposed.
    """
    agent = _agent(tmp_path)
    exposed = "workspace_search"
    assert agent.tool_registry.get_descriptor(exposed) is not None
    agent.tool_registry.register(
        "workspace_read",
        lambda request: ToolResult.success({"output": ""}),
        enabled=True,
        capability="read",
        description="Read a file",
        parameters_schema={"type": "object"},
        chat_exposed=False,
    )

    names = {spec.name for spec in agent._chat_read_tool_specs()}  # noqa: SLF001

    assert exposed in names
    assert "workspace_read" not in names


def test_pool_blocked_principal_hides_the_tool_while_health_is_green(tmp_path: Path) -> None:
    """DOT P2 (a): a retained stage blocks the principal, not the backend.

    The helper and the profile are healthy, so the generic probe says
    ``available``; the next ``prepare`` for this principal still refuses. The
    listing must follow the principal, not only the environment.
    """
    backend = _qualified_backend(tmp_path, blocked_principals=frozenset({"alice"}))
    assert backend.python_availability() is ToolAvailability.AVAILABLE
    assert backend.python_availability(principal_id="alice") is ToolAvailability.UNAVAILABLE
    assert backend.python_availability(principal_id="bob") is ToolAvailability.AVAILABLE


def test_agent_hides_workspace_run_when_its_principal_holds_a_retained_stage(
    tmp_path: Path,
) -> None:
    """The model never sees a tool that would be refused by retained staging."""
    agent = _agent(tmp_path)
    agent._python_backend = _qualified_backend(  # noqa: SLF001
        tmp_path, blocked_principals=frozenset({agent.user_id})
    )

    names = {spec.name for spec in agent.tool_registry.list_tool_specs()}
    assert "workspace_run" not in names

    # Negative control: the same healthy backend publishes for another principal.
    assert agent._python_backend.python_availability(principal_id="someone-else") is (  # noqa: SLF001
        ToolAvailability.AVAILABLE
    )


class _PausingGateway:
    """Gateway that pauses the named tools once each and dispatches the rest."""

    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        paused: dict[str, int] | None = None,
        results: dict[str, ToolResult] | None = None,
        policy: RunPolicy | None = None,
    ) -> None:
        from core.approval_policy import ApprovalPrompt, ApprovalRequest

        self.run_policy = policy
        # Non-paused calls go through the real handler, so a handler that
        # flips its own health really narrows the next listing.
        self._registry = registry
        self.dispatched: list[str] = []
        self._paused = dict(paused or {})
        self._results = results or {}
        self._prompt = ApprovalPrompt(what="x", why="test", risk="test", changes=[])
        self._request_cls = ApprovalRequest

    def _approval(self, tool: str) -> object:
        from core.approval_policy import ApprovalRequired

        return ApprovalRequired(
            self._request_cls(
                category="NETWORK_RISK",
                required_categories=["NETWORK_RISK"],
                prompt=self._prompt,
                tool=tool,
                details={},
                session_id="s1",
            )
        )

    def call(self, request: ToolRequest, **_kwargs: object) -> ToolResult:
        self.dispatched.append(request.name)
        remaining = self._paused.get(request.name, 0)
        if remaining:
            self._paused[request.name] = remaining - 1
            raise self._approval(request.name)
        if request.name in self._results:
            return self._results[request.name]
        descriptor = self._registry.get_descriptor(request.name) if self._registry else None
        if descriptor is not None:
            return descriptor.handler(request)
        return ToolResult.success({"output": request.name})

    def call_approved_once(self, request: ToolRequest, _pause: object) -> ToolResult:
        self.dispatched.append(request.name + ":approved")
        return self._results.get(request.name, ToolResult.success({"output": request.name}))


def test_two_pauses_in_one_batch_keep_the_original_catalog() -> None:
    """DOT P2 (b): a second pause must not record the narrowed list.

    The batch is [exec, gate1, gate2, tail]. ``exec`` proves the backend is
    gone, ``gate1`` and ``gate2`` pause one after another. Both continuations
    must carry the catalog the model was given, or ``tail`` is rejected as
    not-exposed after the second resume.
    """
    from core.tool_loop import AgentToolLoop

    health = {"state": ToolAvailability.AVAILABLE}

    def exec_handler(request: ToolRequest) -> ToolResult:
        health["state"] = ToolAvailability.UNAVAILABLE
        return ToolResult.failure(
            "Запуск недоступен",
            meta={"reason_code": "sandbox_execution_unavailable", "execution_started": False},
        )

    registry = ToolRegistry()
    registry.register(
        "exec_tool",
        exec_handler,
        enabled=True,
        capability="exec",
        availability=lambda: health["state"],
    )
    for name in ("gate1", "gate2", "tail"):
        registry.register(
            name,
            lambda request: ToolResult.success({"output": request.name}),
            enabled=True,
            capability="read",
            description="read",
            parameters_schema={"type": "object"},
        )
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    gateway = _PausingGateway(registry=registry, paused={"gate1": 1, "gate2": 1}, policy=policy)
    batch = [
        ToolCall(id="exec", name="exec_tool", arguments={"path": "a.py"}),
        ToolCall(id="g1", name="gate1", arguments={}),
        ToolCall(id="g2", name="gate2", arguments={}),
        ToolCall(id="t", name="tail", arguments={}),
    ]

    class _Brain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            self.calls += 1
            if self.calls == 1:
                return LLMResult(usage=LLMUsage(0, 0, 0), text="batch", tool_calls=batch)
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    from core.approval_policy import ApprovalRequired

    provider = lambda: registry.list_tool_specs(policy=policy)  # noqa: E731
    loop = AgentToolLoop(max_iterations=3)
    # One brain across the three entries: only the first request emits the batch.
    brain = _Brain()

    with pytest.raises(ApprovalRequired) as first:
        loop.run(
            brain=brain,
            gateway=gateway,
            messages=[LLMMessage(role="user", content="go")],
            tools=provider(),
            tool_specs_provider=provider,
        )
    assert {spec.name for spec in first.value.continuation.tools} == {
        "exec_tool",
        "gate1",
        "gate2",
        "tail",
    }

    # The listing really narrowed before the second pause: the mechanism under
    # test is a difference between the batch catalog and the fresh one.
    assert "exec_tool" not in {spec.name for spec in provider()}

    with pytest.raises(ApprovalRequired) as second:
        loop.run(
            brain=brain,
            gateway=gateway,
            messages=[],
            tools=provider(),
            continuation=first.value.continuation,
            tool_specs_provider=provider,
        )
    assert {spec.name for spec in second.value.continuation.tools} == {
        "exec_tool",
        "gate1",
        "gate2",
        "tail",
    }

    result = loop.run(
        brain=brain,
        gateway=gateway,
        messages=[],
        tools=provider(),
        continuation=second.value.continuation,
        tool_specs_provider=provider,
    )
    assert gateway.dispatched[-1] == "tail"
    assert result.error is None


def test_restored_batch_keeps_its_allowlist_and_generates_with_the_fresh_list() -> None:
    """DOT P2 (c): two different lists on the first resumed pass.

    The pending batch was generated while the tool was published, so its
    allowlist comes from ``continuation.tools``; the next model request is
    generated with the list qualified now.
    """
    from core.approval_policy import ApprovalPrompt, ApprovalRequest
    from core.tool_loop import AgentToolLoop, ToolLoopContinuation

    health = {"state": ToolAvailability.AVAILABLE}

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        lambda request: ToolResult.success({"output": "ran"}),
        enabled=True,
        capability="exec",
        availability=lambda: health["state"],
    )
    registry.register(
        "net_lookup",
        lambda request: ToolResult.success({"output": "ok"}),
        enabled=True,
        capability="read",
        description="read",
        parameters_schema={"type": "object"},
    )
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    old_catalog = registry.list_tool_specs(policy=policy)
    assert {"workspace_run", "net_lookup"} <= {spec.name for spec in old_catalog}

    health["state"] = ToolAvailability.UNAVAILABLE
    fresh_catalog = registry.list_tool_specs(policy=policy)
    assert "workspace_run" not in {spec.name for spec in fresh_catalog}

    seen: list[list[str]] = []

    class _Brain(Brain):
        supports_native_tools = True

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            seen.append([getattr(spec, "name", "") for spec in tools or []])
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    continuation = ToolLoopContinuation(
        history=[LLMMessage(role="user", content="go")],
        executed=[],
        pending_calls=[
            ToolCall(id="n1", name="net_lookup", arguments={}),
            ToolCall(id="w1", name="workspace_run", arguments={"path": "a.py"}),
        ],
        approval=ApprovalRequest(
            category="NETWORK_RISK",
            required_categories=["NETWORK_RISK"],
            prompt=ApprovalPrompt(what="x", why="test", risk="test", changes=[]),
            tool="net_lookup",
            details={},
            session_id="s1",
        ),
        text="",
        iteration=1,
        max_iterations=3,
        tools=old_catalog,
        config=None,
    )
    gateway = _PausingGateway(policy=policy)

    result = AgentToolLoop(max_iterations=3).run(
        brain=_Brain(),
        gateway=gateway,
        messages=[],
        tools=fresh_catalog,
        continuation=continuation,
        tool_specs_provider=lambda: registry.list_tool_specs(policy=policy),
    )

    assert gateway.dispatched == ["net_lookup:approved", "workspace_run"]
    assert result.error is None
    assert "workspace_run" not in seen[0]


def _resume_over_hidden_batch(
    *,
    stored: dict[str, tuple[str, str, bool]],
    fresh: dict[str, tuple[str, str, bool]],
    pending: str = "workspace_run",
    second_call: bool = False,
) -> object:
    """Resume a batch over a backend that is unhealthy now.

    ``continuation.tools`` is the list of the restored batch. The hidden tool is
    not in it, so a restored call for that tool hits the refusal path.
    """
    from core.tool_gateway import ToolGateway as _Gateway
    from core.tool_loop import AgentToolLoop as _Loop
    from core.tool_loop import ToolLoopContinuation as _Continuation
    from core.user_auth import UserAuthRequest as _UserAuth

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        _ok,
        capability="exec",
        availability=lambda: ToolAvailability.UNAVAILABLE,
    )
    registry.register("net_lookup", _ok, capability="read")
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    fresh_catalog = registry.list_tool_specs(policy=policy)
    assert "workspace_run" not in {spec.name for spec in fresh_catalog}

    class _Brain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            del messages, config, tools
            self.calls += 1
            # The restored batch does not generate; this is the next request.
            if second_call and self.calls == 1:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="",
                    tool_calls=[ToolCall(id="w2", name="workspace_run", arguments={})],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    continuation = _Continuation(
        history=[LLMMessage(role="user", content="go")],
        executed=[],
        pending_calls=[ToolCall(id="w1", name=pending, arguments={"path": "a.py"})],
        approval=_UserAuth(
            attempt_id="a1",
            tool=pending,
            page_id="p1",
            url="https://example.test/",
            title="login",
            window_ready_monotonic=0.0,
            session_id="s1",
        ),
        text="",
        iteration=1,
        max_iterations=3,
        tools=fresh_catalog,
        config=None,
        hidden_tools=dict(stored),
    )
    return _Loop(max_iterations=3).run(
        brain=_Brain(),
        gateway=_Gateway(registry, run_policy=policy),
        messages=[],
        tools=fresh_catalog,
        continuation=continuation,
        hidden_tools=fresh,
    )


def test_a_new_pause_keeps_the_reasons_of_its_own_batch() -> None:
    """A real pause stores the map of the list it was generated with."""
    from core.approval_policy import ApprovalContext, ApprovalRequired
    from core.tool_gateway import ToolGateway as _Gateway
    from core.tool_loop import AgentToolLoop as _Loop

    registry = ToolRegistry()
    registry.register(
        "workspace_run",
        _ok,
        capability="exec",
        availability=lambda: ToolAvailability.UNAVAILABLE,
    )
    registry.register("net_ping", _ok, capability="read", risk_classes=["network"])
    policy = RunPolicy(mode="auto", execution_target="sandbox")
    catalog = registry.list_tool_specs(policy=policy)
    hidden = {
        "workspace_run": (
            "sandbox_execution_unavailable",
            "Среда недоступна при выдаче этого списка.",
            False,
        )
    }

    class _Brain(Brain):
        supports_native_tools = True

        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            messages: list[LLMMessage],
            config: ModelConfig | None = None,
            tools: list[object] | None = None,
        ) -> LLMResult:
            del messages, config, tools
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    usage=LLMUsage(0, 0, 0),
                    text="",
                    tool_calls=[
                        ToolCall(id="p1", name="net_ping", arguments={}),
                        ToolCall(id="w1", name="workspace_run", arguments={"path": "a.py"}),
                    ],
                )
            return LLMResult(usage=LLMUsage(0, 0, 0), text="done")

    def _gateway() -> object:
        return _Gateway(
            registry,
            approval_context=ApprovalContext(
                safe_mode=True, session_id="session", approved_categories=set()
            ),
            run_policy=policy,
        )

    with pytest.raises(ApprovalRequired) as paused:
        _Loop(max_iterations=3).run(
            brain=_Brain(),
            gateway=_gateway(),
            messages=[],
            tools=catalog,
            hidden_tools=hidden,
        )

    continuation = paused.value.continuation
    assert continuation is not None
    assert continuation.hidden_tools == hidden

    # The environment is now "degraded" in the fresh map; the restored batch
    # must still answer from the map it was generated with.
    fresh = {
        "workspace_run": (
            "sandbox_execution_unavailable",
            "Среда деградировала после выдачи списка.",
            False,
        )
    }
    result = _Loop(max_iterations=3).run(
        brain=_Brain(),
        gateway=_gateway(),
        messages=[],
        tools=catalog,
        continuation=continuation,
        hidden_tools=fresh,
    )

    refusal = result.tool_calls[-1].result
    assert refusal.ok is False
    assert refusal.meta["reason_code"] == "sandbox_execution_unavailable"
    assert "при выдаче этого списка" in (refusal.error or "")
    assert "деградировала" not in (refusal.error or "")


def test_a_snapshot_refusal_is_not_a_new_proof_of_loss() -> None:
    """DOT P2 on #345: an answer from the list never re-reads the catalog."""
    from core.tool_loop import _availability_lost

    refusal = ToolResult.failure(
        "TOOL_UNAVAILABLE: hidden.",
        meta={
            "policy_reason": "model_tool_not_exposed",
            "reason_code": "sandbox_execution_unavailable",
            "execution_started": False,
            "execution_review_required": False,
            "source": "tool_list_snapshot",
        },
    )

    assert _availability_lost(refusal) is False
    assert (
        _availability_lost(
            ToolResult.failure(
                "unavailable",
                meta={
                    "reason_code": "sandbox_execution_unavailable",
                    "execution_started": False,
                },
            )
        )
        is True
    )


def test_a_resumed_batch_without_its_snapshot_stays_generic() -> None:
    """No stored reason: do not explain the batch with a later state."""
    result = _resume_over_hidden_batch(
        stored={},
        fresh={
            "workspace_run": (
                "sandbox_execution_unavailable",
                "Среда деградировала после выдачи списка.",
                False,
            )
        },
    )

    refusal = result.tool_calls[0].result
    assert refusal.ok is False
    assert "MODEL_TOOL_NOT_EXPOSED" in (refusal.error or "")
    assert "деградировала" not in (refusal.error or "")
    assert refusal.meta is None or "reason_code" not in refusal.meta


def test_a_resumed_batch_answers_from_its_own_snapshot() -> None:
    result = _resume_over_hidden_batch(
        stored={
            "workspace_run": (
                "sandbox_execution_unverified",
                "Проба при выдаче этого списка не дала ответа.",
                False,
            )
        },
        fresh={
            "workspace_run": (
                "sandbox_execution_unavailable",
                "Среда деградировала после выдачи списка.",
                False,
            )
        },
    )

    refusal = result.tool_calls[0].result
    assert refusal.ok is False
    assert refusal.meta["reason_code"] == "sandbox_execution_unverified"
    assert "не дала ответа" in (refusal.error or "")


def test_the_next_model_request_after_resume_uses_the_fresh_reasons() -> None:
    result = _resume_over_hidden_batch(
        stored={},
        fresh={
            "workspace_run": (
                "sandbox_execution_unavailable",
                "Среда недоступна на момент нового запроса.",
                False,
            )
        },
        pending="net_lookup",
        second_call=True,
    )

    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].result.ok is True
    fresh_refusal = result.tool_calls[-1].result
    assert fresh_refusal.ok is False
    assert fresh_refusal.meta["reason_code"] == "sandbox_execution_unavailable"
    assert "на момент нового запроса" in (fresh_refusal.error or "")


def test_real_pool_answers_the_retained_question_from_its_slots(tmp_path: Path) -> None:
    """Codex P1: the blocked check is the pool's own scan, not a lambda.

    ``prepare`` finds a retained stage by the ``operation-<sha256(principal)>-``
    prefix in its slots; the read-only question must read the same place.
    """
    import hashlib
    from types import SimpleNamespace

    from core.rootless_staging import RootlessStagePool, StagingLimits
    from shared.workspace_binding import WorkspaceUnavailable

    pool = RootlessStagePool(SimpleNamespace(state_root=tmp_path), StagingLimits(4096, 32, 1))
    slot = tmp_path / "slot-a"
    slot.mkdir()
    pool._slots = ((slot, (0, 0)),)  # noqa: SLF001 - the slots are the subject here
    prefix = "operation-" + hashlib.sha256(b"alice").hexdigest() + "-"

    assert pool.principal_blocked("alice") is False
    assert pool.principal_blocked("bob") is False

    (slot / (prefix + "retained")).mkdir()
    assert pool.principal_blocked("alice") is True
    assert pool.principal_blocked("bob") is False

    closed_slot = tmp_path / "slot-closed"
    closed_slot.mkdir(mode=0o000)
    pool._slots = ((closed_slot, (0, 0)),)  # noqa: SLF001
    try:
        with pytest.raises(WorkspaceUnavailable, match="unreadable"):
            pool.principal_blocked("alice")
    finally:
        closed_slot.chmod(0o700)
