from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from core.approval_policy import ApprovalContext
from core.desktop_security import DesktopPathSecurity
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
from core.mwv.verifier_runtime import VerifierRuntime
from core.plan_execute import (
    PlanExecutionBindingError,
    PlanLoopApprovalPending,
    PlanLoopCheckpoints,
    PlanLoopContinuationUnavailable,
    StepVerificationHook,
    execute_approved_plan,
    resume_approved_plan,
    validate_approved_plan,
)
from core.postcondition_binding import make_step_verification_hook
from core.postconditions import (
    FileAbsentParams,
    FileContentMatchesParams,
    FileExistsParams,
    Postcondition,
    PostconditionKind,
)
from core.run_contract import build_run_spec
from core.run_outcome import PostconditionCheck, TerminalReason, Verification, VerificationOutcome
from core.tool_gateway import ToolGateway
from llm.types import LLMResult, ToolCall
from server.http.common.workflow_state import plan_hash_payload
from shared.models import JSONValue, ToolResult
from tools.postcondition_readers import DesktopPostconditionReader
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import ReadFileTool, WriteFileTool


class ScriptedBrain:
    """Brain, выдающий заранее заданные вызовы, затем финальный текст."""

    def __init__(self, calls: list[tuple[str, dict[str, JSONValue]]]) -> None:
        self._calls = list(calls)
        self.generate_calls = 0

    def generate(self, messages, config=None, tools=None):
        del messages, config, tools
        self.generate_calls += 1
        if self._calls:
            name, args = self._calls.pop(0)
            return LLMResult(
                text="",
                tool_calls=[
                    ToolCall(
                        id=f"call-{self.generate_calls}",
                        name=name,
                        arguments=dict(args),
                    )
                ],
            )
        return LLMResult(text="Готово")


class ToggleBrain:
    """Brain для resume-теста: сначала утверждённый вызов, потом ошибка."""

    def __init__(self, call: tuple[str, dict[str, JSONValue]]) -> None:
        self._call = call
        self.fail_generate = False
        self.generate_calls = 0

    def generate(self, messages, config=None, tools=None):
        del messages, config, tools
        self.generate_calls += 1
        if self.fail_generate:
            raise RuntimeError("provider boom")
        name, args = self._call
        return LLMResult(
            text="",
            tool_calls=[
                ToolCall(
                    id=f"call-{self.generate_calls}",
                    name=name,
                    arguments=dict(args),
                )
            ],
        )


class FakePlanAgent:
    """Минимальный агент для executor: тот же ToolGateway-путь, что у Agent."""

    def __init__(
        self,
        *,
        brain: ScriptedBrain,
        tools: list[tuple[str, object, str, list[str]]] | None = None,
    ) -> None:
        self.tool_registry = ToolRegistry()
        self.main_config = None
        self._brain = brain
        self.runtime_mode = "ask"
        self.runtime_active_plan: dict[str, JSONValue] | None = None
        self.runtime_active_task: dict[str, JSONValue] | None = None
        self.runtime_auto_state: dict[str, JSONValue] | None = None
        self.runtime_plan_guard_enabled = False
        # Как в UI runner при профиле sandbox: safe_mode включён.
        self.tools_enabled: dict[str, bool] = {"safe_mode": True}
        self._approved_categories: set[str] = set()
        # E04-T02: workspace file tools are fail-closed without a binding,
        # so the fake agent owns a real managed workspace. The default
        # session is "s1" (every set_session_context call in this file
        # uses it); the default access is built for the current session
        # in _default_workspace_access. Tests that need an exact root
        # assign agent._workspace_access / runtime_workspace_root
        # explicitly instead.
        self._session_id: str | None = "s1"
        self._managed_tmp = tempfile.TemporaryDirectory(prefix="plan-workspace-")
        _managed_parent = Path(self._managed_tmp.name) / "managed"
        _managed_parent.mkdir(mode=0o700)
        self._managed_workspace = ManagedWorkspace.create(_managed_parent, principal_id="owner")
        self.runtime_workspace_root: str | None = str(self._managed_workspace.root)
        self._default_access: WorkspaceAccess | None = None
        self.recorded_specs = []
        for name, handler, capability, risk_classes in tools or []:
            self.tool_registry.register(
                name,
                handler,  # type: ignore[arg-type]
                capability=capability,
                risk_classes=risk_classes,
                description=f"test tool {name}",
                parameters_schema={"type": "object"},
            )

    def set_session_context(self, session_id, approved_categories) -> None:
        self._session_id = session_id
        self._approved_categories = set(approved_categories)

    def set_runtime_state(
        self,
        *,
        mode,
        active_plan=None,
        active_task=None,
        auto_state=None,
        enforce_plan_guard=False,
    ) -> None:
        self.runtime_mode = mode
        self.runtime_active_plan = active_plan
        self.runtime_active_task = active_task
        self.runtime_auto_state = auto_state
        self.runtime_plan_guard_enabled = enforce_plan_guard

    def _default_workspace_access(self) -> WorkspaceAccess:
        # The binding session must match the approval session, so the
        # default access is (re)built for the current session.
        session = self._session_id or "s1"
        if self._default_access is None or self._default_access.session_id != session:
            self._default_access = WorkspaceAccess(self._managed_workspace, "owner", session)
        return self._default_access

    def _build_tool_gateway(self, *, budget=None):
        spec = build_run_spec(
            mode=self.runtime_mode,
            active_plan=self.runtime_active_plan,
            active_task=self.runtime_active_task,
            enforce_plan_guard=self.runtime_plan_guard_enabled,
            budget=budget,
        )
        self.recorded_specs.append(spec)
        return ToolGateway(
            self.tool_registry,
            approval_context=ApprovalContext(
                safe_mode=bool(self.tools_enabled.get("safe_mode", False)),
                session_id=self._session_id,
                approved_categories=set(self._approved_categories),
                execution_target="sandbox",
            ),
            workspace_access=getattr(self, "_workspace_access", None)
            or self._default_workspace_access(),
            run_policy=spec.policy,
        )

    def _get_main_brain(self):
        return self._brain


def _step(
    step_id: str,
    tool: str,
    args: dict[str, JSONValue],
    *,
    description: str = "Проверить",
) -> dict[str, JSONValue]:
    return {
        "step_id": step_id,
        "title": f"Шаг {step_id}",
        "description": description,
        "allowed_tool_kinds": [tool],
        "inputs": {"operation": tool, "tool_args": dict(args)},
        "expected_outputs": [],
        "acceptance_checks": [],
        "status": "todo",
        "evidence": None,
    }


def _approved_plan(
    steps: list[dict[str, JSONValue]],
    *,
    plan_id: str = "plan-1",
    revision: int = 1,
) -> tuple[dict[str, JSONValue], dict[str, JSONValue]]:
    plan: dict[str, JSONValue] = {
        "plan_id": plan_id,
        "goal": "Тестовый план",
        "status": "approved",
        "plan_revision": revision,
        "steps": steps,
    }
    plan["plan_hash"] = plan_hash_payload(plan)
    task: dict[str, JSONValue] = {
        "plan_id": plan_id,
        "plan_hash": plan["plan_hash"],
        "task_id": "task-1",
        "status": "running",
        # Ревизия в реальном task не на верхнем уровне, а в контексте
        # task_packet, скомпилированного из плана при execute.
        "task_packet": {
            "context": {
                "plan_id": plan_id,
                "plan_revision": revision,
                "source": "plan_execute",
            },
        },
    }
    return plan, task


def _read_agent(*, brain: ScriptedBrain) -> tuple[FakePlanAgent, list]:
    calls: list = []

    def workspace_list(request):
        calls.append(request)
        return ToolResult.success({"files": ["a.py"]})

    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_list", workspace_list, "read", [])],
    )
    return agent, calls


def test_execute_approved_plan_runs_read_step_through_canonical_loop() -> None:
    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent, calls = _read_agent(brain=brain)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert result.outcome.is_full_done is True
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.verification.outcome is VerificationOutcome.NOT_APPLICABLE
    assert len(result.steps) == 1
    assert result.steps[0].status == "done"
    assert result.tool_calls_used == 1
    assert len(calls) == 1
    assert calls[0].name == "workspace_list"
    assert calls[0].args == {"path": "."}
    # Тот же gateway-путь, что прямой execute: intent=execute, mode=act, guard on.
    assert agent.recorded_specs
    spec = agent.recorded_specs[-1]
    assert spec.intent == "execute"
    assert spec.target == "sandbox"
    assert spec.policy.mode == "act"
    assert spec.policy.enforce_plan_guard is True
    assert agent.runtime_active_task is not None
    assert agent.runtime_active_task.get("current_step_id") == "step-1"


def test_execute_approved_plan_gateway_matches_direct_execute() -> None:
    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent, _ = _read_agent(brain=brain)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])

    execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    plan_spec = agent.recorded_specs[-1]
    # Прямой execute с тем же runtime state строит ту же политику.
    agent.set_runtime_state(
        mode="act",
        active_plan=plan,
        active_task={
            "plan_id": plan.get("plan_id"),
            "plan_hash": plan.get("plan_hash"),
            "current_step_id": "step-1",
        },
        enforce_plan_guard=True,
    )
    agent._build_tool_gateway()
    direct_spec = agent.recorded_specs[-1]
    assert direct_spec.intent == plan_spec.intent == "execute"
    assert direct_spec.policy == plan_spec.policy


def test_tampered_plan_hash_rejected() -> None:
    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent, calls = _read_agent(brain=brain)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])
    plan["steps"][0]["description"] = "Подменённое описание"

    with pytest.raises(PlanExecutionBindingError, match="plan_hash"):
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=PlanLoopCheckpoints(),
        )
    assert calls == []


def test_plan_revision_growth_after_compile_is_allowed() -> None:
    # Ревизия — CAS-счётчик: она растёт при каждом обновлении статуса
    # шага, поэтому пакет, скомпилированный из более старой ревизии, —
    # норма, а не подмена. Подмена ловится хешем и пакетом из будущего.
    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent, calls = _read_agent(brain=brain)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])
    plan["plan_revision"] = 2

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )
    assert result.outcome.is_full_done is True
    assert len(calls) == 1


def test_tampered_packet_revision_rejected() -> None:
    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent, calls = _read_agent(brain=brain)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])
    packet = task["task_packet"]
    assert isinstance(packet, dict)
    context = packet["context"]
    assert isinstance(context, dict)
    context["plan_revision"] = 2

    with pytest.raises(PlanExecutionBindingError, match="plan_binding_mismatch"):
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=PlanLoopCheckpoints(),
        )
    assert calls == []


def test_tampered_task_hash_rejected_by_validate() -> None:
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])
    task["plan_hash"] = "0" * 64

    with pytest.raises(PlanExecutionBindingError, match="plan_binding_mismatch"):
        validate_approved_plan(plan=plan, task=task, plan_hash_fn=plan_hash_payload)


def test_tool_outside_step_is_blocked_by_plan_guard() -> None:
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "x.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[
            ("workspace_list", lambda request: ToolResult.success({}), "read", []),
            ("workspace_write", workspace_write, "write", []),
        ],
    )
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert result.outcome.is_full_done is False
    # tool_policy_denied мапится outcome-модулем в ABORTED, а не FAILED.
    assert result.outcome.terminal_reason is TerminalReason.ABORTED
    assert result.steps[0].status == "failed"
    assert write_calls == []


def test_approval_pause_and_resume() -> None:
    net_calls: list = []

    def net_read(request):
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    brain = ScriptedBrain([("net_read", {"index": 1})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("net_read", net_read, "read", ["network"])],
    )
    plan, task = _approved_plan([_step("step-1", "net_read", {"index": 1})])
    checkpoints = PlanLoopCheckpoints()
    # Runner выставляет session context до запуска (как run_plan_runner).
    agent.set_session_context("s1", set())

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    assert net_calls == []
    assert len(checkpoints) == 1
    checkpoint = excinfo.value.checkpoint
    assert checkpoints.peek(checkpoint.checkpoint_id) is checkpoint
    assert checkpoint.step_id == "step-1"

    # Runner одобряет категорию (как approve_session) и продолжает с паузы.
    agent.set_session_context("s1", {"NETWORK_RISK"})
    taken = checkpoints.take(checkpoint.checkpoint_id)
    assert taken is checkpoint
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
    )

    assert result.outcome.is_full_done is True
    assert len(net_calls) == 1
    assert net_calls[0].args == {"index": 1}
    assert len(checkpoints) == 0


def test_pause_checkpoint_carries_criterion_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F2 (Codex round 3): the trusted criterion hash is fixed once at
    # run start and carried across resume in the checkpoint — a
    # Makefile planted mid-run (or replaced before a pause) never
    # becomes the criterion. The resumed run verifies against the
    # pinned hash, never the replaced file.
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
    from core.mwv.verifier_runtime import CANONICAL_CHECK_COMMAND
    from core.postconditions import CustomCommandParams
    from core.workspace_python_execution import (
        RootlessCommandExecutor,
        RootlessPythonExecutor,
    )
    from server.http.common.workflow_runtime import _plan_step_verification_hook
    from tests.test_postconditions import _FakeCommandExecutor

    net_calls: list = []

    def net_read(request):
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    brain = ScriptedBrain([("net_read", {"index": 1})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("net_read", net_read, "read", ["network"])],
    )
    # Qualified workspace executor + real managed workspace, so the
    # hook captures the criterion hash at run start.
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="owner")
    makefile = b"check:\n\ttrue\n"
    (workspace.root / "Makefile").write_bytes(makefile)
    pinned = hashlib.sha256(makefile).hexdigest()
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
        protected_paths=(parent,),
    )
    fake_cmd = _FakeCommandExecutor()
    monkeypatch.setattr(
        RootlessCommandExecutor,
        "from_python_executor",
        classmethod(lambda cls, executor: fake_cmd),
    )
    agent.desktop_security = security  # type: ignore[attr-defined]
    agent._workspace_access = WorkspaceAccess(workspace, "owner", "s-1", "env-1")  # type: ignore[attr-defined]
    agent._workspace_pool = SimpleNamespace(protected_root=parent)  # type: ignore[attr-defined]
    agent._workspace_executor = MagicMock(spec=RootlessPythonExecutor)  # type: ignore[attr-defined]
    agent.set_session_context("s1", set())

    step = _step("step-1", "net_read", {"index": 1})
    step["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.CUSTOM_COMMAND,
            params=CustomCommandParams(argv=tuple(CANONICAL_CHECK_COMMAND)),
            source="test",
        )
        .with_revision()
        .to_json()
    ]
    plan, task = _approved_plan([step])
    checkpoints = PlanLoopCheckpoints()
    hook = _plan_step_verification_hook(agent, principal_id="owner", session_id="s-1")
    assert hook is not None

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
            step_verification=hook,
        )
    assert net_calls == []
    checkpoint = excinfo.value.checkpoint
    assert checkpoint.verifier_criterion_sha256 == pinned
    assert checkpoint.verifier_criterion_rejected is False

    # The Makefile is replaced before the resume: the resumed run
    # must still verify against the pinned hash, never the new file.
    (workspace.root / "Makefile").write_bytes(b"check:\n\tfalse\n")
    agent.set_session_context("s1", {"NETWORK_RISK"})
    taken = checkpoints.take(checkpoint.checkpoint_id)
    assert taken is checkpoint
    # The runner rebuilds the hook from the stored hash (peek before
    # the hook build) instead of re-capturing from the workspace.
    resumed_hook = _plan_step_verification_hook(
        agent,
        principal_id="owner",
        session_id="s-1",
        criterion_sha256=taken.verifier_criterion_sha256,
        criterion_rejected=taken.verifier_criterion_rejected,
        capture_criterion=False,
    )
    assert resumed_hook is not None
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
        step_verification=resumed_hook,
    )
    assert result.outcome.is_full_done is True
    assert len(net_calls) == 1
    assert fake_cmd.calls == [(tuple(CANONICAL_CHECK_COMMAND), pinned)]


def test_pause_checkpoint_carries_verification_seconds_spent(tmp_path: Path) -> None:
    # F1 (Codex round 14): the spent verification budget travels in
    # the checkpoint next to the criterion hash (round 3) — a resumed
    # run restores it into the new hook instead of restarting the
    # 600 s budget at zero. The hook is built with a pre-seeded spent
    # value (the pre-pause hook's total); the pause itself happens on
    # the first step, before any verification runs.
    from types import SimpleNamespace

    from core.desktop_security import DesktopPathSecurity
    from server.http.common.workflow_runtime import _plan_step_verification_hook

    net_calls: list = []

    def net_read(request):  # type: ignore[no-untyped-def]
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    brain = ScriptedBrain([("net_read", {"index": 1})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("net_read", net_read, "read", ["network"])],
    )
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace_root = parent / "workspace-1"
    workspace_root.mkdir(parents=True)
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
        protected_paths=(parent,),
    )
    agent.desktop_security = security  # type: ignore[attr-defined]
    agent._workspace_access = SimpleNamespace(  # type: ignore[attr-defined]
        workspace=SimpleNamespace(root=workspace_root),
    )
    agent._workspace_pool = SimpleNamespace(protected_root=parent)  # type: ignore[attr-defined]
    agent.set_session_context("s1", set())

    step = _step("step-1", "net_read", {"index": 1})
    plan, task = _approved_plan([step])
    checkpoints = PlanLoopCheckpoints()
    hook = _plan_step_verification_hook(
        agent,
        principal_id="owner",
        session_id="s-1",
        verification_seconds_spent=7.5,
    )
    assert hook is not None
    assert getattr(hook, "verification_seconds_spent", None) == 7.5

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
            step_verification=hook,
        )
    assert net_calls == []
    checkpoint = excinfo.value.checkpoint
    assert checkpoint.verification_seconds_spent == 7.5


def test_resume_rejects_edited_plan_content() -> None:
    net_calls: list = []

    def net_read(request):
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    brain = ScriptedBrain([("net_read", {"index": 1})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("net_read", net_read, "read", ["network"])],
    )
    plan, task = _approved_plan([_step("step-1", "net_read", {"index": 1})])
    checkpoints = PlanLoopCheckpoints()

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    checkpoint = excinfo.value.checkpoint

    # План отредактирован после паузы: контент шага изменён, хеш
    # пересчитан, пакет перекомпилирован из новой ревизии.
    steps = plan["steps"]
    assert isinstance(steps, list)
    step = steps[0]
    assert isinstance(step, dict)
    step["description"] = "Проверить совсем другое"
    plan["plan_revision"] = 2
    plan["plan_hash"] = plan_hash_payload(plan)
    task["plan_hash"] = plan["plan_hash"]
    packet = task["task_packet"]
    assert isinstance(packet, dict)
    context = packet["context"]
    assert isinstance(context, dict)
    context["plan_revision"] = 2

    with pytest.raises(PlanLoopContinuationUnavailable):
        resume_approved_plan(
            agent=agent,
            checkpoint=checkpoint,
            plan=plan,
            task=task,
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    assert net_calls == []
    assert checkpoints.peek(checkpoint.checkpoint_id) is checkpoint


def test_write_step_without_postcondition_is_not_full_done() -> None:
    # E05: до postcondition-модели write-шаг не может дать DONE.
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "x.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "workspace_write", {"path": "x.txt"})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert len(write_calls) == 1
    assert result.steps[0].status == "done"
    assert result.outcome.is_full_done is False
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.verification.outcome is VerificationOutcome.UNKNOWN


def test_write_step_with_typed_postcondition_is_full_done(tmp_path) -> None:
    # E05-T01 group 11: the same write step with a typed file_exists
    # check (via the step_verification hook, the T02 seam) is full DONE.
    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "x.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "workspace_write", {"path": "x.txt"})])
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
    )
    reader = DesktopPostconditionReader(security)
    check = Postcondition(
        kind=PostconditionKind.FILE_EXISTS,
        params=FileExistsParams(path=str(target)),
        source="test",
    ).with_revision()

    def step_verification(step, loop_result):
        del step, loop_result
        return VerifierRuntime().verify_postconditions([check], reader)

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        step_verification=step_verification,
    )

    assert len(write_calls) == 1
    assert target.exists()
    assert result.steps[0].status == "done"
    assert result.outcome.is_full_done is True
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.verification.outcome is VerificationOutcome.PASSED


def test_failed_step_verification_is_preserved_in_plan_outcome() -> None:
    # Round-2 finding: a step check that disproves its postcondition
    # must survive plan-level aggregation — a confirmed mismatch is
    # FAILED, not UNKNOWN. The step keeps FAILED; the plan keeps it too.
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "x.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "workspace_write", {"path": "x.txt"})])

    def step_verification(step, loop_result):
        del step, loop_result
        return Verification(
            outcome=VerificationOutcome.FAILED,
            checks=(
                PostconditionCheck(
                    name="file_exists:x.txt", passed=False, detail="file does not exist"
                ),
            ),
            source="test",
        )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        step_verification=step_verification,
    )

    assert len(write_calls) == 1
    assert result.steps[0].status == "done"
    assert result.steps[0].outcome.verification.outcome is VerificationOutcome.FAILED
    assert result.outcome.is_full_done is False
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.verification.outcome is VerificationOutcome.FAILED
    assert "file_exists:x.txt" in [check.name for check in result.outcome.verification.checks]


# ---------------------------------------------------------------------------
# E05-T02: the real binding hook (suggested + expected).
# ---------------------------------------------------------------------------


def _t02_hook(agent: FakePlanAgent, tmp_path: Path) -> StepVerificationHook:
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
    )
    return make_step_verification_hook(
        reader=DesktopPostconditionReader(security),
        get_capability=agent.tool_registry.get_capability,
    )


def test_write_step_with_t02_hook_suggested_checks_is_full_done(tmp_path) -> None:
    # E05-T02 acceptance: the plan declares NO bar at all, yet the
    # step is full DONE — the binder suggests file_exists +
    # file_content_matches(exact) from the write call itself, and the
    # typed checker verifies them against real state.
    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok", "path": str(target)})

    brain = ScriptedBrain([("workspace_write", {"path": str(target), "content": "written"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": str(target), "content": "written"})]
    )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        step_verification=_t02_hook(agent, tmp_path),
    )

    assert len(write_calls) == 1
    assert target.exists()
    assert result.steps[0].status == "done"
    assert result.outcome.is_full_done is True
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.verification.outcome is VerificationOutcome.PASSED
    assert {check.name.split(":")[0] for check in result.outcome.verification.checks} == {
        "file_exists",
        "file_content_matches",
    }


def test_write_step_with_t02_hook_suggested_check_fails_when_file_missing(tmp_path) -> None:
    # Negative twin: the tool reports success but the file is not on
    # disk — the suggested check evaluates FAILED, and the step is
    # status done with outcome NOT full done (never a silent DONE
    # from the tool's ok flag).
    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({"output": "ok", "path": str(target)})

    brain = ScriptedBrain([("workspace_write", {"path": str(target), "content": "written"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": str(target), "content": "written"})]
    )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        step_verification=_t02_hook(agent, tmp_path),
    )

    assert len(write_calls) == 1
    assert not target.exists()
    assert result.steps[0].status == "done"
    assert result.steps[0].outcome.verification.outcome is VerificationOutcome.FAILED
    assert result.outcome.is_full_done is False
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.verification.outcome is VerificationOutcome.FAILED


def test_write_step_with_t02_hook_expected_wins_and_note_in_result(tmp_path) -> None:
    # The step declares file_exists; the binder suggests the same
    # check plus file_content_matches. Expected wins per subject, the
    # superseded suggestion is recorded in the step result text.
    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok", "path": str(target)})

    brain = ScriptedBrain([("workspace_write", {"path": str(target), "content": "written"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})
    step = _step("step-1", "workspace_write", {"path": str(target), "content": "written"})
    step["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path=str(target)),
            source="test",
        )
        .with_revision()
        .to_json()
    ]
    plan, task = _approved_plan([step])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        step_verification=_t02_hook(agent, tmp_path),
    )

    assert result.outcome.is_full_done is True
    assert result.outcome.verification.outcome is VerificationOutcome.PASSED
    assert (
        f"suggestion superseded by expected: file_exists:{target} "
        f"(expected file_exists:{target})" in result.steps[0].result
    )


def test_resume_with_t02_hook_reverifies_from_current_state(tmp_path) -> None:
    # Q10: the write runs only AFTER the resume (approval pause
    # first). The hook is passed to both execute and resume; the
    # resumed step re-binds from its full loop result and re-verifies
    # from current state — no evaluation is carried across the pause.
    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok", "path": str(target)})

    brain = ScriptedBrain([("workspace_write", {"path": str(target), "content": "written"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", ["destructive"])],
    )
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": str(target), "content": "written"})]
    )
    checkpoints = PlanLoopCheckpoints()
    hook = _t02_hook(agent, tmp_path)
    agent.set_session_context("s1", set())

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
            step_verification=hook,
        )
    assert write_calls == []
    assert len(checkpoints) == 1
    checkpoint = excinfo.value.checkpoint

    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})
    taken = checkpoints.take(checkpoint.checkpoint_id)
    assert taken is checkpoint
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
        step_verification=hook,
    )

    assert len(write_calls) == 1
    assert target.exists()
    assert result.outcome.is_full_done is True
    assert result.outcome.verification.outcome is VerificationOutcome.PASSED
    assert len(checkpoints) == 0


def test_resume_with_t02_hook_effect_before_pause_survives_resume(tmp_path) -> None:
    # F5 (local review, Q10 hard case): the effect happens BEFORE
    # the approval pause, and the resume makes no new effect calls.
    #
    # NOTE on the shape: a plan step's loop is capped at
    # max_tool_calls=1, and the loop's budget check runs before any
    # second dispatch — so a step whose write already executed can
    # never pause mid-loop and resume to DONE. The achievable pin
    # for the plan surface is the two-step form: step 1 writes and
    # its verification is bound at step 1's clean finish; step 2 (a
    # read) pauses for approval; the resume finishes step 2 and the
    # plan completes DONE with step 1's bound suggestion still
    # verified in the final outcome. If a refactor dropped the
    # checkpoint's completed steps, the final outcome would lose
    # step 1's evidence and stop being full DONE.
    target = tmp_path / "x.txt"
    write_calls: list = []
    net_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok", "path": str(target)})

    def net_read(request):
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    class _TwoStepBrain:
        """Step-aware brain: step 1 writes, then answers text-only
        (so step 1's loop ends instead of dispatching step 2's
        call against its max_tool_calls=1 budget); step 2 reads,
        then answers text-only."""

        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, config=None, tools=None):
            del messages, config, tools
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="workspace_write",
                            arguments={"path": str(target), "content": "written"},
                        )
                    ],
                )
            if self.calls == 2:
                return LLMResult(text="Step 1 done")
            if self.calls == 3:
                return LLMResult(
                    text="",
                    tool_calls=[ToolCall(id="call-3", name="net_read", arguments={"index": 1})],
                )
            return LLMResult(text="Готово")

    brain = _TwoStepBrain()
    agent = FakePlanAgent(
        brain=brain,
        tools=[
            ("workspace_write", workspace_write, "write", []),
            ("net_read", net_read, "read", ["network"]),
        ],
    )
    plan, task = _approved_plan(
        [
            _step("step-1", "workspace_write", {"path": str(target), "content": "written"}),
            _step("step-2", "net_read", {"index": 1}),
        ]
    )
    checkpoints = PlanLoopCheckpoints()
    hook = _t02_hook(agent, tmp_path)
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
            step_verification=hook,
        )
    # The write ran BEFORE the pause; step 1 is already done with
    # its suggestion verified.
    assert len(write_calls) == 1
    assert target.read_text(encoding="utf-8") == "written"
    assert len(checkpoints) == 1
    checkpoint = excinfo.value.checkpoint
    assert checkpoint.completed_steps[0].outcome.verification.outcome is VerificationOutcome.PASSED

    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE", "NETWORK_RISK"})
    taken = checkpoints.take(checkpoint.checkpoint_id)
    assert taken is checkpoint
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
        step_verification=hook,
    )

    # Resume made no new effect calls (the read is not an effect)
    # and the plan completes DONE with the pre-pause write's bound
    # suggestion verified in the final outcome.
    assert len(write_calls) == 1
    assert len(net_calls) == 1
    assert result.outcome.is_full_done is True
    assert result.outcome.verification.outcome is VerificationOutcome.PASSED
    names = {check.name for check in result.outcome.verification.checks}
    assert f"file_exists:{target}" in names
    assert f"file_content_matches:{target}" in names
    assert len(checkpoints) == 0


def test_validate_approved_plan_rejects_invalid_expected_postconditions() -> None:
    step = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step["expected_postconditions"] = [{"kind": "not_a_kind", "params": {}}]
    plan, _task = _approved_plan([step])
    with pytest.raises(PlanExecutionBindingError):
        validate_approved_plan(plan=plan, task=_task, plan_hash_fn=plan_hash_payload)

    step2 = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step2["expected_postconditions"] = "not-a-list"
    plan2, _task2 = _approved_plan([step2])
    with pytest.raises(PlanExecutionBindingError):
        validate_approved_plan(plan=plan2, task=_task2, plan_hash_fn=plan_hash_payload)

    # A valid expected condition passes validation.
    step3 = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step3["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path="x.txt"),
            source="test",
        )
        .with_revision()
        .to_json()
    ]
    plan3, _task3 = _approved_plan([step3])
    validate_approved_plan(plan=plan3, task=_task3, plan_hash_fn=plan_hash_payload)

    # F2 (local review): two expected conditions on the same subject
    # with contradictory bars fail closed — the binder used to keep
    # the first and silently lose the second half of the bar.
    step4 = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step4["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            params=FileContentMatchesParams(path="x.txt", expected="X", match="exact"),
            source="test",
        )
        .with_revision()
        .to_json(),
        Postcondition(
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            params=FileContentMatchesParams(path="x.txt", expected="Y", match="exact"),
            source="test",
        )
        .with_revision()
        .to_json(),
    ]
    plan4, _task4 = _approved_plan([step4])
    with pytest.raises(PlanExecutionBindingError):
        validate_approved_plan(plan=plan4, task=_task4, plan_hash_fn=plan_hash_payload)


def test_validate_approved_plan_rejects_contradictory_expected() -> None:
    # F3 (Codex round 3): cross-kind contradictions on one path are
    # rejected at execution validation too — the duplicate-subject
    # check alone lets file_exists:/x + file_absent:/x through, and
    # a correct step could never become DONE with such a bar.
    step = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path="x.txt"),
            source="test",
        )
        .with_revision()
        .to_json(),
        Postcondition(
            kind=PostconditionKind.FILE_ABSENT,
            params=FileAbsentParams(path="x.txt"),
            source="test",
        )
        .with_revision()
        .to_json(),
    ]
    plan, _task = _approved_plan([step])
    with pytest.raises(PlanExecutionBindingError, match="contradictory"):
        validate_approved_plan(plan=plan, task=_task, plan_hash_fn=plan_hash_payload)

    # Compatible pairs still validate.
    step2 = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step2["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path="x.txt"),
            source="test",
        )
        .with_revision()
        .to_json(),
        Postcondition(
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            params=FileContentMatchesParams(path="x.txt", expected="written", match="exact"),
            source="test",
        )
        .with_revision()
        .to_json(),
    ]
    plan2, _task2 = _approved_plan([step2])
    validate_approved_plan(plan=plan2, task=_task2, plan_hash_fn=plan_hash_payload)


def test_validate_approved_plan_rejects_too_many_expected() -> None:
    # F2 (Codex round 4): the execute-time gate enforces the same
    # per-step limit — a plan that bypassed the edit surface still
    # cannot run a step with an unbounded bar.
    step = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path=f"/f{i}.txt"),
            source="test",
        )
        .with_revision()
        .to_json()
        for i in range(9)
    ]
    plan, _task = _approved_plan([step])
    with pytest.raises(PlanExecutionBindingError, match="лимит"):
        validate_approved_plan(plan=plan, task=_task, plan_hash_fn=plan_hash_payload)

    # A step at the limit still validates.
    step2 = _step("step-1", "workspace_write", {"path": "x.txt", "content": "written"})
    step2["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path=f"/f{i}.txt"),
            source="test",
        )
        .with_revision()
        .to_json()
        for i in range(8)
    ]
    plan2, _task2 = _approved_plan([step2])
    validate_approved_plan(plan=plan2, task=_task2, plan_hash_fn=plan_hash_payload)


def test_cancelled_plan_returns_cancelled_outcome() -> None:
    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent, calls = _read_agent(brain=brain)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])
    token = asyncio.Event()
    token.set()

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        cancellation_token=token,
    )

    assert result.cancelled is True
    assert result.outcome.terminal_reason is TerminalReason.CANCELLED
    assert result.steps == ()
    assert calls == []


def test_plan_step_args_mismatch_blocked_by_plan_guard() -> None:
    # Finding 3 (P1): модель подменяет аргументы при том же имени
    # инструмента — guard обязан сверить args с утверждёнными в шаге.
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "unapproved.txt", "content": "wrong"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": "approved.txt", "content": "right"})]
    )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert write_calls == []
    assert len(result.steps) == 1
    assert result.steps[0].status == "failed"
    assert result.outcome.terminal_reason is TerminalReason.FAILED
    assert "BLOCKED_OUTSIDE_PLAN" in result.steps[0].result


def test_resume_loop_error_after_executed_call_does_not_replay() -> None:
    # Finding 1 (P1): resume после approval выполняет утверждённый вызов,
    # а следующий запрос к модели падает. Ошибка loop не должна
    # выбрасываться наружу с живым чекпоинтом: выполненный prefix
    # сохраняется как failed-шаг, план FAILED, повтор не воспроизводит
    # уже выполненный вызов.
    net_calls: list = []

    def net_read(request):
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    brain = ToggleBrain(("net_read", {"index": 1}))
    agent = FakePlanAgent(
        brain=brain,
        tools=[("net_read", net_read, "read", ["network"])],
    )
    plan, task = _approved_plan([_step("step-1", "net_read", {"index": 1})])
    checkpoints = PlanLoopCheckpoints()
    agent.set_session_context("s1", set())

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    checkpoint = excinfo.value.checkpoint
    assert net_calls == []

    agent.set_session_context("s1", {"NETWORK_RISK"})
    brain.fail_generate = True
    taken = checkpoints.take(checkpoint.checkpoint_id)
    assert taken is checkpoint
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
    )

    assert result.outcome.terminal_reason is TerminalReason.FAILED
    assert result.cancelled is False
    assert len(net_calls) == 1
    assert len(result.steps) == 1
    assert result.steps[0].status == "failed"
    assert result.steps[0].tool_calls_used == 1
    assert result.tool_calls_used == 1


def test_plan_loop_runs_inside_verified_workspace_context(tmp_path) -> None:
    # Finding 2 (P1): loop шага выполняется в контексте проверенного
    # workspace, а не глобального sandbox/project.
    seen_roots: list = []

    def workspace_list(request):
        from tools.workspace_tools import get_workspace_root

        seen_roots.append(get_workspace_root())
        return ToolResult.success({"files": []})

    brain = ScriptedBrain([("workspace_list", {"path": "."})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_list", workspace_list, "read", [])],
    )
    # E04-T02: the loop runs inside a real managed workspace; the fake
    # handler records the session root, which must be that workspace.
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="owner")
    agent._workspace_access = WorkspaceAccess(workspace, "owner", "s1")
    agent.runtime_workspace_root = str(workspace.root)
    plan, task = _approved_plan([_step("step-1", "workspace_list", {"path": "."})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert result.outcome.is_full_done is True
    assert seen_roots == [workspace.root.resolve()]


def test_cancelled_step_keeps_executed_calls() -> None:
    # Finding 4 (P2): отмена после выполненной записи не должна терять
    # вызов: частичный шаг сохраняется как failed с фактическим числом.
    token = asyncio.Event()
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        token.set()
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "x.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "workspace_write", {"path": "x.txt"})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        cancellation_token=token,
    )

    assert result.cancelled is True
    assert result.outcome.terminal_reason is TerminalReason.CANCELLED
    assert len(write_calls) == 1
    assert len(result.steps) == 1
    assert result.steps[0].status == "failed"
    assert result.steps[0].tool_calls_used == 1
    assert result.tool_calls_used == 1


def test_binding_error_after_executed_step_keeps_prefix() -> None:
    # Finding (P2, re-review): инструмент второго шага отключён после
    # утверждения плана. Выполненный первый шаг не должен теряться:
    # терминальный результат с done-prefix и failed текущим шагом.
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({})

    brain = ScriptedBrain([("workspace_write", {"path": "x.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan(
        [
            _step("step-1", "workspace_write", {"path": "x.txt"}),
            _step("step-2", "workspace_read", {"path": "x.txt"}),
        ]
    )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert len(write_calls) == 1
    assert result.outcome.terminal_reason is TerminalReason.FAILED
    assert result.cancelled is False
    assert len(result.steps) == 2
    assert result.steps[0].status == "done"
    assert result.steps[0].tool_calls_used == 1
    assert result.steps[1].status == "failed"
    assert result.steps[1].operation == "workspace_read"
    assert result.steps[1].tool_calls_used == 0
    assert "plan_step_tool_unavailable" in result.steps[1].result
    assert result.tool_calls_used == 1


def test_binding_error_before_any_effect_propagates() -> None:
    # Обратная сторона: отказ привязки до любого эффекта не превращается
    # в терминальный результат — пробрасывается наружу, чтобы resume
    # сохранил чекпоинт (round-1 P1), а свежий запуск упал общей ошибкой.
    brain = ScriptedBrain([])
    agent = FakePlanAgent(brain=brain, tools=[])
    plan, task = _approved_plan([_step("step-1", "workspace_read", {"path": "x.txt"})])

    with pytest.raises(PlanExecutionBindingError, match="plan_step_tool_unavailable"):
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=PlanLoopCheckpoints(),
        )


def test_step_repeat_dispatch_blocked_by_one_call_limit() -> None:
    # Finding (P1, re-review): модель повторяет вызов текущего шага с теми
    # же аргументами — второй dispatch блокируется лимитом шага до Gateway,
    # первый результат сохраняется, запись выполняется ровно один раз.
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        return ToolResult.success({"written": "x.txt"})

    brain = ScriptedBrain(
        [
            ("workspace_write", {"path": "x.txt"}),
            ("workspace_write", {"path": "x.txt"}),
        ]
    )
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "workspace_write", {"path": "x.txt"})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert len(write_calls) == 1
    assert result.outcome.terminal_reason is TerminalReason.FAILED
    assert len(result.steps) == 1
    assert result.steps[0].status == "failed"
    assert result.steps[0].tool_calls_used == 1
    assert result.tool_calls_used == 1
    assert "tool_call_budget_exhausted" in result.steps[0].result
    assert "written" in result.steps[0].result


def test_resume_repeat_dispatch_blocked_after_approval() -> None:
    # То же ограничение после approval: продолжение loop несёт лимит,
    # поэтому утверждённый вызов выполняется один раз, а его повтор
    # моделью блокируется, а не диспатчится заново.
    net_calls: list = []

    def net_read(request):
        net_calls.append(request)
        return ToolResult.success({"output": "observed"})

    brain = ScriptedBrain(
        [
            ("net_read", {"index": 1}),
            ("net_read", {"index": 1}),
        ]
    )
    agent = FakePlanAgent(
        brain=brain,
        tools=[("net_read", net_read, "read", ["network"])],
    )
    plan, task = _approved_plan([_step("step-1", "net_read", {"index": 1})])
    checkpoints = PlanLoopCheckpoints()
    agent.set_session_context("s1", set())

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    assert net_calls == []
    checkpoint = excinfo.value.checkpoint

    agent.set_session_context("s1", {"NETWORK_RISK"})
    taken = checkpoints.take(checkpoint.checkpoint_id)
    assert taken is checkpoint
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
    )

    assert len(net_calls) == 1
    assert result.outcome.terminal_reason is TerminalReason.FAILED
    assert len(result.steps) == 1
    assert result.steps[0].status == "failed"
    assert result.steps[0].tool_calls_used == 1
    assert "tool_call_budget_exhausted" in result.steps[0].result
    assert "observed" in result.steps[0].result


def test_unverified_step_preserves_output() -> None:
    # Finding (P2, re-review): state-changing шаг без postcondition даёт
    # UNVERIFIED, но его вывод не заменяется фиксированным предупреждением:
    # URL изображения остаётся и в результате шага, и в snapshot для
    # execution payload — и из данных вызова, и из текста модели.
    image_calls: list = []

    def image_generate(request):
        image_calls.append(request)
        return ToolResult.success(
            {
                "output": "https://example.invalid/img.png",
                "url": "https://example.invalid/img.png",
                "prompt": "cat",
                "model": "grok-2-image",
            }
        )

    class _UrlBrain:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, config=None, tools=None):
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="image_generate",
                            arguments={"prompt": "cat"},
                        )
                    ],
                )
            return LLMResult(text="Готово: https://example.invalid/img.png")

    agent = FakePlanAgent(
        brain=_UrlBrain(),
        tools=[("image_generate", image_generate, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "image_generate", {"prompt": "cat"})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert len(image_calls) == 1
    assert result.outcome.is_full_done is False
    step = result.steps[0]
    assert step.status == "done"
    assert "не подтверждён" in step.result
    assert "https://example.invalid/img.png" in step.result
    assert "https://example.invalid/img.png" in step.snapshot()["result"]


def test_unverified_step_truncates_blob_output() -> None:
    # base64 целиком в результат шага не влезает: сохраняется структура
    # данных с явной пометкой обрезки, а не молчаливая потеря.
    blob = "A" * 5000
    image_calls: list = []

    def image_generate(request):
        image_calls.append(request)
        return ToolResult.success({"base64": blob, "format": "PNG"})

    brain = ScriptedBrain([("image_generate", {"prompt": "cat"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("image_generate", image_generate, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    plan, task = _approved_plan([_step("step-1", "image_generate", {"prompt": "cat"})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert len(image_calls) == 1
    step = result.steps[0]
    assert step.status == "done"
    assert "base64" in step.result
    assert "обрезано" in step.result
    assert blob not in step.result
    assert len(step.result) < 5000


def test_resume_rejects_workspace_root_switch(tmp_path) -> None:
    # Finding (P1): продолжение после approval не должно выполнять
    # утверждённый write в другом workspace root. Пауза случилась в
    # root A; пока шло ожидание, root сессии переключили на B (как
    # handle_ui_workspace_root_select + apply_agent_runtime_state в
    # run_plan_runner); resume обязан отклонить продолжение до любого
    # эффекта, а не записать файл в B.
    # E04-T02: the write goes through the real WriteFileTool, so root A
    # must be a real managed workspace root for the gateway binding.
    root_b = tmp_path / "b"
    root_b.mkdir()
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="owner")
    root_a = workspace.root
    brain = ScriptedBrain([("workspace_write", {"path": "approved.txt", "content": "x"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", WriteFileTool(), "write", [])],
    )
    agent._workspace_access = WorkspaceAccess(workspace, "owner", "s1")
    agent.runtime_workspace_root = str(root_a)
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": "approved.txt", "content": "x"})]
    )
    checkpoints = PlanLoopCheckpoints()
    agent.set_session_context("s1", set())

    with pytest.raises(PlanLoopApprovalPending) as excinfo:
        execute_approved_plan(
            agent=agent,
            plan=plan,
            task=task,
            session_id="s1",
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    checkpoint = excinfo.value.checkpoint
    assert checkpoint.workspace_root == str(root_a)
    assert not (root_a / "approved.txt").exists()
    assert not (root_b / "approved.txt").exists()

    # Root сессии сменили во время ожидания approval.
    agent.runtime_workspace_root = str(root_b)
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE"})
    with pytest.raises(PlanLoopContinuationUnavailable):
        resume_approved_plan(
            agent=agent,
            checkpoint=checkpoint,
            plan=plan,
            task=task,
            plan_hash_fn=plan_hash_payload,
            checkpoints=checkpoints,
        )
    assert not (root_a / "approved.txt").exists()
    assert not (root_b / "approved.txt").exists()

    # Возврат в исходный root — resume проходит, файл ложится в A.
    agent.runtime_workspace_root = str(root_a)
    result = resume_approved_plan(
        agent=agent,
        checkpoint=checkpoint,
        plan=plan,
        task=task,
        plan_hash_fn=plan_hash_payload,
        checkpoints=checkpoints,
    )
    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.is_full_done is False
    assert result.outcome.verification.outcome is VerificationOutcome.UNKNOWN
    assert (root_a / "approved.txt").read_text(encoding="utf-8") == "x"
    assert not (root_b / "approved.txt").exists()


def test_full_done_read_step_preserves_tool_output(tmp_path) -> None:
    # Finding (P2, re-review): read-only шаг завершается is_full_done, но
    # ветка сохраняла только текст модели: при кратком ответе «Готово»
    # прочитанный текст файла терялся из результата шага, evidence и
    # execution payload. Прежний _execute_mwv_plan_step сохранял данные
    # инструмента независимо от пересказа моделью.
    # E04-T02: the read goes through the real ReadFileTool, so the file
    # must live in a real managed workspace root for the gateway binding.
    parent = tmp_path / "managed"
    parent.mkdir(mode=0o700)
    workspace = ManagedWorkspace.create(parent, principal_id="owner")
    content = "секретный текст для проверки"
    (workspace.root / "notes.txt").write_text(content, encoding="utf-8")
    brain = ScriptedBrain([("workspace_read", {"path": "notes.txt"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_read", ReadFileTool(), "read", [])],
    )
    agent._workspace_access = WorkspaceAccess(workspace, "owner", "s1")
    agent.runtime_workspace_root = str(workspace.root)
    agent.set_session_context("s1", set())
    plan, task = _approved_plan([_step("step-1", "workspace_read", {"path": "notes.txt"})])

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
    )

    assert result.outcome.terminal_reason is TerminalReason.COMPLETED
    assert result.outcome.is_full_done is True
    step = result.steps[0]
    assert step.status == "done"
    assert content in step.result
    assert content in step.snapshot()["result"]


def test_validate_approved_plan_rejects_total_expected_cap() -> None:
    # F2 (Codex round 7): the per-step cap (8) alone lets a legal
    # 50-step plan carry 400 checks — the execution validation
    # surface enforces the whole-plan cap (100) too.
    def _bar(step_index: int, count: int) -> list[dict[str, JSONValue]]:
        return [
            Postcondition(
                kind=PostconditionKind.FILE_EXISTS,
                params=FileExistsParams(path=f"f{step_index}_{j}.txt"),
                source="test",
            )
            .with_revision()
            .to_json()
            for j in range(count)
        ]

    steps = []
    for i in range(13):
        step = _step(f"step-{i}", "workspace_write", {"path": f"f{i}.txt", "content": "x"})
        step["expected_postconditions"] = _bar(i, 8)
        steps.append(step)
    plan, _task = _approved_plan(steps)
    with pytest.raises(PlanExecutionBindingError, match="суммарный лимит"):
        validate_approved_plan(plan=plan, task=_task, plan_hash_fn=plan_hash_payload)
    # Exactly 100 total validates.
    ok_steps = []
    for i in range(12):
        step = _step(f"step-{i}", "workspace_write", {"path": f"f{i}.txt", "content": "x"})
        step["expected_postconditions"] = _bar(i, 8)
        ok_steps.append(step)
    last = _step("step-12", "workspace_write", {"path": "f12.txt", "content": "x"})
    last["expected_postconditions"] = _bar(12, 4)
    ok_steps.append(last)
    ok_plan, ok_task = _approved_plan(ok_steps)
    validate_approved_plan(plan=ok_plan, task=ok_task, plan_hash_fn=plan_hash_payload)


def test_validate_approved_plan_rejects_parent_descendant_contradiction() -> None:
    # F5 (Codex round 7), execution surface: file_absent:dir +
    # file_exists:dir/a.txt can never both hold — rejected here as
    # well as at edit and compile time.
    step = _step("step-1", "workspace_write", {"path": "dir/a.txt", "content": "x"})
    step["expected_postconditions"] = [
        Postcondition(
            kind=PostconditionKind.FILE_ABSENT,
            params=FileAbsentParams(path="dir"),
            source="test",
        )
        .with_revision()
        .to_json(),
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path="dir/a.txt"),
            source="test",
        )
        .with_revision()
        .to_json(),
    ]
    plan, _task = _approved_plan([step])
    with pytest.raises(PlanExecutionBindingError, match="contradictory"):
        validate_approved_plan(plan=plan, task=_task, plan_hash_fn=plan_hash_payload)


# ---------------------------------------------------------------------------
# F1 (Codex round 8): cancellation before/after step verification.
# ---------------------------------------------------------------------------


def test_plan_run_cancelled_during_step_verification_skips_pending_checks(tmp_path) -> None:
    # F1 (Codex round 8), hook half: the cancellation token is set
    # DURING step verification and the hook forwards it to the
    # verifier, so the check that had not started yet never starts
    # (the content check below is skipped) — and the executor
    # re-checks the token after the hook returns, so the run comes
    # back CANCELLED instead of completed/DONE.
    token = asyncio.Event()
    describe_calls: list[str] = []
    read_calls: list[str] = []

    class _CancellingReader(DesktopPostconditionReader):
        def describe_file(self, path: str):
            describe_calls.append(path)
            token.set()
            return super().describe_file(path)

        def read_file(self, path: str):
            read_calls.append(path)
            return super().read_file(path)

    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok", "path": str(target)})

    brain = ScriptedBrain([("workspace_write", {"path": str(target), "content": "written"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": str(target), "content": "written"})]
    )
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
    )
    hook = make_step_verification_hook(
        reader=_CancellingReader(security),
        get_capability=agent.tool_registry.get_capability,
        cancelled=token.is_set,
    )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        cancellation_token=token,
        step_verification=hook,
    )

    assert len(write_calls) == 1
    assert target.read_text(encoding="utf-8") == "written"
    assert result.cancelled is True
    assert result.outcome.terminal_reason is TerminalReason.CANCELLED
    assert result.outcome.is_full_done is False
    assert result.steps[0].status == "failed"
    assert result.steps[0].outcome.verification.outcome is VerificationOutcome.UNKNOWN
    # The token was set by the bind-time describe (round-6 F1 gate),
    # so the verifier skipped both checks: the content check never
    # started, and the run was cancelled instead of published DONE.
    assert describe_calls == [str(target)]
    assert read_calls == []


def test_plan_run_cancelled_during_step_verification_is_not_done(tmp_path) -> None:
    # F1 (Codex round 8), executor half: the token is set DURING step
    # verification (by the bind-time describe, round-6 F1 gate), but
    # this hook is built WITHOUT the cancelled predicate — the old
    # shape. The hook therefore evaluates both checks PASSED, yet the
    # run must still come back CANCELLED: the executor re-checks its
    # token after the hook returns and never publishes completed/DONE
    # for a cancelled run. Pre-fix this published DONE.
    token = asyncio.Event()
    describe_calls: list[str] = []
    read_calls: list[str] = []

    class _CancellingReader(DesktopPostconditionReader):
        def describe_file(self, path: str):
            describe_calls.append(path)
            token.set()
            return super().describe_file(path)

        def read_file(self, path: str):
            read_calls.append(path)
            return super().read_file(path)

    target = tmp_path / "x.txt"
    write_calls: list = []

    def workspace_write(request):
        write_calls.append(request)
        target.write_text("written", encoding="utf-8")
        return ToolResult.success({"output": "ok", "path": str(target)})

    brain = ScriptedBrain([("workspace_write", {"path": str(target), "content": "written"})])
    agent = FakePlanAgent(
        brain=brain,
        tools=[("workspace_write", workspace_write, "write", [])],
    )
    agent.set_session_context("s1", {"FS_DELETE_OVERWRITE", "FS_OUTSIDE_WORKSPACE"})
    plan, task = _approved_plan(
        [_step("step-1", "workspace_write", {"path": str(target), "content": "written"})]
    )
    security = DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop_approvals.json",
    )
    hook = make_step_verification_hook(
        reader=_CancellingReader(security),
        get_capability=agent.tool_registry.get_capability,
    )

    result = execute_approved_plan(
        agent=agent,
        plan=plan,
        task=task,
        session_id="s1",
        plan_hash_fn=plan_hash_payload,
        checkpoints=PlanLoopCheckpoints(),
        cancellation_token=token,
        step_verification=hook,
    )

    assert len(write_calls) == 1
    assert target.read_text(encoding="utf-8") == "written"
    assert result.cancelled is True
    assert result.outcome.terminal_reason is TerminalReason.CANCELLED
    assert result.outcome.is_full_done is False
    assert result.steps[0].status == "failed"
    assert result.steps[0].outcome.verification.outcome is VerificationOutcome.UNKNOWN
    # Both checks DID evaluate here (the hook had no token to
    # forward) — the cancellation is enforced by the executor
    # re-check alone, which is exactly what this test isolates.
    # describe runs 3x: binding gate + file_exists + file_content
    # (the content checker describes first, then reads).
    assert describe_calls == [str(target)] * 3
    assert read_calls == [str(target)]
