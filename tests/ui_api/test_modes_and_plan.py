from __future__ import annotations

# ruff: noqa: F403,F405
import os
from pathlib import Path

import pytest

from core.agent_response import AgentResponse
from core.approval_policy import ApprovalContext
from core.managed_workspace import ManagedWorkspace, WorkspaceAccess
from core.tool_gateway import ToolGateway
from llm.brain_base import Brain
from llm.types import LLMResult, ToolCall
from server.http.common.workflow_runtime import (
    compute_plan_completion_state,
    get_plan_loop_checkpoints,
)
from server.http_api import PLAN_AUDIT_MAX_READ_FILES
from shared.models import ToolRequest
from tools.tool_registry import ToolRegistry
from tools.workspace_tools import ListFilesTool, ReadFileTool, workspace_root_context

from .fakes import *


def _assert_mode_target(
    payload: dict[str, object],
    target: str,
    *,
    allowed: bool,
    reason_code: str | None,
    requires_confirm: bool = False,
) -> None:
    transitions = payload.get("mode_transitions")
    assert isinstance(transitions, dict)
    targets = transitions.get("targets")
    assert isinstance(targets, dict)
    entry = targets.get(target)
    assert isinstance(entry, dict)
    assert entry.get("allowed") is allowed
    assert entry.get("reason_code") == reason_code
    assert entry.get("requires_confirm") is requires_confirm


async def _prepare_approved_plan(
    client,
    session_id: str,
    *,
    switch_to_act: bool,
) -> dict[str, JSONValue]:
    mode_resp = await client.post(
        "/ui/api/mode",
        headers={"X-Slavik-Session": session_id},
        json={"mode": "plan"},
    )
    assert mode_resp.status == 200

    draft_resp = await client.post(
        "/ui/api/plan/draft",
        headers={"X-Slavik-Session": session_id},
        json={"goal": "Подготовка плана для execute"},
    )
    assert draft_resp.status == 200
    draft_plan = (await draft_resp.json())["active_plan"]

    approve_resp = await client.post(
        "/ui/api/plan/approve",
        headers={"X-Slavik-Session": session_id},
        json=_plan_binding(draft_plan),
    )
    assert approve_resp.status == 200
    approve_payload = await approve_resp.json()
    active_plan = approve_payload.get("active_plan")
    assert isinstance(active_plan, dict)
    plan_revision = active_plan.get("plan_revision")
    assert isinstance(plan_revision, int)

    if switch_to_act:
        to_act = await client.post(
            "/ui/api/mode",
            headers={"X-Slavik-Session": session_id},
            json={"mode": "act", "confirm": True},
        )
        assert to_act.status == 200
    return _plan_binding(active_plan)


def test_ui_state_and_mode_transitions() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            state_resp = await client.get(
                "/ui/api/state",
                headers={"X-Slavik-Session": session_id},
            )
            assert state_resp.status == 200
            state_payload = await state_resp.json()
            assert state_payload.get("mode") == "ask"
            assert state_payload.get("active_plan") is None
            assert state_payload.get("active_task") is None
            assert state_payload.get("auto_state") is None
            # Resync snapshot: state/status carry the transitions for the
            # same mode they report, so a client that lost the SSE event
            # restores its mode switches from this response alone.
            state_transitions = state_payload.get("mode_transitions")
            assert isinstance(state_transitions, dict)
            assert state_transitions.get("current_mode") == state_payload.get("mode")
            _assert_mode_target(state_payload, "plan", allowed=True, reason_code=None)
            status_transitions = status_payload.get("mode_transitions")
            assert isinstance(status_transitions, dict)
            assert status_transitions.get("current_mode") == status_payload.get("mode")
            _assert_mode_target(status_payload, "plan", allowed=True, reason_code=None)

            session_resp = await client.get(
                f"/ui/api/sessions/{session_id}",
                headers={"X-Slavik-Session": session_id},
            )
            assert session_resp.status == 200
            session_payload = await session_resp.json()
            session = session_payload.get("session")
            assert isinstance(session, dict)
            transitions = session.get("mode_transitions")
            assert isinstance(transitions, dict)
            assert transitions.get("current_mode") == "ask"
            _assert_mode_target(session, "ask", allowed=False, reason_code="already_active")
            _assert_mode_target(session, "plan", allowed=True, reason_code=None)

            to_auto = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "auto"},
            )
            assert to_auto.status == 200
            to_auto_payload = await to_auto.json()
            assert to_auto_payload.get("mode") == "auto"
            _assert_mode_target(
                to_auto_payload,
                "act",
                allowed=False,
                reason_code="mode_transition_not_allowed",
            )

            back_to_ask = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "ask"},
            )
            assert back_to_ask.status == 200
            back_to_ask_payload = await back_to_ask.json()
            assert back_to_ask_payload.get("mode") == "ask"

            to_plan = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "plan"},
            )
            assert to_plan.status == 200
            to_plan_payload = await to_plan.json()
            assert to_plan_payload.get("mode") == "plan"
            _assert_mode_target(
                to_plan_payload,
                "act",
                allowed=False,
                reason_code="plan_not_approved",
            )

            # After a mode change in another tab, the resync snapshot
            # reports the new mode with its matching transitions.
            resync_resp = await client.get(
                "/ui/api/state",
                headers={"X-Slavik-Session": session_id},
            )
            assert resync_resp.status == 200
            resync_payload = await resync_resp.json()
            assert resync_payload.get("mode") == "plan"
            resync_transitions = resync_payload.get("mode_transitions")
            assert isinstance(resync_transitions, dict)
            assert resync_transitions.get("current_mode") == "plan"
            _assert_mode_target(
                resync_payload,
                "act",
                allowed=False,
                reason_code="plan_not_approved",
            )
            resync_status_resp = await client.get(
                "/ui/api/status",
                headers={"X-Slavik-Session": session_id},
            )
            assert resync_status_resp.status == 200
            resync_status_payload = await resync_status_resp.json()
            assert resync_status_payload.get("mode") == "plan"
            resync_status_transitions = resync_status_payload.get("mode_transitions")
            assert isinstance(resync_status_transitions, dict)
            assert resync_status_transitions.get("current_mode") == "plan"

            to_act = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "act", "confirm": True},
            )
            assert to_act.status == 409
            error_payload = await to_act.json()
            error = error_payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "plan_not_approved"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_lifecycle_endpoints() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            mode_resp = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "plan"},
            )
            assert mode_resp.status == 200

            draft_resp = await client.post(
                "/ui/api/plan/draft",
                headers={"X-Slavik-Session": session_id},
                json={"goal": "Добавить Ask/Plan/Act"},
            )
            assert draft_resp.status == 200
            draft_payload = await draft_resp.json()
            plan_raw = draft_payload.get("active_plan")
            assert isinstance(plan_raw, dict)
            assert plan_raw.get("status") == "draft"
            _assert_mode_target(
                draft_payload,
                "act",
                allowed=False,
                reason_code="plan_not_approved",
            )
            plan_revision = plan_raw.get("plan_revision")
            assert isinstance(plan_revision, int)
            assert plan_revision > 0

            approve_resp = await client.post(
                "/ui/api/plan/approve",
                headers={"X-Slavik-Session": session_id},
                json=_plan_binding(plan_raw),
            )
            assert approve_resp.status == 200
            approve_payload = await approve_resp.json()
            approved_plan = approve_payload.get("active_plan")
            assert isinstance(approved_plan, dict)
            assert approved_plan.get("status") == "approved"
            _assert_mode_target(
                approve_payload,
                "act",
                allowed=True,
                reason_code=None,
                requires_confirm=True,
            )
            approved_revision = approved_plan.get("plan_revision")
            assert isinstance(approved_revision, int)

            execute_resp = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "lifecycle-k1",
                },
                json=_plan_binding(approved_plan),
            )
            assert execute_resp.status == 409
            execute_payload = await execute_resp.json()
            decision = execute_payload.get("decision")
            assert isinstance(decision, dict)
            decision_id = decision.get("id")
            assert isinstance(decision_id, str)
            _assert_mode_target(
                execute_payload,
                "act",
                allowed=True,
                reason_code=None,
                requires_confirm=True,
            )
            decision_resp = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session_id},
                json={
                    "session_id": session_id,
                    "decision_id": decision_id,
                    "choice": "approve_once",
                },
            )
            assert decision_resp.status == 200
            decision_payload = await decision_resp.json()
            assert decision_payload.get("mode") == "act"
            _assert_mode_target(
                decision_payload,
                "act",
                allowed=False,
                reason_code="already_active",
            )
            task_raw = decision_payload.get("active_task")
            assert isinstance(task_raw, dict)
            assert task_raw.get("status") == "running"
            task_packet = task_raw.get("task_packet")
            assert isinstance(task_packet, dict)
            assert isinstance(task_packet.get("packet_hash"), str)
            steps = task_packet.get("steps")
            assert isinstance(steps, list) and steps

            # canonical loop доходит до completed асинхронно
            completed = False
            for _ in range(20):
                await asyncio.sleep(0.02)
                state_resp = await client.get(
                    "/ui/api/state",
                    headers={"X-Slavik-Session": session_id},
                )
                assert state_resp.status == 200
                state_payload = await state_resp.json()
                next_task = state_payload.get("active_task")
                if isinstance(next_task, dict) and next_task.get("status") == "completed":
                    execution = next_task.get("execution")
                    assert isinstance(execution, dict)
                    assert execution.get("runner") == "canonical_tool_loop"
                    assert execution.get("terminal_reason") == "completed"
                    assert execution.get("disposition") == "full"
                    assert execution.get("verification") == "not_applicable"
                    completed = True
                    break
            assert completed is True
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_draft_and_approve_never_call_write_tools() -> None:
    """Drafting/approval плана никогда не вызывает write-инструменты."""

    class RecordingAgent(DummyAgent):
        def __init__(self) -> None:
            super().__init__()
            self.tool_calls: list[str] = []

        def call_tool(self, name, *args, **kwargs):
            self.tool_calls.append(name)
            return super().call_tool(name, *args, **kwargs)

    async def run() -> None:
        agent = RecordingAgent()
        client = await _create_client(agent)
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            mode_resp = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "plan"},
            )
            assert mode_resp.status == 200

            draft_resp = await client.post(
                "/ui/api/plan/draft",
                headers={"X-Slavik-Session": session_id},
                json={"goal": "Проверить, что drafting не пишет"},
            )
            assert draft_resp.status == 200
            draft_plan = (await draft_resp.json())["active_plan"]

            approve_resp = await client.post(
                "/ui/api/plan/approve",
                headers={"X-Slavik-Session": session_id},
                json=_plan_binding(draft_plan),
            )
            assert approve_resp.status == 200

            # Readonly audit при drafting ходит только в read-инструменты.
            assert set(agent.tool_calls) <= {"workspace_list", "workspace_read"}
        finally:
            await client.close()

    asyncio.run(run())


# changed_root исключён: кейс проверял привязку MWV packet scope
# (validate_mwv_approval по workspace_root). Canonical loop разрешает
# workspace из сессии при каждом запуске, смена root между паузой и
# resume — не отказ; привязка покрыта hash/revision (см. E01-T06).
@pytest.mark.behavior
@pytest.mark.parametrize(
    "choice,cleanup",
    [
        ("approve_once", None),
        ("approve_session", None),
        ("approve_session", "claim_fault"),
        ("approve_once", "reject"),
        ("approve_once", "reject_no_model"),
        ("approve_once", "reject_storage_fault"),
        ("approve_once", "reset"),
        ("approve_once", "cancel"),
        ("approve_once", "cancel_storage_fault"),
        ("approve_session", "projection_fault"),
        ("approve_session", "publication_fault"),
        ("approve_once", "initial_model_conflict"),
        ("approve_once", "approval_publication_fault"),
        ("approve_once", "resume_approval_publication_fault"),
        ("approve_session", "active_cancel"),
        ("approve_session", "initial_active_cancel"),
        ("approve_once", "queued_cancel"),
        ("approve_once", "initial_pre_dispatch_cancel"),
        ("approve_once", "approval_event_fault"),
    ],
)
def test_ui_plan_execute_waiting_approval_then_resume(
    tmp_path, monkeypatch, choice, cleanup
) -> None:
    from core.agent import Agent
    from shared.models import ToolResult

    class LoopNetworkBrain(Brain):
        """Scripted brain для canonical loop: нечётный generate — вызов
        mwv_network с индексом шага, чётный — финальный текст."""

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
                            name="mwv_network",
                            arguments={"index": (self.calls + 1) // 2},
                        )
                    ],
                )
            return LLMResult(text="Готово")

    provider_brain = LoopNetworkBrain()

    class MWVNativeAgent(Agent):
        brain_builds = 0

        def _build_brain(self):
            self.brain_builds += 1
            return provider_brain

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Makefile").write_text("check:\n\t@true\n")
    agent = MWVNativeAgent(
        brain=provider_brain,
        enable_tools={"safe_mode": True},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )
    executed = []
    agent.tool_registry.register(
        "mwv_network",
        lambda request: executed.append(request) or ToolResult.success({"output": "observed"}),
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    # Stub only structured planner/provider; runner/Gateway/verifier are real.
    agent.compile_plan_steps = lambda goal, audit: [
        {
            "step_id": f"step-{index}",
            "title": "Inspect",
            "description": "Inspect network",
            "allowed_tool_kinds": ["mwv_network"],
            "inputs": {"operation": "mwv_network", "tool_args": {"index": index}},
            "expected_outputs": [],
            "acceptance_checks": [],
            "status": "todo",
            "evidence": None,
        }
        for index in [1, 2]
    ]

    async def run() -> None:
        client = await _create_client(agent)

        def _loop_checkpoints():
            return get_plan_loop_checkpoints(client.server.app)

        async def _wait_loop_execution() -> dict:
            hub = client.server.app["ui_hub"]
            for _ in range(50):
                workflow = await hub.get_session_workflow(session_id)
                execution = workflow["active_task"].get("execution")
                if isinstance(execution, dict) and execution.get("runner") == "canonical_tool_loop":
                    return execution
                await asyncio.sleep(0.01)
            raise AssertionError("canonical_tool_loop execution не опубликован")

        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            await _select_local_model(client, session_id)
            await client.server.app["ui_hub"].set_workspace_root(session_id, str(tmp_path))

            binding = await _prepare_approved_plan(client, session_id, switch_to_act=True)

            if cleanup == "initial_model_conflict":
                from server.agent_provider import AgentScope

                hub = client.server.app["ui_hub"]
                scope = AgentScope(
                    principal_id=await hub.get_session_principal_id(session_id),
                    session_id=session_id,
                )
                lock = client.server.app["agent_provider"].lock_for(scope)
                resolver = client.server.app["runtime_model_resolver"]
                original_resolve = resolver.resolve_main
                resolved = asyncio.Event()

                async def observe_resolve(scope_session):
                    result = await original_resolve(scope_session)
                    resolved.set()
                    return result

                monkeypatch.setattr(resolver, "resolve_main", observe_resolve)
                await lock.acquire()

            if cleanup == "queued_cancel":
                from server.agent_provider import AgentScope

                hub = client.server.app["ui_hub"]
                scope = AgentScope(await hub.get_session_principal_id(session_id), session_id)
                lock = client.server.app["agent_provider"].lock_for(scope)
                await lock.acquire()
                registry = client.server.app["plan_cancellation_registry"]
                original_cancel = registry.request_cancel

                def cancel_queued_and_release(cancel_scope, task_id):
                    assert original_cancel(cancel_scope, task_id)
                    lock.release()
                    return True

                monkeypatch.setattr(registry, "request_cancel", cancel_queued_and_release)

            if cleanup == "initial_pre_dispatch_cancel":
                import server.http.common.workflow_runtime as workflow_runtime_module

                original_execute = workflow_runtime_module.execute_approved_plan

                def cancel_before_dispatch(*args, **kwargs):
                    kwargs["cancellation_token"].set()
                    return original_execute(*args, **kwargs)

                monkeypatch.setattr(
                    workflow_runtime_module, "execute_approved_plan", cancel_before_dispatch
                )

            if cleanup == "approval_publication_fault":
                hub = client.server.app["ui_hub"]
                original_save = hub._storage.save_session
                failed_publication = []

                def fail_approval_save(state, *, expected_security_revision=None):
                    if state.decision is not None and not failed_publication:
                        failed_publication.append(True)
                        raise RuntimeError("approval storage fault")
                    return original_save(
                        state, expected_security_revision=expected_security_revision
                    )

                monkeypatch.setattr(hub._storage, "save_session", fail_approval_save)

            if cleanup == "initial_active_cancel":
                import threading

                from server.agent_provider import AgentScope

                hub = client.server.app["ui_hub"]
                scope = AgentScope(
                    principal_id=await hub.get_session_principal_id(session_id),
                    session_id=session_id,
                )
                await client.server.app["session_store"].approve(scope, {"NETWORK_RISK"})
                entered, release = threading.Event(), threading.Event()

                def blocked_initial_tool(request):
                    executed.append(request)
                    entered.set()
                    assert release.wait(timeout=2)
                    return ToolResult.success({"output": "initial result"})

                agent.tool_registry.register(
                    "mwv_network",
                    blocked_initial_tool,
                    enabled=True,
                    capability="read",
                    risk_classes=["network"],
                    description="Diagnostic read",
                    parameters_schema={"type": "object"},
                )
                registry = client.server.app["plan_cancellation_registry"]
                original_cancel = registry.request_cancel

                def cancel_initial_and_release(scope, task_id):
                    cancelled = original_cancel(scope, task_id)
                    assert cancelled
                    release.set()
                    return cancelled

                monkeypatch.setattr(registry, "request_cancel", cancel_initial_and_release)

            if cleanup == "approval_event_fault":
                hub = client.server.app["ui_hub"]
                original_publish = hub._publish_to_subscribers
                failed_events = []

                def fail_event(subscribers, event):
                    if event.get("type") == "decision.packet" and not failed_events:
                        failed_events.append(True)
                        raise RuntimeError("event delivery fault")
                    return original_publish(subscribers, event)

                monkeypatch.setattr(hub, "_publish_to_subscribers", fail_event)

            execute_resp = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "waiting-approval-k1",
                },
                json=binding,
            )
            assert execute_resp.status == 200

            if cleanup == "initial_pre_dispatch_cancel":
                hub = client.server.app["ui_hub"]
                for _ in range(50):
                    state = await hub.get_session_workflow(session_id)
                    if state["active_task"]["status"] != "running":
                        break
                    await asyncio.sleep(0.01)
                assert state["active_task"]["status"] == "cancelled"
                assert executed == []
                assert len(_loop_checkpoints()) == 0
                return

            if cleanup == "queued_cancel":
                # Wait for registration before signalling, while its Agent lock is held.
                for _ in range(50):
                    if scope in registry._active:
                        break
                    await asyncio.sleep(0.01)
                assert scope in registry._active
                cancelled = await client.post(
                    "/ui/api/plan/cancel", headers={"X-Slavik-Session": session_id}
                )
                assert cancelled.status == 200
                state = await hub.get_session_workflow(session_id)
                assert state["active_plan"]["status"] == "cancelled"
                assert state["active_task"]["status"] == "cancelled"
                assert executed == []
                assert len(_loop_checkpoints()) == 0
                return

            if cleanup == "initial_model_conflict":
                await asyncio.wait_for(resolved.wait(), timeout=1)

                async def missing_model(scope_session):
                    return None

                monkeypatch.setattr(resolver, "resolve_main", missing_model)
                lock.release()
                for _ in range(30):
                    state = await hub.get_session_workflow(session_id)
                    if state["active_task"]["status"] == "failed":
                        break
                    await asyncio.sleep(0.02)
                assert state["active_task"]["status"] == "failed"
                assert state["active_plan"]["status"] == "failed"
                assert executed == []
                assert len(_loop_checkpoints()) == 0
                return

            if cleanup == "approval_publication_fault":
                for _ in range(30):
                    state = await hub.get_session_workflow(session_id)
                    if state["active_task"]["status"] == "failed":
                        break
                    await asyncio.sleep(0.02)
                assert failed_publication == [True]
                assert state["active_task"]["status"] == "failed"
                assert await hub.get_session_decision(session_id) is None
                assert len(_loop_checkpoints()) == 0
                assert executed == []
                return

            if cleanup == "initial_active_cancel":
                assert await asyncio.to_thread(entered.wait, 1)
                cancelled = await client.post(
                    "/ui/api/plan/cancel",
                    headers={"X-Slavik-Session": session_id},
                )
                assert cancelled.status == 200
                assert (await hub.get_session_workflow(session_id))["active_task"][
                    "status"
                ] == "cancelled"
                assert len(executed) == 1
                # Отмена прервала шаг после выполненного вызова: частичный
                # шаг сохраняется как failed с фактическим числом вызовов,
                # а терминальная проекция loop — cancelled.
                execution = await _wait_loop_execution()
                state = await hub.get_session_workflow(session_id)
                assert state["active_task"]["status"] == "cancelled"
                assert state["active_plan"]["status"] == "cancelled"
                assert state["active_plan"]["steps"][0]["status"] == "failed"
                assert execution.get("terminal_reason") == "cancelled"
                assert execution.get("tool_calls_used") == 1
                assert len(_loop_checkpoints()) == 0
                return

            waiting = False
            decision_id = None
            for _ in range(20):
                await asyncio.sleep(0.02)
                state_resp = await client.get(
                    "/ui/api/state",
                    headers={"X-Slavik-Session": session_id},
                )
                assert state_resp.status == 200
                state_payload = await state_resp.json()
                active_task = state_payload.get("active_task")
                decision = state_payload.get("decision")
                if isinstance(active_task, dict):
                    execution = active_task.get("execution")
                    if (
                        isinstance(execution, dict)
                        and execution.get("status") == "waiting_approval"
                    ):
                        assert active_task.get("current_step_id")
                        if isinstance(decision, dict):
                            context_raw = decision.get("context")
                            assert isinstance(context_raw, dict)
                            assert context_raw.get("source_endpoint") == "plan.execute_runner"
                            decision_id_raw = decision.get("id")
                            assert isinstance(decision_id_raw, str)
                            decision_id = decision_id_raw
                            waiting = True
                            break
            assert waiting is True
            assert isinstance(decision_id, str)

            if cleanup == "approval_event_fault":
                assert failed_events == [True]
            builds_before_resume = agent.brain_builds
            hub = client.server.app["ui_hub"]
            if cleanup == "cancel_storage_fault":
                before_workflow = await hub.get_session_workflow(session_id)
                before_decision = await hub.get_session_decision(session_id)
                before_checkpoint_id = before_workflow["active_task"]["execution"]["checkpoint_id"]
                before_checkpoint = _loop_checkpoints().peek(before_checkpoint_id)
                assert before_checkpoint is not None
                original_save = hub._storage.save_session

                def fail_cancel_save(state, *, expected_security_revision=None):
                    if state.decision is None or state.active_task.get("status") == "cancelled":
                        raise RuntimeError("cancel storage fault")
                    return original_save(
                        state, expected_security_revision=expected_security_revision
                    )

                monkeypatch.setattr(hub._storage, "save_session", fail_cancel_save)
                response = await client.post(
                    "/ui/api/plan/cancel", headers={"X-Slavik-Session": session_id}
                )
                assert response.status == 500
                assert _loop_checkpoints().peek(before_checkpoint_id) is before_checkpoint
                assert await hub.get_session_workflow(session_id) == before_workflow
                assert await hub.get_session_decision(session_id) == before_decision
                assert executed == []
                monkeypatch.setattr(hub._storage, "save_session", original_save)
                response = await client.post(
                    "/ui/api/plan/cancel", headers={"X-Slavik-Session": session_id}
                )
                assert response.status == 200
                assert len(_loop_checkpoints()) == 0
                assert await hub.get_session_decision(session_id) is None
                assert (await hub.get_session_workflow(session_id))["active_task"][
                    "status"
                ] == "cancelled"
                return

            if cleanup == "reject_storage_fault":
                before_workflow = await hub.get_session_workflow(session_id)
                before_decision = await hub.get_session_decision(session_id)
                before_checkpoint_id = before_workflow["active_task"]["execution"]["checkpoint_id"]
                before_checkpoint = _loop_checkpoints().peek(before_checkpoint_id)
                assert before_checkpoint is not None
                assert not await hub.set_session_workflow_and_decision(
                    session_id,
                    mode="act",
                    active_plan=before_workflow["active_plan"],
                    active_task=before_workflow["active_task"],
                    decision=before_decision,
                    expected_decision_id="foreign-decision",
                    expected_decision_status="pending",
                )
                assert not await hub.set_session_workflow_and_decision(
                    session_id,
                    mode="act",
                    active_plan=before_workflow["active_plan"],
                    active_task=before_workflow["active_task"],
                    decision=before_decision,
                    expected_decision_id=decision_id,
                    expected_decision_status="executing",
                )
                assert await hub.get_session_workflow(session_id) == before_workflow
                assert await hub.get_session_decision(session_id) == before_decision
                original_save = hub._storage.save_session

                def fail_rejected_save(state, *, expected_security_revision=None):
                    if state.decision and state.decision.get("status") == "rejected":
                        raise RuntimeError("reject storage fault")
                    return original_save(
                        state, expected_security_revision=expected_security_revision
                    )

                monkeypatch.setattr(hub._storage, "save_session", fail_rejected_save)
                response = await client.post(
                    "/ui/api/decision/respond",
                    headers={"X-Slavik-Session": session_id},
                    json={"session_id": session_id, "decision_id": decision_id, "choice": "reject"},
                )
                assert response.status == 500
                assert await hub.get_session_workflow(session_id) == before_workflow
                assert await hub.get_session_decision(session_id) == before_decision
                assert _loop_checkpoints().peek(before_checkpoint_id) is before_checkpoint
                assert executed == []
                monkeypatch.setattr(hub._storage, "save_session", original_save)
                response = await client.post(
                    "/ui/api/decision/respond",
                    headers={"X-Slavik-Session": session_id},
                    json={"session_id": session_id, "decision_id": decision_id, "choice": "reject"},
                )
                assert response.status == 200
                state = await hub.get_session_workflow(session_id)
                assert state["active_task"]["status"] == "failed"
                assert (await hub.get_session_decision(session_id))["status"] == "rejected"
                assert len(_loop_checkpoints()) == 0
                assert executed == []
                return

            if cleanup == "reject_no_model":
                from server.http.handlers import decision as decision_handler

                async def forbidden_resolution(*args, **kwargs):
                    raise AssertionError("cleanup must borrow existing owner")

                monkeypatch.setattr(decision_handler, "_resolve_agent", forbidden_resolution)
            if cleanup in {"reject", "reject_no_model", "reset", "cancel"}:
                if cleanup in {"reject", "reject_no_model"}:
                    response = await client.post(
                        "/ui/api/decision/respond",
                        headers={"X-Slavik-Session": session_id},
                        json={
                            "session_id": session_id,
                            "decision_id": decision_id,
                            "choice": "reject",
                        },
                    )
                elif cleanup == "cancel":
                    response = await client.post(
                        "/ui/api/plan/cancel",
                        headers={"X-Slavik-Session": session_id},
                    )
                    assert await hub.get_session_decision(session_id) is None
                else:
                    response = await client.post(
                        "/ui/api/runtime/init",
                        headers={"X-Slavik-Session": session_id},
                        json={"confirm": True, "force": True},
                    )
                assert response.status == 200
                assert len(_loop_checkpoints()) == 0
                assert executed == []
                return
            if cleanup == "claim_fault":
                import server.http.common.workflow_runtime as workflow_runtime_module
                from core.plan_execute import PlanLoopContinuationUnavailable
                from server.agent_provider import AgentScope

                checkpoint_id = active_task["execution"]["checkpoint_id"]
                checkpoint = _loop_checkpoints().peek(checkpoint_id)
                assert checkpoint is not None
                store = client.server.app["session_store"]
                scope = AgentScope(
                    principal_id=await hub.get_session_principal_id(session_id),
                    session_id=session_id,
                )
                await store.approve(scope, {"SUDO"})
                prior_categories = await store.get_categories(scope)
                original_resume = workflow_runtime_module.resume_approved_plan

                def fail_claim(*args, **kwargs):
                    raise PlanLoopContinuationUnavailable("plan_loop_continuation_unavailable")

                monkeypatch.setattr(workflow_runtime_module, "resume_approved_plan", fail_claim)
                rejected = await client.post(
                    "/ui/api/decision/respond",
                    headers={"X-Slavik-Session": session_id},
                    json={"session_id": session_id, "decision_id": decision_id, "choice": choice},
                )
                assert rejected.status == 409
                assert _loop_checkpoints().peek(checkpoint_id) is checkpoint
                assert executed == []
                assert await store.get_categories(scope) == prior_categories
                assert (await hub.get_session_decision(session_id))["status"] == "pending"
                monkeypatch.setattr(
                    workflow_runtime_module, "resume_approved_plan", original_resume
                )

            if cleanup == "projection_fault":
                from server.http.common import workflow_runtime

                def fail_projection(**kwargs):
                    raise RuntimeError("projection fault")

                monkeypatch.setattr(
                    workflow_runtime, "_plan_loop_execution_payload", fail_projection
                )
            elif cleanup == "publication_fault":
                original_publish = hub.set_session_workflow

                async def fail_terminal_publish(*args, **kwargs):
                    task = kwargs.get("active_task")
                    if isinstance(task, dict) and task.get("status") in {"completed", "failed"}:
                        raise RuntimeError("publication fault")
                    return await original_publish(*args, **kwargs)

                monkeypatch.setattr(hub, "set_session_workflow", fail_terminal_publish)

            if cleanup == "resume_approval_publication_fault":
                original_save = hub._storage.save_session
                failed_publication = []

                def fail_new_approval_save(state, *, expected_security_revision=None):
                    if (
                        state.decision is not None
                        and state.decision["id"] != decision_id
                        and not failed_publication
                    ):
                        failed_publication.append(True)
                        raise RuntimeError("resumed approval storage fault")
                    return original_save(
                        state, expected_security_revision=expected_security_revision
                    )

                monkeypatch.setattr(hub._storage, "save_session", fail_new_approval_save)

            if cleanup == "active_cancel":
                import threading

                from server.agent_provider import AgentScope

                entered, release = threading.Event(), threading.Event()

                def blocked_tool(request):
                    executed.append(request)
                    entered.set()
                    assert release.wait(timeout=2)
                    return ToolResult.success({"output": "completed during cancellation"})

                agent.tool_registry.register(
                    "mwv_network",
                    blocked_tool,
                    enabled=True,
                    capability="read",
                    risk_classes=["network"],
                    description="Diagnostic read",
                    parameters_schema={"type": "object"},
                )
                registry = client.server.app["plan_cancellation_registry"]
                original_cancel = registry.request_cancel

                def cancel_and_release(scope, task_id):
                    cancelled = original_cancel(scope, task_id)
                    assert cancelled
                    release.set()
                    return cancelled

                monkeypatch.setattr(registry, "request_cancel", cancel_and_release)
                approval = asyncio.create_task(
                    client.post(
                        "/ui/api/decision/respond",
                        headers={"X-Slavik-Session": session_id},
                        json={
                            "session_id": session_id,
                            "decision_id": decision_id,
                            "choice": choice,
                        },
                    )
                )
                assert await asyncio.to_thread(entered.wait, 1)
                assert (
                    original_cancel(AgentScope("foreign", session_id), active_task["task_id"])
                    is False
                )
                cancelled = await client.post(
                    "/ui/api/plan/cancel",
                    headers={"X-Slavik-Session": session_id},
                )
                assert cancelled.status == 200
                assert (await approval).status == 200
                state = await hub.get_session_workflow(session_id)
                assert state["active_task"]["status"] == "cancelled"
                assert len(executed) == 1
                # Отмена прервала шаг после выполненного вызова: частичный
                # шаг сохраняется как failed с фактическим числом вызовов
                # (не waiting_approval и не done), план — cancelled.
                state = await hub.get_session_workflow(session_id)
                assert state["active_task"]["status"] == "cancelled"
                assert state["active_plan"]["steps"][0]["status"] == "failed"
                execution = state["active_task"].get("execution")
                assert isinstance(execution, dict)
                assert execution.get("runner") == "canonical_tool_loop"
                assert execution.get("terminal_reason") == "cancelled"
                assert execution.get("tool_calls_used") == 1
                assert len(_loop_checkpoints()) == 0
                assert (await hub.get_session_decision(session_id))["status"] == "resolved"
                return

            approve_resp = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session_id},
                json={
                    "session_id": session_id,
                    "decision_id": decision_id,
                    "choice": choice,
                },
            )
            assert approve_resp.status == 200

            if cleanup == "resume_approval_publication_fault":
                assert failed_publication == [True]
                assert len(executed) == 1
                assert len(_loop_checkpoints()) == 0
                assert (await hub.get_session_decision(session_id))["status"] == "resolved"
                assert (await hub.get_session_workflow(session_id))["active_task"][
                    "status"
                ] == "failed"
                return

            if choice == "approve_once":
                assert len(executed) == 1
                next_decision = await client.server.app["ui_hub"].get_session_decision(session_id)
                assert next_decision["id"] != decision_id
                assert next_decision["status"] == "pending"
                next_response = await client.post(
                    "/ui/api/decision/respond",
                    headers={"X-Slavik-Session": session_id},
                    json={
                        "session_id": session_id,
                        "decision_id": next_decision["id"],
                        "choice": "approve_once",
                    },
                )
                assert next_response.status == 200
            assert [item.args["index"] for item in executed] == [1, 2]
            assert len(_loop_checkpoints()) == 0
            assert agent.brain_builds == builds_before_resume
            if cleanup in {"projection_fault", "publication_fault"}:
                assert (await hub.get_session_decision(session_id))["status"] == "resolved"
                state = await hub.get_session_workflow(session_id)
                if cleanup == "projection_fault":
                    # Проекция упала: план failed с честной причиной.
                    assert state["active_task"]["status"] == "failed"
                    execution = state["active_task"].get("execution")
                    assert isinstance(execution, dict)
                    assert execution.get("runner") == "canonical_tool_loop"
                    assert execution.get("error") == "terminal_projection_failed"
                else:
                    # Публикация терминала упала: состояние так и не село.
                    assert state["active_task"]["status"] == "running"
                return
            completed = False
            for _ in range(30):
                await asyncio.sleep(0.02)
                state_resp = await client.get(
                    "/ui/api/state",
                    headers={"X-Slavik-Session": session_id},
                )
                assert state_resp.status == 200
                state_payload = await state_resp.json()
                active_task = state_payload.get("active_task")
                if isinstance(active_task, dict) and active_task.get("status") == "completed":
                    execution = active_task.get("execution")
                    assert isinstance(execution, dict)
                    assert execution.get("runner") == "canonical_tool_loop"
                    assert execution.get("terminal_reason") == "completed"
                    assert execution.get("verification") == "not_applicable"
                    completed = True
                    break
            assert completed is True
            before_cancel = await hub.get_session_workflow(session_id)
            response = await client.post(
                "/ui/api/plan/cancel",
                headers={"X-Slavik-Session": session_id},
            )
            assert response.status == 200
            assert await hub.get_session_workflow(session_id) == before_cancel
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_draft_allows_audit_soft_cap(tmp_path) -> None:
    class PlanAuditAgent(DummyAgent):
        def __init__(self) -> None:
            super().__init__()
            self.registry = ToolRegistry()
            self.registry.register("workspace_list", ListFilesTool(), capability="read")
            self.registry.register("workspace_read", ReadFileTool(), capability="read")
            self.registry.set_execution_policy(mode="plan")

        def apply_runtime_workspace_root(self, workspace_root):
            # The audit reads the session's real root, so keep it; the
            # base double redirects to its own empty workspace.
            self.runtime_workspace_root = workspace_root

        def _audit_workspace(self):
            # Adopt the session's real root as a managed workspace
            # (E04-T02), cached per root: the audit reads real files
            # through a real gateway, so the root needs a binding.
            root_raw = self.runtime_workspace_root
            if not isinstance(root_raw, str) or not root_raw.strip():
                return None
            root = Path(root_raw)
            if not root.is_dir():
                return None
            cached = getattr(self, "_audit_managed", None)
            if cached is not None and cached.root == root:
                return cached
            root.chmod(0o700)
            info = os.stat(root)
            parent_info = os.stat(root.parent)
            managed = ManagedWorkspace(
                root,
                principal_id="local",
                identity=(info.st_dev, info.st_ino),
                parent_identity=(parent_info.st_dev, parent_info.st_ino),
            )
            self._audit_managed = managed
            return managed

        def call_tool(self, name, args=None, raw_input=None):
            del raw_input
            managed = self._audit_workspace()
            if managed is None:
                return ToolGateway(self.registry).call(ToolRequest(name, args or {}))
            gateway = ToolGateway(
                self.registry,
                approval_context=ApprovalContext(False, "ui-plan-audit", set()),
                workspace_access=WorkspaceAccess(managed, "local", "ui-plan-audit"),
            )
            with workspace_root_context(managed.root):
                return gateway.call(ToolRequest(name, args or {}))

    async def run() -> None:
        client = await _create_client(PlanAuditAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            workspace_root = tmp_path / "audit-soft-cap-workspace"
            workspace_root.mkdir(parents=True, exist_ok=True)
            for idx in range(PLAN_AUDIT_MAX_READ_FILES + 3):
                (workspace_root / f"audit_{idx}.py").write_text(
                    f"print('audit-{idx}')\n",
                    encoding="utf-8",
                )
            hub: UIHub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session_id, str(workspace_root))

            mode_resp = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "plan"},
            )
            assert mode_resp.status == 200

            draft_resp = await client.post(
                "/ui/api/plan/draft",
                headers={"X-Slavik-Session": session_id},
                json={"goal": "Проверка soft-cap audit"},
            )
            assert draft_resp.status == 200
            draft_payload = await draft_resp.json()
            plan_raw = draft_payload.get("active_plan")
            assert isinstance(plan_raw, dict)
            assert plan_raw.get("status") == "draft"
            audit_usage = draft_payload.get("audit_usage")
            assert isinstance(audit_usage, dict)
            read_files = audit_usage.get("read_files")
            assert isinstance(read_files, int)
            assert read_files == PLAN_AUDIT_MAX_READ_FILES
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_ask_mode_does_not_hard_block_action_intent() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "/sh ls"},
            )
            assert response.status == 200
            payload = await response.json()
            messages = payload.get("messages")
            assert isinstance(messages, list)
            assert messages
            last = messages[-1]
            assert isinstance(last, dict)
            content = last.get("content")
            assert isinstance(content, str)
            assert "ASK_MODE_NO_ACTIONS" not in content
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_requires_model_selection() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            runtime_model_state = client.server.app["runtime_model_state"]
            await runtime_model_state.set_global_main(None)
            response = await client.post("/ui/api/chat/send", json={"content": "Ping"})
            assert response.status == 409
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "model_not_selected"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_in_ask_mode_does_not_require_root_gate_for_action_text() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "исправь тесты в проекте"},
            )
            assert response.status == 200
            payload = await response.json()
            decision = payload.get("decision")
            assert decision is None
            output_raw = payload.get("output")
            assert isinstance(output_raw, dict)
            content_raw = output_raw.get("content")
            assert isinstance(content_raw, str)
            assert content_raw.strip()
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_models_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: ([f"{provider}-1", f"{provider}-2"], None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.get("/ui/api/models")
            assert response.status == 200
            payload = await response.json()
            providers = payload.get("providers")
            assert isinstance(providers, list)
            names = {item.get("provider") for item in providers if isinstance(item, dict)}
            assert names == {"local", "openrouter", "xai", "inception", "deepseek"}
            for item in providers:
                assert isinstance(item, dict)
                models = item.get("models")
                assert isinstance(models, list)
                assert len(models) == 2
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_in_auto_mode_returns_auto_state_and_progress_event() -> None:
    class AutoStateAgent(DummyAgent):
        def __init__(self) -> None:
            super().__init__()
            self.last_auto_state = {
                "run_id": "auto-test-1",
                "status": "completed",
                "goal": "goal",
                "pool_size": 3,
                "started_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:01+00:00",
                "planner": {"status": "completed"},
                "plan": {"plan_id": "p1", "goal": "goal", "shards": []},
                "coders": [],
                "merge": {"status": "completed", "changed_paths": []},
                "verifier": {"status": "passed", "command": ["check"], "exit_code": 0},
                "approval": None,
                "error": None,
            }

        def drain_auto_progress_events(self):  # noqa: ANN001
            return [dict(self.last_auto_state)]

        def respond(self, messages, *, auto_capture=None) -> AgentResponse:  # noqa: ANN001
            del messages
            return AgentResponse("auto ok")

    async def run() -> None:
        client = await _create_client(AutoStateAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            to_auto = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "auto"},
            )
            assert to_auto.status == 200

            events_response = await client.get(
                f"/ui/api/chat/events/{session_id}",
                headers={"X-Slavik-Session": session_id},
            )
            assert events_response.status == 200
            try:
                # E01-T08: root-gate больше не срабатывает (его триггером был
                # legacy classifier) — auto-запрос исполняется напрямую.
                send_resp = await client.post(
                    "/ui/api/chat/send",
                    headers={"X-Slavik-Session": session_id},
                    json={"content": "исправь тесты и обнови файл src/main.py"},
                )
                assert send_resp.status == 200
                send_payload = await send_resp.json()
                assert send_payload.get("decision") is None
                auto_state = send_payload.get("auto_state")
                assert isinstance(auto_state, dict)
                assert auto_state.get("status") == "completed"

                events = await _read_sse_events(events_response, max_events=20)
                auto_events = [event for event in events if event.get("type") == "auto.progress"]
                assert auto_events
            finally:
                events_response.close()
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_in_auto_mode_chat_like_request_skips_root_gate() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            to_auto = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "auto"},
            )
            assert to_auto.status == 200

            send_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "Какой софт нужен для Raspberry Pi 4 для умной колонки?"},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            assert send_payload.get("decision") is None
            output_raw = send_payload.get("output")
            assert isinstance(output_raw, dict)
            content_raw = output_raw.get("content")
            assert isinstance(content_raw, str)
            assert content_raw.strip()
            auto_state = send_payload.get("auto_state")
            if isinstance(auto_state, dict):
                assert auto_state.get("status") != "failed_worker"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_chat_send_appends_guidance_for_auto_missing_target_path() -> None:
    class AutoMissingPathAgent(DummyAgent):
        def respond(self, messages, *, auto_capture=None) -> AgentResponse:  # noqa: ANN001
            del messages
            self.last_auto_state = {
                "run_id": "auto-missing-path-1",
                "status": "failed_worker",
                "goal": "goal",
                "pool_size": 3,
                "started_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:01+00:00",
                "planner": {"status": "completed"},
                "plan": {"plan_id": "p1", "goal": "goal", "shards": []},
                "coders": [],
                "merge": {"status": "failed"},
                "verifier": None,
                "approval": None,
                "error": "Не указан путь к файлу workspace для записи.",
                "error_code": "missing_target_path",
            }
            return AgentResponse("AUTO не смог завершить шаг.")

    async def run() -> None:
        client = await _create_client(AutoMissingPathAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)
            await _select_local_model(client, session_id)

            to_auto = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "auto"},
            )
            assert to_auto.status == 200

            send_resp = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session_id},
                json={"content": "Подскажи архитектуру для умной колонки на Raspberry Pi."},
            )
            assert send_resp.status == 200
            send_payload = await send_resp.json()
            output_raw = send_payload.get("output")
            assert isinstance(output_raw, dict)
            content_raw = output_raw.get("content")
            assert isinstance(content_raw, str)
            assert "нужен явный путь к файлу" in content_raw
            assert "создай docs/raspberry-setup.md" in content_raw
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_session_model_not_found_suggests_closest(monkeypatch) -> None:
    monkeypatch.setattr(
        "server.http_api._fetch_provider_models",
        lambda provider, **kwargs: (["grok-4", "grok-3-mini"], None)
        if provider == "xai"
        else (["local-default"], None),
    )

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            response = await client.post(
                "/ui/api/session-model",
                headers={"X-Slavik-Session": "session-1"},
                json={"provider": "xai", "model": "grok-4x"},
            )
            assert response.status == 404
            payload = await response.json()
            error = payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "model_not_found"
            message = error.get("message")
            assert isinstance(message, str)
            assert "Выберите модель из списка доступных" in message
            details = error.get("details")
            assert isinstance(details, dict)
            assert details.get("suggestion") == "grok-4"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_execute_rejects_second_start_when_running(monkeypatch) -> None:  # noqa: ANN001
    async def _slow_runner(**kwargs) -> None:  # noqa: ANN003
        del kwargs
        await asyncio.sleep(0.2)

    monkeypatch.setattr("server.http.handlers.plan._run_plan_runner", _slow_runner)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            binding = await _prepare_approved_plan(client, session_id, switch_to_act=True)

            first = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "second-start-k1",
                },
                json=binding,
            )
            assert first.status == 200
            first_payload = await first.json()
            active_task = first_payload.get("active_task")
            assert isinstance(active_task, dict)
            assert active_task.get("status") == "running"

            second = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "second-start-k2",
                },
                json=binding,
            )
            assert second.status == 409
            second_payload = await second.json()
            error = second_payload.get("error")
            assert isinstance(error, dict)
            assert error.get("code") == "task_already_running"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_execute_records_unavailable_subscription(monkeypatch) -> None:  # noqa: ANN001
    from server.http.handlers import plan

    runner = plan._run_plan_runner

    async def run() -> None:
        finished = asyncio.Event()

        async def tracked_runner(**kwargs):  # noqa: ANN003, ANN202
            try:
                return await runner(**kwargs)
            finally:
                finished.set()

        monkeypatch.setattr(plan, "_run_plan_runner", tracked_runner)
        client = await _create_client(DummyAgent())
        try:
            session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
            binding = await _prepare_approved_plan(client, session_id, switch_to_act=True)
            hub = client.server.app["ui_hub"]
            await hub.set_session_model(session_id, "chatgpt-plan-" + "a" * 32, "gpt")
            response = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "unavailable-sub-k1",
                },
                json=binding,
            )
            assert response.status == 200
            await asyncio.wait_for(finished.wait(), timeout=2)
            active_task = (await hub.get_session_workflow(session_id))["active_task"]
            assert active_task["status"] == "failed"
            assert active_task["execution"]["error"] == "chatgpt_plan_unavailable"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_execute_parallel_race_allows_only_one_runner(monkeypatch) -> None:  # noqa: ANN001
    async def _slow_runner(**kwargs) -> None:  # noqa: ANN003
        del kwargs
        await asyncio.sleep(0.2)

    monkeypatch.setattr("server.http.handlers.plan._run_plan_runner", _slow_runner)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            binding = await _prepare_approved_plan(client, session_id, switch_to_act=True)

            async def _execute_once(key):
                return await client.post(
                    "/ui/api/plan/execute",
                    headers={"X-Slavik-Session": session_id, "Idempotency-Key": key},
                    json=binding,
                )

            first_resp, second_resp = await asyncio.gather(
                _execute_once("race-k1"), _execute_once("race-k2")
            )
            statuses = sorted([first_resp.status, second_resp.status])
            assert statuses == [200, 409]

            payloads = [await first_resp.json(), await second_resp.json()]
            success = next((item for item in payloads if item.get("ok") is True), None)
            conflict = next(
                (item for item in payloads if isinstance(item.get("error"), dict)),
                None,
            )
            assert isinstance(success, dict)
            assert isinstance(conflict, dict)
            conflict_error = conflict.get("error")
            assert isinstance(conflict_error, dict)
            assert conflict_error.get("code") == "task_already_running"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_execute_idempotency_key_matrix(monkeypatch) -> None:  # noqa: ANN001
    async def _slow_runner(**kwargs) -> None:  # noqa: ANN003
        del kwargs
        await asyncio.sleep(0.2)

    monkeypatch.setattr("server.http.handlers.plan._run_plan_runner", _slow_runner)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            binding = await _prepare_approved_plan(client, session_id, switch_to_act=True)
            headers = {
                "X-Slavik-Session": session_id,
                "Idempotency-Key": "plan-exec-k1",
            }

            first = await client.post(
                "/ui/api/plan/execute",
                headers=headers,
                json=binding,
            )
            assert first.status == 200
            first_payload = await first.json()
            first_task = first_payload.get("active_task")
            assert isinstance(first_task, dict)
            first_task_id = first_task.get("task_id")
            assert isinstance(first_task_id, str)

            replay = await client.post(
                "/ui/api/plan/execute",
                headers=headers,
                json=binding,
            )
            assert replay.status == 200
            replay_payload = await replay.json()
            replay_task = replay_payload.get("active_task")
            assert isinstance(replay_task, dict)
            assert replay_task.get("task_id") == first_task_id

            conflict = await client.post(
                "/ui/api/plan/execute",
                headers=headers,
                json={**binding, "client_nonce": "different"},
            )
            assert conflict.status == 409
            conflict_payload = await conflict.json()
            conflict_error = conflict_payload.get("error")
            assert isinstance(conflict_error, dict)
            assert conflict_error.get("code") == "idempotency_key_reused"

            no_key = await client.post(
                "/ui/api/plan/execute",
                headers={"X-Slavik-Session": session_id},
                json=binding,
            )
            assert no_key.status == 400
            no_key_payload = await no_key.json()
            no_key_error = no_key_payload.get("error")
            assert isinstance(no_key_error, dict)
            assert no_key_error.get("code") == "idempotency_key_required"
        finally:
            await client.close()

    asyncio.run(run())


def test_compute_plan_completion_state_matrix() -> None:
    assert (
        compute_plan_completion_state(
            {
                "steps": [
                    {"step_id": "s1", "status": "done"},
                    {"step_id": "s2", "status": "done"},
                ]
            }
        )
        == "completed"
    )
    assert (
        compute_plan_completion_state(
            {
                "steps": [
                    {"step_id": "s1", "status": "done"},
                    {"step_id": "s2", "status": "failed"},
                ]
            }
        )
        == "failed"
    )
    assert (
        compute_plan_completion_state(
            {
                "steps": [
                    {"step_id": "s1", "status": "done"},
                    {"step_id": "s2", "status": "waiting_approval"},
                ]
            }
        )
        == "running"
    )
    assert (
        compute_plan_completion_state(
            {
                "steps": [
                    {"step_id": "s1", "status": "done"},
                    {"step_id": "s2", "status": "blocked"},
                ]
            }
        )
        == "running"
    )


def test_ui_plan_edit_after_execute_start_is_rejected(monkeypatch) -> None:  # noqa: ANN001
    async def _slow_runner(**kwargs) -> None:  # noqa: ANN003
        del kwargs
        await asyncio.sleep(0.2)

    monkeypatch.setattr("server.http.handlers.plan._run_plan_runner", _slow_runner)

    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            binding = await _prepare_approved_plan(client, session_id, switch_to_act=True)
            execute_resp = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "edit-after-exec-k1",
                },
                json=binding,
            )
            assert execute_resp.status == 200
            workflow = await client.server.app["ui_hub"].get_session_workflow(session_id)
            assert workflow["mode"] == "act"
            assert workflow["active_task"]["status"] == "running"
            current_plan = workflow["active_plan"]

            edit_resp = await client.post(
                "/ui/api/plan/edit",
                headers={"X-Slavik-Session": session_id},
                json={
                    **_plan_binding(current_plan),
                    "operation": {
                        "op": "update_step",
                        "step_id": "step-1",
                        "changes": {"title": "Too late"},
                    },
                },
            )
            assert edit_resp.status == 409
            assert (await edit_resp.json())["error"]["code"] == "mode_not_plan"
            workflow = await client.server.app["ui_hub"].get_session_workflow(session_id)
            assert workflow["mode"] == "act"
            assert workflow["active_task"]["status"] == "running"
        finally:
            await client.close()

    asyncio.run(run())


def test_ui_plan_execute_two_step_flow_uses_separate_keys() -> None:
    async def run() -> None:
        client = await _create_client(DummyAgent())
        try:
            status_resp = await client.get("/ui/api/status")
            status_payload = await status_resp.json()
            session_id = status_payload.get("session_id")
            assert isinstance(session_id, str)

            binding = await _prepare_approved_plan(client, session_id, switch_to_act=False)
            plan_step = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "two-step-k1",
                },
                json=binding,
            )
            assert plan_step.status == 409
            assert (await plan_step.json())["error"]["code"] == "switch_to_act_required"

            # The same key cannot cover the act step: the fingerprint includes
            # mode, so replaying K1 in act mode is a conflict, not execution.
            to_act = await client.post(
                "/ui/api/mode",
                headers={"X-Slavik-Session": session_id},
                json={"mode": "act", "confirm": True},
            )
            assert to_act.status == 200
            reused = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "two-step-k1",
                },
                json=binding,
            )
            assert reused.status == 409
            assert (await reused.json())["error"]["code"] == "idempotency_key_reused"

            act_step = await client.post(
                "/ui/api/plan/execute",
                headers={
                    "X-Slavik-Session": session_id,
                    "Idempotency-Key": "two-step-k2",
                },
                json=binding,
            )
            assert act_step.status == 200
        finally:
            await client.close()

    asyncio.run(run())
