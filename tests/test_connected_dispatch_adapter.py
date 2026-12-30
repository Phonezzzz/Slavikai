from __future__ import annotations

import asyncio
from dataclasses import replace

from server.connected_session_dispatch import ConnectedSessionDispatch
from shared.executor_protocol import ExecutorBinding
from shared.models import ToolRequest, ToolResult
from shared.project_pin import ProjectPin
from shared.workspace_binding import WorkspaceFileBudget


class Router:
    def __init__(self, binding):
        self.assignment = binding
        self.calls = []
        self.online = True

    def binding(self, principal_id, project_id):
        return (
            self.assignment
            if (principal_id, project_id)
            == (self.assignment.principal_id, self.assignment.project_id)
            else None
        )

    def supports(self, binding, name):
        return (
            self.online
            and binding == self.assignment
            and name in {"workspace_read", "workspace_write"}
        )

    async def dispatch(self, binding, run_id, operation_id, name, args, *, file_limit=None):
        self.calls.append((binding, run_id, operation_id, name, args, file_limit))
        return ToolResult.success({"remote": True})


def test_exact_binding_and_budget_on_connected_worker():
    async def run():
        binding = ExecutorBinding("owner", "project", "machine", "gen", 1, "root")
        router = Router(binding)
        pin = ProjectPin(binding.project_id, binding.digest)
        source = {"pin": pin}
        adapter = ConnectedSessionDispatch(
            principal_id="owner",
            session_id="session",
            pin=pin,
            router=router,
            loop=asyncio.get_running_loop(),
            current_pin=lambda: source["pin"],
        )
        assert adapter.supports("workspace_read") and not adapter.supports("desktop_file_read")
        assert adapter.allows_local("capability_lookup") and not adapter.allows_local("shell")
        request = ToolRequest(
            "workspace_write",
            {"path": "a.py", "content": "hello"},
            workspace_binding=adapter.workspace_binding("session"),
            workspace_file_budget=WorkspaceFileBudget(3, frozenset({"b.py"})),
        )
        result = await asyncio.to_thread(adapter.dispatch, request, run_id="run", operation_id="op")
        assert result.ok
        assert router.calls == [(binding, "run", "op", "workspace_write", request.args, 3)]
        for bad in [
            replace(request, workspace_binding=None),
            ToolRequest("shell", {"command": "pwd"}),
        ]:
            assert not (
                await asyncio.to_thread(adapter.dispatch, bad, run_id="run", operation_id="other")
            ).ok
        source["pin"] = None
        assert not (
            await asyncio.to_thread(adapter.dispatch, request, run_id="run", operation_id="late")
        ).ok
        assert len(router.calls) == 1

    asyncio.run(run())


def test_unbound_offline_and_event_loop_no_effect():
    async def run():
        binding = ExecutorBinding("owner", "project", "machine", "gen", 1, "root")
        router = Router(binding)
        pin = ProjectPin(binding.project_id, binding.digest)
        loop = asyncio.get_running_loop()
        adapter = ConnectedSessionDispatch(
            principal_id="owner",
            session_id="session",
            pin=pin,
            router=router,
            loop=loop,
            current_pin=lambda: pin,
        )
        request = ToolRequest(
            "workspace_read",
            {"path": "test"},
            workspace_binding=adapter.workspace_binding("session"),
        )
        assert not adapter.dispatch(request, run_id="run", operation_id="eventloop").ok
        router.online = False
        assert not (
            await asyncio.to_thread(adapter.dispatch, request, run_id="run", operation_id="offline")
        ).ok
        no_router = ConnectedSessionDispatch(
            principal_id="owner",
            session_id="session",
            pin=pin,
            router=None,
            loop=loop,
            current_pin=lambda: pin,
        )
        assert not no_router.supports("workspace_read")
        assert not (
            await asyncio.to_thread(
                no_router.dispatch, request, run_id="run", operation_id="disconnected"
            )
        ).ok
        assert router.calls == []

    asyncio.run(run())


def test_actual_agent_registrations_gateway_and_no_local_execution(tmp_path):
    from core.agent import Agent
    from core.task_run_storage import TaskRunStore
    from llm.brain_base import Brain
    from shared.task_run import RunScope, RunState, TransitionAuthority

    class NoModel(Brain):
        def generate(self, messages, config=None, tools=None):
            raise AssertionError("No provider call permitted")

    async def run():
        binding = ExecutorBinding("owner", "project", "machine", "gen", 1, "root")
        router = Router(binding)
        pin = ProjectPin("project", binding.digest)
        adapter = ConnectedSessionDispatch(
            principal_id="owner",
            session_id="session",
            pin=pin,
            router=router,
            loop=asyncio.get_running_loop(),
            current_pin=lambda: pin,
        )
        store = TaskRunStore(tmp_path / "run.db")
        scope = RunScope("owner", "session")
        admitted = store.admit(
            scope,
            request_key="connected-unit",
            goal="read source",
            mode="ask",
            request_fingerprint="a" * 64,
        )
        run = store.transition(
            scope,
            admitted.task_run_id,
            expected_version=admitted.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_claimed",
        )
        agent = Agent(
            brain=NoModel(),
            user_id="owner",
            connected_dispatch=adapter,
            run_stop_store=store,
            memory_db_path=str(tmp_path / "memory.db"),
            vectors_db_path=str(tmp_path / "vectors.db"),
            memory_companion_db_path=str(tmp_path / "mc.db"),
            memory_inbox_db_path=str(tmp_path / "inbox.db"),
            canonical_atoms_db_path=str(tmp_path / "atoms.db"),
        )
        agent.set_session_context("session", set())
        gateway = agent._build_tool_gateway(stop_run_id=run.task_run_id)
        names = {
            tool.name for tool in agent.tool_registry.list_tool_specs(policy=gateway.run_policy)
        }
        assert "workspace_read" in names and "capability_lookup" in names
        assert "shell" not in names and "desktop_file_read" not in names
        # Read through actual registry+Gateway with durable permit, not direct adapter.
        result = await asyncio.to_thread(
            gateway.call, ToolRequest("workspace_read", {"path": "source.py"})
        )
        assert result.ok and len(router.calls) == 1
        assert router.calls[0][1] == run.task_run_id and router.calls[0][2]
        # Remote adapter handles paths that do not exist on the backend.
        assert not (
            await asyncio.to_thread(
                gateway.call, ToolRequest("fs", {"operation": "read", "path": "source.py"})
            )
        ).ok
        assert len(router.calls) == 1

    asyncio.run(run())


def test_connected_verifier_only_internal_exact_pinned_criterion(tmp_path):
    from core.agent import Agent
    from core.task_run_storage import TaskRunStore
    from llm.brain_base import Brain
    from shared.task_run import RunScope, RunState, TransitionAuthority

    class NoModel(Brain):
        def generate(self, messages, config=None, tools=None):
            raise AssertionError("No model request")

    class VerifiedRouter(Router):
        def supports(self, binding, name):
            return super().supports(binding, name) or (
                self.online and binding == self.assignment and name == "executor_verify"
            )

        def criterion_sha256(self, binding):
            return "c" * 64 if binding == self.assignment else None

        async def dispatch(self, binding, run_id, operation_id, name, args, *, file_limit=None):
            self.calls.append((binding, run_id, operation_id, name, args, file_limit))
            return ToolResult.success(
                {"exit_code": 0, "stdout": "verified", "publication": "none", "changed_paths": []},
                meta={"execution_started": True, "workspace_changed_paths": []},
            )

    async def run():
        binding = ExecutorBinding("owner", "work", "machine", "gen", 1, "root")
        pin = ProjectPin("work", binding.digest)
        router = VerifiedRouter(binding)
        adapter = ConnectedSessionDispatch(
            principal_id="owner",
            session_id="session",
            pin=pin,
            router=router,
            loop=asyncio.get_running_loop(),
            current_pin=lambda: pin,
        )
        store = TaskRunStore(tmp_path / "run.db")
        scope = RunScope("owner", "session")
        admitted = store.admit(
            scope,
            request_key="connected-verify",
            goal="verify",
            mode="auto",
            request_fingerprint="d" * 64,
        )
        run = store.transition(
            scope,
            admitted.task_run_id,
            expected_version=admitted.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_claimed",
        )
        agent = Agent(
            brain=NoModel(),
            user_id="owner",
            connected_dispatch=adapter,
            run_stop_store=store,
            memory_db_path=str(tmp_path / "memory.db"),
            vectors_db_path=str(tmp_path / "vectors.db"),
            memory_companion_db_path=str(tmp_path / "mc.db"),
            memory_inbox_db_path=str(tmp_path / "inbox.db"),
            canonical_atoms_db_path=str(tmp_path / "atoms.db"),
        )
        agent.set_session_context("session", set())
        agent.set_runtime_state(
            mode="auto", active_plan=None, active_task=None, enforce_plan_guard=False
        )
        gateway = agent._build_tool_gateway(stop_run_id=run.task_run_id)
        assert not (
            await asyncio.to_thread(
                gateway.call, ToolRequest("executor_verify", {"criterion_sha256": "c" * 64})
            )
        ).ok
        assert not (await asyncio.to_thread(gateway.verify_connected, "d" * 64)).ok
        assert (await asyncio.to_thread(gateway.verify_connected, "c" * 64)).ok
        assert len(router.calls) == 1 and router.calls[0][3] == "executor_verify"
        assert "executor_verify" not in {
            tool.name for tool in agent.tool_registry.list_tool_specs(policy=gateway.run_policy)
        }

    asyncio.run(run())
