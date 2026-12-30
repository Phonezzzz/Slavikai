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
