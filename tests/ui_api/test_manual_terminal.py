from __future__ import annotations

import asyncio
from pathlib import Path

from core.approval_policy import ApprovalContext
from core.desktop_policy import DesktopPolicyRuntime
from core.desktop_runtime import DesktopExecutionControl
from core.desktop_security import DesktopPathSecurity
from core.run_contract import build_run_spec
from core.tool_gateway import ToolGateway
from shared.models import ToolRequest
from tools.desktop_tools import DesktopShellTool

from .fakes import DummyAgent, _create_client


class TerminalAgent(DummyAgent):
    """Real gateway, Desktop tool, execution/approval policies; no provider."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.desktop_execution_control = DesktopExecutionControl()
        self.security = DesktopPathSecurity(
            home=root, policy_store_path=root.parent / "private" / "policy.json"
        )
        self.desktop_policy = DesktopPolicyRuntime()
        self.tool_registry.register(
            "desktop_shell",
            DesktopShellTool(self.security, cancelled=self.desktop_execution_control.cancelled),
            execution_targets={"desktop"},
            risk_classes=["execute"],
        )
        self.calls: list[str] = []

    def set_desktop_policy_context(self, rules, principal_id):
        self.desktop_policy = DesktopPolicyRuntime(rules)

    def clear_desktop_policy_context(self):
        self.desktop_policy = DesktopPolicyRuntime()

    def drain_consumed_desktop_rule_ids(self):
        return self.desktop_policy.drain_consumed_rule_ids()

    def call_tool(self, name, args=None, raw_input=None, **kwargs):
        self.calls.append(name)
        return ToolGateway(
            self.tool_registry,
            approval_context=ApprovalContext(
                safe_mode=False,
                session_id=self._session_id,
                approved_categories=self._approved_categories,
                execution_target="desktop" if self.runtime_mode == "desktop" else "sandbox",
                desktop_security=self.security,
                desktop_policy=self.desktop_policy,
            ),
            run_policy=build_run_spec(mode=self.runtime_mode).policy,
        ).call(ToolRequest(name, args or {}))


def test_owner_terminal_routes_only_explicit_desktop_target_and_executes_pwd(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()

    async def run():
        agent = TerminalAgent(root)
        client = await _create_client(agent)
        try:
            status = await (await client.get("/ui/api/status")).json()
            session = status["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            headers = {"X-Slavik-Session": session}
            response = await client.post(
                "/ui/api/workspace/terminal/run", headers=headers, json={"command": "pwd"}
            )
            body = await response.json()
            assert response.status == 200, body
            assert body["stdout"].strip() == str(root)
            assert body["cwd"] == str(root)
            assert body["exit_code"] == 0
            assert agent.calls == ["desktop_shell"]

            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "sudo pwd"},
            )
            assert response.status == 400
            assert agent.calls == ["desktop_shell"]

            await hub.set_session_workflow(session, mode="act")
            response = await client.post(
                "/ui/api/workspace/terminal/run", headers=headers, json={"command": "pwd"}
            )
            assert response.status != 200
            assert agent.calls[-1] == "workspace_terminal_run"
        finally:
            await client.close()

    asyncio.run(run())


def test_terminal_scoped_approval_resumes_exact_command_and_does_not_repeat(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()

    async def run():
        agent = TerminalAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            headers = {"X-Slavik-Session": session}
            response = await client.post(
                "/ui/api/workspace/terminal/run", headers=headers, json={"command": "echo hello"}
            )
            body = await response.json()
            assert response.status == 202, body
            decision_id = body["decision"]["id"]
            approved = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={"session_id": session, "decision_id": decision_id, "choice": "approve_once"},
            )
            reply = await approved.json()
            assert approved.status == 200, reply
            assert reply["resume"]["ok"] is True, reply
            assert reply["resume"]["data"]["output"].strip() == "hello"
            assert reply["resume"]["data"]["exit_code"] == 0

            again = await client.post(
                "/ui/api/workspace/terminal/run", headers=headers, json={"command": "echo hello"}
            )
            assert again.status == 202  # once grant consumed by the first real command
        finally:
            await client.close()

    asyncio.run(run())


def test_terminal_stop_cancels_active_desktop_command(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()

    async def run():
        agent = TerminalAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            headers = {"X-Slavik-Session": session}
            response = await client.post(
                "/ui/api/workspace/terminal/run", headers=headers, json={"command": "sleep 10"}
            )
            body = await response.json()
            assert response.status == 202, body
            approved = asyncio.create_task(
                client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": body["decision"]["id"],
                        "choice": "approve_once",
                    },
                )
            )
            # Wait for the accepted command to register as an active generation.
            registry = client.server.app["chat_cancellation_registry"]
            generation = None
            for _ in range(100):
                generation = await registry.snapshot(session)
                if generation is not None:
                    break
                await asyncio.sleep(0.01)
            assert generation is not None
            # Command enters the actual subprocess path; allow it a short startup.
            await asyncio.sleep(0.1)
            cancelled = await asyncio.wait_for(
                client.post(
                    "/ui/api/chat/cancel",
                    headers=headers,
                    json={"expected_stream_id": generation["stream_id"]},
                ),
                5,
            )
            cancellation = await cancelled.json()
            assert cancelled.status == 200, cancellation
            assert cancellation["cancelled"] is True
            response = await asyncio.wait_for(approved, 3)
            payload = await response.json()
            assert payload["resume"]["ok"] is False
            assert "cancelled" in payload["resume"]["error"].lower()
            assert await registry.snapshot(session) is None
        finally:
            await client.close()

    asyncio.run(run())


def test_terminal_refuses_before_dispatch_when_runtime_context_cannot_load(tmp_path: Path):
    root = tmp_path / "workspace"
    root.mkdir()

    class BrokenContextAgent(TerminalAgent):
        def set_session_context(self, session_id, approved_categories):
            raise RuntimeError("failed context hydration")

    async def run():
        agent = BrokenContextAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="desktop")
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers={"X-Slavik-Session": session},
                json={"command": "pwd"},
            )
            assert response.status == 503
            assert not agent.calls
        finally:
            await client.close()

    asyncio.run(run())
