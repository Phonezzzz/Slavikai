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


def test_replacement_during_generation_publication_refuses_queued_terminal(
    tmp_path: Path, monkeypatch
):
    from server.ui_hub import UIHub
    from server.ui_session_storage import PersistedSession

    original = UIHub.publish_generation_snapshot
    replaced = False

    async def publish_and_replace(
        self, session_id, *, principal_id=None, expected_incarnation=None
    ):
        nonlocal replaced
        await original(
            self, session_id, principal_id=principal_id, expected_incarnation=expected_incarnation
        )
        if replaced:
            return
        replaced = True
        await self.import_sessions(
            [
                PersistedSession(
                    session_id=session_id,
                    principal_id=principal_id,
                    created_at="2026-12-27T00:00:00",
                    updated_at="2026-12-27T00:00:00",
                    status="idle",
                    decision=None,
                    messages=[],
                )
            ],
            principal_id=principal_id,
            mode="merge",
        )

    monkeypatch.setattr(UIHub, "publish_generation_snapshot", publish_and_replace)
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
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers={"X-Slavik-Session": session},
                json={"command": "pwd"},
            )
            assert response.status != 200
            assert replaced
            assert not agent.calls
            assert await client.server.app["chat_cancellation_registry"].snapshot(session) is None
            coordinator = client.server.app["desktop_run_coordinator"]
            assert coordinator.try_acquire()
            coordinator.release()
        finally:
            await client.close()

    asyncio.run(run())


def test_manual_terminal_repeated_cancellation_keeps_lease_until_worker_settles(tmp_path: Path):
    import threading
    from types import SimpleNamespace

    import pytest

    from core.desktop_runtime import DesktopRunCoordinator
    from server.http.common.chat_cancellation import ChatCancellationRegistry
    from server.http.common.manual_terminal import run_manual_desktop_terminal
    from server.ui_hub import UIHub
    from server.ui_session_storage import PersistedSession
    from shared.models import ToolResult

    entered = threading.Event()
    release = threading.Event()

    class SlowAgent(TerminalAgent):
        def call_tool(self, name, args=None, raw_input=None, **kwargs):
            entered.set()
            assert release.wait(5)
            return ToolResult.success({"output": "done"})

    async def run():
        lock = asyncio.Lock()
        registry = ChatCancellationRegistry(lock=lock)
        hub = UIHub(lock=lock, active_generation_provider=registry.snapshot_now)
        await hub.import_sessions(
            [
                PersistedSession(
                    session_id="manual",
                    principal_id="owner",
                    created_at="2026-12-27T00:00:00",
                    updated_at="2026-12-27T00:00:00",
                    status="idle",
                    decision=None,
                    messages=[],
                )
            ],
            principal_id="owner",
            mode="merge",
        )
        incarnation = await hub.capture_owned_session_incarnation("manual", "owner")
        coordinator = DesktopRunCoordinator()
        request = SimpleNamespace(
            app={
                "desktop_run_coordinator": coordinator,
                "chat_cancellation_registry": registry,
                "ui_hub": hub,
            }
        )
        task = asyncio.create_task(
            run_manual_desktop_terminal(
                request,
                SlowAgent(tmp_path),
                session_id="manual",
                principal_id="owner",
                incarnation=incarnation,
                args={"argv": ["pwd"]},
                desktop_rules=[],
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
            assert not coordinator.try_acquire()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert coordinator.try_acquire()
        coordinator.release()

    asyncio.run(run())


def test_terminal_refreshes_persistent_desktop_policy_at_dispatch(tmp_path: Path, monkeypatch):
    from core.desktop_policy import DesktopApprovalRule, DesktopApprovalScope, DesktopPolicyStore
    from server.ui_hub import UIHub

    root = tmp_path / "workspace"
    root.mkdir()
    store = DesktopPolicyStore(tmp_path / "private" / "desktop_policy.json")
    original = UIHub.publish_generation_snapshot

    class PersistentPolicyAgent(TerminalAgent):
        def set_desktop_policy_context(self, rules, principal_id):
            self.desktop_policy = DesktopPolicyRuntime(
                [
                    *store.list_rules(subject_principal_id=principal_id),
                    *rules,
                ]
            )

    async def publish_and_revoke(self, session_id, *, principal_id=None, expected_incarnation=None):
        await original(
            self, session_id, principal_id=principal_id, expected_incarnation=expected_incarnation
        )
        store.add_rule(
            DesktopApprovalRule.create(
                effect="deny",
                source="persistent",
                scope=DesktopApprovalScope(
                    tool="desktop_shell",
                    action="execute",
                    target_pattern=str(root),
                    # Persistent policy cannot grant command-level execution;
                    # a deny covering this Desktop action is allowed.
                ),
                description="Owner revocation during generation publication",
                subject_principal_id=principal_id,
            )
        )

    monkeypatch.setattr(UIHub, "publish_generation_snapshot", publish_and_revoke)

    async def run():
        agent = PersistentPolicyAgent(root)
        client = await _create_client(agent, desktop_policy_store=store)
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
            body = await response.json()
            assert response.status == 400
            assert "POLICY_DENY" in body["error"]["message"]
        finally:
            await client.close()

    asyncio.run(run())


def test_owner_sandbox_terminal_general_route_requires_explicit_yolo_act(tmp_path: Path):
    from shared.models import ToolResult

    from .fakes import _set_session_policy_via_api

    root = tmp_path / "workspace"
    root.mkdir()

    class OwnerAgent(TerminalAgent):
        def call_owner_terminal(self, *, args, cancelled):
            assert not cancelled()
            self.calls.append("owner_sandbox")
            return ToolResult.success(
                {
                    "output": "created",
                    "stderr": "",
                    "cwd": "/workspace",
                    "exit_code": 0,
                    "publication": "published",
                    "changed_paths": ["test.txt"],
                }
            )

    async def run():
        agent = OwnerAgent(root)
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            hub = client.server.app["ui_hub"]
            await hub.set_workspace_root(session, str(root))
            await hub.set_session_workflow(session, mode="act")
            headers = {"X-Slavik-Session": session}
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "touch test.txt"},
            )
            assert response.status != 200
            assert "owner_sandbox" not in agent.calls
            status, body = await _set_session_policy_via_api(
                client, session_id=session, policy_profile="yolo", confirm_yolo=True
            )
            assert status == 200, body
            response = await client.post(
                "/ui/api/workspace/terminal/run",
                headers=headers,
                json={"command": "touch test.txt"},
            )
            result = await response.json()
            assert response.status == 200, result
            assert result["publication"] == "published"
            assert result["changed_paths"] == ["test.txt"]
            assert agent.calls[-1] == "owner_sandbox"
        finally:
            await client.close()

    asyncio.run(run())
