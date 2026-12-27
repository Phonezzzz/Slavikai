"""Approved Auto writes through the production managed file-only factory."""

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent import Agent
from core.desktop_policy import DesktopPolicyStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage

from .fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, _select_local_model


@pytest.mark.parametrize("tamper", [False, True])
def test_auto_approved_managed_write(tmp_path, monkeypatch, tamper):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app.load_model_configs", lambda: None)
    agents = []
    goal = "Create report.txt with the exact contents: proof ✓"
    content = "proof ✓"
    history = []

    class WriteBrain(Brain):
        supports_native_tools = True

        def generate(self, messages, config=None, tools=None):
            history.append(list(messages))
            if messages[-1].role == "tool":
                assert goal in [message.content for message in messages]
                assert '"ok": true' in messages[-1].content
                if tamper:
                    (agents[-1]._workspace_access.workspace.root / "report.txt").write_bytes(
                        b"wrong bytes"
                    )
                return LLMResult(
                    usage=LLMUsage(0, 0, 0), text="Report report.txt contains proof ✓."
                )
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="",
                tool_calls=[
                    ToolCall(
                        id="write-once",
                        name="workspace_write",
                        arguments={"path": "report.txt", "content": content},
                    )
                ],
            )

    class ScopedAgent(Agent):
        def __init__(self, **kwargs):
            super().__init__(brain=WriteBrain(), **kwargs)
            agents.append(self)

    monkeypatch.setattr("core.agent.Agent", ScopedAgent)

    async def run():
        app = create_app(
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
            ),
            desktop_policy_store=DesktopPolicyStore(tmp_path / ".run" / "desktop_approvals.json"),
        )
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session}
            await _select_local_model(client, session)
            await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
            initial = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": goal}
            )
            payload = await initial.json()
            assert initial.status == 200, payload
            decision = payload["decision"]
            assert decision["context"]["source_endpoint"] == "chat.tool_continue"
            agent = agents[-1]
            target = agent._workspace_access.workspace.root / "report.txt"
            assert not target.exists()
            original_run = agent.last_auto_state["run_id"]
            resumed = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            result = await resumed.json()
            assert resumed.status == 200, result
            assert agent.last_auto_state["run_id"] == original_run
            assert target.read_bytes() == (b"wrong bytes" if tamper else content.encode())
            assert len(history) == 2, result
            # The successful effect is not itself proof: actual bytes decide.
            if tamper:
                assert "результат не подтверждён" in str(result)
                assert "Report report.txt contains" not in str(result)
            else:
                assert "Report report.txt contains proof ✓." in str(result), result
                assert "результат не подтверждён" not in str(result)
            replayed = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            assert replayed.status == 409
        finally:
            await client.close()

    asyncio.run(run())
