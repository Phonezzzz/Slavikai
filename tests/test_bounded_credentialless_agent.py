"""Actual scoped factory, synthetic isolated state, no provider or desktop effects."""

import asyncio
import importlib
from dataclasses import replace

import pytest

from config.http_server_config import HttpAuthConfig
from core.agent import Agent
from llm.diagnostic_deepseek_auto import TOOLS
from server.agent_provider import AgentScope, ScopedAgentProvider
from server.http.common.auth import _principal_id_from_token
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.test_diagnostic_deepseek_auto import CONFIG


def test_credentialless_factory_does_not_replace_ordinary_or_materialize_handles(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("server.http_api.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("server.http.app._load_project_dotenv", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-unused-env")
    calls = []
    allow_ordinary = True

    def resolve(*args, **kwargs):
        assert allow_ordinary
        calls.append("resolve")
        return "synthetic-key"

    def handle(*args, **kwargs):
        assert allow_ordinary
        calls.append("handle")
        return lambda: "synthetic-key"

    # Load legacy facade import consumers before patching facade callables;
    # otherwise lazy module import can retain the fixture after teardown.
    importlib.import_module("server.http.handlers.ui_chat")
    monkeypatch.setattr("server.http_api._resolve_provider_api_key", resolve)
    monkeypatch.setattr("server.http_api._provider_key_handle", handle)
    closed = []
    original_close = Agent.close

    def close(self):
        closed.append(self)
        original_close(self)

    monkeypatch.setattr(Agent, "close", close)
    token = "fixture-token"

    async def run():
        nonlocal allow_ordinary
        app = create_app(
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=token, allow_unauth_local=False, browser_auth_mode="token"
            ),
        )
        provider = app["agent_provider"]
        principal = _principal_id_from_token(token)
        scope = AgentScope(principal, await app["ui_hub"].create_session(principal))
        ordinary = await provider.get_for_current_task(scope, CONFIG)
        assert calls and "workspace_write" in ordinary.tool_registry.list_tools()
        assert ordinary.bounded_diagnostic_workspace_access is None
        count = len(calls)
        allow_ordinary = False
        pool = app["managed_workspace_pool"]
        root = pool.for_principal(principal).root
        acquired = asyncio.Event()
        finish = asyncio.Event()
        instances = []

        async def task():
            agent = await provider.get_credentialless_for_current_task(scope, CONFIG, root=root)
            instances.append(agent)
            assert agent is not ordinary
            assert agent.main_config == CONFIG
            assert agent.user_id == principal
            assert agent.vectors.openai_api_key is None
            assert agent._tool_key_handle("openai", "tts")() is None
            assert agent._main_api_key_provider() is None
            assert agent.tool_registry.list_tools() == {name: True for name in TOOLS}
            access = agent.bounded_diagnostic_workspace_access
            assert access is not None and access.workspace.root == root
            assert access.bind().principal_id == principal
            assert access.bind().session_id == scope.session_id
            assert access.bind().environment_revision is None
            assert agent._workspace_executor is None
            assert agent._workspace_process_registry is None
            agent.tool_registry.set_enabled("workspace_write", True)
            assert "workspace_write" not in agent.tool_registry.list_tools()
            acquired.set()
            async with provider.lock_for(scope):
                await finish.wait()
                assert agent not in closed

        try:
            worker = asyncio.create_task(task())
            ready = asyncio.create_task(acquired.wait())
            done, _ = await asyncio.wait(
                (worker, ready), timeout=2, return_when=asyncio.FIRST_COMPLETED
            )
            if worker in done:
                await worker
            assert ready in done
            assert await provider.get_existing_for_current_task(scope) is ordinary
            assert len(calls) == count
            visited = []
            # Ordinary settings broadcast must never mutate ephemeral Agent.
            # It waits on the same execution lock, so inspect after release.
            with pytest.raises((ValueError, PermissionError, RuntimeError)):
                await provider.get_credentialless_for_current_task(scope, CONFIG, root=root)
            finish.set()
            await worker
            await asyncio.sleep(0)
            assert instances[0] in closed and ordinary not in closed
            assert await provider.get_existing_for_current_task(scope) is ordinary
            await provider.apply_to_existing(visited.append)
            assert visited == [ordinary]
            with pytest.raises((ValueError, PermissionError, RuntimeError)):
                await provider.get_credentialless_for_current_task(
                    scope, replace(CONFIG, model="other"), root=root
                )
            with pytest.raises((ValueError, PermissionError, RuntimeError)):
                await provider.get_credentialless_for_current_task(scope, CONFIG, root=tmp_path)
            with pytest.raises((ValueError, PermissionError, RuntimeError)):
                await provider.get_credentialless_for_current_task(
                    AgentScope("foreign", "fixture-session"), CONFIG, root=root
                )
            with pytest.raises((ValueError, PermissionError, RuntimeError)):
                await provider.get_credentialless_for_current_task(scope, CONFIG, root=None)
            assert len(calls) == count
        finally:
            finish.set()
            await provider.close()
            pool.close()
        assert closed.count(instances[0]) == 1 and closed.count(ordinary) == 1

    asyncio.run(run())


def test_credentialless_retirement_waits_for_borrower_and_existing_run_lock(tmp_path):
    async def run():
        class Owner:
            closed = 0

            def close(self):
                self.closed += 1

        owner = Owner()
        provider = ScopedAgentProvider(
            factory=lambda *_: pytest.fail("ordinary factory called"),
            credentialless_factory=lambda *_: owner,
            retirement_timeout_seconds=0.01,
        )
        scope = AgentScope("owned-principal", "owned-session")
        borrowed = asyncio.Event()
        lock = provider.lock_for(scope)
        await lock.acquire()

        async def caller():
            assert (
                await provider.get_credentialless_for_current_task(scope, CONFIG, root=tmp_path)
                is owner
            )
            borrowed.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(caller())
        await asyncio.wait_for(borrowed.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Request cancellation isn't proof that its worker released the run
        # lock. Provider shutdown defers rather than closing its live Agent.
        await provider.close()
        assert owner.closed == 0
        assert await provider.get_existing_for_current_task(scope) is None
        lock.release()
        for _ in range(10):
            if owner.closed:
                break
            await asyncio.sleep(0)
        assert owner.closed == 1

    asyncio.run(run())
