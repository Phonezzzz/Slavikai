"""E05-T05: the HTTP continue entry resumes a pause it has no memory of.

The UI that asked for the approval is gone with the process that paused the run.
This test removes the in-memory approval before the continue request, so the
handler has only the run's durable record and the decision payload to work from.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.run_outcome import run_outcome_from_state
from core.task_run_storage import RunConflictError, TaskRunStore
from llm.types import LLMResult, LLMUsage, ToolCall
from server.agent_provider import AgentScope, ScopedAgentProvider
from server.http.common.auth import _principal_id_from_token
from server.http.common.key_delegation import KeyAccessContext
from server.http.common.ui_settings import _resolve_provider_api_key
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage, SQLiteUISessionStorage
from shared.models import LLMMessage, ToolResult
from shared.task_run import RunScope, RunState
from tests.test_run_state_resume_findings import _grant_expectation

from .fakes import (
    TEST_API_TOKEN,
    TEST_AUTH_HEADERS,
    _create_client,
    _select_local_model,
)
from .test_stream_and_events import _RealAgentStreamingBrain, _RealStreamingAgent


class _ApprovalBrain(_RealAgentStreamingBrain):
    """One tool call that needs approval, then a final answer."""

    supports_native_tools = True
    supports_streaming_tools = True

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.seen_goals: list[list[str]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        config=None,  # noqa: ANN001
        tools=None,  # noqa: ANN001
    ) -> LLMResult:
        del config, tools
        self.calls += 1
        self.seen_goals.append([message.content for message in messages if message.role == "user"])
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished after approval")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="asking",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


async def _start_server(
    agent: object,
    storage: InMemoryUISessionStorage,
    store: TaskRunStore,
) -> TestClient:
    """A separate server context: its own app, hub and Agent, shared storage."""
    agent.user_id = _principal_id_from_token(TEST_API_TOKEN)  # type: ignore[attr-defined]
    app = create_app(
        agent=agent,
        max_request_bytes=1_000_000,
        ui_storage=storage,
        task_run_store=store,
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
    )
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    return client


def test_the_http_continue_resumes_from_the_durable_record(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    brain = _ApprovalBrain()
    agent = _RealStreamingAgent(
        brain=brain,
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    def _pending_network(request: object) -> ToolResult:
        executed.append("pending_network")
        return ToolResult.success({"output": "ok"})

    agent.tool_registry.register(
        "pending_network",
        _pending_network,
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        # A restarted server has no Agent instance for the session: this provider
        # keeps none until a request asks for one.
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        headers = {"X-Slavik-Session": session, "Idempotency-Key": "restart-resume"}
        sent = await client.post("/ui/api/chat/send", headers=headers, json={"content": "hi"})
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision["decision_type"] == "tool_approval"
        resume_payload = decision["context"]["resume_payload"]
        assert isinstance(resume_payload["durable_run_id"], str)
        assert executed == []

        # The process that paused the run is gone: no in-memory approval left,
        # and no Agent retained for the session either.
        agent.last_approval_request = None
        agent.last_approval_resume_payload = None
        agent._pending_chat_approval = None
        provider._agents.clear()

        response = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "approve_once"},
        )
        payload = await response.json()
        assert response.status == 200, payload
        assert payload["resume"]["ok"] is True, payload
        assert payload["resume"]["data"]["output"] == "finished after approval", payload
        assert executed == ["pending_network"]

        state = TaskRunStore(tmp_path / "runs.db").run_state(
            store.get(
                __import__("shared.task_run", fromlist=["RunScope"]).RunScope(
                    agent.user_id, session
                ),
                resume_payload["durable_run_id"],
            ).scope,
            resume_payload["durable_run_id"],
        )
        assert state.outcome is not None
        assert run_outcome_from_state(state.outcome).ui_label in {"DONE", "UNVERIFIED"}

    import asyncio

    asyncio.run(run())


def test_the_http_continue_refuses_a_session_grant_on_a_restarted_run(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """A restarted run grants nothing until the decision is bound to its pause."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _RealStreamingAgent(
        brain=_ApprovalBrain(),
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    def _pending_network(request: object) -> ToolResult:
        executed.append("pending_network")
        return ToolResult.success({"output": "ok"})

    agent.tool_registry.register(
        "pending_network",
        _pending_network,
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        headers = {"X-Slavik-Session": session, "Idempotency-Key": "restart-no-grant"}
        sent = await client.post("/ui/api/chat/send", headers=headers, json={"content": "hi"})
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision["decision_type"] == "tool_approval"
        resume_payload = decision["context"]["resume_payload"]
        assert executed == []

        agent.last_approval_request = None
        agent.last_approval_resume_payload = None
        agent._pending_chat_approval = None
        provider._agents.clear()

        run_scope = store.get(
            __import__("shared.task_run", fromlist=["RunScope"]).RunScope(agent.user_id, session),
            resume_payload["durable_run_id"],
        ).scope
        session_store = client.app["session_store"]
        before = await session_store.get_categories(
            AgentScope(run_scope.principal_id, run_scope.session_id)
        )
        assert before == set()

        response = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={
                "session_id": session,
                "decision_id": decision["id"],
                "choice": "approve_session",
            },
        )
        payload = await response.json()
        assert response.status == 409, payload
        assert payload["error"]["code"] == "approval_session_grant_unavailable", payload
        # The refusal wrote nothing: no category, no execution.
        assert executed == []
        after = await session_store.get_categories(
            AgentScope(run_scope.principal_id, run_scope.session_id)
        )
        assert after == before
        assert store.run_state(run_scope, resume_payload["durable_run_id"]).outcome is None
        # A refusal does not close the decision: the user can answer it again.
        pending = await hub.get_session_decision(session)
        assert pending is not None and pending["status"] == "pending"

        # The pause was not consumed by the refusal: a retried approve_once
        # through the same HTTP entry continues it exactly once.
        state = store.run_state(run_scope, resume_payload["durable_run_id"])
        assert state.continuation is not None and state.continuation.claimed is False
        retried = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={
                "session_id": session,
                "decision_id": decision["id"],
                "choice": "approve_once",
            },
        )
        retried_payload = await retried.json()
        assert retried.status == 200, retried_payload
        assert retried_payload["resume"]["ok"] is True, retried_payload
        assert retried_payload["resume"]["data"]["output"].startswith("finished after approval")
        assert executed == ["pending_network"]

    import asyncio

    asyncio.run(run())


class _TwiceApprovalBrain(_RealAgentStreamingBrain):
    """Two tool calls that each need approval, then a final answer."""

    supports_native_tools = True
    supports_streaming_tools = True

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        answered = sum(1 for message in messages if message.role == "tool")
        if answered >= 2:
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished after two approvals")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text=f"asking {answered + 1}",
            tool_calls=[ToolCall(id=f"net-{answered + 1}", name="pending_network", arguments={})],
        )


class _TwoCategoryBrain(_RealAgentStreamingBrain):
    """Two tool calls in different categories, each needing its own approval."""

    supports_native_tools = True
    supports_streaming_tools = True

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        answered = sum(1 for message in messages if message.role == "tool")
        if answered >= 2:
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished after two categories")
        name = "pending_network" if answered == 0 else "pending_install"
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text=f"asking {name}",
            tool_calls=[ToolCall(id=f"call-{answered + 1}", name=name, arguments={})],
        )


def _agent_with_counter(tmp_path, brain, executed: list[str]):  # noqa: ANN001, ANN202
    agent = _RealStreamingAgent(
        brain=brain,
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    def _pending_network(request: object) -> ToolResult:
        executed.append("pending_network")
        return ToolResult.success({"output": "ok"})

    agent.tool_registry.register(
        "pending_network",
        _pending_network,
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )

    def _pending_install(request: object) -> ToolResult:
        executed.append("pending_install")
        return ToolResult.success({"output": "ok"})

    agent.tool_registry.register(
        "pending_install",
        _pending_install,
        enabled=True,
        capability="read",
        risk_classes=["install"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )
    return agent


async def _pause_once(client, hub, *, key: str, content: str = "hi") -> tuple[str, dict]:  # noqa: ANN001
    session = (await (await client.get("/ui/api/status")).json())["session_id"]
    await _select_local_model(client, session)
    await hub.set_session_workflow(session, mode="auto")
    headers = {"X-Slavik-Session": session, "Idempotency-Key": key}
    sent = await client.post("/ui/api/chat/send", headers=headers, json={"content": content})
    assert sent.status == 200
    decision = await hub.get_session_decision(session)
    assert decision is not None
    return session, decision


_RESTART_HTTP_SCRIPT = """
import asyncio
import json
import sys
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent import Agent
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from server.http.common.auth import _principal_id_from_token
from server.http_api import create_app
from server.ui_session_storage import SQLiteUISessionStorage
from shared.models import ToolResult
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS

workspace = Path(sys.argv[1])
runs = sys.argv[2]
sessions = sys.argv[3]
session = sys.argv[4]
decision_id = sys.argv[5]
marker = Path(sys.argv[6])


class RestartBrain(Brain):
    supports_native_tools = True
    supports_streaming_tools = True

    def generate(self, messages, config=None, tools=None):
        del config, tools
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished after approval")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="asking",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


def pending_network(request):
    with marker.open("a", encoding="utf-8") as handle:
        handle.write("executed\\n")
    return ToolResult.success({"output": request.name})


agent = Agent(
    brain=RestartBrain(),
    memory_companion_db_path=str(workspace / "companion.db"),
    memory_inbox_db_path=str(workspace / "inbox.db"),
    canonical_atoms_db_path=str(workspace / "atoms.db"),
)
agent.user_id = _principal_id_from_token(TEST_API_TOKEN)
agent.set_session_context(session, set())
agent.set_runtime_state(mode="auto", active_plan=None, active_task=None, enforce_plan_guard=False)
agent.apply_runtime_workspace_root(str(workspace))
agent.tool_registry.register(
    "pending_network",
    pending_network,
    enabled=True,
    capability="read",
    risk_classes=["network"],
    description="Diagnostic read",
    parameters_schema={"type": "object"},
)

app = create_app(
    agent=agent,
    max_request_bytes=1_000_000,
    ui_storage=SQLiteUISessionStorage(Path(sessions)),
    task_run_store=TaskRunStore(Path(runs)),
    auth_config=HttpAuthConfig(
        api_token=TEST_API_TOKEN,
        allow_unauth_local=False,
        browser_auth_mode="token",
    ),
)


async def main():
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    # Browser mutations attest same-origin; this script runs outside
    # pytest, so the conftest browser simulation does not apply.
    origin = str(client.make_url("/")).rstrip("/")
    try:
        response = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session, "Origin": origin},
            json={
                "session_id": session,
                "decision_id": decision_id,
                "choice": "approve_once",
            },
        )
        print(json.dumps({"status": response.status, "payload": await response.json()}))
    finally:
        await client.close()


asyncio.run(main())
"""


_PAUSE_HTTP_SCRIPT = """
import asyncio
import json
import sys
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.agent import Agent
from core.task_run_storage import TaskRunStore
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from server.http.common.auth import _principal_id_from_token
from server.http_api import create_app
from server.ui_session_storage import SQLiteUISessionStorage
from shared.models import ToolResult
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS

workspace = Path(sys.argv[1])
runs = sys.argv[2]
sessions = sys.argv[3]


class AskBrain(Brain):
    supports_native_tools = True
    supports_streaming_tools = True

    def generate(self, messages, config=None, tools=None):
        del config, tools
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished after approval")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="asking",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


agent = Agent(
    brain=AskBrain(),
    memory_companion_db_path=str(workspace / "companion.db"),
    memory_inbox_db_path=str(workspace / "inbox.db"),
    canonical_atoms_db_path=str(workspace / "atoms.db"),
)
agent.user_id = _principal_id_from_token(TEST_API_TOKEN)
agent.tool_registry.register(
    "pending_network",
    lambda request: ToolResult.success({"output": request.name}),
    enabled=True,
    capability="read",
    risk_classes=["network"],
    description="Diagnostic read",
    parameters_schema={"type": "object"},
)

app = create_app(
    agent=agent,
    max_request_bytes=1_000_000,
    ui_storage=SQLiteUISessionStorage(Path(sessions)),
    task_run_store=TaskRunStore(Path(runs)),
    auth_config=HttpAuthConfig(
        api_token=TEST_API_TOKEN,
        allow_unauth_local=False,
        browser_auth_mode="token",
    ),
)


async def main():
    client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
    await client.start_server()
    # Browser mutations attest same-origin; this script runs outside
    # pytest, so the conftest browser simulation does not apply.
    origin = str(client.make_url("/")).rstrip("/")
    try:
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        models = await (await client.get("/ui/api/models?provider=local")).json()
        model = next(
            item
            for provider in models["providers"]
            for item in provider["models"]
            if isinstance(item, str) and item.strip()
        )
        selected = await client.post(
            "/ui/api/session-model",
            headers={"X-Slavik-Session": session, "Origin": origin},
            json={"provider": "local", "model": model},
        )
        assert selected.status == 200
        hub = app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        sent = await client.post(
            "/ui/api/chat/send",
            headers={
                "X-Slavik-Session": session,
                "Idempotency-Key": "fresh-process",
                "Origin": origin,
            },
            json={"content": "hi"},
        )
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        print(
            json.dumps(
                {
                    "session": session,
                    "decision_id": decision["id"],
                    "run_id": decision["context"]["resume_payload"]["durable_run_id"],
                }
            )
        )
    finally:
        await client.close()


asyncio.run(main())
"""


def test_the_http_restart_cycle_runs_on_a_new_server_context(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A real cycle: recovery, a new server (Agent + hub), an accepted result."""
    monkeypatch.chdir(tmp_path)
    # Each process gets its own record of what ran: a shared list would hide a
    # dispatch that happened in the wrong process.
    first_executed: list[str] = []
    second_executed: list[str] = []

    async def run() -> None:
        db = tmp_path / "runs.db"
        sessions = tmp_path / "ui_sessions.db"
        first = await _start_server(
            _agent_with_counter(tmp_path, _ApprovalBrain(), first_executed),
            SQLiteUISessionStorage(sessions),
            TaskRunStore(db),
        )
        second = None
        try:
            first_hub = first.app["ui_hub"]
            goal = "Сохрани точную цель.\nНе меняй ограничения: 42."
            session, decision = await _pause_once(first, first_hub, key="new-server", content=goal)
            run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
            assert first_executed == []
            scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            continuation = TaskRunStore(db).run_state(scope, run_id).continuation
            assert continuation is not None
            assert continuation.goal is None
            assert continuation.goal_reference is not None
            from shared.task_run import sha256_hex

            assert continuation.goal_reference.goal_digest == sha256_hex(goal)
            # The process stops: both stores are closed with it.
            await first.close()
            first = None  # type: ignore[assignment]

            TaskRunStore(db)._mark_unfinished_for_recovery()
            reopened = TaskRunStore(db)
            scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            recovered = reopened.get(scope, run_id)
            assert recovered.state.value == "recovery_required"

            # A new process opens the production SQLite session storage again and
            # reads the user's decision from disk; no in-memory state is shared.
            second_brain = _ApprovalBrain()
            second = await _start_server(
                _agent_with_counter(tmp_path, second_brain, second_executed),
                SQLiteUISessionStorage(sessions),
                reopened,
            )
            hub2 = second.app["ui_hub"]
            assert hub2 is not first_hub
            # The session rows come back from disk: model and workflow survive.
            carried = await hub2.get_session_decision(session)
            assert carried is not None and carried["id"] == decision["id"]
            current = await (
                await second.get("/ui/api/status", headers={"X-Slavik-Session": session})
            ).json()
            task = current["active_auto_task"]
            assert task["availability"] == "verified" and task["task_run_id"] == run_id
            assert (
                task["run_state"] == "recovery_required" and task["activity"] == "waiting_approval"
            )
            assert task["goal"] == goal and task["stream_id"] is None

            response = await second.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            payload = await response.json()
            assert response.status == 200, payload
            assert payload["resume"]["ok"] is True, payload
            assert payload["resume"]["data"]["output"].startswith("finished after approval")
            assert first_executed == []
            assert second_executed == ["pending_network"]
            assert second_brain.seen_goals and all(
                goal in messages for messages in second_brain.seen_goals
            )

            final = reopened.get(scope, run_id)
            # The claim wrote RUNNING (+1) and the result went to that exact row.
            assert final.version > recovered.version + 1
            assert final.state.value in {"result_submitted", "accepted", "completed"}
            assert reopened.run_state(scope, run_id).outcome is not None
        finally:
            if second is not None:
                await second.close()
            if first is not None:
                await first.close()

    import asyncio

    asyncio.run(run())


def _run_script(script: str, tmp_path: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    path = tmp_path / f"restart_{len(list(tmp_path.glob('restart_*.py')))}.py"
    path.write_text(script, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    return subprocess.run(  # noqa: S603 - fixed interpreter and our own script
        [sys.executable, str(path), *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=180,
        check=False,
    )


def test_the_http_restart_cycle_runs_in_a_fresh_process(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A real restart: one interpreter pauses, a new one opens the server and answers."""
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "runs.db"
    sessions = tmp_path / "ui_sessions.db"
    marker = tmp_path / "executions.txt"

    paused = _run_script(_PAUSE_HTTP_SCRIPT, tmp_path, [str(tmp_path), str(db), str(sessions)])
    assert paused.returncode == 0, paused.stderr[-4000:]
    paused_result = json.loads(paused.stdout.strip().splitlines()[-1])
    session = paused_result["session"]
    run_id = paused_result["run_id"]
    assert not marker.exists()

    # Startup recovery in the process that restarts, before any request.
    TaskRunStore(db)._mark_unfinished_for_recovery()

    resumed = _run_script(
        _RESTART_HTTP_SCRIPT,
        tmp_path,
        [str(tmp_path), str(db), str(sessions), session, paused_result["decision_id"], str(marker)],
    )
    assert resumed.returncode == 0, resumed.stderr[-4000:]
    result = json.loads(resumed.stdout.strip().splitlines()[-1])
    assert result["status"] == 200, result
    assert result["payload"]["resume"]["ok"] is True, result
    assert result["payload"]["resume"]["data"]["output"].startswith("finished after approval")
    # The tool ran in the fresh process, and only there.
    assert marker.read_text(encoding="utf-8").splitlines() == ["executed"]

    scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
    reopened = TaskRunStore(db)
    final = reopened.get(scope, run_id)
    assert final.state.value in {"result_submitted", "accepted", "completed"}
    assert reopened.run_state(scope, run_id).outcome is not None


def test_an_unrecorded_result_does_not_reopen_the_decision(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """The tool ran; only its result is missing, so the decision stays consumed."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []

    async def run() -> None:
        agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)
        client = await _start_server(
            agent, InMemoryUISessionStorage(), TaskRunStore(tmp_path / "runs.db")
        )
        try:
            session, decision = await _pause_once(
                client, client.app["ui_hub"], key="result-conflict"
            )
            run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
            store = client.app["task_run_store"]
            store._mark_unfinished_for_recovery()
            agent.last_approval_request = None
            agent.last_approval_resume_payload = None
            agent._pending_chat_approval = None

            submissions: list[str] = []

            def refuse(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                submissions.append(str(kwargs.get("reason_code")))
                raise RunConflictError("stale-result-row")

            monkeypatch.setattr(TaskRunStore, "submit_result", refuse)
            response = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            payload = await response.json()
            assert response.status == 200, payload
            # The answer is consumed: the action happened, so no new approval.
            assert payload["status"] == "resolved", payload
            assert payload["resume"]["ok"] is False, payload
            assert payload["resume"]["error"] == "run_result_unrecorded", payload
            assert payload["resume"]["result_recorded"] is False, payload
            # The tool ran exactly once, and the run still has no recorded result:
            # no second submit on a freshly read version is attempted.
            assert executed == ["pending_network"]
            assert submissions == ["approval_result_submitted"]
            current = await client.app["ui_hub"].get_session_decision(session)
            assert current is not None and current["status"] == "resolved"
            run_scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            assert store.get(run_scope, run_id).state is RunState.RUNNING

            # A second answer is refused before any effect: the decision is closed.
            again = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            again_payload = await again.json()
            assert again.status == 409, again_payload
            assert again_payload["error"]["code"] == "decision_already_resolved", again_payload
            assert executed == ["pending_network"]
        finally:
            await client.close()

    asyncio.run(run())


def test_a_pause_that_was_not_recorded_keeps_its_decision_answerable(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A refusal before the claim must not close the decision it answered."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []

    async def run() -> None:
        from dataclasses import replace

        agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)
        store = TaskRunStore(tmp_path / "runs.db")
        client = await _start_server(agent, InMemoryUISessionStorage(), store)
        try:
            session, decision = await _pause_once(
                client, client.app["ui_hub"], key="pause-unrecorded"
            )
            run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
            run_scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            assert executed == []

            store._mark_unfinished_for_recovery()
            assert store.get(run_scope, run_id).state is RunState.RECOVERY_REQUIRED
            agent.last_approval_request = None
            agent.last_approval_resume_payload = None
            agent._pending_chat_approval = None

            # The pause record is written best-effort. Simulate a write that is
            # not there when the restarted process reads it: every other fact of
            # the run stays as recorded, and the recorder is not changed.
            recorded_state = TaskRunStore.run_state

            def state_without_the_pause(self, scope, task_run_id):  # noqa: ANN001, ANN202
                return replace(recorded_state(self, scope, task_run_id), continuation=None)

            monkeypatch.setattr(TaskRunStore, "run_state", state_without_the_pause)

            response = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            payload = await response.json()
            assert response.status == 409, payload
            assert payload["error"]["code"] == "auto_continuation_unavailable", payload
            # The refused resume wrote nothing: no tool ran and the run is still
            # in recovery, exactly as the missing pause left it.
            assert executed == []
            assert store.get(run_scope, run_id).state is RunState.RECOVERY_REQUIRED
            pending = await client.app["ui_hub"].get_session_decision(session)
            assert pending is not None and pending["status"] == "pending"

            # The same answer again is refused the same way: no tool runs and no
            # 200 claims the pause was continued.
            again = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            again_payload = await again.json()
            assert again.status == 409, again_payload
            assert again_payload["error"]["code"] == "auto_continuation_unavailable", again_payload
            assert executed == []
            assert store.get(run_scope, run_id).state is RunState.RECOVERY_REQUIRED
            still_pending = await client.app["ui_hub"].get_session_decision(session)
            assert still_pending is not None and still_pending["status"] == "pending"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("durable_source", [True, False])
def test_a_restarted_run_pauses_again_and_a_live_approval_finishes_it(
    tmp_path, monkeypatch, durable_source
) -> None:  # noqa: ANN001
    """The run resumed after a restart may ask again: that pause is live."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []

    async def run() -> None:
        db = tmp_path / "runs.db"
        storage = (
            SQLiteUISessionStorage(tmp_path / "ui-sessions.db")
            if durable_source
            else InMemoryUISessionStorage()
        )
        first = await _start_server(
            _agent_with_counter(tmp_path, _TwiceApprovalBrain(), executed),
            storage,
            TaskRunStore(db),
        )
        second = None
        try:
            session, decision = await _pause_once(first, first.app["ui_hub"], key="then-live")
            run_id = str(decision["context"]["resume_payload"]["durable_run_id"])

            TaskRunStore(db)._mark_unfinished_for_recovery()
            reopened = TaskRunStore(db)
            agent2 = _agent_with_counter(tmp_path, _TwiceApprovalBrain(), executed)
            second = await _start_server(agent2, storage, reopened)
            # A restarted server builds the session Agent on the session's own
            # model; do the same so the live follow-up validates like production.
            restart_config = await second.app["runtime_model_resolver"].resolve_main(session)
            assert restart_config is not None
            agent2.reconfigure_models(
                restart_config,
                main_api_key=_resolve_provider_api_key(
                    restart_config.provider,
                    access=KeyAccessContext(
                        principal_id="local_unauth", owner_principal_id="local_unauth"
                    ),
                ),
                persist=False,
            )
            resumed = await second.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            resumed_payload = await resumed.json()
            if not durable_source:
                # Process-local incarnation cannot prove a surviving original
                # to a different Hub; no pending effect may be replayed.
                assert resumed.status == 409, resumed_payload
                assert resumed_payload["error"]["code"] == "approval_continuation_unavailable"
                assert executed == []
                return
            assert resumed.status == 200, resumed_payload
            assert resumed_payload["resume"]["ok"] is True, resumed_payload
            second_decision = resumed_payload["resume"]["data"]["decision"]
            assert second_decision is not None
            assert executed == ["pending_network"]

            # The second pause belongs to this process: a live approval finishes it.
            finished = await second.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": second_decision["id"],
                    "choice": "approve_once",
                },
            )
            finished_payload = await finished.json()
            assert finished.status == 200, finished_payload
            assert finished_payload["resume"]["ok"] is True, finished_payload
            assert finished_payload["resume"]["data"]["output"].startswith(
                "finished after two approvals"
            )
            assert executed == ["pending_network", "pending_network"]

            scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            final = reopened.get(scope, run_id)
            assert final.state.value in {"result_submitted", "accepted", "completed"}
            assert reopened.run_state(scope, run_id).outcome is not None
        finally:
            if second is not None:
                await second.close()
            await first.close()

    import asyncio

    asyncio.run(run())


def test_a_session_grant_renews_the_pause_categories(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A live ``approve_session`` pause must bind the categories it applied."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []

    async def run() -> None:
        client = await _start_server(
            _agent_with_counter(tmp_path, _TwoCategoryBrain(), executed),
            InMemoryUISessionStorage(),
            TaskRunStore(tmp_path / "runs.db"),
        )
        try:
            session, decision = await _pause_once(client, client.app["ui_hub"], key="grant")
            granted = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_session",
                },
            )
            granted_payload = await granted.json()
            assert granted.status == 200, granted_payload
            second_decision = granted_payload["resume"]["data"]["decision"]
            assert second_decision is not None
            assert executed == ["pending_network"]
            applied = await client.app["session_store"].get_categories(
                AgentScope(_principal_id_from_token(TEST_API_TOKEN), session)
            )
            assert applied == {"NETWORK_RISK"}

            # The grant changed the categories the second pause was created under:
            # the next approval compares against that applied set, not the old one.
            finished = await client.post(
                "/ui/api/decision/respond",
                headers={"X-Slavik-Session": session},
                json={
                    "session_id": session,
                    "decision_id": second_decision["id"],
                    "choice": "approve_once",
                },
            )
            finished_payload = await finished.json()
            assert finished.status == 200, finished_payload
            assert finished_payload["resume"]["ok"] is True, finished_payload
            assert finished_payload["resume"]["data"]["output"].startswith(
                "finished after two categories"
            )
            assert executed == ["pending_network", "pending_install"]
        finally:
            await client.close()

    import asyncio

    asyncio.run(run())


@pytest.mark.parametrize("column", ["expires_at", "issued_at"])
def test_a_corrupt_durable_grant_is_a_typed_refusal_not_an_http_500(
    tmp_path, monkeypatch, column: str
) -> None:  # noqa: ANN001
    """A damaged grant must leave the decision answerable, not fail the request."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _RealStreamingAgent(
        brain=_ApprovalBrain(),
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    def _pending_network(request: object) -> ToolResult:
        executed.append("pending_network")
        return ToolResult.success({"output": "ok"})

    agent.tool_registry.register(
        "pending_network",
        _pending_network,
        enabled=True,
        capability="read",
        risk_classes=["network"],
        description="Diagnostic read",
        parameters_schema={"type": "object"},
    )

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        headers = {"X-Slavik-Session": session, "Idempotency-Key": "corrupt-grant"}
        sent = await client.post("/ui/api/chat/send", headers=headers, json={"content": "hi"})
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        run_id = decision["context"]["resume_payload"]["durable_run_id"]
        scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
        with sqlite3.connect(store.path) as conn:
            conn.execute(
                f"UPDATE run_approval_grants SET {column} = 'invalid' "
                "WHERE principal_id = ? AND session_id = ? AND task_run_id = ?",
                (scope.principal_id, scope.session_id, run_id),
            )
        store._mark_unfinished_for_recovery()

        agent.last_approval_request = None
        agent.last_approval_resume_payload = None
        agent._pending_chat_approval = None
        provider._agents.clear()
        response = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "approve_once"},
        )
        payload = await response.json()
        assert response.status == 409, payload
        assert payload["error"]["code"] == "approval_continuation_unavailable", payload
        assert executed == []
        still_pending = await hub.get_session_decision(session)
        assert still_pending is not None and still_pending["id"] == decision["id"]

    import asyncio

    asyncio.run(run())


def test_the_decision_reject_revokes_the_grant_and_marks_the_approval_rejected(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """A UI reject revokes the one-time grant and records the rejection fact."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        sent = await client.post(
            "/ui/api/chat/send",
            headers={"X-Slavik-Session": session, "Idempotency-Key": "reject-grant"},
            json={"content": "hi"},
        )
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision is not None
        run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
        scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
        state = store.run_state(scope, run_id)
        assert state.continuation is not None
        grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
        assert grant is not None and grant.revoked_at is None and grant.consumed_at is None

        rejected = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        payload = await rejected.json()
        assert rejected.status == 200, payload

        after = store.run_state(scope, run_id)
        assert after.approvals and after.approvals[-1].decision == "rejected"
        revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert revoked is not None and revoked.revoked_at is not None
        assert revoked.consumed_at is None
        assert executed == []

    asyncio.run(run())


def test_the_decision_reject_reports_already_claimed_pause_refusal(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A reject that races a claim returns 409 with resume_already_claimed."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        sent = await client.post(
            "/ui/api/chat/send",
            headers={"X-Slavik-Session": session, "Idempotency-Key": "reject-claimed"},
            json={"content": "hi"},
        )
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision is not None
        run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
        scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
        state = store.run_state(scope, run_id)
        run = store.get(scope, run_id)
        assert state.continuation is not None and run is not None
        grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
        assert grant is not None
        assert store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, run.attempt_id),
        )

        rejected = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        payload = await rejected.json()
        assert rejected.status == 409, payload
        assert payload["error"]["code"] == "approval_rejection_failed", payload
        assert payload["error"]["details"]["reason_code"] == "resume_already_claimed", payload
        # A repeated reject of the same claimed decision keeps the refusal.
        repeated = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        repeated_payload = await repeated.json()
        assert repeated.status == 409, repeated_payload
        assert repeated_payload["error"]["code"] == "approval_rejection_failed", repeated_payload
        assert repeated_payload["error"]["details"]["reason_code"] == "resume_already_claimed", (
            repeated_payload
        )
        after = store.run_state(scope, run_id)
        assert after.outcome is None
        assert after.approvals and after.approvals[-1].decision == "pending"
        spent = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert spent is not None and spent.consumed_at is not None and spent.revoked_at is None
        assert executed == []

    asyncio.run(run())


def test_the_decision_reject_claimed_pause_without_agent_returns_refusal(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """After restart, a reject of a claimed pause still returns 409 without an agent."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        sent = await client.post(
            "/ui/api/chat/send",
            headers={"X-Slavik-Session": session, "Idempotency-Key": "reject-claimed-no-agent"},
            json={"content": "hi"},
        )
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision is not None
        run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
        scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
        state = store.run_state(scope, run_id)
        run = store.get(scope, run_id)
        assert state.continuation is not None and run is not None
        grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
        assert grant is not None
        assert store.claim_pause(
            scope,
            run_id,
            expected_version=state.continuation_version,
            continuation=replace(state.continuation, claimed=True, paused_call=None),
            approval=_grant_expectation(state, run.attempt_id),
        )
        provider._agents.clear()

        rejected = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        payload = await rejected.json()
        assert rejected.status == 409, payload
        assert payload["error"]["code"] == "approval_rejection_failed", payload
        assert payload["error"]["details"]["reason_code"] == "resume_already_claimed", payload
        repeated = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        repeated_payload = await repeated.json()
        assert repeated.status == 409, repeated_payload
        assert repeated_payload["error"]["code"] == "approval_rejection_failed", repeated_payload
        assert repeated_payload["error"]["details"]["reason_code"] == "resume_already_claimed", (
            repeated_payload
        )
        after = store.run_state(scope, run_id)
        assert after.outcome is None
        assert after.approvals and after.approvals[-1].decision == "pending"
        spent = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert spent is not None and spent.consumed_at is not None and spent.revoked_at is None
        assert executed == []

    asyncio.run(run())


def test_the_decision_reject_revokes_the_stored_grant_without_a_loaded_agent(
    tmp_path, monkeypatch
) -> None:  # noqa: ANN001
    """After restart, reject revokes the exact stored pause grant with no agent."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        sent = await client.post(
            "/ui/api/chat/send",
            headers={"X-Slavik-Session": session, "Idempotency-Key": "reject-restart"},
            json={"content": "hi"},
        )
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision is not None
        run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
        scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
        state = store.run_state(scope, run_id)
        assert state.continuation is not None
        grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
        assert grant is not None and grant.revoked_at is None and grant.consumed_at is None

        # The restarted process has no loaded agent for this session.
        provider._agents.clear()
        rejected = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        payload = await rejected.json()
        assert rejected.status == 200, payload

        after = store.run_state(scope, run_id)
        assert after.approvals and after.approvals[-1].decision == "rejected"
        revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert revoked is not None and revoked.revoked_at is not None
        assert revoked.consumed_at is None
        assert executed == []

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["record_approvals", "revoke_approval_grant"])
def test_the_decision_reject_fails_closed_when_a_store_write_fails(
    tmp_path, monkeypatch, failure: str
) -> None:  # noqa: ANN001
    """A failed rejection fact write or grant revoke never returns success."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    agent = _agent_with_counter(tmp_path, _ApprovalBrain(), executed)

    async def run() -> None:
        client = await _create_client(agent)  # type: ignore[arg-type]
        provider: ScopedAgentProvider[object] = ScopedAgentProvider(
            factory=lambda _scope, _config: agent
        )
        client.app["agent_provider"] = provider
        store = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = store
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        sent = await client.post(
            "/ui/api/chat/send",
            headers={"X-Slavik-Session": session, "Idempotency-Key": f"reject-fail-{failure}"},
            json={"content": "hi"},
        )
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision is not None
        run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
        scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
        state = store.run_state(scope, run_id)
        assert state.continuation is not None
        grant = store.approval_grant(scope, run_id, continuation_version=state.continuation_version)
        assert grant is not None and grant.revoked_at is None and grant.consumed_at is None

        provider._agents.clear()

        def _boom(*_args: object, **_kwargs: object) -> object:
            raise sqlite3.OperationalError("disk I/O error")

        original = getattr(store, failure)
        monkeypatch.setattr(store, failure, _boom)
        rejected = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        payload = await rejected.json()
        assert rejected.status == 409, payload
        assert payload["error"]["code"] == "approval_rejection_failed", payload
        assert executed == []
        # Revoke happens first, so a failure in either step writes no success
        # state: the approval stays pending until a healthy retry.
        after_grant = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert after_grant is not None
        if failure == "record_approvals":
            assert after_grant.revoked_at is not None
        else:
            assert after_grant.revoked_at is None
        after = store.run_state(scope, run_id)
        assert after.approvals and after.approvals[-1].decision == "pending"

        # A retry while the store still fails must keep answering an error.
        still_failing = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        still_failing_payload = await still_failing.json()
        assert still_failing.status == 409, still_failing_payload
        assert still_failing_payload["error"]["code"] == "approval_rejection_failed"

        # After the write is healthy again, the same reject request must finish
        # revoking the grant of the same decision and pause version.
        monkeypatch.setattr(store, failure, original)
        retried = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "reject"},
        )
        retried_payload = await retried.json()
        assert retried.status == 200, retried_payload
        assert retried_payload["ok"] is True
        after_retry = store.run_state(scope, run_id)
        assert after_retry.approvals and after_retry.approvals[-1].decision == "rejected"
        final_grant = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
        assert final_grant is not None and final_grant.revoked_at is not None
        assert final_grant.consumed_at is None
        assert executed == []

    asyncio.run(run())


def test_auto_goal_capture_rechecks_accepted_context_before_dispatch(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []
    brain = _ApprovalBrain()

    async def run() -> None:
        client = await _start_server(
            _agent_with_counter(tmp_path, brain, executed),
            SQLiteUISessionStorage(tmp_path / "ui.db"),
            TaskRunStore(tmp_path / "runs.db"),
        )
        try:
            hub = client.app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session)
            await hub.set_session_workflow(session, mode="auto")
            capture = hub.capture_auto_goal_reference
            captured = False

            async def capture_then_change(*args, **kwargs):
                nonlocal captured
                proof = await capture(*args, **kwargs)
                assert proof is not None
                captured = True
                await hub.set_session_model(session, "local", "stale-model")
                return proof

            monkeypatch.setattr(hub, "capture_auto_goal_reference", capture_then_change)
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": session},
                json={"content": "synthetic original"},
            )
            assert captured
            payload = await response.json()
            assert response.status == 409, payload
            assert payload["error"]["code"] == "task_run_context_changed"
            assert brain.calls == 0
            assert executed == []
            storage = SQLiteUISessionStorage(tmp_path / "ui.db")
            owner = _principal_id_from_token(TEST_API_TOKEN)
            lineage = storage.get_owned_session_lineage(session, owner)
            assert lineage is not None
            assert (
                storage.read_auto_current_pointer(
                    session,
                    owner,
                    expected_lineage=lineage,
                    expected_transcript_revision=storage.get_transcript_revision(session, owner),
                )
                is None
            )
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("finish", ["approve", "stop", "ambiguous", "read_race"])
def test_current_auto_run_actual_live_pause_and_terminal_readback(
    tmp_path, monkeypatch, finish
) -> None:
    import threading

    monkeypatch.chdir(tmp_path)
    started = threading.Event()
    release = threading.Event()
    executed: list[str] = []

    class HeldBrain(_ApprovalBrain):
        def generate(self, messages, config=None, tools=None):
            if self.calls == 0:
                started.set()
                assert release.wait(5)
            return super().generate(messages, config=config, tools=tools)

    async def run() -> None:
        db = tmp_path / "runs.db"
        client = await _start_server(
            _agent_with_counter(tmp_path, HeldBrain(), executed),
            SQLiteUISessionStorage(tmp_path / "ui.db"),
            TaskRunStore(db),
        )
        sending = None
        try:
            hub = client.app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session)
            await hub.set_session_workflow(session, mode="auto")
            headers = {"X-Slavik-Session": session}
            sending = asyncio.create_task(
                client.post(
                    "/ui/api/chat/send", headers=headers, json={"content": "synthetic active goal"}
                )
            )
            assert await asyncio.to_thread(started.wait, 5)
            live = await (await client.get("/ui/api/status", headers=headers)).json()
            task = live["active_auto_task"]
            assert task["availability"] == "verified", live
            assert task["activity"] == "generation_active"
            assert task["goal"] == "synthetic active goal"
            assert task["recorded_limits"] is None and task["permission_status"] == "unknown"
            assert task["stream_id"] == live["active_generation"]["stream_id"]
            run_id = task["task_run_id"]
            assert run_id != (live.get("auto_state") or {}).get("run_id")
            if finish == "read_race":
                store = client.app["task_run_store"]
                original_readback = store.auto_current_readback
                calls = 0

                def moving_run(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    return original_readback(*args, **kwargs) if calls == 1 else None

                monkeypatch.setattr(store, "auto_current_readback", moving_run)
                raced = await (await client.get("/ui/api/status", headers=headers)).json()
                assert calls == 2 and raced["active_auto_task"] is None
                monkeypatch.setattr(store, "auto_current_readback", original_readback)
            if finish == "ambiguous":
                import uuid

                owner = _principal_id_from_token(TEST_API_TOKEN)
                current_incarnation = await hub.capture_owned_session_incarnation(session, owner)
                assert current_incarnation is not None
                original = (await hub.get_messages(session, lane="chat"))[-1]
                await hub.capture_auto_goal_reference(
                    session,
                    owner,
                    current_incarnation,
                    original,
                    (str(uuid.uuid4()), str(uuid.uuid4())),
                    stream_id=task["stream_id"],
                )
                ambiguous = await (await client.get("/ui/api/status", headers=headers)).json()
                assert ambiguous["active_auto_task"] == {"availability": "unknown"}
            release.set()
            assert (await sending).status == 200
            sending = None
            paused = await (await client.get("/ui/api/status", headers=headers)).json()
            task = paused["active_auto_task"]
            if finish == "ambiguous":
                assert task == {"availability": "unknown"}
            else:
                assert task["availability"] == "verified", paused
                assert task["task_run_id"] == run_id and task["activity"] == "waiting_approval"
                assert task["stream_id"] is None and task["decision_id"] == paused["decision"]["id"]
                assert task["recorded_limits"]["tool_calls_used"] == 0
                assert task["permission_status"] == "unknown" and executed == []
            if finish in {"approve", "ambiguous", "read_race"}:
                response = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": paused["decision"]["id"],
                        "choice": "approve_once",
                    },
                )
                assert response.status == 200, await response.json()
                assert executed == ["pending_network"]
            else:
                response = await client.post(
                    "/ui/api/chat/cancel", headers=headers, json={"session_id": session}
                )
                assert response.status == 200, await response.json()
                assert executed == []
            after = await (await client.get("/ui/api/status", headers=headers)).json()
            assert after["active_auto_task"] is None, after
            storage = SQLiteUISessionStorage(tmp_path / "ui.db")
            owner = _principal_id_from_token(TEST_API_TOKEN)
            lineage = storage.get_owned_session_lineage(session, owner)
            assert lineage is not None
            assert (
                storage.read_auto_current_pointer(
                    session,
                    owner,
                    expected_lineage=lineage,
                    expected_transcript_revision=storage.get_transcript_revision(session, owner),
                )
                is None
            )
        finally:
            release.set()
            if sending is not None:
                await sending
            await client.close()

    asyncio.run(run())


def test_current_auto_operation_approval_states_are_honest(tmp_path, monkeypatch) -> None:
    """Pending grant is a request, not permission; states read back exactly."""
    monkeypatch.chdir(tmp_path)
    executed: list[str] = []

    async def run() -> None:
        db = tmp_path / "runs.db"
        client = await _start_server(
            _agent_with_counter(tmp_path, _ApprovalBrain(), executed),
            SQLiteUISessionStorage(tmp_path / "ui.db"),
            TaskRunStore(db),
        )
        try:
            hub = client.app["ui_hub"]
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            await _select_local_model(client, session)
            await hub.set_session_workflow(session, mode="auto")
            headers = {"X-Slavik-Session": session}
            sent = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "synthetic approval goal"}
            )
            assert sent.status == 200, await sent.json()
            assert executed == []

            async def approval() -> dict:
                body = await (await client.get("/ui/api/status", headers=headers)).json()
                task = body["active_auto_task"]
                assert task["availability"] == "verified", body
                assert task["permission_status"] == "unknown"
                return task["operation_approval"]

            pending = await approval()
            assert pending["status"] == "pending", pending
            assert pending["tool"] == "pending_network" and pending["expires_at"]
            assert pending["broader_task_permissions"] == "unknown"
            rendered = json.dumps(pending)
            assert "active" not in rendered and "grant_id" not in rendered
            with sqlite3.connect(db) as conn:
                conn.row_factory = sqlite3.Row
                grant = dict(conn.execute("SELECT * FROM run_approval_grants").fetchone())
            for secret in (
                grant["grant_id"],
                grant["call_id"],
                grant["subject_digest"],
                grant["request_sha256"],
                grant["policy_sha256"],
            ):
                assert secret not in rendered

            def mutate(sql: str, params: tuple = ()) -> None:
                with sqlite3.connect(db) as conn, conn:
                    conn.execute(sql, params)

            mutate("UPDATE run_approval_grants SET expires_at='2020-01-01T00:00:00+00:00'")
            assert (await approval())["status"] == "expired"
            mutate("UPDATE run_approval_grants SET expires_at=?", (grant["expires_at"],))
            mutate("UPDATE run_approval_grants SET revoked_at='2027-01-01T00:00:00+00:00'")
            assert (await approval())["status"] == "revoked"
            mutate(
                "UPDATE run_approval_grants SET revoked_at=NULL, "
                "consumed_at='2027-01-01T00:00:00+00:00'"
            )
            assert (await approval())["status"] == "consumed"
            # Foreign scope and a replaced continuation version project unknown.
            mutate("UPDATE run_approval_grants SET session_id='foreign-session'")
            foreign = await approval()
            assert foreign["status"] == "unknown" and foreign["tool"] is None
            mutate(
                "UPDATE run_approval_grants SET session_id=?, consumed_at=NULL, "
                "continuation_version=continuation_version+1",
                (grant["session_id"],),
            )
            replaced = await approval()
            assert replaced["status"] == "unknown" and replaced["tool"] is None
            # STOP is immutable, so it is checked last on the restored grant.
            mutate("UPDATE run_approval_grants SET continuation_version=continuation_version-1")
            owner = _principal_id_from_token(TEST_API_TOKEN)
            mutate(
                "INSERT INTO run_stop_requests VALUES (?, ?, '[]', ?)",
                (owner, grant["task_run_id"], "2027-01-01T00:00:00+00:00"),
            )
            assert (await approval())["status"] == "stop_requested"
            assert executed == []
        finally:
            await client.close()

    asyncio.run(run())
