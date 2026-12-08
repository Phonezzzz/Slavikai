"""E05-T05: the HTTP continue entry resumes a pause it has no memory of.

The UI that asked for the approval is gone with the process that paused the run.
This test removes the in-memory approval before the continue request, so the
handler has only the run's durable record and the decision payload to work from.
"""

from __future__ import annotations

from core.run_outcome import run_outcome_from_state
from core.task_run_storage import TaskRunStore
from llm.types import LLMResult, LLMUsage, ToolCall
from server.agent_provider import AgentScope, ScopedAgentProvider
from shared.models import LLMMessage, ToolResult

from .fakes import _create_client, _select_local_model
from .test_stream_and_events import _RealAgentStreamingBrain, _RealStreamingAgent


class _ApprovalBrain(_RealAgentStreamingBrain):
    """One tool call that needs approval, then a final answer."""

    supports_native_tools = True
    supports_streaming_tools = True

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def generate(
        self,
        messages: list[LLMMessage],
        config=None,  # noqa: ANN001
        tools=None,  # noqa: ANN001
    ) -> LLMResult:
        del config, tools
        self.calls += 1
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished after approval")
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="asking",
            tool_calls=[ToolCall(id="net-1", name="pending_network", arguments={})],
        )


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
        assert payload["resume"]["ok"] is False, payload
        assert payload["resume"]["error"] == "approval_session_grant_unavailable", payload
        # The refusal wrote nothing: no category, no execution.
        assert executed == []
        after = await session_store.get_categories(
            AgentScope(run_scope.principal_id, run_scope.session_id)
        )
        assert after == before
        assert store.run_state(run_scope, resume_payload["durable_run_id"]).outcome is None

        # The pause was not consumed by the refusal: it is unclaimed, and the
        # restart entry still continues it exactly once.
        state = store.run_state(run_scope, resume_payload["durable_run_id"])
        assert state.continuation is not None and state.continuation.claimed is False
        resumed = agent.resume_restarted_auto_run(
            str(resume_payload["durable_run_id"]), store=store
        )
        assert resumed.text.startswith("finished after approval")
        assert executed == ["pending_network"]

    import asyncio

    asyncio.run(run())


def test_the_http_restart_cycle_runs_on_a_reopened_store(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """One real cycle: recovery, a reopened store, an accepted result."""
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
        client.app["task_run_store"] = TaskRunStore(tmp_path / "runs.db")
        session = (await (await client.get("/ui/api/status")).json())["session_id"]
        await _select_local_model(client, session)
        hub = client.app["ui_hub"]
        await hub.set_session_workflow(session, mode="auto")
        headers = {"X-Slavik-Session": session, "Idempotency-Key": "restart-full-cycle"}
        sent = await client.post("/ui/api/chat/send", headers=headers, json={"content": "hi"})
        assert sent.status == 200
        decision = await hub.get_session_decision(session)
        assert decision["decision_type"] == "tool_approval"
        run_id = str(decision["context"]["resume_payload"]["durable_run_id"])
        assert executed == []

        # The process that paused the run is gone: no approval, no Agent, and a
        # store reopened from the same file. Startup sweeps the run into recovery.
        agent.last_approval_request = None
        agent.last_approval_resume_payload = None
        agent._pending_chat_approval = None
        provider._agents.clear()
        TaskRunStore(tmp_path / "runs.db")._mark_unfinished_for_recovery()
        reopened = TaskRunStore(tmp_path / "runs.db")
        client.app["task_run_store"] = reopened
        scope = reopened.get(
            __import__("shared.task_run", fromlist=["RunScope"]).RunScope(agent.user_id, session),
            run_id,
        ).scope
        recovered = reopened.get(scope, run_id)
        assert recovered.state.value == "recovery_required"

        response = await client.post(
            "/ui/api/decision/respond",
            headers={"X-Slavik-Session": session},
            json={"session_id": session, "decision_id": decision["id"], "choice": "approve_once"},
        )
        payload = await response.json()
        assert response.status == 200, payload
        assert payload["resume"]["ok"] is True, payload
        assert payload["resume"]["data"]["output"].startswith("finished after approval")
        assert executed == ["pending_network"]

        # The claim wrote RUNNING, and the result was submitted on that version,
        # not on the pre-claim snapshot: the run left RUNNING for a real result.
        claimed_version = agent.last_resumed_run_version
        assert claimed_version == recovered.version + 1
        final = reopened.get(scope, run_id)
        assert final.version > claimed_version
        assert final.state.value in {"result_submitted", "accepted", "completed"}
        state = reopened.run_state(scope, run_id)
        assert state.outcome is not None

    import asyncio

    asyncio.run(run())
