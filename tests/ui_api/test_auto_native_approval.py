import asyncio

import pytest

from core.agent import Agent
from core.agent_tools import ChatApprovalUnavailable
from llm.brain_base import Brain
from llm.types import LLMResult, LLMUsage, ToolCall
from shared.models import ToolResult
from tests.ui_api.fakes import _session_security_headers

from .fakes import _create_client, _select_local_model


class AutoBatchBrain(Brain):
    supports_native_tools = True

    def __init__(self):
        self.network_tool = "auto_network"
        self.initial_requests = 0
        self.history = []

    def generate(self, messages, config=None, tools=None):
        self.history.append(list(messages))
        if messages[-1].role == "tool":
            return LLMResult(usage=LLMUsage(0, 0, 0), text="finished")
        self.initial_requests += 1
        return LLMResult(
            usage=LLMUsage(0, 0, 0),
            text="native batch",
            tool_calls=[
                ToolCall(id="first-original", name="auto_read", arguments={"index": 0}),
                ToolCall(id="network-original-1", name=self.network_tool, arguments={"index": 1}),
                ToolCall(id="network-original-2", name=self.network_tool, arguments={"index": 2}),
            ],
        )


class AutoNativeAgent(Agent):
    pass


@pytest.mark.parametrize(
    "cleanup",
    [
        None,
        "close",
        "reject",
        "security",
        "claim_race",
        "grant_race",
        "chat_cancel",
        "nested_cancel",
        "security_writer",
        "new_message",
        "source_erase",
        "unrelated_append",
        "source_erase_durable",
        "legacy_source_unproven",
        "v3_live_proof_required",
        "unrelated_append_durable",
    ],
)
def test_http_auto_native_approval_preserves_batch_and_once_scope(tmp_path, monkeypatch, cleanup):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Makefile").write_text("check:\n\t@true\n")
    brain = AutoBatchBrain()
    if cleanup in {"security", "security_writer"}:
        brain.network_tool = "web"
    agent = AutoNativeAgent(
        brain=brain,
        enable_tools={"safe_mode": True},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )
    executed = []
    for name, risks in [("auto_read", []), (brain.network_tool, ["network"])]:
        agent.tool_registry.register(
            name,
            lambda request: executed.append(dict(request.args))
            or ToolResult.success({"output": str(request.args)}),
            enabled=True,
            capability="read",
            risk_classes=risks,
            description="Read",
            parameters_schema={"type": "object"},
        )

    async def run():
        if cleanup in {
            "source_erase_durable",
            "unrelated_append_durable",
            "v3_live_proof_required",
        }:
            from aiohttp.test_utils import TestClient, TestServer

            from config.http_server_config import HttpAuthConfig
            from server.http.common.auth import _principal_id_from_token
            from server.http_api import create_app
            from server.ui_session_storage import SQLiteUISessionStorage

            from .fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS

            agent.user_id = _principal_id_from_token(TEST_API_TOKEN)
            app = create_app(
                agent=agent,
                max_request_bytes=1_000_000,
                ui_storage=SQLiteUISessionStorage(tmp_path / "ui.db"),
                auth_config=HttpAuthConfig(
                    api_token=TEST_API_TOKEN, allow_unauth_local=False, browser_auth_mode="token"
                ),
            )
            client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
            await client.start_server()
        else:
            client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session}
            await _select_local_model(client, session)
            await client.server.app["ui_hub"].set_workspace_root(session, str(tmp_path))
            if cleanup in {"security", "security_writer"}:
                enabled = await client.post(
                    "/ui/api/session/security",
                    headers=await _session_security_headers(client, headers),
                    json={"tools": {"state": {"web": True}}},
                )
                assert enabled.status == 200
            await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
            goal = "[COMPACTED HISTORY v1] read three" if cleanup is None else "read three"
            response = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": goal}
            )
            payload = await response.json()
            decision = payload["decision"]
            assert decision["context"]["source_endpoint"] == "chat.tool_continue"
            assert decision["context"]["resume_payload"]["execution_mode"] == "auto"
            assert executed == [{"index": 0}]
            original_run = agent.last_auto_state["run_id"]
            if cleanup == "new_message":
                await client.server.app["ui_hub"].set_session_workflow(session, mode="ask")
                response = await client.post(
                    "/ui/api/chat/send",
                    headers=headers,
                    json={"session_id": session, "content": "найди в интернете погоду"},
                )
                assert response.status == 200, await response.json()
                workflow = await client.server.app["ui_hub"].get_session_workflow(session)
                assert workflow["auto_state"]["status"] == "cancelled"
                assert agent.drain_auto_progress_events() == []
                assert original_run not in agent.auto_preset._paused_runs
                assert executed == [{"index": 0}]
                return
            if cleanup == "nested_cancel":
                from core.approval_policy import ApprovalRequired
                from core.tool_gateway import ToolGateway

                live = []
                original_resume = agent.auto_preset.resume
                original_call = ToolGateway.call

                def resumed(run_id, *, cancellation_token=None):
                    live.append(cancellation_token)
                    return original_resume(run_id, cancellation_token=cancellation_token)

                def call(gateway, request):
                    try:
                        return original_call(gateway, request)
                    except ApprovalRequired:
                        live[0].set()
                        raise

                monkeypatch.setattr(agent.auto_preset, "resume", resumed)
                monkeypatch.setattr(ToolGateway, "call", call)
                response = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
                assert response.status == 200
                assert agent.last_auto_state["status"] == "cancelled"
                assert original_run not in agent.auto_preset._paused_runs
                assert agent.last_approval_request is None
                assert executed == [{"index": 0}, {"index": 1}]
                return
            if cleanup == "security_writer":
                import threading

                entered, release = threading.Event(), threading.Event()
                original_resume = agent.resume_chat_approval

                def held(identity, *, cancellation_token=None):
                    entered.set()
                    assert release.wait(timeout=3)
                    return original_resume(identity, cancellation_token=cancellation_token)

                monkeypatch.setattr(agent, "resume_chat_approval", held)
                approval = asyncio.create_task(
                    client.post(
                        "/ui/api/decision/respond",
                        headers=headers,
                        json={
                            "session_id": session,
                            "decision_id": decision["id"],
                            "choice": "approve_once",
                        },
                    )
                )
                assert await asyncio.to_thread(entered.wait, 2)
                writer = asyncio.create_task(
                    client.post(
                        "/ui/api/session/security",
                        headers=await _session_security_headers(client, headers),
                        json={"tools": {"state": {"web": False}}},
                    )
                )
                try:
                    await asyncio.sleep(0.05)
                    assert not writer.done()
                finally:
                    release.set()
                assert (await approval).status == 200
                assert (await writer).status == 200
                assert executed == [{"index": 0}, {"index": 1}]
                return
            if cleanup == "chat_cancel":
                cancelled = await client.post(
                    "/ui/api/chat/cancel", headers=headers, json={"session_id": session}
                )
                assert cancelled.status == 200
                workflow = await client.server.app["ui_hub"].get_session_workflow(session)
                assert workflow["auto_state"]["status"] == "cancelled"
                assert agent.drain_auto_progress_events() == []
                assert original_run not in agent.auto_preset._paused_runs
                assert executed == [{"index": 0}]
                return
            if cleanup == "grant_race":
                store = client.server.app["session_store"]
                original_categories = store.get_categories

                async def existing_grant(scope):
                    await store.approve(scope, {"SUDO"})
                    return await original_categories(scope)

                monkeypatch.setattr(store, "get_categories", existing_grant)
                original_resume = agent.auto_preset.resume

                def cancel_before_claim(run_id, *, cancellation_token=None):
                    cancellation_token.set()
                    return original_resume(run_id, cancellation_token=cancellation_token)

                monkeypatch.setattr(agent.auto_preset, "resume", cancel_before_claim)
                rejected = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_session",
                    },
                )
                assert rejected.status == 409
                assert agent.approved_categories == set()
                store = client.server.app["session_store"]
                for scope in store._approved:
                    assert await original_categories(scope) == {"SUDO"}
                assert original_run in agent.auto_preset._paused_runs
                assert executed == [{"index": 0}]
                return
            if cleanup == "security":
                disabled = await client.post(
                    "/ui/api/session/security",
                    headers=await _session_security_headers(client, headers),
                    json={"tools": {"state": {"web": False}}},
                )
                assert disabled.status == 200
                accepted = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
                assert accepted.status == 409
                assert agent.tools_enabled["web"] is True
                assert executed == [{"index": 0}]
                paused = agent.auto_preset._paused_runs[original_run]
                assert len(paused.continuation.executed) == 1
                assert paused.continuation.executed[0].result.ok is True
                assert brain.initial_requests == 1
                current = await client.server.app["ui_hub"].get_session_decision(session)
                assert current["status"] == "pending"
                return
            if cleanup == "claim_race":
                identity = decision["context"]["resume_payload"]["continuation_id"]
                token = asyncio.Event()
                original_resume = agent.auto_preset.resume

                def race(run_id, *, cancellation_token=None):
                    token.set()
                    return original_resume(run_id, cancellation_token=cancellation_token)

                monkeypatch.setattr(agent.auto_preset, "resume", race)
                with pytest.raises(ChatApprovalUnavailable, match="not_started"):
                    agent.resume_chat_approval(identity, cancellation_token=token)
                token.clear()
                agent.validate_chat_approval(identity)
                assert original_run in agent.auto_preset._paused_runs
                assert agent.last_approval_resume_payload["continuation_id"] == identity
                assert executed == [{"index": 0}]
                return
            if cleanup == "v3_live_proof_required":
                identity = decision["context"]["resume_payload"]["continuation_id"]
                with pytest.raises(
                    ChatApprovalUnavailable, match="approval_continuation_unavailable"
                ):
                    agent.resume_chat_approval(identity)
                assert executed == [{"index": 0}]
                accepted = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
                result = await accepted.json()
                assert accepted.status == 200 and result["resume"]["ok"] is True, result
                assert executed == [{"index": 0}, {"index": 1}]
                return
            if cleanup == "legacy_source_unproven":
                hub = client.server.app["ui_hub"]
                stored = await hub.get_session_decision(session)
                stored["context"]["resume_payload"].pop("auto_source_digest", None)
                await hub.set_session_decision(session, stored)
                attempted = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
                assert attempted.status == 409, await attempted.json()
                assert executed == [{"index": 0}]
                return
            if cleanup in {
                "source_erase",
                "unrelated_append",
                "source_erase_durable",
                "unrelated_append_durable",
            }:
                from server.http.handlers import ui_chat

                original = ui_chat.plan_quota_is_locked
                calls = 0

                async def mutate_after_initial_checks(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        hub = client.server.app["ui_hub"]
                        if cleanup in {"source_erase", "source_erase_durable"}:
                            history = await hub.get_messages(session, lane="chat")
                            if history[-1]["role"] == "user":
                                await hub.append_message(
                                    session,
                                    hub.create_message(
                                        role="assistant",
                                        content="synthetic",
                                        parent_user_message_id=history[-1]["message_id"],
                                    ),
                                )
                            removed, _ = await hub.delete_last_message_pair(session)
                            assert len(removed) == 2
                        else:
                            await hub.append_message(
                                session,
                                hub.create_message(
                                    role="assistant", content="unrelated", lane="workspace"
                                ),
                                lane="workspace",
                            )
                    return await original(*args, **kwargs)

                monkeypatch.setattr(ui_chat, "plan_quota_is_locked", mutate_after_initial_checks)
                accepted = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
                assert calls >= 2
                result = await accepted.json()
                if cleanup in {"source_erase", "source_erase_durable"}:
                    assert accepted.status == 409, result
                    assert (
                        result.get("error", {}).get("code") == "approval_continuation_unavailable"
                    ), result
                    assert executed == [{"index": 0}]
                    repeated = await client.post(
                        "/ui/api/decision/respond",
                        headers=headers,
                        json={
                            "session_id": session,
                            "decision_id": decision["id"],
                            "choice": "approve_once",
                        },
                    )
                    assert repeated.status in {404, 409}
                    assert executed == [{"index": 0}]
                else:
                    assert result["resume"]["ok"] is True, result
                    assert executed == [{"index": 0}, {"index": 1}]
                return
            if cleanup is not None:
                identity = decision["context"]["resume_payload"]["continuation_id"]
                if cleanup == "close":
                    agent.close()
                else:
                    rejected = await client.post(
                        "/ui/api/decision/respond",
                        headers=headers,
                        json={
                            "session_id": session,
                            "decision_id": decision["id"],
                            "choice": "reject",
                        },
                    )
                    assert rejected.status == 200
                    rejected_payload = await rejected.json()
                    assert rejected_payload["auto_state"]["status"] == "cancelled"
                    workflow = await client.server.app["ui_hub"].get_session_workflow(session)
                    assert workflow["auto_state"]["status"] == "cancelled"
                    assert agent.drain_auto_progress_events() == []
                with pytest.raises(ChatApprovalUnavailable):
                    agent.validate_chat_approval(identity)
                assert original_run not in agent.auto_preset._paused_runs
                assert executed == [{"index": 0}]
                return
            for expected_index in [1, 2]:
                accepted = await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision["id"],
                        "choice": "approve_once",
                    },
                )
                result = await accepted.json()
                assert accepted.status == 200, result
                assert result["resume"]["ok"] is True, result
                assert executed == [{"index": i} for i in range(expected_index + 1)]
                assert agent.approved_categories == set()
                assert agent.drain_auto_progress_events() == []
                assert agent.last_auto_state["run_id"] == original_run
                if expected_index == 1:
                    following = result["decision"]
                    assert following["id"] != decision["id"]
                    assert following["status"] == "pending"
                    assert result["status"] == "pending"
                    decision = following
            assert brain.initial_requests == 1
            assert all(
                any(msg.role == "user" and msg.content == goal for msg in history)
                for history in brain.history
            )
            assert [msg.tool_call_id for msg in brain.history[-1] if msg.role == "tool"] == [
                "first-original",
                "network-original-1",
                "network-original-2",
            ]
            # This Auto run selected a workspace with a criterion pinned
            # before its first tool call. All three approvals were consumed
            # exactly once, but no unavailable verifier can be reported PASS.
            assert agent.last_auto_state["status"] == "failed_verifier"
            assert agent.last_auto_state["verifier"]["error"] == "sandbox_execution_unavailable"
            repeated = await client.post(
                "/ui/api/decision/respond",
                headers=headers,
                json={
                    "session_id": session,
                    "decision_id": decision["id"],
                    "choice": "approve_once",
                },
            )
            assert repeated.status == 409
            assert len(executed) == 3
        finally:
            await client.close()
            if cleanup != "close":
                agent.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("mode", "pinned"),
    [("auto", False), ("auto", True), ("ask", True)],
)
def test_http_repository_research_three_approvals_preserve_answer_and_never_execute(
    tmp_path, monkeypatch, mode, pinned
):
    """Real HTTP dispatch/approval path; only the network and model are fixtures."""
    monkeypatch.chdir(tmp_path)
    if pinned:
        (tmp_path / "Makefile").write_text("check:\n\t@false\n", encoding="utf-8")
    goal = (
        "Privet https://github.com/pickle-com/credential-enclave.git "
        "kak dumaesh vnedrit li tebe takoe?"
    )
    urls = [
        "https://github.com/pickle-com/credential-enclave",
        "https://api.github.com/repos/pickle-com/credential-enclave/readme",
        "https://api.github.com/repos/pickle-com/credential-enclave/contents",
    ]
    outputs = ["fixture description", "fixture README", "fixture source tree"]
    executed = []
    final = "Из fixture README и source tree: сравнить границы credential handle."

    class ResearchBrain(Brain):
        supports_native_tools = True
        supports_streaming_tools = True

        def __init__(self):
            self.generation_count = 0

        def generate(self, messages, config=None, tools=None):
            self.generation_count += 1
            assert any(m.role == "user" and goal in m.content for m in messages)
            observed = [m for m in messages if m.role == "tool"]
            assert [m.tool_call_id for m in observed] == [
                f"web-{index}" for index in range(len(observed))
            ]
            for index, m in enumerate(observed):
                assert outputs[index] in m.content
            if len(observed) == len(urls):
                return LLMResult(usage=LLMUsage(0, 0, 0), text=final)
            index = len(observed)
            return LLMResult(
                usage=LLMUsage(0, 0, 0),
                text="",
                tool_calls=[
                    ToolCall(id=f"web-{index}", name="web", arguments={"query": urls[index]})
                ],
            )

    brain = ResearchBrain()
    agent = AutoNativeAgent(
        brain=brain,
        enable_tools={"safe_mode": True, "web": True},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    def read(request):
        url = request.args["query"]
        index = urls.index(url)
        executed.append(url)
        return ToolResult.success({"output": outputs[index], "url": url, "status": 200})

    agent.tool_registry.register(
        "web",
        read,
        enabled=True,
        capability="read",
        risk_classes=["read", "network", "external_side_effect"],
        description="Read URL",
        parameters_schema={"type": "object"},
        chat_exposed=True,
    )

    from core.mwv.verifier_runtime import VerifierRuntime

    def unexpected_process(*args, **kwargs):
        pytest.fail("A process verifier must not run in this read-only research fixture")

    monkeypatch.setattr(VerifierRuntime, "run", unexpected_process)

    async def run():
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session}
            await _select_local_model(client, session)
            await client.server.app["ui_hub"].set_workspace_root(session, str(tmp_path))
            enabled = await client.post(
                "/ui/api/session/security",
                headers=await _session_security_headers(client, headers),
                json={"tools": {"state": {"web": True}}},
            )
            assert enabled.status == 200
            if mode == "ask":
                # Exercise the actual trusted mode transition, not a heuristic
                # on the natural-language goal (Ask is the initial mode).
                assert (
                    await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
                ).status == 200
            assert (
                await client.post("/ui/api/mode", headers=headers, json={"mode": mode})
            ).status == 200
            response = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": goal}
            )
            payload = await response.json()
            assert response.status == 200, payload
            run_id = agent.last_auto_state["run_id"] if mode == "auto" else None
            if run_id is not None:
                frame = agent.auto_preset._paused_runs[run_id].frame
                assert (frame.verifier_criterion_sha256 is not None) == pinned
            decision = payload["decision"]

            async def approve(decision_id):
                return await client.post(
                    "/ui/api/decision/respond",
                    headers=headers,
                    json={
                        "session_id": session,
                        "decision_id": decision_id,
                        "choice": "approve_once",
                    },
                )

            for index in range(len(urls)):
                assert decision is not None, (
                    agent.last_auto_state,
                    executed,
                    brain.generation_count,
                    payload["messages"][-1],
                )
                assert decision["status"] == "pending"
                assert agent.last_approval_request.required_categories == ["NETWORK_RISK"]
                assert executed == urls[:index]
                decided = decision["id"]
                response = await approve(decided)
                payload = await response.json()
                assert response.status == 200, payload
                assert executed == urls[: index + 1]
                replay = await approve(decided)
                assert replay.status == 409, await replay.json()
                assert executed == urls[: index + 1]
                if mode == "auto":
                    assert agent.last_auto_state["run_id"] == run_id
                assert agent.approved_categories == set()
                if index + 1 < len(urls):
                    decision = payload["decision"]
                    assert decision["id"] != decided
            if mode == "auto":
                assert agent.last_auto_state["execution_metrics"]["files_touched"] == 0
                if pinned:
                    assert agent.last_auto_state["status"] == "failed_verifier"
                    assert (
                        agent.last_auto_state["verifier"]["error"]
                        == "sandbox_execution_unavailable"
                    )
                else:
                    assert agent.last_auto_state["status"] == "completed"
                    assert agent.last_auto_state["verifier"] is None
            else:
                # The trusted Ask lane does not start an Auto run or pin a
                # local process verifier; the selected workspace is unchanged.
                assert agent.last_auto_state is None
            assert brain.generation_count == 4
            messages = await client.server.app["ui_hub"].get_messages(session, lane="chat")
            matching = [msg["content"] for msg in messages if final in msg.get("content", "")]
            assert len(matching) == 1
            if mode == "auto" and pinned:
                assert "Информационный ответ" in matching[0]
                assert "verifier не прошёл" in matching[0]
                assert "Ask" in matching[0]
                assert payload["auto_state"]["status"] == "failed_verifier"
                report = payload["resume"]["data"]["mwv_report"]
                assert report["stop_reason_code"] == "VERIFIER_FAILED"
                assert report["verifier"]["status"] == "fail"
                from core.run_outcome import run_outcome_from_state
                from shared.task_run import RunScope

                durable_id = decision["context"]["resume_payload"]["durable_run_id"]
                state = client.app["task_run_store"].run_state(
                    RunScope(agent.user_id, session), durable_id
                )
                assert state.outcome is not None
                assert state.outcome.verification_outcome == "unknown"
                assert not run_outcome_from_state(state.outcome).is_full_done
            if pinned:
                assert (tmp_path / "Makefile").read_text(encoding="utf-8") == "check:\n\t@false\n"
            assert agent._pending_chat_approval is None
        finally:
            await client.close()
            agent.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["auto", "ask"])
def test_http_response_only_on_pinned_workspace_preserves_trusted_mode(mode, tmp_path, monkeypatch):
    from core.mwv.verifier_runtime import VerifierRuntime

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Makefile").write_text("check:\n\t@true\n", encoding="utf-8")
    answer = "Ответ без tool calls."

    class ResponseOnlyBrain(Brain):
        supports_native_tools = True
        supports_streaming_tools = True

        def generate(self, messages, config=None, tools=None):
            return LLMResult(usage=LLMUsage(0, 0, 0), text=answer)

    agent = AutoNativeAgent(
        brain=ResponseOnlyBrain(),
        enable_tools={"safe_mode": True},
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )

    def unexpected_process(*args, **kwargs):
        pytest.fail("No qualified process verifier in fixture")

    monkeypatch.setattr(VerifierRuntime, "run", unexpected_process)

    async def run():
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session}
            await _select_local_model(client, session)
            await client.server.app["ui_hub"].set_workspace_root(session, str(tmp_path))
            if mode == "ask":
                assert (
                    await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
                ).status == 200
            assert (
                await client.post("/ui/api/mode", headers=headers, json={"mode": mode})
            ).status == 200
            response = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "Как дела?"}
            )
            payload = await response.json()
            assert response.status == 200, payload
            messages = await client.server.app["ui_hub"].get_messages(session, lane="chat")
            matching = [msg["content"] for msg in messages if answer in msg.get("content", "")]
            assert len(matching) == 1
            if mode == "auto":
                assert payload["auto_state"]["status"] == "failed_verifier"
                assert payload["auto_state"]["verifier"]["error"] == "sandbox_execution_unavailable"
                assert payload["mwv_report"]["stop_reason_code"] == "VERIFIER_FAILED"
                assert payload["mwv_report"]["verifier"]["status"] == "fail"
                assert "Информационный ответ" in matching[0]
                assert "Auto-run не подтверждён" in matching[0]
                assert payload["auto_state"]["execution_metrics"]["tool_calls_used"] == 0
            else:
                assert payload["mode"] == "ask"
                assert agent.last_auto_state is None
                assert matching[0] == answer
        finally:
            await client.close()
            agent.close()

    asyncio.run(run())
