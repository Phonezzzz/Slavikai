from __future__ import annotations

import asyncio
import threading

import pytest

from core.agent import Agent
from core.decision.memory_save import build_memory_save_packet
from core.tool_gateway import ToolGateway
from llm.brain_base import Brain
from llm.types import LLMResult
from shared.models import LLMMessage
from tests.ui_api.fakes import _create_client


class SummaryBrain(Brain):
    def __init__(self):
        self.calls = []
        self.text = "Обсудили контракт Memory."
        self.failure = False
        self.started = threading.Event()
        self.release = threading.Event()
        self.block = False

    def generate(self, messages, config=None):
        self.calls.append(messages)
        self.started.set()
        if self.block:
            assert self.release.wait(5)
        if self.failure:
            raise RuntimeError("summary unavailable")
        return LLMResult(text=self.text)


def _agent(tmp_path, monkeypatch):
    brain = SummaryBrain()
    agent = Agent(
        brain=brain,
        memory_db_path=str(tmp_path / "memory.db"),
        vectors_db_path=str(tmp_path / "vectors.db"),
        memory_companion_db_path=str(tmp_path / "companion.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
        canonical_atoms_db_path=str(tmp_path / "atoms.db"),
    )
    monkeypatch.setattr(agent, "reconfigure_models", lambda *a, **kw: None)
    vector_syncs = []
    agent.confirmed_tool_calls = []
    original_call = ToolGateway.call

    def trace_call(gateway, request):
        agent.confirmed_tool_calls.append((request.name, gateway.confirmed_decision))
        return original_call(gateway, request)

    monkeypatch.setattr(ToolGateway, "call", trace_call)
    monkeypatch.setattr(agent._atom_embedding_index, "sync_atom", vector_syncs.append)
    agent.short_term.append(LLMMessage(role="user", content="контекст остаётся до закрытия"))
    return agent, brain, vector_syncs


async def _setup(agent):
    client = await _create_client(agent)
    session_id = (await (await client.get("/ui/api/status")).json())["session_id"]
    hub = client.server.app["ui_hub"]
    message = hub.create_message(role="user", content="Обсудим Memory", lane="chat")
    await hub.append_message(session_id, message, lane="chat")
    return client, session_id, hub


async def _begin(client, sid):
    response = await client.post(
        "/ui/api/chat/send",
        headers={"X-Slavik-Session": sid},
        json={"content": "/end-session"},
    )
    assert response.status == 200, await response.text()
    return (await response.json())["decision"]


async def _choose(client, sid, decision, choice, **extra):
    return await client.post(
        "/ui/api/decision/respond",
        headers={"X-Slavik-Session": sid},
        json={"session_id": sid, "decision_id": decision["id"], "choice": choice, **extra},
    )


@pytest.mark.parametrize("choice,closed", [("reject", True), ("abort", False)])
def test_end_without_memory_needs_no_model_and_retains_history(
    tmp_path, monkeypatch, choice, closed
):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            decision = await _begin(client, sid)
            assert decision["decision_type"] == "end_session"
            assert brain.calls == []
            result = await _choose(client, sid, decision, choice)
            assert result.status == 200, await result.text()
            assert (await result.json())["resume"]["data"] == {"closed": closed, "saved": False}
            assert bool(agent.short_term) is not closed
            assert len(await hub.get_messages(sid, lane="chat")) == (3 if closed else 2)
            assert agent._canonical_store.list_atoms() == []
            assert brain.calls == syncs == []
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("choice", ["confirm", "edit_and_confirm", "reject"])
def test_summary_requires_second_confirm_and_exact_edit(tmp_path, monkeypatch, choice):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            first = await _begin(client, sid)
            response = await _choose(client, sid, first, "confirm")
            assert response.status == 200, await response.text()
            second = (await response.json())["decision"]
            assert second["decision_type"] == "memory_save"
            assert second["id"] != first["id"]
            assert second["proposed_action"]["text"] == brain.text
            assert "/end-session" not in brain.calls[0][-1].content
            assert agent._canonical_store.list_atoms() == syncs == []
            assert agent.short_term
            stale = await _choose(client, sid, first, "confirm")
            assert stale.status == 409
            assert (await _begin(client, sid))["id"] == second["id"]
            normal = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={"content": "другое сообщение"},
            )
            assert normal.status == 409
            edited = " \n    remember: точные отредактированные данные\n "
            result = await _choose(client, sid, second, choice, edited_action={"text": edited})
            assert result.status == 200, await result.text()
            atoms = agent._canonical_store.list_atoms()
            if choice == "reject":
                assert atoms == syncs == []
                assert agent.short_term
            else:
                assert len(atoms) == len(syncs) == 1
                assert agent.confirmed_tool_calls == [("memory_save_confirmed", True)]
                assert atoms[0].value_json == {
                    "text": edited if choice == "edit_and_confirm" else brain.text
                }
                assert agent.short_term == []
                duplicate = await _choose(client, sid, second, "confirm")
                assert duplicate.status == 409
                assert len(syncs) == 1
            assert len(await hub.get_messages(sid, lane="chat")) == (2 if choice == "reject" else 3)
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["empty", "exception", "write"])
def test_failed_summary_or_write_keeps_decision_retryable(tmp_path, monkeypatch, failure):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            first = await _begin(client, sid)
            if failure == "empty":
                brain.text = ""
            if failure == "exception":
                brain.failure = True
            result = await _choose(client, sid, first, "confirm")
            if failure == "write":
                second = (await result.json())["decision"]

                def fail(*a, **kw):
                    raise RuntimeError("store unavailable")

                monkeypatch.setattr(agent, "apply_confirmed_memory_save", fail)
                result = await _choose(client, sid, second, "confirm")
                pending_id = second["id"]
            else:
                pending_id = first["id"]
            assert result.status in {409, 503}, await result.text()
            pending = await hub.get_session_decision(sid)
            assert pending["id"] == pending_id and pending["status"] == "pending"
            assert agent.short_term and agent._canonical_store.list_atoms() == syncs == []
        finally:
            await client.close()

    asyncio.run(run())


def test_existing_decision_and_active_generation_are_not_overwritten(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            pending = build_memory_save_packet({"text": "keep", "claims": []}).to_dict()
            await hub.set_session_decision(sid, pending)
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={"content": "/end-session"},
            )
            assert response.status == 409
            assert (await hub.get_session_decision(sid))["id"] == pending["id"]
            await hub.set_session_decision(sid, None)
            registry = client.server.app["chat_cancellation_registry"]
            active = await registry.start(session_id=sid, stream_id="active")
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={"content": "/end-session"},
            )
            assert response.status == 409
            assert not active.token.is_set()
            assert await hub.get_session_decision(sid) is None
            await registry.finish(active)
            assert brain.calls == syncs == []
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_summary_drains_and_never_publishes_memory_preview(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        brain.block = True
        try:
            decision = await _begin(client, sid)
            pending = asyncio.create_task(_choose(client, sid, decision, "confirm"))
            assert await asyncio.to_thread(brain.started.wait, 3)
            registry = client.server.app["chat_cancellation_registry"]
            cancelled = await registry.request_cancel(sid)
            assert cancelled is not None
            assert not cancelled.generation.finished.is_set()
            second = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={"content": "/end-session"},
            )
            assert second.status == 409
            brain.release.set()
            response = await pending
            assert response.status == 409
            assert (await response.json())["error"]["code"] == "session_end_cancelled"
            assert cancelled.generation.finished.is_set()
            current = await hub.get_session_decision(sid)
            assert current["id"] == decision["id"] and current["status"] == "pending"
            assert agent._canonical_store.list_atoms() == syncs == []
            assert agent.short_term
        finally:
            brain.release.set()
            await client.close()

    asyncio.run(run())


def test_end_session_respects_session_ownership_and_decision_binding(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            decision = await _begin(client, sid)
            foreign = await hub.create_session("foreign-principal")
            forbidden = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": foreign},
                json={"content": "/end-session"},
            )
            assert forbidden.status == 404
            forbidden = await _choose(client, foreign, decision, "confirm")
            assert forbidden.status == 404
            assert (await hub.get_session_decision(sid))["id"] == decision["id"]
            assert brain.calls == syncs == []
            assert agent.short_term
        finally:
            await client.close()

    asyncio.run(run())


def test_no_does_not_resolve_model_or_clear_approval_grants(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        agent.approved_categories = {"GIT_PUBLISH"}
        agent.runtime_workspace_root = "/unchanged-workspace"

        async def forbidden(*args):
            raise AssertionError("No attempted model resolution")

        monkeypatch.setattr(client.server.app["runtime_model_resolver"], "resolve_main", forbidden)
        try:
            decision = await _begin(client, sid)
            response = await _choose(client, sid, decision, "reject")
            assert response.status == 200
            assert agent.short_term == []
            assert agent.approved_categories == {"GIT_PUBLISH"}
            assert agent.runtime_workspace_root == "/unchanged-workspace"
            assert agent._canonical_store.list_atoms() == syncs == []
        finally:
            await client.close()

    asyncio.run(run())


def test_competing_decision_wins_atomic_start_without_overwrite(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        original = hub.transition_session_decision
        pending = build_memory_save_packet({"text": "competing", "claims": []}).to_dict()

        async def compete(session_id, **kwargs):
            await hub.set_session_decision(session_id, pending)
            return await original(session_id, **kwargs)

        monkeypatch.setattr(hub, "transition_session_decision", compete)
        try:
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={"content": "/end-session"},
            )
            assert response.status == 409
            assert (await hub.get_session_decision(sid))["id"] == pending["id"]
            assert len(await hub.get_messages(sid, lane="chat")) == 1
            assert brain.calls == syncs == agent.confirmed_tool_calls == []
        finally:
            await client.close()

    asyncio.run(run())


def test_pending_execution_owner_blocks_end_session_without_cancelling(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        # E01-T08: _mwv_checkpoints удалены; занятость агента — это
        # _pending_chat_approval (см. session_context_busy).
        monkeypatch.setattr(agent, "session_context_busy", lambda: True)
        try:
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={"content": "/end-session"},
            )
            assert response.status == 409
            assert agent.session_context_busy()
            assert agent.short_term
            assert await hub.get_session_decision(sid) is None
            assert brain.calls == syncs == []
        finally:
            await client.close()

    asyncio.run(run())


def test_replaced_executing_decision_cannot_write_old_preview(tmp_path, monkeypatch):
    import server.http.common.session_end as module

    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            first = await _begin(client, sid)
            second_response = await _choose(client, sid, first, "confirm")
            second = (await second_response.json())["decision"]
            replacement = build_memory_save_packet({"text": "new request", "claims": []}).to_dict()

            async def replace(*args):
                await hub.set_session_decision(sid, replacement)
                return agent

            monkeypatch.setattr(module, "_resolve_agent", replace)
            response = await _choose(client, sid, second, "confirm")
            assert response.status == 409
            assert (await hub.get_session_decision(sid))["id"] == replacement["id"]
            assert agent._canonical_store.list_atoms() == syncs == agent.confirmed_tool_calls == []
            assert agent.short_term
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("selected_model", [False, True])
def test_end_session_rejects_attachments_before_model_dispatch(
    tmp_path, monkeypatch, selected_model
):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            if selected_model:
                await hub.set_session_model(sid, "local", "isolated-model")
            response = await client.post(
                "/ui/api/chat/send",
                headers={"X-Slavik-Session": sid},
                json={
                    "content": "/end-session",
                    "attachments": [
                        {"name": "note.txt", "mime": "text/plain", "content": "do not discard"}
                    ],
                },
            )
            assert response.status == 400
            assert (await response.json())["error"][
                "code"
            ] == "end_session_attachments_not_supported"
            assert await hub.get_session_decision(sid) is None
            assert len(await hub.get_messages(sid, lane="chat")) == 1
            assert brain.calls == syncs == []
            assert agent.short_term
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_at_preview_publication_is_checked_inside_cas(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        original = hub.transition_session_decision
        cancelled = []

        async def cancel_before_cas(session_id, **kwargs):
            if kwargs["next_decision"].get("decision_type") == "memory_save":
                registry = client.server.app["chat_cancellation_registry"]
                cancelled.append(await registry.request_cancel(sid))
            return await original(session_id, **kwargs)

        try:
            first = await _begin(client, sid)
            monkeypatch.setattr(hub, "transition_session_decision", cancel_before_cas)
            response = await _choose(client, sid, first, "confirm")
            assert response.status == 409
            assert (await response.json())["error"]["code"] == "session_end_cancelled"
            pending = await hub.get_session_decision(sid)
            assert pending["id"] == first["id"] and pending["status"] == "pending"
            assert cancelled[0].generation.finished.is_set()
            assert agent._canonical_store.list_atoms() == syncs == agent.confirmed_tool_calls == []
            assert agent.short_term
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("responding", [False, True])
def test_active_plan_is_rejected_before_waiting_for_its_agent_lock(
    tmp_path, monkeypatch, responding
):
    from server.agent_provider import AgentScope

    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        try:
            decision = await _begin(client, sid) if responding else None
            await hub.set_session_workflow(
                sid,
                active_task={
                    "task_id": "running-task",
                    "plan_id": "plan",
                    "plan_hash": "hash",
                    "status": "running",
                },
            )
            lock = client.server.app["agent_provider"].lock_for(AgentScope("static", sid))
            async with lock:
                if responding:
                    operation = _choose(client, sid, decision, "reject")
                else:
                    operation = client.post(
                        "/ui/api/chat/send",
                        headers={"X-Slavik-Session": sid},
                        json={"content": "/end-session"},
                    )
                response = await asyncio.wait_for(operation, timeout=0.5)
                assert response.status == 409
                assert (await response.json())["error"]["code"] == "task_already_running"
            assert agent.short_term
            assert brain.calls == syncs == []
            if responding:
                assert (await hub.get_session_decision(sid))["status"] == "pending"
            else:
                assert await hub.get_session_decision(sid) is None
        finally:
            await client.close()

    asyncio.run(run())


def test_successful_memory_write_reports_success_when_later_decision_replaces_it(
    tmp_path, monkeypatch
):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        original = hub.append_message
        replacement = build_memory_save_packet({"text": "new decision", "claims": []}).to_dict()

        async def replace_after_saved(session_id, message, **kwargs):
            if message.get("role") == "assistant":
                await hub.set_session_decision(session_id, replacement)
            return await original(session_id, message, **kwargs)

        try:
            first = await _begin(client, sid)
            second = (await (await _choose(client, sid, first, "confirm")).json())["decision"]
            monkeypatch.setattr(hub, "append_message", replace_after_saved)
            response = await _choose(client, sid, second, "confirm")
            assert response.status == 200, await response.text()
            body = await response.json()
            assert body["resume"]["data"]["saved"] is True
            assert body["resume"]["data"]["closed"] is True
            assert body["decision"]["id"] == replacement["id"]
            assert (await hub.get_session_decision(sid))["id"] == replacement["id"]
            assert len(agent._canonical_store.list_atoms()) == len(syncs) == 1
            assert agent.confirmed_tool_calls == [("memory_save_confirmed", True)]
            assert agent.short_term == []
            assert (await _choose(client, sid, second, "confirm")).status == 409
            assert len(syncs) == 1
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("storage_failure", [False, True])
def test_close_success_survives_notice_and_decision_persistence_failure(
    tmp_path, monkeypatch, save, storage_failure
):
    import sqlite3

    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)

        def fail(*args, **kwargs):
            raise sqlite3.OperationalError("synthetic disk I/O error")

        try:
            first = await _begin(client, sid)
            decision = (
                (await (await _choose(client, sid, first, "confirm")).json())["decision"]
                if save
                else first
            )
            if storage_failure:
                close = agent.close_session_context

                def close_then_fault():
                    close()
                    monkeypatch.setattr(hub._storage, "save_session", fail)

                monkeypatch.setattr(agent, "close_session_context", close_then_fault)
            else:
                monkeypatch.setattr(hub, "append_message", fail)
            response = await _choose(client, sid, decision, "confirm" if save else "reject")
            assert response.status == 200, await response.text()
            data = (await response.json())["resume"]["data"]
            assert data["saved"] is save and data["closed"] is True
            assert data["warnings"][0]["code"] == "session_notice_failed"
            if storage_failure:
                assert data["decision_persistence_failed"] is True
            assert (await hub.get_session_decision(sid))["status"] == "resolved"
            assert len(agent._canonical_store.list_atoms()) == len(syncs) == int(save)
            assert agent.short_term == []
            assert (
                await _choose(client, sid, decision, "confirm" if save else "reject")
            ).status == 409
            assert len(syncs) == int(save)
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_first_question_while_waiting_for_lock_publishes_nothing(tmp_path, monkeypatch):
    from server.agent_provider import AgentScope

    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        registry = client.server.app["chat_cancellation_registry"]
        start = registry.start
        start_now = registry.start_now
        started = asyncio.Event()

        async def mark_started(**kwargs):
            generation = await start(**kwargs)
            started.set()
            return generation

        def mark_started_now(**kwargs):
            # Bound end-session registration goes through start_now
            # under the shared hub/registry lock.
            generation = start_now(**kwargs)
            started.set()
            return generation

        monkeypatch.setattr(registry, "start", mark_started)
        monkeypatch.setattr(registry, "start_now", mark_started_now)
        try:
            lock = client.server.app["agent_provider"].lock_for(AgentScope("static", sid))
            async with lock:
                pending = asyncio.create_task(
                    client.post(
                        "/ui/api/chat/send",
                        headers={"X-Slavik-Session": sid},
                        json={"content": "/end-session"},
                    )
                )
                await asyncio.wait_for(started.wait(), 2)
                cancelled = await registry.request_cancel(sid)
                assert cancelled is not None
            response = await pending
            assert response.status == 409
            assert (await response.json())["error"]["code"] == "session_end_cancelled"
            assert await hub.get_session_decision(sid) is None
            assert len(await hub.get_messages(sid, lane="chat")) == 1
            assert cancelled.generation.finished.is_set()
            assert agent.short_term and brain.calls == syncs == []
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "stage", ["summary", "summary_expired", "memory_before_write", "memory_after_write"]
)
def test_restart_recovers_orphaned_end_session_without_replaying_memory(
    tmp_path, monkeypatch, stage
):
    from server.ui_hub import UIHub
    from server.ui_session_storage import SQLiteUISessionStorage

    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        storage = SQLiteUISessionStorage(tmp_path / "ui-restart.db")
        try:
            first = await _begin(client, sid)
            if stage.startswith("summary"):
                decision = first
                if stage == "summary_expired":
                    decision = {**decision, "expires_at": "1970-01-01T00:00:00+00:00"}
            else:
                decision = (await (await _choose(client, sid, first, "confirm")).json())["decision"]
                if stage == "memory_after_write":
                    saved = agent.apply_confirmed_memory_save(
                        decision["proposed_action"], source_kind="session.summary", source_id=sid
                    )
                    assert saved.ok
            await hub.set_session_decision(sid, {**decision, "status": "executing"})
            principal = await hub.get_session_principal_id(sid)
            assert isinstance(principal, str)
            for session in await hub.export_sessions(principal):
                storage.save_session(session)
            restored = UIHub(storage=storage)
            client.server.app["ui_hub"] = restored
            recovered = await restored.get_session_decision(sid)
            assert recovered["id"] == decision["id"]
            if stage == "summary_expired":
                assert recovered["status"] == "expired" and recovered["blocking"] is False
                notice = (await restored.get_messages(sid, lane="chat"))[-1]["content"]
                assert "Отправьте /end-session снова" in notice
                assert "Выбор можно повторить" not in notice
                assert (await _begin(client, sid))["id"] != recovered["id"]
            elif stage == "summary":
                assert recovered["status"] == "pending"
                response = await _choose(client, sid, recovered, "abort")
                assert response.status == 200
            else:
                assert recovered["status"] == "resolved" and recovered["blocking"] is False
                response = await _choose(client, sid, recovered, "confirm")
                assert response.status == 409
                assert (
                    "могла завершиться"
                    in (await restored.get_messages(sid, lane="chat"))[-1]["content"]
                )
                assert (await _begin(client, sid))["decision_type"] == "end_session"
            expected_writes = int(stage == "memory_after_write")
            assert len(agent._canonical_store.list_atoms()) == len(syncs) == expected_writes
            assert len(brain.calls) == int(not stage.startswith("summary"))
            assert any(
                message["content"] == "Обсудим Memory"
                for message in await restored.get_messages(sid, lane="chat")
            )
        finally:
            await client.close()

    asyncio.run(run())


def test_cancel_after_latest_read_preserves_context_without_memory(tmp_path, monkeypatch):
    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        original = hub.get_session_decision
        registry = client.server.app["chat_cancellation_registry"]
        cancelled = []

        async def cancel_after_read(session_id):
            decision = await original(session_id)
            if decision and decision.get("status") == "executing" and not cancelled:
                cancelled.append(await registry.request_cancel(session_id))
            return decision

        try:
            first = await _begin(client, sid)
            monkeypatch.setattr(hub, "get_session_decision", cancel_after_read)
            response = await _choose(client, sid, first, "reject")
            assert response.status == 409, await response.text()
            assert (await response.json())["error"]["code"] == "session_end_cancelled"
            assert cancelled[0] is not None
            assert cancelled[0].generation.finished.is_set()
            assert agent.short_term and brain.calls == syncs == []
            assert (await original(sid))["status"] == "pending"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("choice,preview", [("reject", False), ("abort", False), ("reject", True)])
def test_restart_after_disk_fault_preserves_durable_no_save_choice(
    tmp_path, monkeypatch, choice, preview
):
    import sqlite3

    from server.ui_hub import UIHub
    from server.ui_session_storage import SQLiteUISessionStorage

    async def run():
        agent, brain, syncs = _agent(tmp_path, monkeypatch)
        client, sid, hub = await _setup(agent)
        storage = SQLiteUISessionStorage(tmp_path / "close-fault.db")
        try:
            first = await _begin(client, sid)
            if preview:
                first = (await (await _choose(client, sid, first, "confirm")).json())["decision"]
            principal = await hub.get_session_principal_id(sid)
            for session in await hub.export_sessions(principal):
                storage.save_session(session)
            hub._storage = storage
            # Instrument the common transaction entry for both typed hot
            # delta and explicit snapshot saves; the durable-choice fault
            # and all subsequent assertions remain exactly the same.
            save = storage._save_session
            transition = hub.transition_session_decision

            def fail(*args, **kwargs):
                raise sqlite3.OperationalError("synthetic disk I/O error")

            async def fault_after_durable_choice(*args, **kwargs):
                result = await transition(*args, **kwargs)
                if kwargs["next_decision"]["status"] == "executing":
                    monkeypatch.setattr(storage, "_save_session", fail)
                return result

            monkeypatch.setattr(hub, "transition_session_decision", fault_after_durable_choice)
            # Отмена не имеет необратимого эффекта; ошибка диска может прервать её HTTP-ответ.
            if choice == "abort" or preview:
                await _choose(client, sid, first, choice)
            else:
                response = await _choose(client, sid, first, choice)
                assert response.status == 200, await response.text()
                assert (await response.json())["resume"]["data"]["closed"] is True
                assert agent.short_term == []
            monkeypatch.setattr(storage, "_save_session", save)
            durable = next(item for item in storage.load_sessions() if item.session_id == sid)
            assert durable.decision["status"] == "executing"
            assert durable.decision["context"]["session_end_choice"] == choice
            restored = UIHub(storage=storage)
            decision = await restored.get_session_decision(sid)
            assert decision["status"] == "resolved" and decision["blocking"] is False
            assert await restored.get_session_principal_id(sid) == principal
            history = await restored.get_messages(sid, lane="chat")
            assert (
                "без сохранения" in history[-1]["content"]
                if choice == "reject" and not preview
                else "отменено" in history[-1]["content"]
            )
            assert len(brain.calls) == int(preview) and syncs == []
            assert agent._canonical_store.list_atoms() == []
            again = UIHub(storage=storage)
            assert len(await again.get_messages(sid, lane="chat")) == len(history)
            client.server.app["ui_hub"] = restored
            assert (await _choose(client, sid, first, "confirm")).status == 409
        finally:
            await client.close()

    asyncio.run(run())
