"""An explicit Auto pause rejection settles the same durable Run, not its result."""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from server.http.common.auth import _principal_id_from_token
from shared.models import ToolResult
from shared.task_run import RunProcessRef, RunScope, RunState, TransitionAuthority

from .fakes import TEST_API_TOKEN, _create_client, _select_local_model
from .test_auto_native_approval import AutoBatchBrain, AutoNativeAgent


@pytest.mark.parametrize(
    "scenario",
    ["live", "concurrent", "interrupted", "restart", "stop", "unknown_process", "changed_workflow"],
)
def test_http_auto_rejection_settles_original_run_once(tmp_path, monkeypatch, scenario):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Makefile").write_text("check:\n\t@true\n")
    brain = AutoBatchBrain()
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
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session}
            key_headers = {**headers, "Idempotency-Key": "review-reject-1"}
            await _select_local_model(client, session)
            await client.server.app["ui_hub"].set_workspace_root(session, str(tmp_path))
            await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
            response = await client.post(
                "/ui/api/chat/send", headers=key_headers, json={"content": "read three"}
            )
            payload = await response.json()
            assert response.status == 200, payload
            decision = payload["decision"]
            run_id = decision["context"]["resume_payload"]["durable_run_id"]
            lookup = f"/ui/api/sessions/{session}/runs/by-request"
            projection = f"/ui/api/sessions/{session}/runs/{run_id}/projection"
            corr = await (await client.get(lookup, headers=key_headers)).json()
            workflow_before = await (await client.get("/ui/api/state", headers=headers)).json()
            legacy_run = workflow_before["auto_state"]["run_id"]
            assert workflow_before["auto_state"]["status"] == "waiting_approval"
            before = await (await client.get(projection, headers=headers)).json()
            assert corr["task_run_id"] == run_id and before["waiting_for"] == "approval"
            body = {"session_id": session, "decision_id": decision["id"], "choice": "reject"}
            store = client.app["task_run_store"]
            scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            operating = store.run_state(scope, run_id)

            def approval_record_count():
                with sqlite3.connect(store.path) as conn:
                    return conn.execute(
                        "SELECT count(*) FROM run_state_records "
                        "WHERE task_run_id=? AND kind='approvals'",
                        (run_id,),
                    ).fetchone()[0]

            before_approval_count = approval_record_count()
            grant = store.approval_grant(
                scope, run_id, continuation_version=operating.continuation_version
            )
            assert grant is not None
            if scenario == "restart":
                # No in-memory agent or outcome survives. Recovery settles from
                # the durable unclaimed pause after revoke, not model replay.
                from server.agent_provider import ScopedAgentProvider

                client.app["agent_provider"] = ScopedAgentProvider(
                    factory=lambda _scope, _config: agent
                )
                original = store.get(scope, run_id)
                store.transition(
                    scope,
                    run_id,
                    expected_version=original.version,
                    state=RunState.RECOVERY_REQUIRED,
                    authority=TransitionAuthority.RECOVERY,
                    reason_code="synthetic_restart",
                )
                before = await (await client.get(projection, headers=headers)).json()
            if scenario in {"stop", "unknown_process"}:
                if scenario == "stop":
                    store.request_run_stop(scope.principal_id, run_id, ("process:unconfirmed",))
                else:
                    store.record_processes(
                        scope,
                        run_id,
                        (RunProcessRef("synthetic-process", "test", "2026-12-28T00:00:00Z"),),
                    )
                rejected = await client.post("/ui/api/decision/respond", headers=headers, json=body)
                assert rejected.status == 409, await rejected.json()
                after = await (await client.get(projection, headers=headers)).json()
                assert after["run"]["state"] == "running"
                assert after["outcome"] is None
                assert after["last_approval"]["decision"] == "rejected"
                state = await (await client.get("/ui/api/state", headers=headers)).json()
                assert state["auto_state"]["status"] == "waiting_approval"
                assert executed == [{"index": 0}]
                return
            if scenario == "interrupted":
                original_settlement = store.settle_rejected_auto_pause

                def unavailable(*_args, **_kwargs):
                    raise sqlite3.OperationalError("synthetic settlement interruption")

                monkeypatch.setattr(store, "settle_rejected_auto_pause", unavailable)
                rejected = await client.post("/ui/api/decision/respond", headers=headers, json=body)
                assert rejected.status == 409, await rejected.json()
                after = await (await client.get(projection, headers=headers)).json()
                assert after["run"]["state"] == "running"
                assert after["outcome"] is None
                assert after["last_approval"]["decision"] == "rejected"
                state = await (await client.get("/ui/api/state", headers=headers)).json()
                assert state["auto_state"]["status"] == "waiting_approval"
                monkeypatch.setattr(store, "settle_rejected_auto_pause", original_settlement)
            if scenario == "changed_workflow":
                hub = client.app["ui_hub"]
                original_publish = hub.settle_rejected_auto_workflow

                async def replace_workflow(*args, **kwargs):
                    # A different Auto run appeared between durable settlement
                    # and the workflow CAS. Old rejection cannot clear it.
                    await hub.set_session_workflow(
                        session,
                        auto_state={
                            **workflow_before["auto_state"],
                            "run_id": "successor-auto",
                            "status": "running",
                            "updated_at": "2099-01-01T00:00:00Z",
                        },
                    )
                    return await original_publish(*args, **kwargs)

                monkeypatch.setattr(hub, "settle_rejected_auto_workflow", replace_workflow)
                rejected = await client.post("/ui/api/decision/respond", headers=headers, json=body)
                assert rejected.status == 409, await rejected.json()
                monkeypatch.setattr(hub, "settle_rejected_auto_workflow", original_publish)
                retry = await client.post("/ui/api/decision/respond", headers=headers, json=body)
                assert retry.status == 409, await retry.json()
                after = await (await client.get(projection, headers=headers)).json()
                assert after["run"]["state"] == "aborted"
                state = await (await client.get("/ui/api/state", headers=headers)).json()
                assert state["auto_state"]["run_id"] == "successor-auto"
                assert state["auto_state"]["status"] == "running"
                assert executed == [{"index": 0}]
                return
            if scenario == "concurrent":
                results = await asyncio.gather(
                    *(
                        client.post("/ui/api/decision/respond", headers=headers, json=body)
                        for _ in range(2)
                    )
                )
                assert 200 in {response.status for response in results}
                assert all(response.status in {200, 409} for response in results)
            else:
                rejected = await client.post("/ui/api/decision/respond", headers=headers, json=body)
                assert rejected.status == 200, await rejected.json()
            settled = await (await client.get(projection, headers=headers)).json()
            assert settled["run"]["state"] == "aborted"
            assert settled["waiting_for"] is None
            state = await (await client.get("/ui/api/state", headers=headers)).json()
            assert state["auto_state"]["run_id"] == legacy_run
            assert state["auto_state"]["status"] == "cancelled"
            assert settled["outcome"] == {
                "phase": "terminal",
                "terminal_reason": "cancelled",
                "disposition": "none",
                "verification": "unknown",
                "state_changing": True,
            }
            assert settled["run"]["version"] == before["run"]["version"] + 1
            assert settled["last_approval"]["decision"] == "rejected"
            assert approval_record_count() == before_approval_count + 1
            revoked = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
            assert (
                revoked is not None
                and revoked.revoked_at is not None
                and revoked.consumed_at is None
            )
            assert executed == [{"index": 0}]
            # A repeated rejection can reconcile the same consumed decision but
            # cannot create a transition or execute the pending tool.
            replay = await client.post("/ui/api/decision/respond", headers=headers, json=body)
            assert replay.status == 200, await replay.json()
            assert (await (await client.get(projection, headers=headers)).json()) == settled
            assert approval_record_count() == before_approval_count + 1
            assert executed == [{"index": 0}]
            switched = await client.post("/ui/api/mode", headers=headers, json={"mode": "ask"})
            assert switched.status == 200, await switched.json()
            replay_after_switch = await client.post(
                "/ui/api/decision/respond", headers=headers, json=body
            )
            assert replay_after_switch.status == 409, await replay_after_switch.json()
            latest = await (await client.get("/ui/api/state", headers=headers)).json()
            assert latest["mode"] == "ask"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("scenario", ["live", "stop", "restart", "claimed"])
def test_chat_cancel_durable_auto_settles_or_refuses_typed(tmp_path, monkeypatch, scenario):
    """Legacy chat-cancel must not bypass durable Auto settlement (#691 P1)."""
    from dataclasses import replace

    from tests.test_run_state_resume_findings import _grant_expectation

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Makefile").write_text("check:\n\t@true\n")
    brain = AutoBatchBrain()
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
        client = await _create_client(agent)
        try:
            session = (await (await client.get("/ui/api/status")).json())["session_id"]
            headers = {"X-Slavik-Session": session}
            await _select_local_model(client, session)
            await client.server.app["ui_hub"].set_workspace_root(session, str(tmp_path))
            await client.post("/ui/api/mode", headers=headers, json={"mode": "auto"})
            response = await client.post(
                "/ui/api/chat/send", headers=headers, json={"content": "read three"}
            )
            payload = await response.json()
            assert response.status == 200, payload
            decision = payload["decision"]
            run_id = decision["context"]["resume_payload"]["durable_run_id"]
            projection = f"/ui/api/sessions/{session}/runs/{run_id}/projection"
            store = client.app["task_run_store"]
            scope = RunScope(_principal_id_from_token(TEST_API_TOKEN), session)
            if scenario == "restart":
                from server.agent_provider import ScopedAgentProvider

                client.app["agent_provider"] = ScopedAgentProvider(
                    factory=lambda _scope, _config: agent
                )
                original = store.get(scope, run_id)
                store.transition(
                    scope,
                    run_id,
                    expected_version=original.version,
                    state=RunState.RECOVERY_REQUIRED,
                    authority=TransitionAuthority.RECOVERY,
                    reason_code="synthetic_restart",
                )
            elif scenario == "stop":
                store.request_run_stop(scope.principal_id, run_id, ("process:unconfirmed",))
            elif scenario == "claimed":
                state = store.run_state(scope, run_id)
                assert state.continuation is not None
                original_revoke = store.revoke_approval_grant

                def claim_then_revoke(*args, **kwargs):
                    assert store.claim_pause(
                        scope,
                        run_id,
                        expected_version=state.continuation_version,
                        continuation=replace(state.continuation, claimed=True, paused_call=None),
                        approval=_grant_expectation(state, store.get(scope, run_id).attempt_id),
                    )
                    return original_revoke(*args, **kwargs)

                monkeypatch.setattr(store, "revoke_approval_grant", claim_then_revoke)
            cancelled = await client.post(
                "/ui/api/chat/cancel", headers=headers, json={"session_id": session}
            )
            body = await cancelled.json()
            after = await (await client.get(projection, headers=headers)).json()
            workflow = await client.server.app["ui_hub"].get_session_workflow(session)
            assert executed == [{"index": 0}]
            if scenario in {"live", "restart"}:
                assert cancelled.status == 200, body
                assert body["cancelled"] is True
                assert after["run"]["state"] == "aborted"
                assert after["outcome"]["terminal_reason"] == "cancelled"
                assert after["outcome"]["state_changing"] is True
                assert workflow["auto_state"]["status"] == "cancelled"
                repeat = await client.post(
                    "/ui/api/chat/cancel", headers=headers, json={"session_id": session}
                )
                assert repeat.status == 200, await repeat.json()
                assert (await (await client.get(projection, headers=headers)).json()) == after
            else:
                assert cancelled.status == 409, body
                assert body.get("cancelled") is not True
                assert after["run"]["state"] == "running"
                assert after["outcome"] is None
                assert workflow["auto_state"]["status"] == "waiting_approval"
                if scenario == "claimed":
                    assert body["error"]["details"]["reason_code"] == "resume_already_claimed"
                    assert after["last_approval"]["decision"] == "pending"
        finally:
            await client.close()

    asyncio.run(run())
