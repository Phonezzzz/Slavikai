"""Synthetic provider, actual UI/Agent/ToolGateway/remote device path; not S1 acceptance."""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from config.http_server_config import HttpAuthConfig
from core.task_run_storage import TaskRunStore
from executor.device import DeviceExecutor
from llm.types import ModelConfig
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from server.http.app import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from shared.executor_protocol import ExecutorBinding
from tests.s1_native_fixture import native_reply


@pytest.mark.parametrize("write", [False, True])
def test_ui_auto_native_call_reaches_connected_device(tmp_path, monkeypatch, write):
    async def run():
        wires = []

        async def completion(request):
            body = await request.json()
            wires.append(body)
            if len(wires) == 1:
                message = {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "workspace_write" if write else "workspace_read",
                                "arguments": json.dumps(
                                    {"path": "source.txt", "content": "updated"}
                                    if write
                                    else {"path": "source.txt"}
                                ),
                            },
                        }
                    ],
                }
            else:
                message = {"content": "I read the source."}
            return web.json_response(native_reply(message))

        provider = web.Application()
        provider.router.add_post("/api/chat", completion)
        async with TestServer(provider) as endpoint:
            config = ModelConfig(
                "local",
                "qwen3:8b",
                base_url=str(endpoint.make_url("/api/chat")),
                max_tokens=512,
                context_limit_tokens=8192,
                context_limit_source="verified_capability",
                input_budget_chars=25000,
                thinking_enabled=False,
                reasoning_effort="instant",
            )
            monkeypatch.setattr("server.http.app.load_model_configs", lambda: config)
            root = tmp_path / "executor-project"
            root.mkdir(mode=0o700)
            (root / "source.txt").write_text("UNIQUE_REMOTE_SOURCE_CONTENT")
            private = Ed25519PrivateKey.generate()
            binding = ExecutorBinding("local_unauth", "work", "home", "gen", 1, "root")
            device = DeviceExecutor.create(tmp_path / "device.db", private, binding, root)
            router = ConnectedExecutorRouter(
                (binding,),
                (
                    DeviceRegistration(
                        "home",
                        "gen",
                        device.ledger_id,
                        private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                    ),
                ),
                tmp_path / "server.db",
                initialize=True,
            )
            store = TaskRunStore(tmp_path / "runs.db")
            app = create_app(
                connected_executor=router,
                ui_storage=InMemoryUISessionStorage(),
                task_run_store=store,
                auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
            )
            async with TestClient(TestServer(app)) as client:
                task = asyncio.create_task(
                    device.connect_once(
                        str(client.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                    )
                )
                try:
                    for _ in range(100):
                        if router.available(binding):
                            break
                        await asyncio.sleep(0.01)
                    created = await (
                        await client.post("/ui/api/connected/projects/work/sessions")
                    ).json()
                    sid = created["session"]["session_id"]
                    assert created["session"]["mode"] == "auto"
                    response = await client.post(
                        "/ui/api/chat/send",
                        headers={"X-Slavik-Session": sid},
                        json={"content": "Read source.txt and summarize it without changes."},
                    )
                    assert response.status == 200, await response.text()
                    if write:
                        status = await (
                            await client.get("/ui/api/status", headers={"X-Slavik-Session": sid})
                        ).json()
                        decision = status.get("decision")
                        assert decision is not None, (status, await response.text())
                        assert (root / "source.txt").read_text() == "UNIQUE_REMOTE_SOURCE_CONTENT"
                        approved = await client.post(
                            "/ui/api/decision/respond",
                            headers={"X-Slavik-Session": sid},
                            json={
                                "session_id": sid,
                                "decision_id": decision["id"],
                                "choice": "approve_once",
                            },
                        )
                        assert approved.status == 200, await approved.text()
                        assert (root / "source.txt").read_text() == "updated", await approved.text()
                    assert len(wires) >= 2, await response.text()
                    assert write or any(
                        "UNIQUE_REMOTE_SOURCE_CONTENT" in str(m)
                        for m in wires[1]["messages"]
                        if m.get("role") == "tool"
                    )
                    names = {entry["function"]["name"] for entry in wires[0]["tools"]}
                    assert (
                        "workspace_read" in names
                        and "executor_verify" not in names
                        and "shell" not in names
                    )
                    assert wires[0]["options"]["num_predict"] == 512
                    assert wires[0]["truncate"] is False and wires[0]["shift"] is False
                    assert (root / "source.txt").read_text() == (
                        "updated" if write else "UNIQUE_REMOTE_SOURCE_CONTENT"
                    )
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize(
    "choice",
    [
        "reject",
        "approve_once",
        "proof_failure",
        "publication_failure",
        "clarify_storage",
        "clarify_http",
        "clarify_append_failure",
    ],
)
def test_qualified_connected_git_pause_is_visible_and_live_decision_works(
    tmp_path, monkeypatch, choice
):
    async def run():
        from executor.files import root_identity
        from shared.executor_protocol import refused
        from shared.task_run import RunScope, RunState

        wires = []
        invoked = []
        criterion = "a" * 64

        class InertProcess:
            def __init__(self, root):
                self.root = root
                self.principal_id = "local_unauth"
                self.root_inode = root_identity(root)

            def capabilities(self):
                return frozenset({"workspace_git_stage", "executor_verify"})

            def execute(self, operation, token):
                invoked.append(operation.name)
                # No mutation: the model-provided snapshot is not trusted.
                return refused("executor_git_snapshot_mismatch")

        async def completion(request):
            body = await request.json()
            wires.append(body)
            calls = [
                ("workspace_search", {"query": "REMOTE"}),
                ("workspace_read", {"path": "source.txt"}),
                (
                    "workspace_git_stage",
                    {"paths": ["source.txt"], "expected_snapshot_sha256": "b" * 64},
                ),
            ]
            if len(wires) <= len(calls):
                name, args = calls[len(wires) - 1]
                message = {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call-{len(wires)}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            elif choice == "clarify_http" and len(wires) == 4:
                message = {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "new-write",
                            "type": "function",
                            "function": {
                                "name": "workspace_write",
                                "arguments": json.dumps(
                                    {"path": "new.txt", "content": "synthetic"}
                                ),
                            },
                        }
                    ],
                }
            else:
                message = {"content": "Stopped without changing files."}
            return web.json_response(native_reply(message))

        provider = web.Application()
        provider.router.add_post("/api/chat", completion)
        async with TestServer(provider) as endpoint:
            config = ModelConfig(
                "local",
                "qwen3:8b",
                base_url=str(endpoint.make_url("/api/chat")),
                max_tokens=512,
                context_limit_tokens=8192,
                context_limit_source="verified_capability",
                input_budget_chars=25000,
                thinking_enabled=False,
                reasoning_effort="instant",
            )
            monkeypatch.setattr("server.http.app.load_model_configs", lambda: config)
            root = tmp_path / "executor-project"
            root.mkdir(mode=0o700)
            (root / "source.txt").write_text("UNIQUE_REMOTE_SOURCE_CONTENT")
            private = Ed25519PrivateKey.generate()
            binding = ExecutorBinding("local_unauth", "work", "home", "gen", 1, "root")
            device = DeviceExecutor.create(
                tmp_path / "device.db", private, binding, root, processes=InertProcess(root)
            )
            router = ConnectedExecutorRouter(
                (binding,),
                (
                    DeviceRegistration(
                        "home",
                        "gen",
                        device.ledger_id,
                        private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                    ),
                ),
                tmp_path / "server.db",
                initialize=True,
                verifier_criteria={binding.digest: criterion},
            )
            queries = []
            lookup_receipt = router.lookup_receipt

            async def observed_lookup(target, run_id, operation_id):
                queries.append((target, run_id, operation_id))
                if choice == "proof_failure":
                    return refused("executor_receipt_missing")
                return await lookup_receipt(target, run_id, operation_id)

            monkeypatch.setattr(router, "lookup_receipt", observed_lookup)
            store = TaskRunStore(tmp_path / "runs.db")
            app = create_app(
                connected_executor=router,
                ui_storage=InMemoryUISessionStorage(),
                task_run_store=store,
                auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
            )
            async with TestClient(TestServer(app)) as client:
                task = asyncio.create_task(
                    device.connect_once(
                        str(client.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                    )
                )
                try:
                    for _ in range(100):
                        if router.available(binding):
                            break
                        await asyncio.sleep(0.01)
                    created = await (
                        await client.post("/ui/api/connected/projects/work/sessions")
                    ).json()
                    sid = created["session"]["session_id"]
                    assert created["session"]["mode"] == "auto"
                    headers = {"X-Slavik-Session": sid, "Idempotency-Key": "qualified-pause"}
                    response = await client.post(
                        "/ui/api/chat/send",
                        headers=headers,
                        json={"content": "Read source and do not stage anything without approval."},
                    )
                    assert response.status == (500 if choice == "proof_failure" else 200), (
                        await response.text()
                    )
                    snapshot = await (await client.get("/ui/api/status", headers=headers)).json()
                    decision = snapshot["decision"]
                    lookup = await client.get(
                        f"/ui/api/sessions/{sid}/runs/by-request", headers=headers
                    )
                    run_id = (await lookup.json())["task_run_id"]
                    scope = RunScope("local_unauth", sid)
                    assert (
                        store.task_context(scope, run_id).connected_anchor.criterion_sha256
                        == criterion
                    )
                    expected_state = (
                        RunState.RECOVERY_REQUIRED
                        if choice == "proof_failure"
                        else RunState.RUNNING
                    )
                    assert store.get(scope, run_id).state == expected_state
                    state = store.run_state(scope, run_id)
                    assert state.continuation is not None
                    assert state.approvals[-1].decision == "pending"
                    assert len(store.run_dispatch_evidence(scope, run_id)) == 2
                    assert invoked == []
                    assert queries and all(
                        target == binding and rid == run_id for target, rid, _ in queries
                    )
                    if choice == "proof_failure":
                        assert decision is None
                        assert snapshot["auto_state"] is None
                        assert snapshot["active_generation"] is None
                        recovery = await (
                            await client.get(f"/ui/api/sessions/{sid}/runs/recovery")
                        ).json()
                        assert recovery["runs"][0]["task_run_id"] == run_id
                        assert recovery["runs"][0]["run_state"] == "recovery_required"
                        return
                    assert decision is not None
                    assert decision["status"] == "pending"
                    grant = store.approval_grant(
                        scope, run_id, continuation_version=state.continuation_version
                    )
                    assert grant is not None and grant.consumed_at is None
                    if choice == "clarify_append_failure":
                        from server.ui_hub import MessageHistoryConflictError

                        current = store.get(scope, run_id)
                        path = f"/ui/api/connected/sessions/{sid}/runs/{run_id}/clarify"

                        async def broken_append(*args, **kwargs):
                            raise MessageHistoryConflictError("synthetic append CAS conflict")

                        monkeypatch.setattr(
                            app["ui_hub"], "append_message_with_history", broken_append
                        )
                        request_body = {
                            "content": "Preserve source file.",
                            "decision_id": decision["id"],
                            "expected_run_version": current.version,
                        }
                        clarify = await client.post(
                            path, headers={"Idempotency-Key": "append-failure"}, json=request_body
                        )
                        assert clarify.status == 409, await clarify.text()
                        assert store.get(scope, run_id).state == RunState.ABORTED
                        recovery = await (
                            await client.get(f"/ui/api/sessions/{sid}/runs/recovery")
                        ).json()
                        assert len(recovery["runs"]) == 1
                        child = store.get(scope, recovery["runs"][0]["task_run_id"])
                        assert child.task_id == current.task_id and child.task_revision == 2
                        assert child.state == RunState.RECOVERY_REQUIRED
                        assert len(wires) == 3 and invoked == []
                        repeated = await client.post(
                            path, headers={"Idempotency-Key": "append-failure"}, json=request_body
                        )
                        assert repeated.status == 409 and len(wires) == 3
                        return
                    if choice == "clarify_http":
                        current = store.get(scope, run_id)
                        path = f"/ui/api/connected/sessions/{sid}/runs/{run_id}/clarify"
                        eligible = await (await client.get(path)).json()
                        assert eligible["eligible"] and eligible["decision_id"] == decision["id"]
                        head = await client.head(path)
                        assert head.status == 200 and not await head.read()
                        assert not store.run_stop_requested(scope.principal_id, run_id)
                        assert (
                            await client.post(
                                "/ui/api/chat/send",
                                headers={
                                    "X-Slavik-Session": sid,
                                    "Idempotency-Key": "ordinary-while-pending",
                                },
                                json={"content": "A different task"},
                            )
                        ).status == 409
                        request_body = {
                            "content": "Preserve source file.",
                            "decision_id": decision["id"],
                            "expected_run_version": current.version,
                        }
                        body_on_get = await client.get(path, data=b"{}")
                        assert body_on_get.status == 400
                        assert (await body_on_get.json())["error"]["code"] == "unexpected_body"
                        body_on_head = await client.head(path, data=b"{}")
                        assert body_on_head.status == 400
                        query_get = await client.get(path + "?session_id=other")
                        assert query_get.status == 400
                        assert (await query_get.json())["error"][
                            "code"
                        ] == "unknown_query_parameter"
                        query_post = await client.post(
                            path + "?session_id=other",
                            headers={"Idempotency-Key": "query-rejected"},
                            json=request_body,
                        )
                        assert query_post.status == 400
                        assert (await query_post.json())["error"][
                            "code"
                        ] == "unknown_query_parameter"
                        duplicate = await client.post(
                            path,
                            headers=[
                                ("Origin", str(client.make_url("/")).rstrip("/")),
                                ("Idempotency-Key", "first"),
                                ("Idempotency-Key", "second"),
                            ],
                            json=request_body,
                        )
                        assert duplicate.status == 400
                        assert (await duplicate.json())["error"][
                            "code"
                        ] == "duplicate_idempotency_key"
                        assert not store.run_stop_requested(scope.principal_id, run_id)
                        assert store.get(scope, run_id) == current and len(wires) == 3
                        stale = await client.post(
                            path,
                            headers={"Idempotency-Key": "stale-clarify"},
                            json={**request_body, "expected_run_version": current.version + 1},
                        )
                        assert stale.status == 409
                        assert not store.run_stop_requested(scope.principal_id, run_id)
                        clarify = await client.post(
                            path, headers={"Idempotency-Key": "clarify-1"}, json=request_body
                        )
                        assert clarify.status == 200, await clarify.text()
                        data = await clarify.json()
                        child = store.get(scope, data["task_run_id"])
                        assert child.task_id == current.task_id and child.task_revision == 2
                        assert data["task_id"] == current.task_id and data["task_revision"] == 2
                        assert store.get(scope, run_id).state == RunState.ABORTED
                        assert store.approval_grant(
                            scope, run_id, grant_id=grant.grant_id
                        ).revoked_at
                        assert len(wires) >= 4, data
                        combined = "Read source and do not stage anything without approval."
                        assert any(
                            combined in str(message) and "Preserve source file." in str(message)
                            for message in wires[3]["messages"]
                        )
                        child_amendment = store.task_context(scope, child.task_run_id).amendment
                        assert child_amendment is not None
                        child_usage = store.run_provider_budget_status(scope, child.task_run_id)
                        assert child_usage["token_cap"] <= child_amendment.remaining_tokens
                        assert (
                            child_usage["token_cap"]
                            < store.run_provider_budget_status(scope, run_id)["token_cap"]
                        )
                        assert child.state == RunState.RUNNING
                        new_decision = data["decision"]
                        assert (
                            new_decision["status"] == "pending"
                            and new_decision["id"] != decision["id"]
                        )
                        assert (
                            new_decision["context"]["resume_payload"]["durable_run_id"]
                            == child.task_run_id
                        )
                        assert not (root / "new.txt").exists()
                        await client.post(
                            "/ui/api/decision/respond",
                            headers={"X-Slavik-Session": sid},
                            json={
                                "session_id": sid,
                                "decision_id": decision["id"],
                                "choice": "approve_once",
                            },
                        )
                        assert not (root / "new.txt").exists()
                        assert (root / "source.txt").read_text() == "UNIQUE_REMOTE_SOURCE_CONTENT"
                        assert "workspace_git_stage" not in invoked
                        previous_count = len(wires)
                        repeated = await client.post(
                            path, headers={"Idempotency-Key": "clarify-1"}, json=request_body
                        )
                        assert repeated.status == 200, await repeated.text()
                        assert len(wires) == previous_count
                        child_state = store.run_state(scope, child.task_run_id)
                        assert (
                            child_state.policy.sha256
                            == state.policy.sha256
                            == child_amendment.policy_sha256
                        )
                        assert (
                            child_state.continuation.max_tool_calls
                            <= child_amendment.remaining_tool_calls
                        )
                        assert (
                            child_state.continuation.max_files_touched
                            <= child_amendment.max_files_touched
                        )
                        from datetime import datetime, timedelta

                        assert datetime.fromisoformat(
                            child_state.continuation.started_at
                        ) + timedelta(
                            seconds=child_state.continuation.deadline_seconds
                        ) <= datetime.fromisoformat(child_amendment.deadline_at)
                        child_grant = store.approval_grant(
                            scope,
                            child.task_run_id,
                            continuation_version=child_state.continuation_version,
                        )
                        assert child_grant is not None and child_grant.consumed_at is None
                        approved_child = await client.post(
                            "/ui/api/decision/respond",
                            headers={"X-Slavik-Session": sid},
                            json={
                                "session_id": sid,
                                "decision_id": new_decision["id"],
                                "choice": "approve_once",
                            },
                        )
                        assert approved_child.status == 200, await approved_child.text()
                        assert (root / "new.txt").read_text() == "synthetic"
                        assert store.approval_grant(
                            scope, child.task_run_id, grant_id=child_grant.grant_id
                        ).consumed_at
                        assert (
                            store.run_provider_budget_status(scope, child.task_run_id)["token_cap"]
                            == child_usage["token_cap"]
                        )
                        assert "workspace_git_stage" not in invoked
                        return
                    if choice == "clarify_storage":
                        from server.connected_run_stop import stop_connected_run

                        current = store.get(scope, run_id)
                        capsule, amendment, prefix = store.clarification_preview(
                            scope,
                            run_id,
                            expected_version=current.version,
                            expected_pause_version=state.continuation_version,
                        )
                        assert len(prefix) == 2 and amendment.prior_receipt_count == 2
                        from core.task_run_storage import RunConflictError

                        with pytest.raises(RunConflictError):
                            store.admit_clarification(
                                scope,
                                run_id,
                                expected_version=current.version,
                                expected_pause_version=state.continuation_version,
                                request_key="before-stop",
                                supplement="Preserve source file.",
                                proved=amendment,
                            )
                        assert (
                            store.approval_grant(scope, run_id, grant_id=grant.grant_id).revoked_at
                            is None
                        )
                        stopped = await stop_connected_run(
                            store,
                            app["ui_hub"],
                            router,
                            principal_id=scope.principal_id,
                            session_id=sid,
                            run_id=run_id,
                        )
                        assert stopped.settled
                        from dataclasses import replace

                        with pytest.raises(RunConflictError):
                            store.admit_clarification(
                                scope,
                                run_id,
                                expected_version=current.version,
                                expected_pause_version=state.continuation_version,
                                request_key="tampered-cap",
                                supplement="Preserve source file.",
                                proved=replace(
                                    amendment, remaining_tokens=amendment.remaining_tokens + 1
                                ),
                            )
                        assert (
                            store.approval_grant(scope, run_id, grant_id=grant.grant_id).revoked_at
                            is None
                        )

                        def claim(key):
                            return store.admit_clarification(
                                scope,
                                run_id,
                                expected_version=current.version,
                                expected_pause_version=state.continuation_version,
                                request_key=key,
                                supplement="Preserve source file.",
                                proved=amendment,
                            )

                        keys = ("clarification-a", "clarification-b")
                        claims = await asyncio.gather(
                            *(asyncio.to_thread(claim, key) for key in keys), return_exceptions=True
                        )
                        successes = [
                            (key, result)
                            for key, result in zip(keys, claims, strict=True)
                            if not isinstance(result, BaseException)
                        ]
                        assert (
                            len(successes) == 1
                            and sum(isinstance(item, RunConflictError) for item in claims) == 1
                        )
                        winning_key, (child, created, goal) = successes[0]
                        assert (
                            created
                            and child.task_id == current.task_id
                            and child.task_revision == 2
                        )
                        assert child.task_run_id != run_id and child.state == RunState.ADMITTED
                        assert store.get(scope, run_id).state == RunState.ABORTED
                        assert store.approval_grant(
                            scope, run_id, grant_id=grant.grant_id
                        ).revoked_at
                        new_capsule = store.task_context(scope, child.task_run_id)
                        assert new_capsule.connected_anchor == capsule.connected_anchor
                        assert new_capsule.amendment == amendment
                        assert goal == (
                            "Read source and do not stage anything without approval.\n\n"
                            "Owner supplemental requirement (preserve original constraints):\n"
                            "Preserve source file."
                        )
                        repeated, created, _ = store.admit_clarification(
                            scope,
                            run_id,
                            expected_version=current.version,
                            expected_pause_version=state.continuation_version,
                            request_key=winning_key,
                            supplement="Preserve source file.",
                            proved=amendment,
                        )
                        assert not created and repeated == child
                        assert invoked == []
                        from core.run_state_stop import RunStopError
                        from shared.task_run import TransitionAuthority

                        store.transition(
                            scope,
                            child.task_run_id,
                            expected_version=child.version,
                            state=RunState.RUNNING,
                            authority=TransitionAuthority.RUNTIME,
                            reason_code="execution_claimed",
                        )
                        with pytest.raises(RunStopError):
                            store.reserve_provider_attempt(
                                scope,
                                child.task_run_id,
                                route_digest=amendment.route_sha256,
                                token_cap=amendment.remaining_tokens + 1,
                                reserved_tokens=1,
                            )
                        with pytest.raises(RunStopError):
                            store.reserve_provider_attempt(
                                scope,
                                child.task_run_id,
                                route_digest="c" * 64,
                                token_cap=amendment.remaining_tokens,
                                reserved_tokens=1,
                            )
                        return
                    if choice == "publication_failure":
                        from server.http.handlers import ui_chat

                        original = ui_chat._drain_auto_progress

                        async def broken_drain(*args, **kwargs):
                            if invoked:
                                raise RuntimeError("synthetic post-grant publication failure")
                            return await original(*args, **kwargs)

                        monkeypatch.setattr(ui_chat, "_drain_auto_progress", broken_drain)
                    answer_choice = "approve_once" if choice == "publication_failure" else choice
                    answer = await client.post(
                        "/ui/api/decision/respond",
                        headers={"X-Slavik-Session": sid},
                        json={
                            "session_id": sid,
                            "decision_id": decision["id"],
                            "choice": answer_choice,
                        },
                    )
                    assert answer.status == 200, await answer.text()
                    if choice == "publication_failure":
                        response = await answer.json()
                        assert response["resume_started"] is True
                        assert response["status"] == "resolved"
                        assert response["resume"]["ok"] is False
                        assert response["resume"]["error"] == "connected_resume_recovery_required"
                        assert response["resume"]["data"]["automatic_replay"] is False
                        assert store.get(scope, run_id).state == RunState.RECOVERY_REQUIRED
                        consumed = store.approval_grant(scope, run_id, grant_id=grant.grant_id)
                        assert consumed is not None and consumed.consumed_at is not None
                        receipts = store.run_dispatch_evidence(scope, run_id)
                        assert len(receipts) == 3 and all(
                            item["status"] == "observed" for item in receipts
                        )
                        snapshot = await (
                            await client.get("/ui/api/status", headers=headers)
                        ).json()
                        assert (
                            snapshot["active_generation"] is None and snapshot["auto_state"] is None
                        )
                        await client.post(
                            "/ui/api/decision/respond",
                            headers={"X-Slavik-Session": sid},
                            json={
                                "session_id": sid,
                                "decision_id": decision["id"],
                                "choice": "approve_once",
                            },
                        )
                    assert invoked.count("workspace_git_stage") == (
                        1 if answer_choice == "approve_once" else 0
                    )
                    assert (root / "source.txt").read_text() == "UNIQUE_REMOTE_SOURCE_CONTENT"
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
