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
    "choice", ["reject", "approve_once", "proof_failure", "publication_failure"]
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
