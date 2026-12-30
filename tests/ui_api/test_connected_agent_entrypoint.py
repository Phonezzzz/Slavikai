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
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": message,
                            "finish_reason": "tool_calls" if len(wires) == 1 else "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
                }
            )

        provider = web.Application()
        provider.router.add_post("/v1/chat/completions", completion)
        async with TestServer(provider) as endpoint:
            config = ModelConfig(
                "local",
                "qwen3:8b",
                base_url=str(endpoint.make_url("/v1/chat/completions")),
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
                    assert wires[0]["max_tokens"] == 512
                    assert (root / "source.txt").read_text() == (
                        "updated" if write else "UNIQUE_REMOTE_SOURCE_CONTENT"
                    )
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
