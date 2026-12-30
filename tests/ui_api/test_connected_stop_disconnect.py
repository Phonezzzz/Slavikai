"""STOP after loss of the UI transport cannot misreport unknown provider usage."""

from __future__ import annotations

import asyncio
import json
from threading import Event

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


@pytest.mark.parametrize("device_online", [True, False])
def test_disconnect_preserves_pinned_stop_truth(tmp_path, monkeypatch, device_online):
    async def run():
        wires = []
        provider_started = asyncio.Event()
        provider_release = asyncio.Event()
        close_entered = Event()
        close_release = Event()
        from server.http.common import chat_cancellation

        original_close = chat_cancellation.cancel_generation

        def delayed_close(token):
            close_entered.set()
            assert close_release.wait(5), "Test never released stuck provider cleanup"
            return original_close(token)

        monkeypatch.setattr(chat_cancellation, "cancel_generation", delayed_close)

        async def completion(request):
            body = await request.json()
            wires.append(body)
            provider_started.set()
            await provider_release.wait()
            if len(wires) == 1:
                message = {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "workspace_read",
                                "arguments": json.dumps({"path": "source.txt"}),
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
                    payload = json.dumps({"content": "Read source.txt."}).encode()
                    key = "detached-native-stop"
                    reader, writer = await asyncio.open_connection(
                        client.server.host, client.server.port
                    )
                    writer.write(
                        (
                            "POST /ui/api/chat/send HTTP/1.1\r\n"
                            f"Host: {client.server.host}:{client.server.port}\r\n"
                            f"Origin: http://{client.server.host}:{client.server.port}\r\n"
                            f"X-Slavik-Session: {sid}\r\n"
                            f"Idempotency-Key: {key}\r\nContent-Type: application/json\r\n"
                            f"Content-Length: {len(payload)}\r\n\r\n"
                        ).encode()
                        + payload
                    )
                    await writer.drain()
                    try:
                        await asyncio.wait_for(provider_started.wait(), 3)
                    except TimeoutError:
                        raise AssertionError(await asyncio.wait_for(reader.read(2000), 2)) from None
                    writer.close()
                    await writer.wait_closed()
                    await asyncio.sleep(0.05)
                    lookup = await client.get(
                        f"/ui/api/sessions/{sid}/runs/by-request", headers={"Idempotency-Key": key}
                    )
                    run_id = (await lookup.json())["task_run_id"]
                    if not device_online:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        for _ in range(100):
                            if not router.available(binding):
                                break
                            await asyncio.sleep(0.01)
                        assert not router.available(binding)
                    cancel = asyncio.create_task(
                        client.post("/ui/api/chat/cancel", headers={"X-Slavik-Session": sid})
                    )
                    assert await asyncio.to_thread(close_entered.wait, 3)
                    # Even uncooperative provider cleanup cannot prevent admission fencing.
                    assert store.run_stop_requested("local_unauth", run_id)
                    assert (
                        store.run_stop_status("local_unauth", run_id).pending_provider_attempts == 1
                    )
                    assert not cancel.done()
                    close_release.set()
                    for _ in range(100):
                        snapshot = (await (await client.get(f"/ui/api/sessions/{sid}")).json())[
                            "session"
                        ]
                        generation = snapshot["active_generation"]
                        if generation and generation["cancelling"]:
                            break
                        if cancel.done():
                            break
                        await asyncio.sleep(0.01)
                    response = await asyncio.wait_for(cancel, 12)
                    assert response.status == 200, await response.text()
                    payload = await response.json()
                    assert payload["cancelled"] is True
                    outcome = payload["run_stop"]
                    assert outcome["run_id"] == run_id
                    assert store.run_stop_requested("local_unauth", run_id)
                    status = store.run_stop_status("local_unauth", run_id)
                    assert status.pending_dispatches == 0
                    assert outcome["settled"] is status.stopped
                    assert outcome["unconfirmed"] is (not status.stopped)
                    assert status.pending_provider_attempts == 1
                    assert not status.stopped
                    assert outcome["attempted"] is True
                    assert outcome["unconfirmed"] is True
                    assert outcome["settled"] is False
                    if device_online:
                        assert status.to_payload()["target_outcomes"] == {
                            "connected_executor": "settled"
                        }
                        assert len(status.targets) == 1
                        assert status.targets[0].evidence == f"device_fence:{binding.digest}"
                    else:
                        assert status.to_payload()["target_outcomes"] != {
                            "connected_executor": "settled"
                        }
                    assert (root / "source.txt").read_text() == "UNIQUE_REMOTE_SOURCE_CONTENT"
                    assert len(wires) == 1
                finally:
                    close_release.set()
                    provider_release.set()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_active_remote_terminal_receives_stop_before_generation_cleanup(tmp_path, monkeypatch):
    import time

    from executor.files import root_identity
    from shared.models import ToolResult

    class BlockingProcess:
        """Synthetic command runner; real device token and transport own STOP."""

        def __init__(self, root):
            self.root = root
            self.principal_id = "local_unauth"
            self.root_inode = root_identity(root)
            self.started = Event()
            self.stopped = Event()
            self.release = Event()
            self.calls = 0

        def capabilities(self):
            return frozenset({"workspace_terminal_run"})

        def execute(self, operation, token):
            self.calls += 1
            assert operation.name == "workspace_terminal_run"
            self.started.set()
            deadline = time.monotonic() + 5
            while not token.cancelled and time.monotonic() < deadline:
                time.sleep(0.005)
            if not token.cancelled:
                raise AssertionError("Device did not receive STOP promptly")
            self.stopped.set()
            assert self.release.wait(5), "Test never released process settlement"
            return ToolResult.success({"exit_code": -15, "stdout": "", "stderr": ""})

    async def run():
        wires = []

        async def completion(request):
            wires.append(await request.json())
            message = {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-terminal",
                        "type": "function",
                        "function": {
                            "name": "workspace_terminal_run",
                            "arguments": json.dumps({"command": "python -m unittest discover"}),
                        },
                    }
                ],
            }
            return web.json_response(
                {
                    "choices": [{"message": message, "finish_reason": "tool_calls"}],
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
            root = tmp_path / "project"
            root.mkdir(mode=0o700)
            private = Ed25519PrivateKey.generate()
            binding = ExecutorBinding("local_unauth", "work", "home", "gen", 1, "root")
            process = BlockingProcess(root)
            device = DeviceExecutor.create(
                tmp_path / "device.db", private, binding, root, processes=process
            )
            observed_stops = []
            original_stop = device.stop

            def capture_stop(target, run_id):
                observed_stops.append((target, run_id))
                return original_stop(target, run_id)

            monkeypatch.setattr(device, "stop", capture_stop)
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
                device_task = asyncio.create_task(
                    device.connect_once(
                        str(client.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                    )
                )
                approval = stop = None
                try:
                    for _ in range(100):
                        if router.available(binding):
                            break
                        await asyncio.sleep(0.01)
                    assert router.supports(binding, "workspace_terminal_run")
                    sid = (
                        await (await client.post("/ui/api/connected/projects/work/sessions")).json()
                    )["session"]["session_id"]
                    headers = {"X-Slavik-Session": sid, "Idempotency-Key": "active-terminal"}
                    response = await client.post(
                        "/ui/api/chat/send", headers=headers, json={"content": "Run the tests."}
                    )
                    assert response.status == 200, await response.text()
                    decision = (await (await client.get("/ui/api/status", headers=headers)).json())[
                        "decision"
                    ]
                    assert decision is not None, await response.text()
                    approval = asyncio.create_task(
                        client.post(
                            "/ui/api/decision/respond",
                            headers={"X-Slavik-Session": sid},
                            json={
                                "session_id": sid,
                                "decision_id": decision["id"],
                                "choice": "approve_once",
                            },
                        )
                    )
                    assert await asyncio.to_thread(process.started.wait, 3)
                    lookup = await client.get(
                        f"/ui/api/sessions/{sid}/runs/by-request", headers=headers
                    )
                    run_id = (await lookup.json())["task_run_id"]
                    stop = asyncio.create_task(
                        client.post("/ui/api/chat/cancel", headers={"X-Slavik-Session": sid})
                    )
                    # Wait less than the generation timeout. The command
                    # cannot settle until it receives the actual device token.
                    assert await asyncio.to_thread(process.stopped.wait, 2)
                    assert store.run_stop_requested("local_unauth", run_id)
                    assert not stop.done() and not approval.done()
                    assert store.run_stop_status("local_unauth", run_id).pending_dispatches == 1
                    process.release.set()
                    result = await asyncio.wait_for(stop, 5)
                    assert result.status == 200, await result.text()
                    outcome = (await result.json())["run_stop"]
                    assert outcome["run_id"] == run_id
                    status = store.run_stop_status("local_unauth", run_id)
                    assert outcome["settled"] == status.stopped
                    assert outcome["unconfirmed"] == (not status.stopped)
                    assert status.stopped and not status.pending_dispatches
                    assert observed_stops == [(binding, run_id), (binding, run_id)]
                    # First STOP interrupts the live token; the second queries
                    # the same durable fence after the admitted effect settles.
                    await asyncio.wait_for(approval, 5)
                    assert process.calls == 1 and len(wires) == 1
                finally:
                    process.release.set()
                    pending = [task for task in (approval, stop) if task is not None]
                    for pending_task in pending:
                        if not pending_task.done():
                            pending_task.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    device_task.cancel()
                    await asyncio.gather(device_task, return_exceptions=True)

    asyncio.run(run())
