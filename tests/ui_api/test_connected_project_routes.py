from __future__ import annotations

import asyncio

from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from config.http_server_config import HttpAuthConfig
from executor.device import DeviceExecutor
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from server.http.app import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from shared.executor_protocol import ExecutorBinding


def test_connected_project_route_and_manual_server_effect_refusal(tmp_path):
    async def run():
        root = tmp_path / "project"
        root.mkdir(mode=0o700)
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("local_unauth", "work", "home", "generation", 1, "root-handle")
        device = DeviceExecutor.create(tmp_path / "device.db", private, binding, root)
        router = ConnectedExecutorRouter(
            (binding,),
            (
                DeviceRegistration(
                    "home",
                    "generation",
                    device.ledger_id,
                    private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                ),
            ),
            tmp_path / "server.db",
            initialize=True,
        )
        app = create_app(
            connected_executor=router,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
        )
        async with TestClient(TestServer(app)) as client:
            listed = await client.get("/ui/api/connected/projects")
            assert listed.status == 200
            card = (await listed.json())["projects"][0]
            assert (
                card["project_id"] == "work"
                and card["machine_id"] == "home"
                and card["state"] == "offline"
            )
            assert "root_handle" not in card and "public_key" not in str(card)
            response = await client.post("/ui/api/connected/projects/work/sessions")
            assert response.status == 200
            session = (await response.json())["session"]
            sid = session["session_id"]
            assert session["connected_project"] == {
                "project_id": "work",
                "binding_id": binding.digest,
            }
            assert (await client.post("/ui/api/connected/projects/foreign/sessions")).status == 404
            assert (await client.post("/ui/api/terminal", json={"session_id": sid})).status == 409
            assert (await client.get(f"/ui/api/workspace/tree?session_id={sid}")).status == 409
            assert (await client.post("/ui/api/settings/chats/import", json={})).status == 409
            assert (await client.get(f"/ui/api/sessions/{sid}")).status == 200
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
                assert router.available(binding)
                card = (await (await client.get("/ui/api/connected/projects")).json())["projects"][
                    0
                ]
                assert card["state"] == "online" and "workspace_read" in card["capabilities"]
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
