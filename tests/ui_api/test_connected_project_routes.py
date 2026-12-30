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
            assert session["mode"] == "auto"
            listed_sessions = await (await client.get("/ui/api/sessions")).json()
            matching = next(s for s in listed_sessions["sessions"] if s["session_id"] == sid)
            assert matching["connected_project"] == session["connected_project"]
            assert listed.status == 200 and (await listed.json())["connected_only"] is True
            assert response.headers["X-Slavik-Session"] == sid
            assert (
                await client.post(
                    "/ui/api/mode", headers={"X-Slavik-Session": sid}, json={"mode": "desktop"}
                )
            ).status == 409
            assert session["connected_project"] == {
                "project_id": "work",
                "binding_id": binding.digest,
            }
            assert (await client.post("/ui/api/connected/projects/foreign/sessions")).status == 404
            assert (await client.post("/ui/api/terminal", json={"session_id": sid})).status == 409
            assert (await client.get(f"/ui/api/workspace/tree?session_id={sid}")).status == 409
            assert (await client.post("/ui/api/settings/chats/import", json={})).status == 409
            assert (
                await client.get(f"/ui/api/sessions/{sid}/files/download?path=demo.txt")
            ).status == 409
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


def test_connected_stop_proves_device_fence_and_never_uses_local_backend(tmp_path):
    from core.task_run_storage import TaskRunStore
    from server.connected_run_stop import stop_connected_run
    from server.ui_hub import UIHub
    from shared.project_pin import ProjectPin
    from shared.task_run import RunScope, RunState, TransitionAuthority

    async def run():
        root = tmp_path / "project"
        root.mkdir(mode=0o700)
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "work", "home", "generation", 1, "root-handle")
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
        hub = UIHub(legacy_principal_id="owner")
        sid = await hub.create_session("owner", connected_pin=ProjectPin("work", binding.digest))
        store = TaskRunStore(tmp_path / "runs.db")
        scope = RunScope("owner", sid)
        admitted = store.admit(
            scope,
            request_key="stop-connected",
            goal="read source",
            mode="auto",
            request_fingerprint="b" * 64,
        )
        run = store.transition(
            scope,
            admitted.task_run_id,
            expected_version=admitted.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_claimed",
        )
        # Offline, no claimed settlement but gateway fence is durable.
        first = await stop_connected_run(
            store, hub, router, principal_id="owner", session_id=sid, run_id=run.task_run_id
        )
        assert (
            first.unconfirmed
            and not first.settled
            and store.run_stop_requested("owner", run.task_run_id)
        )
        from aiohttp import web

        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            task = asyncio.create_task(
                device.connect_once(
                    str(server.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                )
            )
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                second = await stop_connected_run(
                    store, hub, router, principal_id="owner", session_id=sid, run_id=run.task_run_id
                )
                assert second.settled and not second.unconfirmed
                assert second.covers == ("connected_executor",)
                assert not (
                    await router.dispatch(
                        binding,
                        run.task_run_id,
                        "op-after-stop",
                        "workspace_write",
                        {"path": "x", "content": "no"},
                    )
                ).ok
                assert not (root / "x").exists()
                foreign = await stop_connected_run(
                    store,
                    hub,
                    router,
                    principal_id="foreign",
                    session_id=sid,
                    run_id=run.task_run_id,
                )
                assert not foreign.settled
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_exact_receipt_reconciliation_does_not_repeat_effect(tmp_path):
    from aiohttp import web

    from core.task_run_storage import TaskRunStore
    from server.connected_run_recovery import reconcile_connected_run
    from server.ui_hub import UIHub
    from shared.project_pin import ProjectPin
    from shared.task_run import RunScope, RunState, TransitionAuthority

    async def run():
        root = tmp_path / "project"
        root.mkdir(mode=0o700)
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("owner", "work", "home", "gen", 1, "root")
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
        hub = UIHub(legacy_principal_id="owner")
        sid = await hub.create_session("owner", connected_pin=ProjectPin("work", binding.digest))
        scope = RunScope("owner", sid)
        store = TaskRunStore(tmp_path / "run.db")
        admitted = store.admit(
            scope,
            request_key="reconcile",
            goal="write once",
            mode="auto",
            request_fingerprint="e" * 64,
        )
        run = store.transition(
            scope,
            admitted.task_run_id,
            expected_version=admitted.version,
            state=RunState.RUNNING,
            authority=TransitionAuthority.RUNTIME,
            reason_code="execution_claimed",
        )
        op = store.admit_tool_dispatch(
            "owner", run.task_run_id, "workspace_write", "a" * 64, session_id=sid
        )
        assert op
        app = web.Application()
        router.register_routes(app)
        async with TestServer(app) as server:
            task = asyncio.create_task(
                device.connect_once(
                    str(server.make_url("/executor/v1/connect")), allow_insecure_loopback=True
                )
            )
            try:
                for _ in range(100):
                    if router.available(binding):
                        break
                    await asyncio.sleep(0.01)
                result = await router.dispatch(
                    binding,
                    run.task_run_id,
                    op,
                    "workspace_write",
                    {"path": "x.txt", "content": "first"},
                )
                assert result.ok and store.pending_tool_dispatch("owner", run.task_run_id) == op
                # Lost acknowledgement between two durable ledgers: do not finish permit yet.
                (root / "x.txt").write_text("external change")
                recovery = await reconcile_connected_run(
                    store, hub, router, principal_id="owner", session_id=sid, run_id=run.task_run_id
                )
                assert (
                    recovery["status"] == "receipt_observed"
                    and recovery["automatic_replay"] is False
                )
                assert store.pending_tool_dispatch("owner", run.task_run_id) is None
                assert (root / "x.txt").read_text() == "external change"
                repeat = await reconcile_connected_run(
                    store, hub, router, principal_id="owner", session_id=sid, run_id=run.task_run_id
                )
                assert (
                    repeat["status"] == "no_pending_dispatch"
                    and (root / "x.txt").read_text() == "external change"
                )
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_exact_durable_stop_after_restart_offline_then_online_and_foreign_denied(tmp_path):
    from core.task_run_storage import TaskRunStore, open_task_run_server
    from server.ui_session_storage import SQLiteUISessionStorage
    from shared.project_pin import ProjectPin
    from shared.task_run import RunScope, RunState, TransitionAuthority

    async def run():
        root = tmp_path / "project"
        root.mkdir(mode=0o700)
        private = Ed25519PrivateKey.generate()
        binding = ExecutorBinding("local_unauth", "work", "home", "generation", 1, "root-handle")
        device = DeviceExecutor.create(tmp_path / "device.db", private, binding, root)
        registration = DeviceRegistration(
            "home",
            "generation",
            device.ledger_id,
            private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        )

        def make_app(initialize):
            router = ConnectedExecutorRouter(
                (binding,), (registration,), tmp_path / "server.db", initialize=initialize
            )
            store = TaskRunStore(tmp_path / "runs.db")
            app = create_app(
                connected_executor=router,
                task_run_store=store,
                ui_storage=SQLiteUISessionStorage(tmp_path / "sessions.db"),
                auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
            )
            return app, store, router

        def admit(store, scope, key):
            admitted = store.admit(
                scope, request_key=key, goal="inspect", mode="auto", request_fingerprint="a" * 64
            )
            return store.transition(
                scope,
                admitted.task_run_id,
                expected_version=admitted.version,
                state=RunState.RUNNING,
                authority=TransitionAuthority.RUNTIME,
                reason_code="execution_claimed",
            )

        app, store, _ = make_app(True)
        async with TestClient(TestServer(app)) as client:
            created = await (await client.post("/ui/api/connected/projects/work/sessions")).json()
            sid = created["session"]["session_id"]
            scope = RunScope("local_unauth", sid)
            run = admit(store, scope, "owned")
            foreign_sid = await app["ui_hub"].create_session(
                "foreign", connected_pin=ProjectPin("work", binding.digest)
            )
            foreign_run = admit(store, RunScope("foreign", foreign_sid), "foreign")
        # Run the production DB lease/unfinished recovery startup path.
        with open_task_run_server(tmp_path / "runs.db"):
            pass
        app, reopened, router = make_app(False)
        async with TestClient(TestServer(app)) as client:
            path = f"/ui/api/connected/sessions/{sid}/runs/{run.task_run_id}/stop"
            assert reopened.get(scope, run.task_run_id).state == RunState.RECOVERY_REQUIRED
            assert (
                await client.post(
                    f"/ui/api/connected/sessions/{foreign_sid}/runs/{foreign_run.task_run_id}/stop"
                )
            ).status == 404
            assert (
                await client.post(
                    f"/ui/api/connected/sessions/{sid}/runs/{foreign_run.task_run_id}/stop"
                )
            ).status == 404
            assert not reopened.run_stop_requested("foreign", foreign_run.task_run_id)
            first = await client.post(path)
            assert first.status == 200, await first.text()
            outcome = (await first.json())["run_stop"]
            assert outcome["run_id"] == run.task_run_id and outcome["unconfirmed"]
            assert reopened.run_stop_requested(scope.principal_id, run.task_run_id)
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
                for _ in range(2):
                    response = await client.post(path)
                    assert response.status == 200, await response.text()
                    outcome = (await response.json())["run_stop"]
                    assert outcome["settled"] and not outcome["unconfirmed"]
                    assert outcome["run_id"] == run.task_run_id
                assert len(reopened.run_stop_records(scope.principal_id, run.task_run_id)) == 1
                assert not (
                    await router.dispatch(
                        binding,
                        run.task_run_id,
                        "after-stop",
                        "workspace_write",
                        {"path": "x", "content": "no"},
                    )
                ).ok
                assert not (root / "x").exists()
                assert reopened.get(scope, run.task_run_id).state == RunState.RECOVERY_REQUIRED
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())
