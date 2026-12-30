"""E08 slice 46: bounded admission for long handlers after the body.

Slices 43-45 bounded the head/body, the aggregate transport (256
connections) and the SSE subscriber count, but the handler after a
complete body stayed unbounded: generation awaits inline in
``chat/send`` and ``/v1/chat/completions``, and provider egress,
tool/subprocess runs and whole-file downloads hold their connection
the same way.  One principal may hold 200 sessions, so one
principal could occupy most of the 256 connection slots with long
handlers and starve the other surfaces.

Now one admission middleware after auth and every gate bounds the
explicitly classified long-handler routes: per-principal 16 and
instance-wide 64 concurrent, typed 503 ``handler_capacity_exceeded``
before the handler runs, live handlers never evicted or cut by
time, the slot freed on completion/exception/disconnect.  Cheap
surfaces, health and the cancel/STOP routes stay admissible at a
full budget; SSE stays with slice 45.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.http.common.auth import _principal_id_from_token
from server.http.common.request_identity import RequestIdentity
from server.http.handler_admission import (
    LONG_HANDLER_ROUTES,
    MAX_LONG_HANDLERS_PER_PRINCIPAL,
    MAX_LONG_HANDLERS_TOTAL,
    OTHER_ROUTES,
    OWNER_ONLY_LONG_ROUTES,
    HandlerAdmission,
    handler_admission_middleware,
)
from server.metrics import metrics_snapshot
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent


def _metric(reason: str) -> int:
    snapshot: dict[str, Any] = metrics_snapshot()  # type: ignore[assignment]
    for series in snapshot["metrics"]["request_resource_denials_total"]:
        if series["labels"] == {"reason": reason}:
            return int(series["value"])
    raise AssertionError(f"series missing for {reason}")


def test_admission_budgets_are_sized_against_connection_bound() -> None:
    # A quarter of the 256-connection bound for long handlers; one
    # principal gets a quarter of that, so four principals at their
    # cap fill the instance budget and nobody starves the rest.
    assert MAX_LONG_HANDLERS_TOTAL == 64
    assert MAX_LONG_HANDLERS_PER_PRINCIPAL == 16


def test_unit_per_principal_and_total_caps() -> None:
    admission = HandlerAdmission(max_per_principal=2, max_total=3)
    assert admission.try_acquire("owner")
    assert admission.try_acquire("owner")
    # Per-principal cap: the owner is refused, a member is not.
    assert not admission.try_acquire("owner")
    assert admission.try_acquire("member")
    # Instance cap: now everyone is refused.
    assert not admission.try_acquire("member")
    assert not admission.try_acquire("other")
    assert admission.total == 3
    # Release frees exactly one slot (concurrency, not a quota).
    admission.release("owner")
    assert admission.held_by("owner") == 1
    assert admission.try_acquire("other")
    admission.release("owner")
    admission.release("member")
    admission.release("other")
    assert admission.total == 0
    with pytest.raises(RuntimeError):
        admission.release("owner")


@pytest.mark.parametrize("connected", [False, True])
def test_route_inventory_is_fully_classified(tmp_path, connected: bool) -> None:
    """Guard both actual router compositions, not only the legacy app."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
    from shared.executor_protocol import ExecutorBinding

    router = None
    if connected:
        private = Ed25519PrivateKey.generate()
        router = ConnectedExecutorRouter(
            (ExecutorBinding("owner", "work", "home", "gen", 1, "root-handle"),),
            (
                DeviceRegistration(
                    "home",
                    "gen",
                    "ledger",
                    private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                ),
            ),
            tmp_path / "ledger.db",
            initialize=True,
        )
    app = create_app(
        agent=None if connected else DummyAgent(),
        connected_executor=router,
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )
    routes = {(route.method, route.resource.canonical) for route in app.router.routes()}
    assert LONG_HANDLER_ROUTES & OTHER_ROUTES == frozenset()
    unclassified = routes - LONG_HANDLER_ROUTES - OTHER_ROUTES
    assert unclassified == set(), f"unclassified routes: {sorted(unclassified)}"
    stale = (LONG_HANDLER_ROUTES | OTHER_ROUTES) - routes
    device_routes = {("GET", "/executor/v1/connect"), ("HEAD", "/executor/v1/connect")}
    # The optional route must actually be present in connected composition,
    # and absent in the legacy composition; classification remains closed.
    assert routes & device_routes == (device_routes if connected else set())
    expected_conditional_absence = set() if connected else device_routes
    assert (
        stale - {("GET", "/ui/assets"), ("HEAD", "/ui/assets")} == expected_conditional_absence
    ), f"stale classification entries: {sorted(stale)}"
    # SSE stays with slice 45; cancel/STOP and health stay admissible.
    for key in (
        ("GET", "/ui/api/chat/events/{session_id}"),
        ("GET", "/ui/api/terminal/stream"),
        ("POST", "/ui/api/chat/cancel"),
        ("POST", "/ui/api/plan/cancel"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/stop"),
        ("GET", "/ui/api/connected/projects"),
        ("GET", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"),
        ("POST", "/ui/api/connected/projects/{project_id}/sessions"),
        ("GET", "/executor/v1/connect"),
        ("GET", "/healthz"),
        ("GET", "/ui/api/diagnostics"),
    ):
        assert key in OTHER_ROUTES, key
    # The generation/egress/tool/download class is long.
    for key in (
        ("POST", "/ui/api/chat/send"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/ui/api/plan/draft"),
        ("POST", "/ui/api/plan/execute"),
        ("POST", "/ui/api/decision/respond"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/reconcile"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"),
        ("POST", "/ui/api/tts/speak"),
        ("POST", "/ui/api/stt/transcribe"),
        ("POST", "/ui/api/workspace/run"),
        ("POST", "/ui/api/tools/project"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/download-all"),
    ):
        assert key in LONG_HANDLER_ROUTES, key
    assert OWNER_ONLY_LONG_ROUTES <= LONG_HANDLER_ROUTES


def _slow_app(admission: HandlerAdmission) -> tuple[web.Application, asyncio.Event, list[str]]:
    """Minimal app: the real middleware over a blocking long handler."""
    release = asyncio.Event()
    entered: list[str] = []

    @web.middleware
    async def identity(request: web.Request, handler: Any) -> web.StreamResponse:
        principal = request.headers.get("X-Principal", "owner")
        role = request.headers.get("X-Role", "owner")
        request["principal_id"] = principal
        request["request_identity"] = RequestIdentity(
            principal_id=principal,
            role=role,  # type: ignore[arg-type]
            auth_method="browser_cookie",
        )
        return await handler(request)

    async def long_handler(request: web.Request) -> web.Response:
        entered.append(request["principal_id"])
        await release.wait()
        return web.json_response({"ok": True})

    async def cheap(request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "cheap": True})

    app = web.Application(middlewares=[identity, handler_admission_middleware])
    app["handler_admission"] = admission
    app.router.add_post("/ui/api/chat/send", long_handler)
    app.router.add_post("/ui/api/tts/speak", long_handler)
    app.router.add_post("/ui/api/chat/cancel", cheap)
    app.router.add_post(
        "/ui/api/connected/sessions/{session_id}/runs/{run_id}/reconcile", long_handler
    )
    app.router.add_post("/ui/api/connected/sessions/{session_id}/runs/{run_id}/stop", cheap)
    app.router.add_get("/ui/api/connected/projects", cheap)
    app.router.add_get("/ui/api/sessions", cheap)
    return app, release, entered


def test_middleware_refuses_beyond_cap_and_keeps_cheap_and_cancel() -> None:
    async def run() -> None:
        admission = HandlerAdmission(max_per_principal=2, max_total=3)
        app, release, entered = _slow_app(admission)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            before = _metric("handler_limit")
            held = [
                asyncio.create_task(client.post("/ui/api/chat/send", json={"content": "x"}))
                for _ in range(2)
            ]
            for _ in range(100):
                if len(entered) == 2:
                    break
                await asyncio.sleep(0.01)
            assert len(entered) == 2
            # Third long handler of the same principal: typed 503
            # before the handler runs (entered does not grow).
            refused = await client.post("/ui/api/chat/send", json={"content": "x"})
            assert refused.status == 503
            payload = await refused.json()
            assert payload["error"]["code"] == "handler_capacity_exceeded"
            assert len(entered) == 2
            assert _metric("handler_limit") == before + 1
            # Another principal still has budget (total is 3).
            member = asyncio.create_task(
                client.post(
                    "/ui/api/chat/send",
                    json={"content": "x"},
                    headers={"X-Principal": "member", "X-Role": "member"},
                )
            )
            for _ in range(100):
                if len(entered) == 3:
                    break
                await asyncio.sleep(0.01)
            assert len(entered) == 3
            # Total exhausted: a fresh principal is refused too.
            refused_total = await client.post(
                "/ui/api/chat/send",
                json={"content": "x"},
                headers={"X-Principal": "other", "X-Role": "member"},
            )
            assert refused_total.status == 503
            # Cheap reads and cancel/STOP stay admissible at full budget.
            cheap = await client.get("/ui/api/sessions")
            assert cheap.status == 200
            cancel = await client.post("/ui/api/chat/cancel", json={})
            assert cancel.status == 200
            receipt = await client.post("/ui/api/connected/sessions/s/runs/r/reconcile")
            assert receipt.status == 503
            assert (await receipt.json())["error"]["code"] == "handler_capacity_exceeded"
            stop = await client.post("/ui/api/connected/sessions/s/runs/r/stop")
            assert stop.status == 200
            projects = await client.get("/ui/api/connected/projects")
            assert projects.status == 200
            # Live handlers are not evicted or cut: releasing the
            # event lets all three finish normally.
            release.set()
            for task in [*held, member]:
                response = await task
                assert response.status == 200
            assert admission.total == 0
            # A freed budget admits again.
            again = await client.post("/ui/api/chat/send", json={"content": "x"})
            assert again.status == 200
        finally:
            release.set()
            await client.close()

    asyncio.run(run())


def test_middleware_owner_only_keeps_403_priority_at_full_budget() -> None:
    async def run() -> None:
        admission = HandlerAdmission(max_per_principal=1, max_total=1)
        assert admission.try_acquire("member")
        app, release, entered = _slow_app(admission)
        release.set()
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # Member at a full budget still gets the handler's own
            # 403 owner_required, not the capacity refusal, and the
            # handler never runs.
            refused = await client.post(
                "/ui/api/tts/speak",
                json={"text": "x"},
                headers={"X-Principal": "member", "X-Role": "member"},
            )
            assert refused.status == 403
            payload = await refused.json()
            assert payload["error"]["code"] == "owner_required"
            assert entered == []
        finally:
            await client.close()

    asyncio.run(run())


def test_middleware_disconnect_frees_the_slot() -> None:
    async def run() -> None:
        admission = HandlerAdmission(max_per_principal=1, max_total=1)
        app, release, entered = _slow_app(admission)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            held = asyncio.create_task(client.post("/ui/api/chat/send", json={"content": "x"}))
            for _ in range(100):
                if entered:
                    break
                await asyncio.sleep(0.01)
            assert entered == ["owner"]
            assert admission.total == 1
            # Client disconnect cancels the handler task server-side;
            # the slot must free without the handler completing.
            held.cancel()
            with pytest.raises(asyncio.CancelledError):
                await held
            for _ in range(100):
                if admission.total == 0:
                    break
                await asyncio.sleep(0.01)
            assert admission.total == 0
            release.set()
            again = await client.post("/ui/api/chat/send", json={"content": "x"})
            assert again.status == 200
        finally:
            release.set()
            await client.close()

    asyncio.run(run())


def test_real_app_capacity_refusal_and_precedence() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
            effects_disabled=False,
        )
        admission = HandlerAdmission(max_per_principal=1, max_total=1)
        app["handler_admission"] = admission
        owner = _principal_id_from_token(TEST_API_TOKEN)
        assert admission.try_acquire(owner)
        client = TestClient(TestServer(app), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        anon = TestClient(TestServer(app))
        await anon.start_server()
        try:
            before = _metric("handler_limit")
            refused = await client.post("/ui/api/chat/send", json={"content": "Ping"})
            assert refused.status == 503
            payload = await refused.json()
            assert payload["error"]["code"] == "handler_capacity_exceeded"
            assert _metric("handler_limit") == before + 1
            # Cheap surface and cancel stay admissible.
            sessions = await client.get("/ui/api/sessions")
            assert sessions.status == 200
            cancel = await client.post("/ui/api/chat/cancel", json={})
            cancel_payload = await cancel.json()
            assert cancel_payload.get("error", {}).get("code") != "handler_capacity_exceeded"
            health = await client.get("/healthz")
            assert health.status == 200
            # Auth and router-missing keep priority over capacity.
            unauth = await anon.post("/ui/api/chat/send", json={"content": "Ping"})
            assert unauth.status == 401
            missing = await client.post("/ui/api/no-such-route", json={})
            assert missing.status == 404
            assert (await missing.json())["error"]["code"] == "not_found"
            # Freeing the slot admits the handler again: the same
            # request now reaches chat/send validation instead of
            # the capacity refusal (no model selected in this app,
            # so the exact handler answer is not the point).
            admission.release(owner)
            admitted = await client.post("/ui/api/chat/send", json={"content": "Ping"})
            admitted_payload = await admitted.json()
            assert admitted_payload.get("error", {}).get("code") != "handler_capacity_exceeded"
            assert admission.total == 0
            # Missing session on a long download keeps its 404 when
            # admitted.
            download = await client.get("/ui/api/sessions/nope/files/download?path=a.txt")
            assert download.status == 404
            assert (await download.json())["error"]["code"] == "session_not_found"
        finally:
            await client.close()
            await anon.close()

    asyncio.run(run())
