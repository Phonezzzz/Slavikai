"""E08 cache contract for the document and static-asset surfaces.

The private API surfaces are ``no-store`` (see
``tests/test_api_cache_contract.py``), but the browser document and
its static assets went out with no ``Cache-Control`` at all -- only
the ``ETag``/``Last-Modified`` aiohttp's file responses emit. A
response with validators and no explicit freshness is
heuristic-cacheable (RFC 9111: a fraction of the time since
``Last-Modified``), which is wrong in both directions for this
deployment:

- the document (``/``, ``/workspace``, ``/ui/``, ``/ui/workspace``)
  names the hashed chunks of one build. A heuristically fresh
  document from before a redeploy references chunk files the new
  ``ui/dist`` no longer has, so the UI breaks until the heuristic
  lifetime expires. The document must be stored only with
  revalidation (``no-cache``): the 304 is cheap, a stale document
  is impossible.
- a hashed asset (the vite/rollup default
  ``assets/[name]-[hash].[ext]`` naming; ``ui/vite.config.ts``
  overrides no file-name pattern) is content-addressed by name: a
  new build is a new URL. It gets
  ``private, max-age=31536000, immutable`` -- ``private`` because
  the deployment is identity-bound behind Cloudflare Access and a
  shared cache must not store its responses past the identity that
  fetched them; the browser cache keeps the full benefit. A
  non-hashed file that happens to sit in ``dist/assets`` is not
  content-addressed and only revalidates (``no-cache``).
- errors and redirects on these surfaces are ``no-store``: 404 is
  a heuristic-cacheable status, so a missing chunk (or a document
  requested before the UI was built) could otherwise be pinned by
  the browser past the deploy that fixes it. The same holds for
  respelled paths (repeated slashes, dot segments) that 404 in the
  router and for unknown browser-surface paths.

304 answers carry the same directive the 200 would (RFC 9110), so
revalidation refreshes the stored response instead of dropping its
cache policy. The API surfaces and ``/healthz`` keep their own
contracts and are not modified by this hook.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from core.bridge_effect_store import BridgeEffectStore
from core.desktop_policy import DesktopPolicyStore
from core.task_run_storage import TaskRunStore
from server.http import app as http_app
from server.http.common.auth import _principal_id_from_token
from server.ui_session_storage import InMemoryUISessionStorage

TEST_API_TOKEN = "test-token"
_HASHED = "index-Ab3dEf7h.js"
_IMMUTABLE = "private, max-age=31536000, immutable"


class _StubAgent:
    pass


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> web.Application:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    monkeypatch.delenv("SLAVIK_EFFECTS_DISABLED", raising=False)
    dist = tmp_path / "ui" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>slavikai</html>", encoding="utf-8")
    (dist / "assets" / _HASHED).write_text("console.log(1)", encoding="utf-8")
    (dist / "assets" / "plain.js").write_text("console.log(2)", encoding="utf-8")
    (dist / "assets" / "sub").mkdir()
    (dist / "assets" / "sub" / "chunk-Ab3dEf7h.js").write_text("console.log(3)", encoding="utf-8")
    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    owner_principal = _principal_id_from_token(TEST_API_TOKEN)
    return http_app.create_app(
        agent=cast(http_app.AgentProtocol, _StubAgent()),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        task_run_store=TaskRunStore(tmp_path / "task_runs.db"),
        bridge_effect_store=BridgeEffectStore(tmp_path / "bridge_effects.db"),
        desktop_policy_store=DesktopPolicyStore(
            tmp_path / "desktop_approvals.json",
            legacy_subject_principal_id=owner_principal,
        ),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )


def _run(app: web.Application, check: Callable[[TestClient], Awaitable[None]]) -> None:
    async def run() -> None:
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            await check(client)
        finally:
            await client.close()

    asyncio.run(run())


def test_document_revalidates_never_heuristic_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def check(client: TestClient) -> None:
        for path in ("/", "/workspace", "/ui/", "/ui/workspace"):
            response = await client.get(path)
            await response.read()
            assert response.status == 200, path
            assert response.headers.getall("Cache-Control", []) == ["no-cache"], path
            etag = response.headers.get("ETag")
            assert etag, path
            # Revalidation is the cheap path the contract buys: a
            # matching validator answers 304 carrying the same
            # directive the 200 carried.
            revalidated = await client.get(path, headers={"If-None-Match": etag})
            await revalidated.read()
            assert revalidated.status == 304, path
            assert revalidated.headers.getall("Cache-Control", []) == ["no-cache"], path
        head = await client.head("/ui/")
        await head.read()
        assert head.headers.getall("Cache-Control", []) == ["no-cache"]

    _run(_make_app(tmp_path, monkeypatch), check)


def test_hashed_asset_is_immutable_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(client: TestClient) -> None:
        response = await client.get(f"/ui/assets/{_HASHED}")
        await response.read()
        assert response.status == 200
        assert response.headers.getall("Cache-Control", []) == [_IMMUTABLE]
        etag = response.headers.get("ETag")
        assert etag
        revalidated = await client.get(f"/ui/assets/{_HASHED}", headers={"If-None-Match": etag})
        await revalidated.read()
        assert revalidated.status == 304
        assert revalidated.headers.getall("Cache-Control", []) == [_IMMUTABLE]
        ranged = await client.get(f"/ui/assets/{_HASHED}", headers={"Range": "bytes=0-3"})
        await ranged.read()
        assert ranged.status == 206
        assert ranged.headers.getall("Cache-Control", []) == [_IMMUTABLE]
        # A query variant is the same content-addressed file; the
        # URL including the query is the cache key.
        queried = await client.get(f"/ui/assets/{_HASHED}?v=1")
        await queried.read()
        assert queried.status == 200
        assert queried.headers.getall("Cache-Control", []) == [_IMMUTABLE]
        nested = await client.get("/ui/assets/sub/chunk-Ab3dEf7h.js")
        await nested.read()
        assert nested.status == 200
        assert nested.headers.getall("Cache-Control", []) == [_IMMUTABLE]

    _run(_make_app(tmp_path, monkeypatch), check)


def test_non_hashed_asset_only_revalidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def check(client: TestClient) -> None:
        response = await client.get("/ui/assets/plain.js")
        await response.read()
        assert response.status == 200
        assert response.headers.getall("Cache-Control", []) == ["no-cache"]

    _run(_make_app(tmp_path, monkeypatch), check)


def test_document_static_errors_and_redirect_are_no_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def check(client: TestClient) -> None:
        cases = (
            ("GET", "/ui/assets/no-such-chunk-Ab3dEf7h.js", 404),
            ("GET", "/ui/no-such-page", 404),
            ("GET", "/favicon.ico", 404),
            ("POST", "/ui/", 405),
            ("GET", "/ui", 302),
            ("GET", "/ui/assets/", 403),
            ("POST", f"/ui/assets/{_HASHED}", 405),
        )
        for method, path, status in cases:
            response = await client.request(method, path, allow_redirects=False)
            await response.read()
            assert response.status == status, (method, path, response.status)
            assert response.headers.getall("Cache-Control", []) == ["no-store"], (
                method,
                path,
            )

        bare = await client.get("/ui/assets", allow_redirects=False)
        await bare.read()
        assert bare.status >= 300, bare.status
        assert bare.headers.getall("Cache-Control", []) == ["no-store"]
        unsatisfiable = await client.get(f"/ui/assets/{_HASHED}", headers={"Range": "bytes=9999-"})
        await unsatisfiable.read()
        assert unsatisfiable.status == 416
        assert unsatisfiable.headers.getall("Cache-Control", []) == ["no-store"]

    _run(_make_app(tmp_path, monkeypatch), check)


def test_respelled_document_static_paths_are_no_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Repeated-slash / dot-segment spellings 404 in the router; the
    # error must still not be stored. Raw sockets: the test client
    # would normalize these URLs away.
    app = _make_app(tmp_path, monkeypatch)

    async def raw(port: int, path: str) -> str:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode()
        )
        await writer.drain()
        data = await reader.read()
        writer.close()
        await writer.wait_closed()
        return data.split(b"\r\n\r\n")[0].decode(errors="replace")

    async def run() -> None:
        server = TestServer(app)
        await server.start_server()
        try:
            assert server.port is not None
            for path in (
                "//ui/",
                "/ui//assets/index-Ab3dEf7h.js",
                "/./ui/",
                "/ui/./assets/plain.js",
            ):
                head = await raw(server.port, path)
                assert " 404 " in head.splitlines()[0], (path, head)
                assert "Cache-Control: no-store" in head, (path, head)
        finally:
            await server.close()

    asyncio.run(run())


def test_api_and_healthz_contracts_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def check(client: TestClient) -> None:
        health = await client.get("/healthz")
        await health.read()
        assert health.headers.getall("Cache-Control", []) == ["no-store"]
        api = await client.get("/ui/api/sessions")
        await api.read()
        assert api.status == 401
        assert api.headers.getall("Cache-Control", []) == ["no-store"]

    _run(_make_app(tmp_path, monkeypatch), check)


def test_vite_keeps_default_hashed_asset_names() -> None:
    # The immutable classification rests on vite/rollup's default
    # ``assets/[name]-[hash].[ext]`` naming. A custom file-name
    # pattern in the vite config must reopen this contract instead
    # of silently pinning non-content-addressed URLs for a year.
    config = (Path(__file__).resolve().parents[1] / "ui" / "vite.config.ts").read_text(
        encoding="utf-8"
    )
    for override in ("assetFileNames", "chunkFileNames", "entryFileNames"):
        assert override not in config, override


def test_non_api_route_inventory_is_document_static_or_healthz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every route outside the machine surfaces must be one this
    # contract classifies; a new browser-surface route cannot slip
    # out with heuristic caching by default.
    app = _make_app(tmp_path, monkeypatch)
    canonicals = {
        route.resource.canonical for route in app.router.routes() if route.resource is not None
    }
    non_api = {
        path
        for path in canonicals
        if not path.startswith(("/ui/api/", "/v1/", "/slavik/"))
        and path not in {"/ui/api", "/v1", "/slavik"}
    }
    assert non_api <= {
        "/healthz",
        "/",
        "/workspace",
        "/ui",
        "/ui/",
        "/ui/workspace",
        "/ui/assets",
    }, non_api
