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
  revalidation (``no-cache``): the 304 is cheap, and a document
  stored under this policy can never be served stale on reopen.
  A document stored *before* this contract carries no directive
  to obey: it stays heuristic-fresh until that lifetime expires,
  so the first transition off a pre-contract build is bounded by
  heuristic freshness, not by this policy (pinned by the
  filled-cache transition tests below).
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
import os
import re
import time
from collections.abc import Awaitable, Callable
from email.utils import formatdate, parsedate_to_datetime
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
            # /healthz success carries its own no-store, but its
            # errors must not bypass the error rule: 404/405 are
            # heuristic-cacheable statuses.
            ("POST", "/healthz", 405),
            ("GET", "/healthz/", 404),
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
                "//healthz",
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


# --- Filled-cache build transition -------------------------------------
#
# Header assertions alone do not prove the user-visible contract:
# after a redeploy, an ordinary reopen (no manual cache clear, no
# hard reload) must land on a working UI, and private answers must
# not be reused across sessions. The minimal private-cache
# emulation below implements exactly the RFC 9111 rules this
# contract relies on -- no-store is never stored, no-cache is
# stored but revalidated before every reuse, max-age/immutable is
# fresh for its lifetime, and a response with validators but no
# Cache-Control is heuristic-fresh for 10% of the time since
# Last-Modified -- so the transition is exercised at HTTP level
# against the real application, with the build swapped under a
# filled cache.


class _CachedResponse:
    def __init__(self, status: int, headers: dict[str, str], body: bytes, stored_at: float) -> None:
        self.status = status
        self.headers = headers
        self.body = body
        self.stored_at = stored_at

    def is_fresh(self, now: float) -> bool:
        cache_control = self.headers.get("cache-control", "")
        if "no-store" in cache_control or "no-cache" in cache_control:
            return False
        max_age = re.search(r"max-age=(\d+)", cache_control)
        if max_age:
            return now - self.stored_at < int(max_age.group(1))
        # Heuristic freshness (RFC 9111 section 5.2.2).
        last_modified = self.headers.get("last-modified")
        date = self.headers.get("date")
        if last_modified and date:
            lifetime = 0.1 * max(
                0.0,
                parsedate_to_datetime(date).timestamp()
                - parsedate_to_datetime(last_modified).timestamp(),
            )
            return now - self.stored_at < lifetime
        return False


class _BrowserCache:
    """One browser profile's private HTTP cache, reopen semantics."""

    def __init__(self, client: TestClient) -> None:
        self._client = client
        self.store: dict[str, _CachedResponse] = {}

    async def get(self, path: str, now: float) -> tuple[int, bytes, str]:
        """Ordinary reopen/navigation: fresh cache wins, else network."""
        entry = self.store.get(path)
        if entry is not None and entry.is_fresh(now):
            return entry.status, entry.body, "cache-fresh"
        headers: dict[str, str] = {}
        if entry is not None and entry.headers.get("etag"):
            headers["If-None-Match"] = entry.headers["etag"]
        response = await self._client.get(path, headers=headers, allow_redirects=False)
        body = await response.read()
        response_headers = {name.lower(): value for name, value in response.headers.items()}
        if response.status == 304 and entry is not None:
            entry.headers.update(response_headers)
            entry.stored_at = now
            return entry.status, entry.body, "revalidated-304"
        if "no-store" in response_headers.get("cache-control", ""):
            self.store.pop(path, None)
        else:
            self.store[path] = _CachedResponse(response.status, response_headers, body, now)
        return response.status, body, "network"


def _write_build(dist: Path, tag: str, chunk: str, mtime: float) -> None:
    assets = dist / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for old in assets.iterdir():
        if old.is_file():
            old.unlink()
    index = dist / "index.html"
    index.write_text(
        f'<html><script type="module" src="/ui/assets/{chunk}"></script><!--{tag}--></html>',
        encoding="utf-8",
    )
    (assets / chunk).write_text(f"console.log('{tag}')", encoding="utf-8")
    os.utime(index, (mtime, mtime))
    os.utime(assets / chunk, (mtime, mtime))


def test_reopen_after_rebuild_with_filled_cache_gets_new_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The post-contract transition: the document in cache was stored
    # under no-cache, so an ordinary reopen after the build swap
    # revalidates, receives the new document (the validator no
    # longer matches), and its hashed chunk loads -- no manual
    # cache clear, no hard reload.
    dist = tmp_path / "ui" / "dist"
    app = _make_app(tmp_path, monkeypatch)
    now = time.time()
    _write_build(dist, "A", "index-Aaaa1111.js", now - 3600)

    async def check(client: TestClient) -> None:
        cache = _BrowserCache(client)
        status, body, _source = await cache.get("/ui/", now)
        assert status == 200 and b"index-Aaaa1111.js" in body
        status, _body, _source = await cache.get("/ui/assets/index-Aaaa1111.js", now)
        assert status == 200
        assert "/ui/" in cache.store  # filled cache, stored under no-cache

        # Redeploy: new hashed chunk, the old one deleted from dist.
        _write_build(dist, "B", "index-Bbbb2222.js", now + 60)

        status, body, source = await cache.get("/ui/", now + 120)
        assert status == 200 and source == "network", (status, source)
        assert b"index-Bbbb2222.js" in body and b"index-Aaaa1111.js" not in body
        status, _body, _source = await cache.get("/ui/assets/index-Bbbb2222.js", now + 120)
        assert status == 200

        # Reopen again on the same build: cheap 304, stored document.
        status, body, source = await cache.get("/ui/", now + 240)
        assert status == 200 and source == "revalidated-304", (status, source)
        assert b"index-Bbbb2222.js" in body

        # The old chunk stays in cache under immutable (content-
        # addressed code; harmless, the new document never names
        # it), while a network ask for the deleted file answers
        # 404 no-store: the error is never pinned, so a deploy
        # that restores the file is not masked by a stored 404.
        status, _body, source = await cache.get("/ui/assets/index-Aaaa1111.js", now + 300)
        assert (status, source) == (200, "cache-fresh")
        missing = await client.get("/ui/assets/index-Aaaa1111.js")
        await missing.read()
        assert missing.status == 404
        assert missing.headers.getall("Cache-Control", []) == ["no-store"]

    _run(app, check)


def test_first_transition_from_pre_contract_document_is_heuristic_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first transition off a build that predates this contract:
    # the stored document carries no Cache-Control, so no server
    # policy can recall it -- the browser serves it heuristic-fresh
    # (10% of the time since Last-Modified) without asking the
    # server. This is a transition limitation, not a contract
    # failure, and it is bounded: once the heuristic lifetime
    # expires, the reopen revalidates and lands on the new build
    # under the new policy. "Stale document impossible" is claimed
    # only for documents stored under the contract.
    dist = tmp_path / "ui" / "dist"
    app = _make_app(tmp_path, monkeypatch)
    now = time.time()
    _write_build(dist, "B", "index-Bbbb2222.js", now - 60)
    pre_contract_headers = {
        "etag": '"pre-contract-etag"',
        # Build deployed 10 days before the first visit: heuristic
        # lifetime is about a day.
        "last-modified": formatdate(now - 10 * 86400, usegmt=True),
        "date": formatdate(now, usegmt=True),
        "content-type": "text/html",
    }
    old_document = b'<html><script src="/ui/assets/index-Aaaa1111.js"></script><!--A--></html>'

    async def check(client: TestClient) -> None:
        # Chunk still heuristic-fresh alongside the document: the
        # old build keeps working entirely from cache.
        warm = _BrowserCache(client)
        warm.store["/ui/"] = _CachedResponse(200, dict(pre_contract_headers), old_document, now)
        warm.store["/ui/assets/index-Aaaa1111.js"] = _CachedResponse(
            200, dict(pre_contract_headers), b"console.log('A')", now
        )
        status, body, source = await warm.get("/ui/", now + 3600)
        assert (status, source) == (200, "cache-fresh") and body == old_document
        status, _body, source = await warm.get("/ui/assets/index-Aaaa1111.js", now + 3600)
        assert (status, source) == (200, "cache-fresh")

        # Chunk evicted while the document is heuristic-fresh: the
        # reopen does not reach the server for the document, and
        # the chunk it names is gone. Broken until the heuristic
        # lifetime expires (or a manual reload) -- the honest
        # first-transition bound.
        cold = _BrowserCache(client)
        cold.store["/ui/"] = _CachedResponse(200, dict(pre_contract_headers), old_document, now)
        status, body, source = await cold.get("/ui/", now + 7200)
        assert (status, source) == (200, "cache-fresh") and body == old_document
        status, _body, source = await cold.get("/ui/assets/index-Aaaa1111.js", now + 7200)
        assert (status, source) == (404, "network")

        # After the heuristic lifetime the same ordinary reopen
        # revalidates, receives the new document under no-cache,
        # and from then on the post-contract transition applies.
        status, body, source = await cold.get("/ui/", now + 2 * 86400)
        assert (status, source) == (200, "network")
        assert b"index-Bbbb2222.js" in body
        stored = cold.store["/ui/"]
        assert stored.headers.get("cache-control") == "no-cache"
        status, _body, _source = await cold.get("/ui/assets/index-Bbbb2222.js", now + 2 * 86400)
        assert status == 200

    _run(app, check)
