"""Private API cache contract (E08 residual).

Principal-scoped API responses must never be stored by a browser or
shared cache. ``Cache-Control: no-store`` used to be sprinkled on
individual surfaces (diagnostics, metrics, settings read views,
recovery, memory management) while the rest of the API -- sessions,
state, settings, trace, bridge effects, workspace, the automation
lanes -- went out without any cache directive. The contract is now
enforced at one point for every API surface; an explicit handler
directive (the SSE ``no-cache, no-transform``) is preserved, and
non-API responses (UI index, static assets) are untouched.
"""

from __future__ import annotations

import asyncio

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent


def _app() -> web.Application:
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
    )


# Representative principal-scoped reads/writes across every API lane.
# Status is not asserted per endpoint (some legitimately answer
# 4xx in this fixture); the cache contract must hold either way.
_API_REQUESTS = (
    ("GET", "/ui/api/sessions"),
    ("GET", "/ui/api/folders"),
    ("GET", "/ui/api/state"),
    ("GET", "/ui/api/status"),
    ("GET", "/ui/api/settings"),
    ("GET", "/ui/api/models"),
    ("GET", "/ui/api/bridge/effects"),
    ("GET", "/ui/api/desktop/approvals"),
    ("GET", "/ui/api/memory/conflicts"),
    ("GET", "/ui/api/trace/no-such-trace"),
    ("GET", "/ui/api/no-such-route"),
    ("POST", "/ui/api/sessions"),
    ("GET", "/v1/models"),
    ("GET", "/slavik/trace/no-such-trace"),
    ("GET", "/slavik/tool-calls/no-such-trace"),
)


def test_api_responses_are_no_store() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app()), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            for method, path in _API_REQUESTS:
                response = await client.request(method, path)
                await response.read()
                assert response.headers.get("Cache-Control") == "no-store", (
                    method,
                    path,
                    response.status,
                    response.headers.get("Cache-Control"),
                )
        finally:
            await client.close()

    asyncio.run(run())


def test_unauthenticated_api_errors_are_no_store() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app()))
        await client.start_server()
        try:
            for path in ("/ui/api/sessions", "/v1/models", "/slavik/trace/x"):
                response = await client.get(path)
                await response.read()
                assert response.status == 401, (path, response.status)
                assert response.headers.get("Cache-Control") == "no-store", path
        finally:
            await client.close()

    asyncio.run(run())


def test_sse_explicit_cache_directive_is_preserved() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app()), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            created = await client.post("/ui/api/sessions", json={})
            payload = await created.json()
            session = payload.get("session")
            session_id = session.get("session_id") if isinstance(session, dict) else None
            assert isinstance(session_id, str) and session_id, payload
            stream = await client.get(f"/ui/api/chat/events/{session_id}")
            try:
                assert stream.status == 200
                assert stream.headers.get("Cache-Control") == "no-cache, no-transform"
            finally:
                stream.close()
        finally:
            await client.close()

    asyncio.run(run())


def test_non_api_responses_are_untouched() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app()), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            # The UI index is a static shell with no principal data;
            # its caching is a deployment concern outside this
            # contract, and healthz keeps its own explicit no-store.
            index = await client.get("/ui/")
            await index.read()
            assert index.headers.get("Cache-Control") != "no-store"
            health = await client.get("/healthz")
            await health.read()
            assert health.headers.get("Cache-Control") == "no-store"
        finally:
            await client.close()

    asyncio.run(run())


def test_respelled_api_paths_are_no_store() -> None:
    """Repeated-slash / dot-segment spellings classify as the API.

    The router 404s ``//ui/api/...`` before any handler, so no
    payload is at stake, but the contract covers error responses
    on the API surface however the path is spelled. Raw sockets:
    the test client would normalize these URLs away.
    """

    async def raw(port: int, path: str) -> str:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        headers = "".join(f"{k}: {v}\r\n" for k, v in TEST_AUTH_HEADERS.items())
        writer.write(
            f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}Connection: close\r\n\r\n".encode()
        )
        await writer.drain()
        data = await reader.read()
        writer.close()
        await writer.wait_closed()
        return data.split(b"\r\n\r\n")[0].decode(errors="replace")

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None
            for path in (
                "//ui/api/sessions",
                "/ui//api/sessions",
                "///ui/api/sessions",
                "/./ui/api/sessions",
                "/ui/./api/sessions",
                "//v1/models",
                "//slavik/trace/x",
            ):
                head = await raw(server.port, path)
                assert "Cache-Control: no-store" in head, (path, head)
        finally:
            await server.close()

    asyncio.run(run())
