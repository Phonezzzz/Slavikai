"""Private API cache contract (E08 residual).

Principal-scoped API responses must never be stored by a browser or
shared cache. ``Cache-Control: no-store`` used to be sprinkled on
individual surfaces (diagnostics, metrics, settings read views,
recovery, memory management) while the rest of the API -- sessions,
state, settings, trace, bridge effects, workspace, the automation
lanes -- went out without any cache directive. The contract is now
enforced at one point for every API surface. A weaker explicit
handler directive does not survive: ``no-cache`` permits storage
(with revalidation), so the SSE streams carry
``no-store, no-transform`` and the hook forces ``no-store`` over
any storage-permitting directive a handler sets on a private API
path. Non-API responses are untouched by this contract: the
document/static surfaces carry their own cache contract
(``tests/test_document_static_cache_contract.py``).
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.app import _private_api_cache_header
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


def test_sse_stream_is_no_store() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app()), headers=TEST_AUTH_HEADERS)
        await client.start_server()
        try:
            created = await client.post("/ui/api/sessions")
            payload = await created.json()
            session = payload.get("session")
            session_id = session.get("session_id") if isinstance(session, dict) else None
            assert isinstance(session_id, str) and session_id, payload
            stream = await client.get(f"/ui/api/chat/events/{session_id}")
            try:
                assert stream.status == 200
                assert stream.headers.get("Cache-Control") == "no-store, no-transform"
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
            # The UI index is a static shell with no principal data:
            # this contract does not force no-store on it. Its own
            # document/static contract answers no-cache on the
            # built document and no-store on the missing-dist error
            # (which of the two depends on whether ui/dist is built
            # in this checkout); healthz keeps its explicit no-store.
            index = await client.get("/ui/")
            await index.read()
            assert index.headers.get("Cache-Control") in {"no-cache", "no-store"}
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


def _hook(path: str, headers: dict[str, str] | None = None) -> web.StreamResponse:
    response = web.StreamResponse(headers=headers or {})
    request = cast(web.Request, SimpleNamespace(path=path))
    asyncio.run(_private_api_cache_header(request, response))
    return response


def test_hook_forces_no_store_over_weaker_handler_directives() -> None:
    # no-cache permits storage; public/max-age permit shared caching.
    # None of them may survive on a principal-scoped API response.
    cases = (
        ({"Cache-Control": "no-cache, no-transform"}, "no-store, no-transform"),
        ({"Cache-Control": "public, max-age=3600"}, "no-store"),
        ({"Cache-Control": "private, max-age=60"}, "no-store"),
        ({"Cache-Control": "no-store, max-age=60"}, "no-store"),
        ({"Cache-Control": "No-Store"}, "no-store"),
        ({}, "no-store"),
    )
    for headers, expected in cases:
        response = _hook("/ui/api/sessions", headers)
        assert response.headers.getall("Cache-Control") == [expected], headers


def test_hook_collapses_multiple_cache_control_headers() -> None:
    response = web.StreamResponse()
    response.headers.add("Cache-Control", "public")
    response.headers.add("Cache-Control", "no-transform")
    request = cast(web.Request, SimpleNamespace(path="/v1/models"))
    asyncio.run(_private_api_cache_header(request, response))
    assert response.headers.getall("Cache-Control") == ["no-store, no-transform"]


def test_hook_preserves_vary_and_non_api_directives() -> None:
    response = _hook(
        "/ui/api/settings",
        {"Cache-Control": "no-store", "Vary": "Cookie, Authorization"},
    )
    assert response.headers.get("Cache-Control") == "no-store"
    assert response.headers.get("Vary") == "Cookie, Authorization"
    # Non-API responses keep whatever directive they carry (or none).
    index = _hook("/ui/", {"Cache-Control": "public, max-age=60"})
    assert index.headers.get("Cache-Control") == "public, max-age=60"
    bare = _hook("/ui/")
    assert "Cache-Control" not in bare.headers


def test_no_weak_cache_directive_in_server_sources() -> None:
    # Guard: no handler may reintroduce a storage-permitting
    # directive; the hook would override it on private paths, but
    # the literal itself is the regression DOT flagged on SSE. The
    # one legitimate use is the document/static cache contract
    # (the shell and non-hashed assets revalidate instead of
    # heuristic-fresh storage), so exactly that hook is allowlisted
    # by file and function name.
    offenders: list[str] = []
    server_root = Path(__file__).resolve().parents[1] / "server"
    sources = sorted(server_root.rglob("*.py"))
    assert sources, server_root
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        parents: dict[int, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[id(child)] = node

        def enclosing_function(node: ast.AST, parents: dict[int, ast.AST] = parents) -> str | None:
            current: ast.AST | None = node
            while current is not None:
                if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef):
                    return current.name
                current = parents.get(id(current))
            return None

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and "no-cache" in node.value.lower()
                and not (
                    path.name == "app.py"
                    and enclosing_function(node) == "_document_static_cache_header"
                )
            ):
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
