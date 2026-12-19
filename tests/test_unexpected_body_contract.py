"""Unexpected request bodies on bodyless routes as a class (E08).

Slice 28 closed the declared type of bodies endpoints read.  The
honest residual was the body nobody reads: on every route whose
handler never reads a body the content was silently ignored, so
``POST /ui/api/sessions {"title": ...}`` created a session without
the title, a GET carrying a filter body answered unfiltered, and a
DELETE carrying ``{"force": true}`` deleted without force -- the
client believed its parameters were applied.

The contract is therefore closed by registry, not by method: a GET
(``/ui/api/memory/items``) and a DELETE
(``/ui/api/workspace/file``) legitimately read bodies.  Every API
route (``/ui/api/``, ``/v1/``, ``/slavik/``) plus ``/healthz`` whose
handler never reads a body is named in
``server/http/body_gate.py``; a body declared by its framing
(``Content-Length`` above zero, or any ``Transfer-Encoding``) on
such a route is a typed 400 ``unexpected_body`` before the handler
runs -- before any session creation or other side effect -- and the
body is never read to decide.  Bodyless requests and an explicit
``Content-Length: 0`` keep working exactly as before: the UI sends
its bodyless POSTs that way.  Document and static surfaces are
honestly outside the class, and unmatched paths keep the router's
404/405.

Auth, effects-disabled and unknown-query refusals keep precedence:
the gate sits after them in ``create_app``, so an unauthenticated
caller still gets the same 401 and learns nothing about the
contract.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import DummyAgent

ROOT = Path(__file__).resolve().parent.parent


def _local_bypass_app():  # type: ignore[no-untyped-def]
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


async def _chunked(payload: bytes) -> AsyncIterator[bytes]:
    yield payload


async def _empty_chunked() -> AsyncIterator[bytes]:
    if False:  # pragma: no cover - framing only, no chunk is yielded
        yield b""


def test_body_on_bodyless_routes_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # A GET whose handler reads no body: the filter the
            # client sent must not silently not apply.
            refused = await client.get("/ui/api/folders", data=b'{"name": "x"}')
            assert refused.status == 400
            body = await refused.json()
            assert body["error"]["code"] == "unexpected_body"
            assert "name" not in body["error"]["message"]

            # HEAD mirrors GET.
            head = await client.head("/ui/api/folders", data=b"{}")
            assert head.status == 400

            # A bodyless POST mutation: no session is created from
            # parameters the handler never read.
            refused_post = await client.post("/ui/api/sessions", json={"title": "must-not-apply"})
            assert refused_post.status == 400
            assert (await refused_post.json())["error"]["code"] == "unexpected_body"
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            # Chunked framing declares a body the same way, even
            # when the chunk stream turns out empty: the gate
            # judges the framing and never reads the body.
            chunked = await client.post("/ui/api/sessions", data=_chunked(b"{}"))
            assert chunked.status == 400
            assert (await chunked.json())["error"]["code"] == "unexpected_body"
            empty_chunked = await client.post("/ui/api/sessions", data=_empty_chunked())
            assert empty_chunked.status == 400
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            # Automation and health surfaces are closed the same way.
            automation = await client.get("/v1/models", data=b"{}")
            assert automation.status == 400
            assert (await automation.json())["error"]["code"] == "unexpected_body"
            health = await client.get("/healthz", data=b"{}")
            assert health.status == 400
            assert (await health.json())["error"]["code"] == "unexpected_body"

            # A DELETE with parameters nobody reads does not delete.
            created = await client.post("/ui/api/sessions")
            assert created.status == 200
            session_id = (await created.json())["session"]["session_id"]
            refused_delete = await client.delete(
                f"/ui/api/sessions/{session_id}", json={"force": True}
            )
            assert refused_delete.status == 400
            assert (await refused_delete.json())["error"]["code"] == "unexpected_body"
            still_there = await client.get(f"/ui/api/sessions/{session_id}")
            assert still_there.status == 200
            deleted = await client.delete(f"/ui/api/sessions/{session_id}")
            assert deleted.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_bodyless_and_body_reading_routes_are_unchanged() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Bodyless and explicit Content-Length: 0 keep working.
            assert (await client.get("/ui/api/folders")).status == 200
            assert (await client.get("/ui/api/folders", data=b"")).status == 200
            created = await client.post("/ui/api/sessions", data=b"")
            assert created.status == 200
            assert (await client.get("/healthz")).status == 200

            # Routes that read a body keep reading it, including
            # the GET and DELETE that legitimately do.
            folder = await client.post("/ui/api/folders", json={"name": "kept"})
            assert folder.status == 200
            items = await client.get("/ui/api/memory/items", json={})
            assert items.status != 400 or (
                (await items.json())["error"]["code"] != "unexpected_body"
            )
            file_delete = await client.delete("/ui/api/workspace/file?path=nope.txt", json={})
            assert file_delete.status != 400 or (
                (await file_delete.json())["error"]["code"] != "unexpected_body"
            )

            # No handler exists for these: the router's own refusal
            # stands, not a body-contract 400.
            unmatched = await client.post("/ui/api/no-such-route", json={})
            assert unmatched.status == 404
            wrong_method = await client.delete("/ui/api/folders", json={})
            assert wrong_method.status == 405

            # The document surface is outside the class.
            index = await client.get("/", data=b"{}")
            assert index.status != 400

            # Unknown-query precedence is preserved.
            both = await client.get("/ui/api/folders?bogus=1", data=b"{}")
            assert both.status == 400
            assert (await both.json())["error"]["code"] == "unknown_query_parameter"
        finally:
            await client.close()

    asyncio.run(run())


def test_auth_precedence_is_preserved() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="test-token", browser_auth_mode="token"),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            refused = await client.get("/ui/api/folders", data=b"{}")
            assert refused.status == 401
        finally:
            await client.close()

    asyncio.run(run())


def test_refusal_counted_by_surface_only() -> None:
    async def run() -> None:
        from server.metrics import metrics_snapshot

        def series(snapshot: dict) -> dict[str, int]:  # type: ignore[type-arg]
            return {
                item["labels"]["surface"]: item["value"]
                for item in snapshot["metrics"]["unexpected_body_denials_total"]
            }

        before = series(metrics_snapshot())
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (await client.get("/ui/api/folders", data=b"{}")).status == 400
            assert (await client.get("/v1/models", data=b"{}")).status == 400
            assert (await client.get("/healthz", data=b"{}")).status == 400
        finally:
            await client.close()
        after = series(metrics_snapshot())
        assert after["ui_api"] == before["ui_api"] + 1
        assert after["automation"] == before["automation"] + 1
        assert after["health"] == before["health"] + 1

    asyncio.run(run())


_BODY_READERS = {
    "json_object_or_error",
    "read_json_object",
    "has_json_content_type",
    "has_multipart_content_type",
}


def _import_map(path: Path) -> dict[str, tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mapping: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                mapping[alias.asname or alias.name] = (node.module, alias.name)
    return mapping


def _module_import_map(path: Path) -> dict[str, str]:
    """Local name -> dotted module for import a.b [as c] and
    from a import b where the call site uses b.func(...)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    mapping[alias.asname] = alias.name
                else:
                    mapping[alias.name.split(".")[0]] = alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                mapping[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return mapping


def _actual_bodyless_routes() -> frozenset[tuple[str, str]]:
    """API/health routes whose handler never reads a body (transitive).

    Every body read goes through ``json_body`` (guarded by
    ``test_content_type_contract``), except the single STT
    ``request.multipart()``; both are recovered by walking the call
    graph from each route handler, resolving re-exports through the
    ``server.http_api`` shim.  A handler that reads a body on any
    branch is a body-reading route: the gate must never refuse a
    body some path of the handler consumes.
    """
    shim = _import_map(ROOT / "server" / "http_api.py")

    def resolve(module: str, name: str, depth: int = 0) -> tuple[str, str]:
        if depth <= 5 and module == "server.http_api" and name in shim:
            next_module, next_name = shim[name]
            return resolve(next_module, next_name, depth + 1)
        return (module, name)

    functions: dict[tuple[str, str], tuple[bool, set[tuple[str, str]]]] = {}
    scanned = 0
    for path in sorted((ROOT / "server" / "http").rglob("*.py")):
        scanned += 1
        module = ".".join(path.with_suffix("").relative_to(ROOT).parts)
        imports = _import_map(path)
        module_imports = _module_import_map(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in tree.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            reads = False
            callees: set[tuple[str, str]] = set()
            for node in ast.walk(fn):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "request"
                    and node.attr in {"content", "payload", "_payload"}
                ):
                    # Streaming access to the body stream is a body
                    # read even without a read() call on the request
                    # itself (async for chunk in request.content).
                    reads = True
                if not isinstance(node, ast.Call):
                    continue
                if isinstance(node.func, ast.Name):
                    if node.func.id in _BODY_READERS:
                        reads = True
                    elif node.func.id in imports:
                        callees.add(resolve(*imports[node.func.id]))
                    else:
                        callees.add((module, node.func.id))
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in _BODY_READERS or (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "request"
                        and node.func.attr in {"multipart", "read", "json", "text", "post"}
                    ):
                        # A qualified body read (json_body.read_json_object)
                        # or a direct request read (request.multipart) is
                        # a read the registry must account for.  An
                        # unrelated ``.read()`` on some other object is
                        # not a body read and must not exempt a route.
                        reads = True
                    base: ast.expr = node.func.value
                    parts: list[str] = []
                    while isinstance(base, ast.Attribute):
                        parts.append(base.attr)
                        base = base.value
                    if isinstance(base, ast.Name) and base.id in module_imports:
                        dotted = module_imports[base.id]
                        if parts:
                            dotted += "." + ".".join(reversed(parts))
                        callees.add(resolve(dotted, node.func.attr))
            functions[(module, fn.name)] = (reads, callees)
    assert scanned > 20, "empty scan must fail, not pass"
    assert functions

    def reads_body(start: tuple[str, str]) -> bool:
        # A handler the scanner cannot see must fail loudly, never
        # silently classify as bodyless and demand a registry entry
        # that would block bodies the handler actually expects.
        assert start in functions, f"handler {start} not in scanned functions"
        seen: set[tuple[str, str]] = set()
        stack = [start]
        while stack:
            current = stack.pop()
            if current in seen or current not in functions:
                continue
            seen.add(current)
            reads, callees = functions[current]
            if reads:
                return True
            stack.extend(callees)
        return False

    routes_tree = ast.parse((ROOT / "server" / "http" / "routes.py").read_text(encoding="utf-8"))
    bodyless: set[tuple[str, str]] = set()
    total = 0
    for node in ast.walk(routes_tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("add_")
            and len(node.args) >= 2
        ):
            continue
        # A registration the scanner cannot read must fail loudly,
        # never silently leave a route outside the guard.
        assert isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str), (
            f"routes.py:{node.lineno}: non-literal route path"
        )
        method = node.func.attr[4:].upper()
        path = str(node.args[0].value)
        if path != "/healthz" and not path.startswith(("/ui/api/", "/v1/", "/slavik/")):
            continue
        total += 1
        assert isinstance(node.args[1], ast.Attribute) and isinstance(
            node.args[1].value, ast.Name
        ), f"routes.py:{node.lineno}: unsupported handler pattern for {method} {path}"
        handler_module = "server.http.handlers." + node.args[1].value.id
        if not reads_body((handler_module, node.args[1].attr)):
            bodyless.add((method, path))
    assert total > 100, "guard must see the route table, not an empty scan"
    assert bodyless
    return frozenset(bodyless)


def test_registry_matches_every_bodyless_route() -> None:
    """Guard the class: the closed registry names exactly the routes
    whose handlers never read a body -- a new route or a new body
    read cannot silently widen or narrow the contract."""
    from server.http.body_gate import BODYLESS_ROUTES

    assert BODYLESS_ROUTES == _actual_bodyless_routes()
