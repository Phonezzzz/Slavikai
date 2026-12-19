"""Unknown query parameters as a class (E08).

Slices eleven/seventeen canonicalised every query parameter the API
reads: canonical int/bool/enum spellings, duplicates refused.  The
honest residual was the parameter nobody reads: an unknown name was
silently ignored on every endpoint, so a typo (``?summry=1``,
``?limt=5``) silently changed the request's meaning, and a
``session_id`` on an endpoint with no session binding silently bound
nothing.

The API query contract is now closed: every API route
(``/ui/api/``, ``/v1/``, ``/slavik/``) declares the exact parameter
names its handler reads (including the transitive ``session_id``
binding), and an unknown name is a typed 400
``unknown_query_parameter`` before the handler runs -- before any
session creation or other side effect.  Document, static-asset and
health surfaces are honestly outside the class: deep links, tracking
parameters, a Cloudflare Access return and health probes must not
break, and the UI never reads ``location.search``.
"""

from __future__ import annotations

import ast
import asyncio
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


def test_unknown_query_parameter_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # A route that reads no query parameters at all.
            refused = await client.get("/ui/api/folders?bogus=1")
            assert refused.status == 400
            assert (await refused.json())["error"]["code"] == "unknown_query_parameter"

            # An empty parameter name is unknown too.
            refused_empty = await client.get("/ui/api/folders?=x")
            assert refused_empty.status == 400
            assert (await refused_empty.json())["error"]["code"] == "unknown_query_parameter"

            # A typo next to a real parameter does not silently
            # degrade to the default view.
            typo = await client.get("/ui/api/models?summry=1")
            assert typo.status == 400
            assert (await typo.json())["error"]["code"] == "unknown_query_parameter"
            known = await client.get("/ui/api/models?summary=1")
            assert known.status != 400 or (
                (await known.json())["error"]["code"] != "unknown_query_parameter"
            )

            # session_id binds only where the handler resolves a
            # session; elsewhere it must not silently bind nothing.
            unbound = await client.get("/ui/api/folders?session_id=someone")
            assert unbound.status == 400
            assert (await unbound.json())["error"]["code"] == "unknown_query_parameter"

            # Automation surfaces are closed the same way.
            automation = await client.get("/slavik/trace/abc?bogus=1")
            assert automation.status == 400
            assert (await automation.json())["error"]["code"] == "unknown_query_parameter"

            # HEAD mirrors GET.
            head = await client.head("/ui/api/folders?bogus=1")
            assert head.status == 400

            # The refusal precedes side effects: no folder created,
            # no session auto-created by the state read.
            refused_post = await client.post("/ui/api/folders?bogus=1", json={"name": "x"})
            assert refused_post.status == 400
            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []
            refused_state = await client.get("/ui/api/state?bogus=1")
            assert refused_state.status == 400
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []
        finally:
            await client.close()

    asyncio.run(run())


def test_document_health_and_unmatched_surfaces_are_not_refused() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Health probes and document deep links keep working:
            # these surfaces are outside the closed API contract.
            health = await client.get("/healthz?probe=1")
            assert health.status == 200
            index = await client.get("/?utm_source=test")
            assert index.status != 400
            static = await client.get("/ui/assets/nope.js?v=1")
            assert static.status == 404
            # No handler exists for these: the router's own refusal
            # stands, not a query-contract 400.
            unmatched = await client.get("/ui/api/no-such-route?bogus=1")
            assert unmatched.status == 404
            wrong_method = await client.delete("/ui/api/folders?bogus=1")
            assert wrong_method.status == 405
        finally:
            await client.close()

    asyncio.run(run())


_HELPERS = {
    "parse_int_query_param",
    "parse_bool_query_param",
    "parse_enum_query_param",
    "single_query_value",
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


def _actual_route_parameters() -> dict[tuple[str, str], frozenset[str]]:
    """Route -> query names its handler actually reads (transitive).

    Every query read goes through ``query_params.py`` helpers with a
    literal name (guarded by ``test_canonical_query_params``), and
    the session binding reads ``session_id`` inside
    ``_resolve_ui_session_id_for_principal``; both are recovered by
    walking the call graph, resolving re-exports through the
    ``server.http_api`` shim.
    """
    shim = _import_map(ROOT / "server" / "http_api.py")

    def resolve(module: str, name: str, depth: int = 0) -> tuple[str, str]:
        if depth <= 5 and module == "server.http_api" and name in shim:
            next_module, next_name = shim[name]
            return resolve(next_module, next_name, depth + 1)
        return (module, name)

    functions: dict[tuple[str, str], tuple[set[str], set[tuple[str, str]]]] = {}
    scanned = 0
    for path in sorted((ROOT / "server" / "http").rglob("*.py")):
        if path.name == "query_params.py":
            continue
        scanned += 1
        module = ".".join(path.with_suffix("").relative_to(ROOT).parts)
        imports = _import_map(path)
        module_imports = _module_import_map(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            params: set[str] = set()
            callees: set[tuple[str, str]] = set()
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                # Bare helper name or module-attribute form
                # (query_params.parse_int_query_param(...)): both are
                # query reads the registry must account for.
                if isinstance(node.func, ast.Name):
                    name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    name = node.func.attr
                else:
                    continue
                if name in _HELPERS:
                    # The parameter name may be positional or the
                    # name= keyword; anything non-literal fails the
                    # guard loudly instead of silently undercounting
                    # the handler reads.
                    literal: ast.expr | None = node.args[1] if len(node.args) >= 2 else None
                    if literal is None:
                        literal = next((kw.value for kw in node.keywords if kw.arg == "name"), None)
                    assert isinstance(literal, ast.Constant) and isinstance(literal.value, str), (
                        f"{path}:{node.lineno}: non-literal query parameter name"
                    )
                    params.add(literal.value)
                elif isinstance(node.func, ast.Name):
                    if name in imports:
                        callees.add(resolve(*imports[name]))
                    else:
                        callees.add((module, name))
                elif isinstance(node.func, ast.Attribute):
                    # Qualified call module.func(...): resolve the
                    # base name through the module imports so the
                    # transitive closure cannot silently stop at a
                    # helper that reads query parameters.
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
            functions[(module, fn.name)] = (params, callees)
    assert scanned > 0
    assert functions

    def closure(start: tuple[str, str]) -> frozenset[str]:
        seen: set[tuple[str, str]] = set()
        params: set[str] = set()
        stack = [start]
        while stack:
            current = stack.pop()
            if current in seen or current not in functions:
                continue
            seen.add(current)
            own, callees = functions[current]
            params |= own
            stack.extend(callees)
        return frozenset(params)

    routes_tree = ast.parse((ROOT / "server" / "http" / "routes.py").read_text(encoding="utf-8"))
    actual: dict[tuple[str, str], frozenset[str]] = {}
    for node in ast.walk(routes_tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("add_")
            and len(node.args) >= 2
        ):
            continue
        # A registration the scanner cannot read must fail loudly,
        # never silently leave an API route outside the guard.
        assert isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str), (
            f"routes.py:{node.lineno}: non-literal route path"
        )
        method = node.func.attr[4:].upper()
        path = str(node.args[0].value)
        if not path.startswith(("/ui/api/", "/v1/", "/slavik/")):
            continue
        assert isinstance(node.args[1], ast.Attribute) and isinstance(
            node.args[1].value, ast.Name
        ), f"routes.py:{node.lineno}: unsupported handler pattern for {method} {path}"
        handler_module = "server.http.handlers." + node.args[1].value.id
        actual[(method, path)] = closure((handler_module, node.args[1].attr))
    assert actual
    return actual


def test_query_registry_matches_every_api_route_and_its_reads() -> None:
    """Guard the class: the closed registry names every API route
    exactly once and allows exactly the parameters its handler
    reads -- a new route or a new query read cannot silently widen
    or narrow the contract."""
    from server.http.query_gate import QUERY_PARAMETERS

    actual = _actual_route_parameters()
    assert dict(QUERY_PARAMETERS) == actual
