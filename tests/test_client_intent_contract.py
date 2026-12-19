"""Declared client-intent (Prefer / Expect / only-if-cached) contract (E08).

Slice 31 closed the precondition nobody evaluates.  The mirror
residual is the declared processing intent nobody evaluates:
``Prefer``, ``Expect`` and the request ``Cache-Control`` are read
nowhere in ``server/`` (``Cache-Control`` is only ever emitted as
``no-store``), and no route ever emits ``Preference-Applied``.  A
client that declared ``Prefer: return=minimal``, ``wait=N``,
``handling=strict`` or ``respond-async`` therefore got synchronous
full execution and the full representation while believing the
server had applied its preference; an ``Expect`` other than
``100-continue`` was refused by the aiohttp transport before auth
with a bare ``text/plain`` 417 that echoed the declared value back;
and ``Cache-Control: only-if-cached`` silently got a fresh
origin response although this API keeps no cache and RFC 9111
requires 504.

The contract is closed by registry
(``server/http/client_intent_gate.py``): no machine route evaluates
a preference, so any ``Prefer`` on a matched machine route is a
typed 400 ``unsupported_preference`` before the handler runs, hence
before any side effect; an ``Expect`` that is not exactly one
``100-continue`` is a typed 417 ``expectation_failed``; and
``only-if-cached`` is a typed 504 ``only_if_cached_unsatisfied``.
Refusing ``Prefer`` outright is stricter than RFC 7240's advisory
model, deliberately, the same stance as the conditional slice: a
declared intent this API does not evaluate is an explicit refusal,
never a silent divergence between what the client asked and what
ran.

Honestly outside the refusal: ``Expect: 100-continue`` itself (the
aiohttp transport answers it when the handler reads the body), the
other request ``Cache-Control`` directives (``no-cache``,
``no-store``, ``max-age`` and friends are already satisfied --
machine responses are fresh and ``no-store``, and browser fetch
cache modes must keep working), and the headers browsers send on
their own (``Accept-Language``, ``Priority``).  Document and
static-asset surfaces are outside the class, and unmatched paths
keep the router's 404/405.

Auth, effects-disabled, unknown-query, unexpected-body, Accept and
conditional refusals keep precedence: the gate sits after them in
``create_app``, so an unauthenticated caller still gets the same
401 and learns nothing about the contract.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import DummyAgent

ROOT = Path(__file__).resolve().parent.parent
PREFER_CODE = "unsupported_preference"
EXPECT_CODE = "expectation_failed"
CACHED_CODE = "only_if_cached_unsatisfied"


def _local_bypass_app():  # type: ignore[no-untyped-def]
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


async def _raw_request(client, method, path, header_lines, payload=None):  # type: ignore[no-untyped-def]
    """One raw HTTP request: the aiohttp test client merges
    duplicate header lines into one value, so a duplicate
    declaration can only be proven at the transport level."""
    port = client.server.port
    body = b"" if payload is None else json.dumps(payload).encode()
    lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Origin: http://127.0.0.1:{port}",
        *header_lines,
    ]
    if payload is not None:
        lines.append("Content-Type: application/json")
    lines += [f"Content-Length: {len(body)}", "Connection: close", "", ""]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write("\r\n".join(lines).encode() + body)
    await writer.drain()
    data = (await reader.read()).decode(errors="replace")
    writer.close()
    status = int(data.split(" ", 2)[1])
    return status, json.loads(data.split("\r\n\r\n", 1)[1])


def test_unevaluated_preference_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Prefer on an ordinary mutation: refused, nothing
            # created, and the declared value is never echoed back.
            refused = await client.post(
                "/ui/api/sessions",
                headers={"Prefer": "return=minimal, handling=strict-secret-xyz"},
            )
            assert refused.status == 400
            body = await refused.json()
            assert body["error"]["code"] == PREFER_CODE
            assert "strict-secret-xyz" not in body["error"]["message"]
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            # Every preference shape, across surfaces.
            for path, headers in (
                ("/ui/api/folders", {"Prefer": "wait=5"}),
                ("/healthz", {"Prefer": "respond-async"}),
                ("/v1/models", {"Prefer": "return=representation"}),
                ("/ui/api/folders", {"prefer": "handling=lenient"}),
                ("/ui/api/folders", {"Prefer": ""}),
            ):
                resp = await client.get(path, headers=headers)
                assert resp.status == 400, (path, headers, resp.status)
                assert (await resp.json())["error"]["code"] == PREFER_CODE

            # HEAD mirrors GET.
            head = await client.head("/ui/api/folders", headers={"Prefer": "wait=5"})
            assert head.status == 400

            # A download route is closed the same way.
            download = await client.get(
                "/ui/api/settings/chats/export", headers={"Prefer": "wait=5"}
            )
            assert download.status == 400
            assert (await download.json())["error"]["code"] == PREFER_CODE

            # Duplicate Prefer lines are one declaration too many:
            # still refused, proven at the transport level.
            status, payload_body = await _raw_request(
                client,
                "GET",
                "/ui/api/folders",
                ["Prefer: wait=5", "Prefer: return=minimal"],
            )
            assert status == 400
            assert payload_body["error"]["code"] == PREFER_CODE
        finally:
            await client.close()

    asyncio.run(run())


def test_unsupported_expectation_is_417_and_100_continue_works() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Any expectation but 100-continue: RFC 9110 requires
            # 417, and the mutation must not have run.
            refused = await client.post("/ui/api/sessions", headers={"Expect": "magic-secret-xyz"})
            assert refused.status == 417
            body = await refused.json()
            assert body["error"]["code"] == EXPECT_CODE
            assert "magic-secret-xyz" not in body["error"]["message"]
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            for path, headers in (
                ("/ui/api/folders", {"Expect": "100-continue, magic"}),
                ("/healthz", {"Expect": "magic"}),
                ("/v1/models", {"expect": "100-Continue-please"}),
                ("/ui/api/folders", {"Expect": ""}),
            ):
                resp = await client.get(path, headers=headers)
                assert resp.status == 417, (path, headers, resp.status)
                assert (await resp.json())["error"]["code"] == EXPECT_CODE

            # Duplicate Expect lines, even of 100-continue, are not
            # exactly one expectation.
            status, payload_body = await _raw_request(
                client,
                "GET",
                "/ui/api/folders",
                ["Expect: 100-continue", "Expect: 100-continue"],
            )
            assert status == 417
            assert payload_body["error"]["code"] == EXPECT_CODE

            # Exactly one 100-continue (any case, optional
            # whitespace) is the transport's contract and passes.
            for value in ("100-continue", "100-Continue", " 100-continue "):
                resp = await client.get("/ui/api/folders", headers={"Expect": value})
                assert resp.status == 200, (value, resp.status)
        finally:
            await client.close()

    asyncio.run(run())


def test_only_if_cached_is_504_and_other_directives_pass() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # No cache exists here, so only-if-cached cannot be
            # satisfied: RFC 9111 requires 504, before the handler.
            refused = await client.post(
                "/ui/api/sessions", headers={"Cache-Control": "only-if-cached"}
            )
            assert refused.status == 504
            body = await refused.json()
            assert body["error"]["code"] == CACHED_CODE
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            for path, headers in (
                ("/healthz", {"Cache-Control": "only-if-cached"}),
                ("/v1/models", {"Cache-Control": "max-age=0, only-if-cached"}),
                ("/ui/api/folders", {"cache-control": "ONLY-IF-CACHED"}),
            ):
                resp = await client.get(path, headers=headers)
                assert resp.status == 504, (path, headers, resp.status)
                assert (await resp.json())["error"]["code"] == CACHED_CODE

            # Duplicate Cache-Control lines are one directive list.
            status, payload_body = await _raw_request(
                client,
                "GET",
                "/ui/api/folders",
                ["Cache-Control: no-cache", "Cache-Control: only-if-cached"],
            )
            assert status == 504
            assert payload_body["error"]["code"] == CACHED_CODE

            # The remaining directives are already satisfied --
            # responses are fresh and no-store -- and browser fetch
            # cache modes send exactly these.
            for value in (
                "no-cache",
                "no-store",
                "max-age=0",
                "no-cache, no-store, max-age=0",
                "max-stale",
                "min-fresh=60",
            ):
                resp = await client.get("/ui/api/folders", headers={"Cache-Control": value})
                assert resp.status == 200, (value, resp.status)
            pragma = await client.get("/ui/api/folders", headers={"Pragma": "no-cache"})
            assert pragma.status == 200

            # A comma inside a quoted-string value is value text,
            # not a directive separator: only-if-cached named only
            # inside quotes declares nothing, escaped quotes
            # included, while a real directive after a quoted
            # extension is still refused.
            for value, expected in (
                ('extension="a,only-if-cached,b"', 200),
                ('extension="a\\",only-if-cached"', 200),
                ('extension="a,b", only-if-cached', 504),
            ):
                resp = await client.get("/ui/api/folders", headers={"Cache-Control": value})
                assert resp.status == expected, (value, resp.status)
        finally:
            await client.close()

    asyncio.run(run())


def test_no_declared_intent_and_browser_headers_keep_working() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (await client.get("/ui/api/folders")).status == 200
            # Headers browsers send on their own are outside the
            # refusal: refusing them would break the UI itself.
            browser = await client.get(
                "/ui/api/folders",
                headers={"Accept-Language": "ru,en;q=0.9", "Priority": "u=1, i"},
            )
            assert browser.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_precedence_and_outside_the_class() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Unknown-query, unexpected-body, Accept and conditional
            # refusals stand.
            both = await client.get("/ui/api/folders?bogus=1", headers={"Prefer": "wait=5"})
            assert both.status == 400
            assert (await both.json())["error"]["code"] == "unknown_query_parameter"
            body = await client.post(
                "/ui/api/sessions",
                json={"title": "x"},
                headers={"Prefer": "return=minimal"},
            )
            assert body.status == 400
            assert (await body.json())["error"]["code"] == "unexpected_body"
            accept = await client.get(
                "/ui/api/folders",
                headers={"Accept": "text/csv", "Prefer": "wait=5"},
            )
            assert accept.status == 406
            assert (await accept.json())["error"]["code"] == "not_acceptable"
            conditional = await client.get(
                "/ui/api/folders",
                headers={"If-None-Match": "*", "Prefer": "wait=5"},
            )
            assert conditional.status == 400
            assert (await conditional.json())["error"]["code"] == (
                "unsupported_conditional_request"
            )

            # No handler exists: the router's refusal stands.
            unmatched = await client.get("/ui/api/no-such-route", headers={"Prefer": "wait=5"})
            assert unmatched.status == 404
            wrong_method = await client.delete("/ui/api/folders", headers={"Prefer": "wait=5"})
            assert wrong_method.status == 405

            # The same for Expect: the transport's pre-auth 417 must
            # not pre-empt the router's typed 404/405 on machine
            # paths, respelled ones included.
            unmatched_expect = await client.get(
                "/ui/api/no-such-route", headers={"Expect": "magic"}
            )
            assert unmatched_expect.status == 404
            assert (await unmatched_expect.json())["error"]["code"] == "not_found"
            wrong_expect = await client.delete("/ui/api/folders", headers={"Expect": "magic"})
            assert wrong_expect.status == 405
            respelled = await client.get("/ui//api/folders", headers={"Expect": "magic"})
            assert respelled.status == 404

            # The document surface is outside the class.
            index = await client.get("/", headers={"Prefer": "wait=5"})
            assert index.status != 400 or (await index.json())["error"]["code"] != PREFER_CODE
        finally:
            await client.close()

        # Auth precedence: unauthenticated learns nothing.
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="secret-token", browser_auth_mode="token"),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            refused = await client.get("/ui/api/folders", headers={"Prefer": "wait=5"})
            assert refused.status == 401
            # Expect too: no pre-auth transport 417, no echo.
            refused_expect = await client.get(
                "/ui/api/folders", headers={"Expect": "magic-secret-xyz"}
            )
            assert refused_expect.status == 401
            assert "magic-secret-xyz" not in await refused_expect.text()
        finally:
            await client.close()

    asyncio.run(run())


def test_refusal_counted_by_surface_and_reason_only() -> None:
    async def run() -> None:
        from server.metrics import metrics_snapshot

        def series(snapshot: dict) -> dict[tuple[str, str], int]:  # type: ignore[type-arg]
            return {
                (item["labels"]["surface"], item["labels"]["reason"]): item["value"]
                for item in snapshot["metrics"]["client_intent_denials_total"]
            }

        before = series(metrics_snapshot())
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (await client.get("/ui/api/folders", headers={"Prefer": "wait=5"})).status == 400
            assert (await client.get("/v1/models", headers={"Expect": "magic"})).status == 417
            assert (
                await client.get("/healthz", headers={"Cache-Control": "only-if-cached"})
            ).status == 504
        finally:
            await client.close()
        after = series(metrics_snapshot())
        assert after[("ui_api", "unsupported_preference")] == (
            before[("ui_api", "unsupported_preference")] + 1
        )
        assert after[("automation", "unsupported_expectation")] == (
            before[("automation", "unsupported_expectation")] + 1
        )
        assert after[("health", "only_if_cached")] == (before[("health", "only_if_cached")] + 1)

    asyncio.run(run())


def test_registry_matches_the_actual_client_intent_reads() -> None:
    """Guard: the closed registry cannot silently go stale.

    Every string literal in ``server/`` naming a declared-intent
    header (or the ``Preference-Applied`` response header, or the
    ``only-if-cached`` directive) sits at a known site: the gate
    itself.  A new preference/expectation read or a
    ``Preference-Applied`` emission anywhere fails here until the
    registry and this contract name it.  An empty scan fails too:
    a guard that scanned nothing proves nothing.  The machine
    inventory the gate closes by default must also be non-empty.
    """
    names = {"prefer", "expect", "preference-applied", "only-if-cached"}
    sites: set[tuple[str, str]] = set()
    scanned = 0
    for path in sorted((ROOT / "server").rglob("*.py")):
        scanned += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.lower() in names
            ):
                sites.add((str(path.relative_to(ROOT)), node.value.lower()))
    assert scanned > 0
    assert sites == {
        ("server/http/client_intent_gate.py", "prefer"),
        ("server/http/client_intent_gate.py", "expect"),
        ("server/http/client_intent_gate.py", "only-if-cached"),
    }

    routes_tree = ast.parse((ROOT / "server/http/routes.py").read_text(encoding="utf-8"))
    machine: set[tuple[str, str]] = set()
    for node in ast.walk(routes_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("add_")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            canonical = node.args[0].value
            if canonical == "/healthz" or canonical.startswith(("/ui/api/", "/v1/", "/slavik/")):
                machine.add((node.func.attr[4:].upper(), canonical))
    assert machine
