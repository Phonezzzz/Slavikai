"""Conditional-request (precondition header) contract as a class (E08).

Slice 30 closed the response type nobody negotiates.  The mirror
residual is the precondition nobody evaluates: of the 111 machine
routes (``/ui/api/``, ``/v1/``, ``/slavik/``, ``/healthz``) only
three read ``If-Match`` as an application-level compare-and-swap
(personal settings, session security, delete-last-message), and
``If-None-Match`` / ``If-Modified-Since`` / ``If-Unmodified-Since``
are read nowhere in ``server/``; ``If-Range`` is evaluated only on
the three download routes, against the strong ``ETag`` the one
download helper emits (the validator slice), and no route emits
``Last-Modified``.  Machine responses are ``no-store``, so apart
from the download validator there is nothing a client could
revalidate against.  A client that declared a precondition (``If-Match`` on an
ordinary mutation, ``If-None-Match: *`` on a create,
``If-Unmodified-Since`` on a write) therefore got unconditional
execution: the mutation had already run while the client believed
the server had checked its condition.  Duplicate ``If-Match`` on a
CAS route silently kept the first value, and the installation
branch of ``POST /ui/api/settings`` ignored ``If-Match`` entirely.

The contract is closed by registry (``server/http/conditional_gate.py``):
the three CAS routes keep their exact existing ``If-Match``
semantics (428 when required and absent, their own 400/409 codes),
and every other declared precondition on a matched machine route --
the three headers nobody evaluates anywhere, ``If-Range`` on a
non-download route, ``If-Match`` on a non-CAS route, a duplicate
``If-Match`` on a CAS route, and
``If-Match`` on the installation branch of settings -- is a typed
400 ``unsupported_conditional_request`` before the handler runs,
hence before any side effect.  ``Range`` alone is honestly outside
the refusal: RFC 9110 lets a server ignore it, and a download
resume that receives the full 200 keeps working; ``If-Range`` is
evaluated on the download routes against their strong ``ETag``
and refused everywhere else, where no validator is emitted.
Document and static surfaces are outside the class (the static
file response evaluates conditions itself), and unmatched paths
keep the router's 404/405.

Auth, effects-disabled, unknown-query, unexpected-body and Accept
refusals keep precedence: the gate sits after them in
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
CODE = "unsupported_conditional_request"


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


def test_unevaluated_precondition_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # If-Match on an ordinary mutation: refused, nothing created,
            # and the declared value is never echoed back.
            refused = await client.post(
                "/ui/api/sessions", headers={"If-Match": '"secret-token-xyz"'}
            )
            assert refused.status == 400
            body = await refused.json()
            assert body["error"]["code"] == CODE
            assert "secret-token-xyz" not in body["error"]["message"]
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            # The four headers nobody evaluates, across surfaces.
            for path, headers in (
                ("/ui/api/folders", {"If-None-Match": "*"}),
                ("/healthz", {"If-Modified-Since": "Wed, 01 Jan 2025 00:00:00 GMT"}),
                ("/v1/models", {"If-Unmodified-Since": "Wed, 01 Jan 2025 00:00:00 GMT"}),
                ("/ui/api/folders", {"If-Range": '"abc"', "Range": "bytes=0-1"}),
                ("/ui/api/folders", {"if-none-match": '"abc"'}),
            ):
                resp = await client.get(path, headers=headers)
                assert resp.status == 400, (path, headers, resp.status)
                assert (await resp.json())["error"]["code"] == CODE

            # HEAD mirrors GET.
            head = await client.head("/ui/api/folders", headers={"If-None-Match": "*"})
            assert head.status == 400

            # A download route is closed the same way.
            download = await client.get(
                "/ui/api/settings/chats/export", headers={"If-Modified-Since": "x"}
            )
            assert download.status == 400
            assert (await download.json())["error"]["code"] == CODE
        finally:
            await client.close()

    asyncio.run(run())


def test_range_alone_and_no_precondition_keep_working() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (await client.get("/ui/api/folders")).status == 200
            # Range is ignored, not refused (RFC 9110 MAY-ignore):
            # the full representation answers, as before.
            ranged = await client.get("/ui/api/folders", headers={"Range": "bytes=0-1"})
            assert ranged.status == 200
            assert "Content-Range" not in ranged.headers
        finally:
            await client.close()

    asyncio.run(run())


def test_cas_routes_keep_their_if_match_semantics() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Personal settings: absent If-Match is still the handler's
            # 428, a wrong one its 409 -- the gate passes a single
            # If-Match through untouched.
            missing = await client.post("/ui/api/settings", json={"appearance": {"theme": "oled"}})
            assert missing.status == 428
            assert (await missing.json())["error"]["code"] == ("preferences_precondition_required")
            wrong = await client.post(
                "/ui/api/settings",
                json={"appearance": {"theme": "oled"}},
                headers={"If-Match": "not-the-etag"},
            )
            assert wrong.status == 409
            assert (await wrong.json())["error"]["code"] == "preferences_conflict"

            # Installation branch: If-Match conditions nothing there,
            # so it is refused instead of silently ignored; without
            # it the branch keeps its own refusal.
            installation = await client.post(
                "/ui/api/settings",
                json={"context_budget_snapshot": {}},
                headers={"If-Match": '"abc"'},
            )
            assert installation.status == 400
            assert (await installation.json())["error"]["code"] == CODE
            plain = await client.post("/ui/api/settings", json={"context_budget_snapshot": {}})
            assert plain.status == 400
            assert (await plain.json())["error"]["code"] == "context_budget_read_only"

            # Session security: 428 absent, handler 400 malformed.
            security_missing = await client.post("/ui/api/session/security", json={})
            assert security_missing.status == 428
            security_bad = await client.post(
                "/ui/api/session/security", json={}, headers={"If-Match": "nope"}
            )
            assert security_bad.status == 400
            assert (await security_bad.json())["error"]["code"] == (
                "invalid_session_security_precondition"
            )

            # Delete-last: a single If-Match reaches the handler
            # (unknown session answers its own 404).
            delete_last = await client.delete(
                "/ui/api/sessions/nope/messages/last",
                headers={"If-Match": "message-1"},
            )
            assert delete_last.status == 404
            assert (await delete_last.json())["error"]["code"] == "session_not_found"

            # Duplicate If-Match on a CAS route: the second value was
            # silently dropped before; now the declaration is refused.
            for method, path, payload in (
                ("POST", "/ui/api/settings", {"appearance": {"theme": "oled"}}),
                ("POST", "/ui/api/session/security", {}),
                ("DELETE", "/ui/api/sessions/nope/messages/last", None),
            ):
                status, payload_body = await _raw_request(
                    client,
                    method,
                    path,
                    ['If-Match: "a"', 'If-Match: "b"'],
                    payload,
                )
                assert status == 400, (path, status)
                assert payload_body["error"]["code"] == CODE

            # Another precondition next to a valid CAS If-Match is
            # still refused: only If-Match is evaluated there.
            mixed = await client.post(
                "/ui/api/session/security",
                json={},
                headers={"If-Match": '"' + "a" * 32 + '"', "If-None-Match": "*"},
            )
            assert mixed.status == 400
            assert (await mixed.json())["error"]["code"] == CODE
        finally:
            await client.close()

    asyncio.run(run())


def test_precedence_and_outside_the_class() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Unknown-query, unexpected-body and Accept refusals stand.
            both = await client.get("/ui/api/folders?bogus=1", headers={"If-None-Match": "*"})
            assert both.status == 400
            assert (await both.json())["error"]["code"] == "unknown_query_parameter"
            body = await client.post(
                "/ui/api/sessions",
                json={"title": "x"},
                headers={"If-Match": '"a"'},
            )
            assert body.status == 400
            assert (await body.json())["error"]["code"] == "unexpected_body"
            accept = await client.get(
                "/ui/api/folders",
                headers={"Accept": "text/csv", "If-None-Match": "*"},
            )
            assert accept.status == 406
            assert (await accept.json())["error"]["code"] == "not_acceptable"

            # No handler exists: the router's refusal stands.
            unmatched = await client.get("/ui/api/no-such-route", headers={"If-None-Match": "*"})
            assert unmatched.status == 404
            wrong_method = await client.delete("/ui/api/folders", headers={"If-None-Match": "*"})
            assert wrong_method.status == 405

            # The document surface is outside the class.
            index = await client.get("/", headers={"If-Modified-Since": "x"})
            assert index.status != 400 or (await index.json())["error"]["code"] != CODE
        finally:
            await client.close()

        # Auth precedence: unauthenticated learns nothing.
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="secret", browser_auth_mode="token"),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            refused = await client.get("/ui/api/folders", headers={"If-None-Match": "*"})
            assert refused.status == 401
        finally:
            await client.close()

    asyncio.run(run())


def test_refusal_counted_by_surface_and_reason_only() -> None:
    async def run() -> None:
        from server.metrics import metrics_snapshot

        def series(snapshot: dict) -> dict[tuple[str, str], int]:  # type: ignore[type-arg]
            return {
                (item["labels"]["surface"], item["labels"]["reason"]): item["value"]
                for item in snapshot["metrics"]["conditional_request_denials_total"]
            }

        before = series(metrics_snapshot())
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (
                await client.get("/ui/api/folders", headers={"If-None-Match": "*"})
            ).status == 400
            assert (await client.get("/v1/models", headers={"If-Match": '"a"'})).status == 400
            assert (await client.get("/healthz", headers={"If-Modified-Since": "x"})).status == 400
            duplicate_status, _ = await _raw_request(
                client,
                "POST",
                "/ui/api/session/security",
                ['If-Match: "a"', 'If-Match: "b"'],
                {},
            )
            assert duplicate_status == 400
        finally:
            await client.close()
        after = series(metrics_snapshot())
        assert after[("ui_api", "unsupported_precondition")] == (
            before[("ui_api", "unsupported_precondition")] + 1
        )
        assert after[("automation", "unsupported_precondition")] == (
            before[("automation", "unsupported_precondition")] + 1
        )
        assert after[("health", "unsupported_precondition")] == (
            before[("health", "unsupported_precondition")] + 1
        )
        assert after[("ui_api", "duplicate_if_match")] == (
            before[("ui_api", "duplicate_if_match")] + 1
        )

    asyncio.run(run())


def test_registry_matches_the_actual_conditional_reads() -> None:
    """Guard: the CAS registry cannot silently go stale.

    Every string literal in ``server/`` naming a precondition
    header (or a validator response header) sits at a known site:
    the gate itself, the three CAS handlers reading ``If-Match``,
    and the one ``ETag`` emission.  A new conditional read, a new
    validator, or a ``Last-Modified`` anywhere fails here until
    the registry and this contract name it.  An empty scan fails
    too: a guard that scanned nothing proves nothing.  The
    registry routes must also exist in the actual route table.
    """
    from server.http.conditional_gate import IF_MATCH_ROUTES, IF_RANGE_ROUTES

    assert set(IF_MATCH_ROUTES) == {
        ("POST", "/ui/api/settings"),
        ("POST", "/ui/api/session/security"),
        ("DELETE", "/ui/api/sessions/{session_id}/messages/last"),
    }
    assert set(IF_RANGE_ROUTES) == {
        ("GET", "/ui/api/sessions/{session_id}/files/download"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/download-all"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download"),
    }

    names = {
        "if-match",
        "if-none-match",
        "if-modified-since",
        "if-unmodified-since",
        "if-range",
        "etag",
        "last-modified",
    }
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
        ("server/http/conditional_gate.py", "if-match"),
        ("server/http/conditional_gate.py", "if-none-match"),
        ("server/http/conditional_gate.py", "if-modified-since"),
        ("server/http/conditional_gate.py", "if-unmodified-since"),
        ("server/http/conditional_gate.py", "if-range"),
        ("server/http/handlers/sessions.py", "if-match"),
        ("server/http/handlers/settings.py", "if-match"),
        ("server/http/handlers/workspace.py", "if-match"),
        ("server/http/handlers/workspace.py", "etag"),
        ("server/http/common/responses.py", "if-range"),
        ("server/http/common/responses.py", "etag"),
    }

    # Registry routes exist in the real route table, and the
    # machine inventory the gate closes by default is non-empty.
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
    assert set(IF_MATCH_ROUTES) <= machine
    assert set(IF_RANGE_ROUTES) <= machine
