"""Accept response-negotiation contract as a class (E08).

Slice 29 closed the request body nobody reads.  The mirror residual
was the response type nobody negotiated: ``Accept`` was read nowhere
in ``server/``, so a client that declared only ``text/csv`` (or
``application/json;q=0``) silently received JSON -- and a POST
mutation had already run before the client learned the answer was
in a representation it does not accept.  SSE routes likewise handed
``text/event-stream`` to a client that asked only for JSON, and TTS
handed ``audio/*`` to a client that asked only for JSON.

The successful representations are a closed registry
(``server/http/accept_gate.py``): every machine route (``/ui/api/``,
``/v1/``, ``/slavik/``) plus ``/healthz`` answers
``application/json;charset=utf-8``, except the two SSE streams
(``text/event-stream``), TTS (``audio/mp3`` / ``audio/wav``) and
the three downloads whose type follows the file.  A fixed
representation the client's ``Accept`` excludes is refused with a
typed 406 ``not_acceptable`` before the handler runs -- before any
side effect; a variable download type is judged on the actual
response, and a successful response outside ``Accept`` is replaced
by the same 406.  Handler errors are never replaced: the typed
error JSON is the only channel that can explain a refusal, 406
included.  A malformed ``Accept`` (bad media range, bad ``q``,
contradictory duplicate range) is a typed 400 ``invalid_accept``;
an empty ``Accept`` accepts nothing and is a 406.  Absent
``Accept``, ``*/*`` and the browser's own fetch / EventSource /
download-navigation values keep working exactly as before.
Document and static surfaces are outside the class, and unmatched
paths keep the router's 404/405.

Auth, effects-disabled, unknown-query and unexpected-body refusals
keep precedence: the gate sits after them in ``create_app``, so an
unauthenticated caller still gets the same 401 and learns nothing
about the contract.

The mirror residual is the response coding: ``Accept-Encoding``
was read nowhere and no machine route compresses, so a client that
excluded the identity coding (``identity;q=0`` or ``*;q=0`` without
a more specific identity entry) silently received identity anyway.
The same gate now refuses an excluded identity with the typed 406
before the handler runs and a malformed ``Accept-Encoding`` with
the typed 400; the browser spellings keep working, gated responses
carry ``Vary: Accept-Encoding`` beside ``Vary: Accept``, and a
guard keeps the no-compression premise honest.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.http_contract_ast import is_catalog_upstream_encoding_read
from tests.ui_api.fakes import DummyAgent

ROOT = Path(__file__).resolve().parent.parent


def _local_bypass_app():  # type: ignore[no-untyped-def]
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


def test_excluded_json_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            refused = await client.get("/ui/api/folders", headers={"Accept": "text/csv"})
            assert refused.status == 406
            body = await refused.json()
            assert body["error"]["code"] == "not_acceptable"
            assert "text/csv" not in body["error"]["message"]
            assert "Accept" in refused.headers.get("Vary", "")

            # A POST mutation must not run for a client that cannot
            # accept the answer.
            refused_post = await client.post("/ui/api/sessions", headers={"Accept": "text/html"})
            assert refused_post.status == 406
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            # Automation and health surfaces are closed the same way.
            assert (await client.get("/v1/models", headers={"Accept": "text/plain"})).status == 406
            assert (await client.get("/healthz", headers={"Accept": "text/plain"})).status == 406

            # HEAD mirrors GET.
            head = await client.head("/ui/api/folders", headers={"Accept": "text/csv"})
            assert head.status == 406
        finally:
            await client.close()

    asyncio.run(run())


def test_acceptable_json_spellings_keep_working() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # No Accept header at all: any type is acceptable.
            assert (await client.get("/ui/api/folders")).status == 200
            for accept in (
                "*/*",
                "application/*",
                "application/json",
                "Application/JSON",
                "application/json; charset=utf-8",
                'application/json;charset="UTF-8"',
                "text/html, application/json;q=0.9, */*;q=0.8",
                # The browser download-navigation shape.
                "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                # Accept extensions after q do not narrow the range.
                "application/json;q=0.9;level=1",
                # HTAB is legal qdtext inside a quoted string.
                'application/json;q=0.9;note="a\tb"',
                # Empty list elements are ignored by the list rule.
                "application/json,,",
            ):
                resp = await client.get("/ui/api/folders", headers={"Accept": accept})
                assert resp.status == 200, accept
                assert "Accept" in resp.headers.get("Vary", ""), accept
        finally:
            await client.close()

    asyncio.run(run())


def test_specificity_and_q_zero_exclude() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for accept in (
                # The exact range excludes what the wildcard allows.
                "application/json;q=0, */*;q=0.5",
                "application/*;q=0, */*",
                # A parameter the representation does not carry.
                "application/json; charset=iso-8859-1",
                "application/json; version=1",
                # A vendor type the endpoint never produces.
                "application/vnd.api+json",
                # Empty Accept accepts nothing.
                "",
                ",",
            ):
                resp = await client.get("/ui/api/folders", headers={"Accept": accept})
                assert resp.status == 406, accept
            # The exact range rescues what the wildcard excludes.
            rescued = await client.get(
                "/ui/api/folders",
                headers={"Accept": "*/*;q=0, application/json"},
            )
            assert rescued.status == 200
            # A parameterised exact range beats the bare exact range.
            param = await client.get(
                "/ui/api/folders",
                headers={"Accept": "application/json;q=0, application/json;charset=utf-8;q=0.5"},
            )
            assert param.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_malformed_accept_is_a_typed_400() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for accept in (
                "garbage",
                "*/json",
                "application/",
                "application/json;q=2",
                "application/json;q=abc",
                "application/json;q=0.1234",
                "application/json;q",
                "application/json; charset",
                # Contradictory duplicate range.
                "application/json, application/json;q=0.5",
                "application/json;q=0.5;q=0.6",
                # Duplicate parameter across the q boundary, and
                # duplicated accept extension.
                "application/json;charset=utf-8;q=1;charset=utf-8",
                "application/json;q=1;level=1;level=2",
            ):
                resp = await client.get("/ui/api/folders", headers={"Accept": accept})
                assert resp.status == 400, accept
                body = await resp.json()
                assert body["error"]["code"] == "invalid_accept", accept
                assert accept not in body["error"]["message"], accept
        finally:
            await client.close()

    asyncio.run(run())


def test_special_representations_are_negotiated() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # SSE: JSON-only client is refused before the stream.
            created = await client.post("/ui/api/sessions")
            session_id = (await created.json())["session"]["session_id"]
            refused = await client.get(
                f"/ui/api/chat/events/{session_id}",
                headers={"Accept": "application/json"},
            )
            assert refused.status == 406
            assert (await refused.json())["error"]["code"] == "not_acceptable"
            # The EventSource spelling passes the gate and streams.
            stream = await client.get(
                f"/ui/api/chat/events/{session_id}",
                headers={"Accept": "text/event-stream"},
                timeout=5,
            )
            assert stream.status == 200
            assert stream.headers.get("Content-Type") == "text/event-stream"
            assert "Accept" in stream.headers.get("Vary", "")
            stream.close()

            # TTS: JSON-only client is refused before synthesis.
            tts = await client.post(
                "/ui/api/tts/speak",
                json={"text": "hello"},
                headers={"Accept": "application/json"},
            )
            assert tts.status == 406
            assert (await tts.json())["error"]["code"] == "not_acceptable"
            # An audio client passes the gate; whatever the handler
            # then decides (typed error JSON here), it is not a 406.
            tts_audio = await client.post(
                "/ui/api/tts/speak",
                json={"text": "hello"},
                headers={"Accept": "audio/*"},
            )
            assert tts_audio.status != 406
        finally:
            await client.close()

    asyncio.run(run())


def test_variable_download_type_is_judged_on_the_response() -> None:
    async def run() -> None:
        from server.http.accept_gate import accept_middleware

        async def download(_request: web.Request) -> web.Response:
            return web.Response(body=b"plain", content_type="text/plain")

        async def missing(_request: web.Request) -> web.Response:
            return web.json_response({"error": {}}, status=404)

        app = web.Application(middlewares=[accept_middleware])
        app.router.add_get(
            "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download",
            download,
        )
        app.router.add_get("/ui/api/folders", missing)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            path = "/ui/api/sessions/s1/artifacts/a1/download"
            refused = await client.get(path, headers={"Accept": "application/zip"})
            assert refused.status == 406
            assert (await refused.json())["error"]["code"] == "not_acceptable"
            ok = await client.get(path, headers={"Accept": "text/plain"})
            assert ok.status == 200
            assert await ok.read() == b"plain"
            # Handler errors are never replaced by a 406.
            error = await client.get("/ui/api/folders", headers={"Accept": "application/json"})
            assert error.status == 404
        finally:
            await client.close()

    asyncio.run(run())


def test_precedence_and_outside_the_class() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Unknown-query and unexpected-body refusals stand.
            both = await client.get("/ui/api/folders?bogus=1", headers={"Accept": "text/csv"})
            assert both.status == 400
            assert (await both.json())["error"]["code"] == "unknown_query_parameter"
            body = await client.post(
                "/ui/api/sessions",
                json={"title": "x"},
                headers={"Accept": "text/csv"},
            )
            assert body.status == 400
            assert (await body.json())["error"]["code"] == "unexpected_body"

            # No handler exists: the router's refusal stands.
            unmatched = await client.get("/ui/api/no-such-route", headers={"Accept": "text/csv"})
            assert unmatched.status == 404
            wrong_method = await client.delete("/ui/api/folders", headers={"Accept": "text/csv"})
            assert wrong_method.status == 405

            # The document surface is outside the class.
            index = await client.get("/", headers={"Accept": "application/json"})
            assert index.status != 406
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
            refused = await client.get("/ui/api/folders", headers={"Accept": "text/csv"})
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
                for item in snapshot["metrics"]["accept_denials_total"]
            }

        before = series(metrics_snapshot())
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (
                await client.get("/ui/api/folders", headers={"Accept": "text/csv"})
            ).status == 406
            assert (await client.get("/v1/models", headers={"Accept": "garbage"})).status == 400
            assert (await client.get("/healthz", headers={"Accept": "text/csv"})).status == 406
        finally:
            await client.close()
        after = series(metrics_snapshot())
        assert after[("ui_api", "not_acceptable")] == (before[("ui_api", "not_acceptable")] + 1)
        assert after[("automation", "invalid_accept")] == (
            before[("automation", "invalid_accept")] + 1
        )
        assert after[("health", "not_acceptable")] == (before[("health", "not_acceptable")] + 1)

    asyncio.run(run())


def test_registry_matches_the_actual_response_constructions() -> None:
    """Guard: the JSON default cannot silently go stale.

    Every response construction in ``server/`` is either the single
    JSON helper or one of the known special sites behind the six
    registry routes (2 SSE, TTS, 3 downloads, the document index).
    A new handler answering anything else -- or a new special site
    -- fails here until the registry names its representation.  An
    scan fails too.  The one known literal is the request-side
    Content-Encoding gate judging the declared body coding; it
    sets no response header.
    nothing.
    """
    from server.http.accept_gate import SPECIAL_RESPONSE_TYPES

    assert set(SPECIAL_RESPONSE_TYPES) == {
        ("GET", "/ui/api/terminal/stream"),
        ("GET", "/ui/api/chat/events/{session_id}"),
        ("POST", "/ui/api/tts/speak"),
        ("GET", "/ui/api/sessions/{session_id}/files/download"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/download-all"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download"),
    }

    constructions: set[tuple[str, str, str]] = set()
    scanned = 0
    for path in sorted((ROOT / "server").rglob("*.py")):
        scanned += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "web"
                    and func.attr in {"Response", "StreamResponse", "FileResponse", "json_response"}
                ):
                    constructions.add(
                        (
                            str(path.relative_to(ROOT)),
                            fn.name,
                            func.attr,
                        )
                    )
    assert scanned > 0
    assert constructions == {
        ("server/http/common/responses.py", "json_response", "json_response"),
        ("server/http/handlers/events.py", "_handle_ui_events_stream", "StreamResponse"),
        ("server/http/handlers/terminal.py", "handle_ui_terminal_stream", "StreamResponse"),
        ("server/http/handlers/settings.py", "handle_ui_tts_speak", "Response"),
        # The three download routes build through the one
        # range-honouring helper, not per-handler constructions.
        ("server/http/common/responses.py", "download_response", "Response"),
        ("server/http/handlers/workspace.py", "handle_ui_index", "FileResponse"),
    }

    # Every special route exists, and every machine route is either
    # special or covered by the JSON default.
    app = _local_bypass_app()
    machine: set[tuple[str, str]] = set()
    for resource in app.router.resources():
        for route in resource:
            if route.method == "HEAD":
                continue
            canonical = resource.canonical
            if canonical == "/healthz" or canonical.startswith(("/ui/api/", "/v1/", "/slavik/")):
                machine.add((route.method, canonical))
    assert machine
    assert set(SPECIAL_RESPONSE_TYPES) <= machine


def test_excluded_identity_coding_is_refused_before_the_handler() -> None:
    """Accept-Encoding mirror of the Accept class (E08).

    No machine route compresses: every successful response is the
    identity coding.  A client that excludes identity -- directly
    or through ``*;q=0`` without a more specific identity entry --
    must not silently receive it, and a POST mutation must not run
    for a client that cannot accept the answer's coding.
    """

    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for encoding in (
                "identity;q=0",
                "Identity; q=0.000",
                "*;q=0",
                "gzip, identity;q=0",
                "gzip;q=1, *;q=0",
                "br;q=0.9, identity;q=0, *;q=0.5",
            ):
                refused = await client.get("/ui/api/folders", headers={"Accept-Encoding": encoding})
                assert refused.status == 406, encoding
                body = await refused.json()
                assert body["error"]["code"] == "not_acceptable", encoding
                assert encoding not in body["error"]["message"], encoding
                assert "Accept-Encoding" in refused.headers.get("Vary", ""), encoding

            refused_post = await client.post(
                "/ui/api/sessions", headers={"Accept-Encoding": "identity;q=0"}
            )
            assert refused_post.status == 406
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []

            # Automation and health surfaces are closed the same way.
            assert (
                await client.get("/v1/models", headers={"Accept-Encoding": "*;q=0"})
            ).status == 406
            assert (
                await client.get("/healthz", headers={"Accept-Encoding": "identity;q=0"})
            ).status == 406
            head = await client.head("/ui/api/folders", headers={"Accept-Encoding": "identity;q=0"})
            assert head.status == 406

            # The special representations are identity-coded too:
            # SSE and TTS refuse an excluded identity before the
            # stream/synthesis, not after.
            created = await client.post("/ui/api/sessions")
            session_id = (await created.json())["session"]["session_id"]
            stream = await client.get(
                f"/ui/api/chat/events/{session_id}",
                headers={"Accept-Encoding": "identity;q=0"},
            )
            assert stream.status == 406
            tts = await client.post(
                "/ui/api/tts/speak",
                json={"text": "hello"},
                headers={"Accept-Encoding": "*;q=0"},
            )
            assert tts.status == 406

            # Duplicate header lines are one list value: the
            # exclusion on the second line still refuses.
            duplicated = await client.get(
                "/ui/api/folders",
                headers=[
                    ("Accept-Encoding", "gzip"),
                    ("Accept-Encoding", "identity;q=0"),
                ],
            )
            assert duplicated.status == 406
        finally:
            await client.close()

    asyncio.run(run())


def test_identity_coding_spellings_keep_working() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # No Accept-Encoding at all: any coding is acceptable,
            # identity included.
            assert (await client.get("/ui/api/folders")).status == 200
            for encoding in (
                # The browser spellings: identity is implicitly
                # acceptable when it is not excluded.
                "gzip, deflate, br, zstd",
                "gzip, deflate",
                "gzip;q=0",
                "identity",
                "identity;q=0.5",
                # A specific identity entry rescues what the
                # wildcard excludes.
                "*;q=0, identity;q=0.5",
                "*",
                # Empty field value: only identity is acceptable,
                # which is exactly what the server produces.
                "",
                ",",
                "gzip,,identity",
                # The same coding repeated with the same weight.
                "gzip, gzip;q=1",
            ):
                resp = await client.get("/ui/api/folders", headers={"Accept-Encoding": encoding})
                assert resp.status == 200, encoding
                assert "Accept-Encoding" in resp.headers.get("Vary", ""), encoding
                # The answer really is the identity coding.
                assert "Content-Encoding" not in resp.headers, encoding
        finally:
            await client.close()

    asyncio.run(run())


def test_malformed_accept_encoding_is_a_typed_400() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for encoding in (
                "gzip;q=2",
                "gzip;q=abc",
                "gzip;q=0.1234",
                "gzip;q",
                "gzip;level=1",
                "gzip;q=0.5;q=0.6",
                "gzip;q=0.5;level=1",
                # Contradictory duplicate coding.
                "gzip, gzip;q=0.5",
                "identity, identity;q=0",
                "not a token",
                "gzip/deflate",
            ):
                resp = await client.get("/ui/api/folders", headers={"Accept-Encoding": encoding})
                assert resp.status == 400, encoding
                body = await resp.json()
                assert body["error"]["code"] == "invalid_accept", encoding
                assert encoding not in body["error"]["message"], encoding
        finally:
            await client.close()

    asyncio.run(run())


def test_accept_encoding_precedence_and_outside_the_class() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Earlier gates keep precedence over the coding refusal.
            both = await client.get(
                "/ui/api/folders?bogus=1", headers={"Accept-Encoding": "identity;q=0"}
            )
            assert both.status == 400
            assert (await both.json())["error"]["code"] == "unknown_query_parameter"

            # No handler exists: the router's refusal stands.
            unmatched = await client.get(
                "/ui/api/no-such-route", headers={"Accept-Encoding": "identity;q=0"}
            )
            assert unmatched.status == 404
            wrong_method = await client.delete(
                "/ui/api/folders", headers={"Accept-Encoding": "identity;q=0"}
            )
            assert wrong_method.status == 405

            # The document surface is outside the class.
            index = await client.get("/", headers={"Accept-Encoding": "identity;q=0"})
            assert index.status != 406
        finally:
            await client.close()

        # Auth precedence: unauthenticated learns nothing.
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(api_token="test-token", browser_auth_mode="token"),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            refused = await client.get(
                "/ui/api/folders", headers={"Accept-Encoding": "identity;q=0"}
            )
            assert refused.status == 401
        finally:
            await client.close()

    asyncio.run(run())


def test_no_response_compression_site_exists() -> None:
    """Guard: the identity-only premise cannot silently go stale.

    The Accept-Encoding refusal is honest only while no machine
    response is ever compressed.  A new ``enable_compression`` (or
    a hand-set response ``Content-Encoding``) site in ``server/`` fails here
    until the gate negotiates the coding it produces.  An empty
    scan fails too.
    """
    sites: set[tuple[str, str]] = set()
    upstream_reads = 0
    scanned = 0
    for path in sorted((ROOT / "server").rglob("*.py")):
        scanned += 1
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "enable_compression":
                sites.add((str(path.relative_to(ROOT)), "enable_compression"))
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value.lower() == "content-encoding":
                    relative = path.relative_to(ROOT).as_posix()
                    if is_catalog_upstream_encoding_read(relative, tree, node):
                        upstream_reads += 1
                    else:
                        sites.add((relative, "content-encoding"))
    assert scanned > 0
    assert upstream_reads == 1
    assert sites == {("server/http/content_encoding_gate.py", "content-encoding")}
