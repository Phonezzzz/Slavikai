"""Content-Encoding contract as a class (E08).

Slices 28-31 closed the declared media type, the body nobody
reads, the response type nobody negotiates and the precondition
nobody evaluates.  The mirror residual was the declared body
coding nobody judged: ``Content-Encoding`` was read nowhere in
``server/``, and the aiohttp transport decodes exactly one
spelling -- a single header whose value is exactly ``gzip`` or
``deflate`` -- before the handler, with ``client_max_size``
applied to the decoded body.  Every other declaration silently
diverged: a coding list, a case variant, a trailing space,
``x-gzip``, a parameter, an unknown coding and an empty value
reached the handler as raw still-encoded bytes (a correctly
encoded body failed as misleading ``invalid_json``, a plain body
was silently accepted under a coding never applied), a duplicate
header decoded once first-wins, and a body that declared
``gzip`` but did not decode raised the transport's bare
text/plain payload error from inside the handler.

The contract is closed by exact spelling in
``server/http/content_encoding_gate.py``: absent, or exactly one
header with value exactly ``gzip`` / ``deflate`` / ``identity``,
passes; every other declaration on a matched machine route is a
typed 415 ``unsupported_content_encoding`` before the handler and
any side effect.  A declared coding whose body does not decode
is a typed 400 ``content_decoding_failed`` from the one JSON
body reader, and the one multipart reader (STT) keeps its typed
refusal the same way.  ``br``/``zstd`` never reach the gate: the
aiohttp parser refuses them before auth with its own bare 400 --
the parser seam, honestly outside this typed class (its headers
still carry the shared contract).  Document/static
surfaces are outside the class; unmatched paths keep 404/405.

Auth, effects-disabled, unknown-query, unexpected-body, Accept
and conditional refusals keep precedence: the gate sits after
them in ``create_app``, so an unauthenticated caller still gets
the same 401 and learns nothing about the contract.
"""

from __future__ import annotations

import ast
import asyncio
import gzip
import json
import zlib
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.http_contract_ast import is_catalog_upstream_encoding_read
from tests.ui_api.fakes import DummyAgent

ROOT = Path(__file__).resolve().parent.parent
CODE = "unsupported_content_encoding"


def _local_bypass_app():  # type: ignore[no-untyped-def]
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


async def _raw_request(client, method, path, header_lines, body=b""):  # type: ignore[no-untyped-def]
    """One raw HTTP request: the aiohttp test client normalises
    duplicate header lines and trailing whitespace, so those
    declarations can only be proven at the transport level."""
    port = client.server.port
    lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Origin: http://127.0.0.1:{port}",
        *header_lines,
        f"Content-Length: {len(body)}",
        "Connection: close",
        "",
        "",
    ]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write("\r\n".join(lines).encode() + body)
    await writer.drain()
    data = (await reader.read()).decode(errors="replace")
    writer.close()
    status = int(data.split(" ", 2)[1])
    return status, json.loads(data.split("\r\n\r\n", 1)[1])


async def _raw_request_split_body(client, method, path, header_lines, body=b""):  # type: ignore[no-untyped-def]
    """Raw request with the body sent after a pause: a body the
    transport cannot decode, arriving in the same segment as the
    headers, can fail in the parser before dispatch (the parser
    seam); sent after dispatch it deterministically reaches the
    gate/handler judgement this contract owns."""
    port = client.server.port
    lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Origin: http://127.0.0.1:{port}",
        *header_lines,
        f"Content-Length: {len(body)}",
        "Connection: close",
        "",
        "",
    ]
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write("\r\n".join(lines).encode())
    await writer.drain()
    await asyncio.sleep(0.2)
    writer.write(body)
    await writer.drain()
    data = (await reader.read()).decode(errors="replace")
    writer.close()
    status = int(data.split(" ", 2)[1])
    return status, json.loads(data.split("\r\n\r\n", 1)[1])


def test_unapplied_coding_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            body = json.dumps({"name": "encoded"}).encode()
            for declared in (
                "gzip, gzip",
                "identity, gzip",
                "gzip, identity",
                "x-gzip",
                "gzip; foo=bar",
                "identity;q=0",
                "compress",
                "secret-coding-xyz",
                "",
            ):
                resp = await client.post(
                    "/ui/api/folders",
                    data=gzip.compress(body),
                    headers={
                        "Content-Type": "application/json",
                        "Content-Encoding": declared,
                    },
                )
                assert resp.status == 415, (declared, resp.status)
                payload = await resp.json()
                assert payload["error"]["code"] == CODE, declared
                assert "secret-coding-xyz" not in payload["error"]["message"]

            # Case variants: the transport tries to inflate them,
            # so the body is sent after dispatch (split raw).
            for declared in ("GZIP", "Gzip"):
                status, payload = await _raw_request_split_body(
                    client,
                    "POST",
                    "/ui/api/folders",
                    [
                        "Content-Type: application/json",
                        f"Content-Encoding: {declared}",
                    ],
                    gzip.compress(body),
                )
                assert status == 415, declared
                assert payload["error"]["code"] == CODE

            # Trailing whitespace and a duplicate header: raw only.
            status, payload = await _raw_request(
                client,
                "POST",
                "/ui/api/folders",
                ["Content-Type: application/json", "Content-Encoding: gzip "],
                gzip.compress(body),
            )
            assert status == 415
            assert payload["error"]["code"] == CODE
            status, payload = await _raw_request(
                client,
                "POST",
                "/ui/api/folders",
                [
                    "Content-Type: application/json",
                    "Content-Encoding: gzip",
                    "Content-Encoding: gzip",
                ],
                gzip.compress(body),
            )
            assert status == 415
            assert payload["error"]["code"] == CODE

            # Nothing was created by any refused declaration.
            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []

            # Read surfaces are closed the same way, HEAD mirrors GET.
            for path in ("/ui/api/folders", "/v1/models", "/healthz"):
                resp = await client.get(path, headers={"Content-Encoding": "foo"})
                assert resp.status == 415, (path, resp.status)
                assert (await resp.json())["error"]["code"] == CODE
            head = await client.head("/ui/api/folders", headers={"Content-Encoding": "foo"})
            assert head.status == 415
        finally:
            await client.close()

    asyncio.run(run())


def test_applied_codings_and_absent_header_keep_working() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            cases = (
                ("gzip-folder", gzip.compress, "gzip"),
                ("deflate-folder", zlib.compress, "deflate"),
                ("identity-folder", lambda raw: raw, "identity"),
                ("plain-folder", lambda raw: raw, None),
            )
            for name, encode, declared in cases:
                headers = {"Content-Type": "application/json"}
                if declared is not None:
                    headers["Content-Encoding"] = declared
                resp = await client.post(
                    "/ui/api/folders",
                    data=encode(json.dumps({"name": name}).encode()),
                    headers=headers,
                )
                assert resp.status in (200, 201), (name, resp.status)
            folders = await (await client.get("/ui/api/folders")).json()
            assert {folder["name"] for folder in folders["folders"]} == {
                name for name, _encode, _declared in cases
            }

            # A bodyless read with a supported declaration is fine.
            resp = await client.get("/ui/api/folders", headers={"Content-Encoding": "identity"})
            assert resp.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_undecodable_declared_body_is_typed_not_bare_transport() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for declared, body in (
                ("gzip", b"not a gzip stream"),
                ("gzip", json.dumps({"name": "plain"}).encode()),
                ("deflate", b"not a deflate stream"),
            ):
                status, payload = await _raw_request_split_body(
                    client,
                    "POST",
                    "/ui/api/folders",
                    [
                        "Content-Type: application/json",
                        f"Content-Encoding: {declared}",
                    ],
                    body,
                )
                assert status == 400, (declared, status)
                assert payload["error"]["code"] == "content_decoding_failed"
            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []

            # The decoded size is what client_max_size bounds: an
            # expanding gzip body keeps the transport 413, it is
            # not masked as a decoding failure.
            big = gzip.compress(json.dumps({"name": "x" * 1_100_000}).encode())
            resp = await client.post(
                "/ui/api/folders",
                data=big,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
            )
            assert resp.status == 413
        finally:
            await client.close()

    asyncio.run(run())


def test_precedence_and_outside_the_class() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Earlier gates keep precedence over the encoding gate.
            resp = await client.get("/ui/api/folders?bogus=1", headers={"Content-Encoding": "foo"})
            assert resp.status == 400
            assert (await resp.json())["error"]["code"] == "unknown_query_parameter"

            resp = await client.get(
                "/ui/api/folders",
                headers={"Content-Encoding": "foo", "Accept": "text/csv"},
            )
            assert resp.status == 406
            assert (await resp.json())["error"]["code"] == "not_acceptable"

            resp = await client.get(
                "/ui/api/folders",
                headers={"Content-Encoding": "foo", "If-None-Match": "*"},
            )
            assert resp.status == 400
            assert (await resp.json())["error"]["code"] == ("unsupported_conditional_request")

            # No handler exists: the router's refusal stands.
            unmatched = await client.get(
                "/ui/api/no-such-route", headers={"Content-Encoding": "foo"}
            )
            assert unmatched.status == 404
            wrong_method = await client.delete(
                "/ui/api/folders", headers={"Content-Encoding": "foo"}
            )
            assert wrong_method.status == 405

            # The document surface is outside the class.
            index = await client.get("/", headers={"Content-Encoding": "foo"})
            assert index.status != 415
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
            refused = await client.get("/ui/api/folders", headers={"Content-Encoding": "foo"})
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
                for item in snapshot["metrics"]["content_encoding_denials_total"]
            }

        before = series(metrics_snapshot())
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            assert (
                await client.get("/ui/api/folders", headers={"Content-Encoding": "foo"})
            ).status == 415
            assert (
                await client.get("/v1/models", headers={"Content-Encoding": "foo"})
            ).status == 415
            assert (await client.get("/healthz", headers={"Content-Encoding": "foo"})).status == 415
            status, _payload = await _raw_request(
                client,
                "POST",
                "/ui/api/folders",
                [
                    "Content-Type: application/json",
                    "Content-Encoding: gzip",
                    "Content-Encoding: identity",
                ],
                b"{}",
            )
            assert status == 415
        finally:
            await client.close()
        after = series(metrics_snapshot())
        for surface in ("ui_api", "automation", "health"):
            assert after[(surface, "unsupported_content_encoding")] == (
                before[(surface, "unsupported_content_encoding")] + 1
            )
        assert after[("ui_api", "duplicate_content_encoding")] == (
            before[("ui_api", "duplicate_content_encoding")] + 1
        )

    asyncio.run(run())


def test_gate_is_the_only_content_encoding_read() -> None:
    """Guard: no second judgement site can silently widen the
    contract, and the body readers stay the two known sites."""
    encoding_sites: set[str] = set()
    upstream_reads = 0
    read_sites: set[str] = set()
    scanned = 0
    for path in sorted((ROOT / "server").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scanned += 1
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == "Content-Encoding":
                if is_catalog_upstream_encoding_read(relative, tree, node):
                    upstream_reads += 1
                else:
                    encoding_sites.add(relative)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "read"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "request"
                ):
                    read_sites.add(relative)
                if node.func.attr == "multipart":
                    read_sites.add(relative)
    assert scanned > 0
    assert upstream_reads == 1
    assert encoding_sites == {"server/http/content_encoding_gate.py"}
    # The gate drains a refused body through json_body, so the
    # body readers stay the two known sites: the one JSON reader
    # and the STT multipart reader.
    assert read_sites == {
        "server/http/common/json_body.py",
        "server/http/handlers/settings.py",
    }
