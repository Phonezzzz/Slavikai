"""E08 slice 43: request resource bounds as one class.

The body size was already bounded (``client_max_size`` from
config), but the rest of the class was transport defaults: aiohttp
allows 32768 headers per request, and nothing bounded how long a
connection may take to finish a request head (the keepalive timer
starts only after a response, so partial headers or silence before
the first request held the connection indefinitely) or how long a
declared body may take to arrive once a reader consumes it (a slow
body held the handler indefinitely).

The contract now: explicit parser limits forced at the one
``_make_handler`` point every serving path goes through (line and
field 8190 bytes pinned, header count 100), a request-head
deadline armed on connect and after each keepalive response and
disarmed by a complete head (long handlers, SSE and pipelined
requests are never cut by it), and a body-read deadline at the
only body readers (``json_body`` and the multipart STT handler)
with a typed refusal.  Raw sockets against the real application:
the test client cannot spell a partial head or a slow body.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from config.http_server_config import HttpAuthConfig
from server.http import app as app_module
from server.http.app import (
    MAX_REQUEST_FIELD_BYTES,
    MAX_REQUEST_HEADERS,
    MAX_REQUEST_LINE_BYTES,
    create_app,
)
from server.http.common import json_body
from server.http.common.json_body import json_object_or_error
from server.metrics import metrics_snapshot
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import TEST_API_TOKEN, DummyAgent

ROOT = Path(__file__).resolve().parents[1]


def _app() -> web.Application:
    app = create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )

    async def _slow(_request: web.Request) -> web.Response:
        # Longer than the shortened head deadline in the tests: a
        # complete head must disarm the deadline for the handler.
        await asyncio.sleep(0.9)
        return web.Response(text="slow-ok")

    async def _json(request: web.Request) -> web.Response:
        payload, error = await json_object_or_error(request)
        if error is not None:
            return error
        return web.json_response({"ok": True, "keys": sorted(payload or {})})

    app.router.add_get("/__resource_slow", _slow)
    app.router.add_post("/__resource_json", _json)
    return app


def _metric(reason: str) -> int:
    snapshot: dict[str, Any] = metrics_snapshot()  # type: ignore[assignment]
    for series in snapshot["metrics"]["request_resource_denials_total"]:
        if series["labels"] == {"reason": reason}:
            return int(series["value"])
    raise AssertionError(f"series missing for {reason}")


async def _read_until_close(reader: asyncio.StreamReader, timeout: float = 5.0) -> bytes:
    chunks: list[bytes] = []
    try:
        while True:
            chunk = await asyncio.wait_for(reader.read(65536), timeout=timeout)
            if not chunk:
                break
            chunks.append(chunk)
    except TimeoutError:
        raise AssertionError("connection was not closed by the server") from None
    return b"".join(chunks)


def _status(raw: bytes) -> int:
    return int(raw.split(b" ", 2)[1])


def test_parser_limits_are_explicit_and_bounded() -> None:
    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None

            async def raw(payload: bytes) -> bytes:
                reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
                try:
                    writer.write(payload)
                    await writer.drain()
                    return await _read_until_close(reader)
                finally:
                    writer.close()
                    await writer.wait_closed()

            # Header count: exactly the cap passes (Host included),
            # one more is a parser refusal, not 32768.
            at_cap = b"".join(b"X-Pad-%d: v\r\n" % i for i in range(MAX_REQUEST_HEADERS - 2))
            ok = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + at_cap
                + b"Connection: close\r\n\r\n"
            )
            assert _status(ok) == 200, ok[:200]
            over_cap = b"".join(b"X-Pad-%d: v\r\n" % i for i in range(MAX_REQUEST_HEADERS - 1))
            refused = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + over_cap
                + b"Connection: close\r\n\r\n"
            )
            assert _status(refused) == 400, refused[:200]

            # Field size: a large-but-legitimate field (a long
            # cookie) passes; beyond the pinned bound refuses.
            legit = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nCookie: "
                + b"a" * (MAX_REQUEST_FIELD_BYTES - 100)
                + b"\r\nConnection: close\r\n\r\n"
            )
            assert _status(legit) == 200, legit[:200]
            oversized = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: "
                + b"a" * (MAX_REQUEST_FIELD_BYTES + 100)
                + b"\r\nConnection: close\r\n\r\n"
            )
            assert _status(oversized) == 400, oversized[:200]

            # Request line beyond the pinned bound refuses.
            long_line = await raw(
                b"GET /"
                + b"a" * (MAX_REQUEST_LINE_BYTES + 100)
                + b" HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            assert _status(long_line) == 400, long_line[:200]
        finally:
            await server.close()

    asyncio.run(run())


def test_head_deadline_closes_silent_and_partial_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "REQUEST_HEAD_TIMEOUT_SECONDS", 0.3)
    before = _metric("head_timeout")

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None
            for payload in (
                b"",  # silence before the first request
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Unfinished: ",  # partial head
                b"GET /healthz HTTP/1.1\r\n",  # head never completed
            ):
                reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
                try:
                    if payload:
                        writer.write(payload)
                        await writer.drain()
                    # Closed by the deadline, with no invented
                    # response for a head that never arrived.
                    assert await _read_until_close(reader) == b""
                finally:
                    writer.close()
                    await writer.wait_closed()
        finally:
            await server.close()

    asyncio.run(run())
    assert _metric("head_timeout") == before + 3


def test_head_deadline_covers_next_head_but_not_handler_or_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "REQUEST_HEAD_TIMEOUT_SECONDS", 0.3)

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None

            # A complete head disarms the deadline: the slow
            # handler (0.9 s > 0.3 s deadline) answers normally.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(
                    b"GET /__resource_slow HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert _status(raw) == 200 and b"slow-ok" in raw, raw[:200]
            finally:
                writer.close()
                await writer.wait_closed()

            # Pipelined complete heads: the second (slow) request
            # is already queued when the first response finishes,
            # so no deadline is armed into its handler.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                    b"GET /__resource_slow HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert raw.count(b"HTTP/1.1 200") == 2 and b"slow-ok" in raw, raw[:400]
            finally:
                writer.close()
                await writer.wait_closed()

            # A deep pipelined queue is served whole, and an
            # over-limit head pipelined behind a valid one is
            # refused when its turn comes, not served.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n" * 20)
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert raw.count(b"HTTP/1.1 200") == 21, raw[:400]
            finally:
                writer.close()
                await writer.wait_closed()

            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                pads = b"".join(b"X-Pad-%d: v\r\n" % i for i in range(MAX_REQUEST_HEADERS))
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n" + pads + b"\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert raw.count(b"HTTP/1.1 200") == 1, raw[:400]
                assert b" 400 Bad Request" in raw, raw[:400]
            finally:
                writer.close()
                await writer.wait_closed()

            # After a keepalive response the next head is owed
            # within the deadline: a partial second head is cut.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                await writer.drain()
                first = await asyncio.wait_for(reader.read(65536), timeout=5)
                assert _status(first) == 200, first[:200]
                writer.write(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Unfinished: ")
                await writer.drain()
                assert await _read_until_close(reader) == b""
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            await server.close()

    asyncio.run(run())


def test_slow_json_body_is_a_typed_408_not_a_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(json_body, "BODY_READ_TIMEOUT_SECONDS", 0.3)
    before = _metric("body_timeout")

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                body = b'{"a": 1}'
                writer.write(
                    b"POST /__resource_json HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body[:3]  # the rest never arrives in time
                )
                await writer.drain()
                # The refusal itself is prompt; the transport then
                # lingering-drains the unread remainder for a
                # bounded window (aiohttp lingering_time) before
                # closing, since the body may still be arriving.
                raw = await asyncio.wait_for(reader.read(65536), timeout=5)
                assert _status(raw) == 408, raw[:300]
                assert b"request_body_timeout" in raw, raw[:300]
                assert await _read_until_close(reader, timeout=15) == b""
            finally:
                writer.close()
                await writer.wait_closed()

            # A body that arrives promptly is unaffected.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                body = b'{"a": 1}'
                writer.write(
                    b"POST /__resource_json HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\nConnection: close\r\n"
                    b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert _status(raw) == 200, raw[:300]
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            await server.close()

    asyncio.run(run())
    assert _metric("body_timeout") == before + 1


def test_body_read_sites_stay_in_the_bounded_readers() -> None:
    """Guard: a new body-read site cannot bypass the deadline.

    Every ``request.read/text/json/post/multipart/content`` access
    under ``server/`` must live in the two bounded readers:
    ``json_body`` (deadline in ``_read_declared_body``/drain) and
    the STT handler (one ``timeout_at`` deadline over every
    multipart await).
    """
    allowed = {
        "server/http/common/json_body.py",
        "server/http/handlers/settings.py",
    }
    offenders: list[str] = []
    for path in sorted((ROOT / "server").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "request"
                and node.attr in {"read", "text", "json", "post", "multipart", "content"}
                and rel not in allowed
            ):
                offenders.append(f"{rel}:{node.lineno} request.{node.attr}")
    assert offenders == []

    settings = (ROOT / "server/http/handlers/settings.py").read_text(encoding="utf-8")
    # multipart(), next(), part.text(), read_chunk(): every await
    # that consumes the declared body sits under the one deadline.
    assert settings.count("asyncio.timeout_at(body_deadline)") == 4
