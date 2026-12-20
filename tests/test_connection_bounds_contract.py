"""E08 slice 44: aggregate connection/head resource bounds.

Slice 43 bounded each request (line/field/count, head deadline,
body deadline), but the aggregate class was still whatever the
transport defaults happened to be -- measured on the real
application before this slice: 200 silent connections were all
accepted and held, 301 pipelined heads on one connection were all
queued and answered, and a head of 97 fields just under the
per-field bound (767 KB total) was served with 200.

The contract now also bounds the aggregate at the same handler
points every serving path goes through: one head is at most
MAX_REQUEST_HEAD_BYTES, at most MAX_QUEUED_REQUEST_HEADS complete
heads may wait in one connection's pipeline queue (the first head
beyond it gets the parser-error 400/force-close and everything
behind it is dropped unread), and one serving instance holds at
most MAX_CONCURRENT_CONNECTIONS connections (beyond it the
connection is closed before any request exists, with no invented
response).  Raw sockets against the real application: the test
client cannot spell a silent connection or a pipelined queue.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from config.http_server_config import HttpAuthConfig
from server.http import app as app_module
from server.http.app import (
    MAX_CONCURRENT_CONNECTIONS,
    MAX_QUEUED_REQUEST_HEADS,
    MAX_REQUEST_HEAD_BYTES,
    create_app,
)
from server.metrics import metrics_snapshot
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import TEST_API_TOKEN, DummyAgent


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
        effects_disabled=False,
    )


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


async def _read_one_response(reader: asyncio.StreamReader) -> bytes:
    """Read exactly one response (headers + Content-Length body)."""
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
    length = 0
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1])
    body = await asyncio.wait_for(reader.readexactly(length), timeout=5) if length else b""
    return head + body


def test_aggregate_bounds_are_explicit_and_sane() -> None:
    # A legitimate head (Cloudflare Access cookie, browser header
    # set) is a few KB; the bound must leave it room while closing
    # the 767 KB the per-field bound alone allowed.
    assert 16384 <= MAX_REQUEST_HEAD_BYTES <= 262144
    # Browsers do not pipeline; the queue bound is headroom for
    # batch tooling, not an unbounded buffer.
    assert 4 <= MAX_QUEUED_REQUEST_HEADS <= 128
    # A closed owner/member group: browsers, SSE streams and the
    # tunnel pool fit; the bound exists to cap file descriptors
    # and per-connection buffers, not to ration the group.
    assert 32 <= MAX_CONCURRENT_CONNECTIONS <= 4096


def test_total_head_bytes_bounded_as_a_class() -> None:
    before = _metric("head_bytes")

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

            # A fat-but-legitimate head (several large fields, each
            # under the per-field bound, total under the byte
            # bound) passes.
            legit_pads = b"".join(b"X-Pad-%d: " % i + b"a" * 6500 + b"\r\n" for i in range(5))
            legit = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + legit_pads
                + b"Connection: close\r\n\r\n"
            )
            assert _status(legit) == 200, legit[:200]

            # Many fields, each under the per-field bound and the
            # count under its cap, but the head as a whole over
            # the byte bound: refused before routing/auth through
            # the parser-error path, values never echoed.
            pads = b"".join(b"X-Pad-%d: " % i + b"a" * 7900 + b"\r\n" for i in range(20))
            refused = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                + pads
                + b"Connection: close\r\n\r\n"
            )
            assert _status(refused) == 400, refused[:200]
            assert b"a" * 100 not in refused
            assert b"Server: SlavikAI" in refused
            assert b"Cache-Control: no-store" in refused

            # One field over the byte bound but under the
            # per-field bound cannot exist (8190 < 65536), so the
            # class is many-field heads -- including one pipelined
            # behind a valid head, refused when its turn comes.
            pipelined = await raw(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n" + pads + b"\r\n"
            )
            assert pipelined.count(b"HTTP/1.1 200") == 1, pipelined[:400]
            assert b" 400 Bad Request" in pipelined, pipelined[:400]
        finally:
            await server.close()

    asyncio.run(run())
    assert _metric("head_bytes") == before + 2


def test_pipelined_queue_depth_bounded_as_a_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "MAX_QUEUED_REQUEST_HEADS", 4)
    before = _metric("pipeline_limit")

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None
            # Padded so all heads arrive in one segment and queue
            # together, as a pipelining client would send them.
            head = b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + b"a" * 200 + b"\r\n\r\n"

            # At the bound the queue is served whole.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(head * 3)
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert raw.count(b"HTTP/1.1 200") == 4, raw[:400]
                assert b" 400 " not in raw, raw[:400]
            finally:
                writer.close()
                await writer.wait_closed()

            # Beyond the bound: the queued heads up to it are
            # answered, the first excess head gets the
            # parser-error 400 with the shared security headers,
            # everything behind it is dropped unread, and the
            # connection closes -- 20 pipelined heads never become
            # 20 answers.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(head * 20)
                await writer.drain()
                raw = await _read_until_close(reader)
                assert raw.count(b"HTTP/1.1 200") == 4, raw[:400]
                assert raw.count(b" 400 Bad Request") == 1, raw[:400]
                assert b"Server: SlavikAI" in raw
            finally:
                writer.close()
                await writer.wait_closed()

            # Sequential keepalive is not pipelining: request,
            # answer, request -- the queue never holds more than
            # the head being served, so it is never refused.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                for _ in range(10):
                    writer.write(head)
                    await writer.drain()
                    first = await _read_one_response(reader)
                    assert _status(first) == 200, first[:200]
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert _status(raw) == 200, raw[:200]
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            await server.close()

    asyncio.run(run())
    assert _metric("pipeline_limit") == before + 1


def test_concurrent_connections_bounded_as_a_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "MAX_CONCURRENT_CONNECTIONS", 3)
    before = _metric("connection_limit")

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        held: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []
        try:
            assert server.port is not None
            # Fill the bound with silent connections (the head
            # deadline would close them in 30 s; the connection
            # bound is about how many may exist at once).
            for _ in range(3):
                held.append(await asyncio.open_connection("127.0.0.1", server.port))
            await asyncio.sleep(0.2)

            # The next connection is refused before any request:
            # closed with no invented response, even though it
            # immediately sends a valid head.
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                assert await _read_until_close(reader) == b""
            finally:
                writer.close()
                await writer.wait_closed()

            # Held connections are unaffected: one of them still
            # gets its answer.
            held_reader, held_writer = held[0]
            held_writer.write(
                b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            await held_writer.drain()
            raw = await _read_until_close(held_reader)
            assert _status(raw) == 200, raw[:200]

            # Once slots free up, new connections are served
            # again: the bound is concurrency, not a quota.
            for _, held_writer in held[1:]:
                held_writer.close()
                await held_writer.wait_closed()
            held.clear()
            await asyncio.sleep(0.5)
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                writer.write(
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                await writer.drain()
                raw = await _read_until_close(reader)
                assert _status(raw) == 200, raw[:200]
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            for _, held_writer in held:
                held_writer.close()
            await server.close()

    asyncio.run(run())
    assert _metric("connection_limit") == before + 1
