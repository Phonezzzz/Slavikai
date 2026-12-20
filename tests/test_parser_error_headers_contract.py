"""E08 parser-error header contract: whole-ingress security headers.

aiohttp answers HTTP parser errors (malformed request line/headers,
bad method, oversized header, duplicate Content-Length, unsupported
content-encoding at headers-complete) before routing, so the
on_response_prepare security-headers hook never runs for them:
they used to carry the default Server: Python/x.y aiohttp/x.y.z
fingerprint and none of the security headers -- the named residual
of every E08 header slice. The same bypass applied to the other
RequestHandler.handle_error answers (unhandled handler exception
500, handler timeout 504), which also skip Application._handle.

Now the application serves through a RequestHandler subclass
whose handle_error applies the one shared header contract (the
same code point as on_response_prepare, plus Cache-Control:
no-store: a parser error has no classified path, and an error
answer must never be stored) after aiohttp builds the response.
Status, body, force-close and logging semantics stay aiohttp's.

Raw sockets against the real application on an ephemeral port: the
test client cannot even spell these requests. The contract values
are not duplicated here -- parser-error headers must equal the
headers of a normal application response (/healthz).
"""

from __future__ import annotations

import asyncio
import inspect

from aiohttp import web
from aiohttp.test_utils import TestServer
from aiohttp.web_protocol import RequestHandler
from aiohttp.web_server import Server

from config.http_server_config import HttpAuthConfig
from server.http.app import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import TEST_API_TOKEN, TEST_AUTH_HEADERS, DummyAgent

# The security-header set of the application contract. Values are
# compared against a live application response, never restated.
_CONTRACT_HEADERS = (
    "Server",
    "X-Frame-Options",
    "X-Content-Type-Options",
    "Referrer-Policy",
    "Permissions-Policy",
    "Cross-Origin-Opener-Policy",
    "Cross-Origin-Resource-Policy",
    "Cross-Origin-Embedder-Policy",
    "Content-Security-Policy",
    "Strict-Transport-Security",
)

# One representative per parser-error class aiohttp answers before
# routing. Every one is a 400 today; the status must be preserved,
# only the headers change.
_PARSER_ERRORS = {
    "bad_method": b"BREW / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    "malformed_request_line": b"garbage\r\n\r\n",
    "bad_http_version": b"GET / HTTP/9.9\r\nHost: 127.0.0.1\r\n\r\n",
    "malformed_header": b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nBad Header: y\r\n\r\n",
    "header_without_colon": b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nBadHeader\r\n\r\n",
    "oversized_header": (
        b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + b"a" * 9000 + b"\r\n\r\n"
    ),
    "duplicate_content_length": (
        b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\na"
    ),
    "unsupported_content_encoding": (
        b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Encoding: br\r\nContent-Length: 1\r\n\r\na"
    ),
}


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

    async def _boom(_request: web.Request) -> web.Response:
        raise RuntimeError("parser-contract-boom")

    async def _slow(_request: web.Request) -> web.Response:
        raise TimeoutError

    app.router.add_get("/__parser_contract_boom", _boom)
    app.router.add_get("/__parser_contract_slow", _slow)
    return app


async def _raw(port: int, payload: bytes) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        writer.write(payload)
        await writer.drain()
        return await asyncio.wait_for(reader.read(), timeout=10)
    finally:
        writer.close()
        await writer.wait_closed()


def _parse(raw: bytes) -> tuple[int, dict[str, list[str]], bytes]:
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode(errors="replace").split("\r\n")
    status = int(lines[0].split()[1])
    headers: dict[str, list[str]] = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers.setdefault(name.strip().lower(), []).append(value.strip())
    return status, headers, body


def _assert_contract(
    raw: bytes,
    *,
    expected_status: int,
    reference: dict[str, list[str]],
    label: str,
) -> None:
    status, headers, _body = _parse(raw)
    assert status == expected_status, (label, raw[:400])
    # No runtime fingerprint anywhere in the answer.
    assert b"Python/" not in raw, (label, raw[:400])
    assert b"aiohttp/" not in raw, (label, raw[:400])
    assert headers.get("server") == ["SlavikAI"], (label, headers)
    assert headers.get("cache-control") == ["no-store"], (label, headers)
    for name in _CONTRACT_HEADERS:
        assert headers.get(name.lower()) == reference.get(name.lower()), (
            label,
            name,
            headers.get(name.lower()),
            reference.get(name.lower()),
        )


def test_parser_errors_carry_the_application_header_contract() -> None:
    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None
            # Reference: a normal application response on plain HTTP
            # (no HSTS) and one effectively-HTTPS (HSTS present).
            _s, plain_ref, _b = _parse(
                await _raw(
                    server.port,
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                )
            )
            assert "strict-transport-security" not in plain_ref
            _s, https_ref, _b = _parse(
                await _raw(
                    server.port,
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"X-Forwarded-Proto: https\r\nConnection: close\r\n\r\n",
                )
            )
            assert https_ref.get("strict-transport-security") == ["max-age=31536000"]

            for label, payload in _PARSER_ERRORS.items():
                _assert_contract(
                    await _raw(server.port, payload),
                    expected_status=400,
                    reference=plain_ref,
                    label=label,
                )

            # HSTS is the one header a parser error cannot carry
            # behind the TLS proxy: aiohttp builds the error
            # request without the parsed headers, so the forwarded
            # scheme is honestly unknown there and no pin is
            # invented (direct TLS termination still pins via
            # request.secure; the next application response behind
            # the proxy pins as usual). Everything else matches.
            _assert_contract(
                await _raw(
                    server.port,
                    b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"X-Forwarded-Proto: https\r\n"
                    b"Content-Length: 1\r\nContent-Length: 2\r\n\r\na",
                ),
                expected_status=400,
                reference=plain_ref,
                label="duplicate_content_length_https",
            )
        finally:
            await server.close()

    asyncio.run(run())


def test_handle_error_500_and_504_carry_the_contract() -> None:
    """The same override covers aiohttp's other pre-hook answers.

    An unhandled handler exception (500) and a handler timeout
    (504) are answered by RequestHandler.handle_error outside
    Application._handle; they must not leak the fingerprint or
    skip the security headers either, and the 500 body must stay
    free of the exception text (no debug traceback).
    """
    auth = "".join(f"{k}: {v}\r\n" for k, v in TEST_AUTH_HEADERS.items())

    async def run() -> None:
        server = TestServer(_app())
        await server.start_server()
        try:
            assert server.port is not None
            _s, plain_ref, _b = _parse(
                await _raw(
                    server.port,
                    b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                )
            )
            boom = await _raw(
                server.port,
                (
                    "GET /__parser_contract_boom HTTP/1.1\r\n"
                    f"Host: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n"
                ).encode(),
            )
            _assert_contract(boom, expected_status=500, reference=plain_ref, label="boom_500")
            boom_https = await _raw(
                server.port,
                (
                    "GET /__parser_contract_boom HTTP/1.1\r\n"
                    f"Host: 127.0.0.1\r\n{auth}"
                    "X-Forwarded-Proto: https\r\nConnection: close\r\n\r\n"
                ).encode(),
            )
            _s, boom_https_headers, _b = _parse(boom_https)
            assert boom_https_headers.get("strict-transport-security") == ["max-age=31536000"]
            assert b"parser-contract-boom" not in boom
            assert b"Traceback" not in boom
            slow = await _raw(
                server.port,
                (
                    "GET /__parser_contract_slow HTTP/1.1\r\n"
                    f"Host: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n"
                ).encode(),
            )
            _assert_contract(slow, expected_status=504, reference=plain_ref, label="slow_504")
        finally:
            await server.close()

    asyncio.run(run())


def test_aiohttp_internals_the_override_relies_on() -> None:
    """Guard the aiohttp seam: fail loudly if upstream moves it.

    The contract hangs off three upstream facts: the application
    builds its server in Application._make_handler, the server
    is the protocol factory (Server.__call__ creates the
    per-connection RequestHandler), and every pre-routing /
    unhandled-error answer is built by
    RequestHandler.handle_error(request, status, exc, message).
    If an aiohttp upgrade changes any of these, this test -- not a
    silent fingerprint leak in production -- is where it shows.
    """
    assert callable(web.Application._make_handler)
    assert callable(Server.__call__)
    params = list(inspect.signature(RequestHandler.handle_error).parameters)
    assert params == ["self", "request", "status", "exc", "message"]
    # The serving path really goes through our subclasses: the
    # application create_app returns must build a server whose
    # protocol factory produces the contract handler. Exercised
    # end-to-end by the raw-socket tests above; here the class
    # wiring itself is pinned so a refactor cannot drop it quietly.
    from server.http import app as http_app

    assert issubclass(http_app._SlavikApplication, web.Application)
    assert issubclass(http_app._SecurityHeadersServer, Server)
    assert issubclass(http_app._SecurityHeadersRequestHandler, RequestHandler)
    assert isinstance(_app(), http_app._SlavikApplication)
