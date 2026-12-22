"""DNS-rebinding Host contract for the loopback local bypass.

The bypass grants owner identity with no credential and boot accepts
it only on a provably loopback bind.  A foreign name that resolves
to this server attests same-origin in both ``Origin`` and
``Sec-Fetch-Site``, so the CSRF guard cannot see it; the ``Host``
authority itself is the evidence.  In bypass mode only a loopback
authority reaches the UI/automation API surfaces -- a foreign,
missing or duplicated ``Host`` is a typed 403 before identity and
before the handler.  Other auth modes are out of scope: the
Cloudflare public hostname is not in config, and there the Access
JWT audience and the host-only cookie bind the request.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.common.auth import _is_loopback_authority
from server.http_api import create_app
from server.metrics import metrics_snapshot
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import DummyAgent


def _app(auth_config: HttpAuthConfig):
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=auth_config,
    )


def _bypass_app():
    return _app(HttpAuthConfig(api_token="", allow_unauth_local=True))


def _invalid_host_denials() -> int:
    metrics = metrics_snapshot()["metrics"]
    assert isinstance(metrics, dict)
    series = metrics["auth_denials_total"]
    assert isinstance(series, list)
    for entry in series:
        assert isinstance(entry, dict)
        labels = entry["labels"]
        assert isinstance(labels, dict)
        if labels.get("reason") == "invalid_host":
            value = entry["value"]
            assert isinstance(value, int)
            return value
    return 0


async def _raw(port: int, request: str) -> tuple[int, dict]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(request.encode())
    await writer.drain()
    data = await asyncio.wait_for(reader.read(65536), 5)
    writer.close()
    head, _, body = data.decode(errors="replace").partition("\r\n\r\n")
    status = int(head.splitlines()[0].split()[1])
    return status, json.loads(body) if body.strip() else {}


@pytest.mark.parametrize(
    "authority",
    [
        "localhost",
        "localhost:8000",
        "LOCALHOST.",
        "127.0.0.1",
        "127.0.0.2:8000",
        "127.255.0.9",
        "[::1]",
        "[::1]:8000",
        "[::ffff:127.0.0.1]",
        "[::ffff:7f00:1]:8000",
    ],
)
def test_loopback_authorities_qualify(authority: str) -> None:
    assert _is_loopback_authority(authority)


@pytest.mark.parametrize(
    "authority",
    [
        "",
        "evil.example",
        "evil.example:8000",
        "localhost.evil.example",
        "localhost..",
        "127.1",
        "0x7f.0.0.1",
        "0177.0.0.1",
        "127.0.0.1.evil.example",
        "192.168.1.10",
        "100.75.22.9",
        "0.0.0.0",
        "[::]",
        "[fe80::1]",
        "::1",
        "user@127.0.0.1",
        "127.0.0.1@evil.example",
        "%31%32%37.0.0.1",
        "127.0.0.1:http",
        "127.0.0.1:",
        "[::1]extra",
        "[::1",
        "localhost:80:80",
    ],
)
def test_foreign_or_malformed_authorities_do_not_qualify(authority: str) -> None:
    assert not _is_loopback_authority(authority)


def test_rebinding_shape_is_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_bypass_app()))
        await client.start_server()
        try:
            port = client.server.port
            assert port is not None
            before = _invalid_host_denials()
            body = json.dumps({"name": "rebound"})

            # The rebinding shape: foreign name, same-origin
            # attestation for that name.  Mutation and read alike.
            status, payload = await _raw(
                port,
                "POST /ui/api/folders HTTP/1.1\r\n"
                "Host: evil.example\r\n"
                "Origin: https://evil.example\r\n"
                "Sec-Fetch-Site: same-origin\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n{body}",
            )
            assert status == 403
            assert payload["error"]["code"] == "invalid_host"

            status, payload = await _raw(
                port,
                "GET /ui/api/folders HTTP/1.1\r\n"
                "Host: evil.example\r\n"
                "Origin: https://evil.example\r\n"
                "Sec-Fetch-Site: same-origin\r\n"
                "Connection: close\r\n\r\n",
            )
            assert status == 403
            assert payload["error"]["code"] == "invalid_host"

            # Automation reads need no attestation under the bypass,
            # so the authority check is their only rebinding guard.
            status, payload = await _raw(
                port,
                "GET /v1/models HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
            )
            assert status == 403
            assert payload["error"]["code"] == "invalid_host"

            # A duplicated Host attests nothing, whichever came first.
            status, payload = await _raw(
                port,
                "GET /ui/api/folders HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Host: evil.example\r\n"
                "Connection: close\r\n\r\n",
            )
            assert status == 403
            assert payload["error"]["code"] == "invalid_host"

            # No Host at all (HTTP/1.0) attests nothing either.
            status, payload = await _raw(
                port,
                "GET /ui/api/folders HTTP/1.0\r\nConnection: close\r\n\r\n",
            )
            assert status == 403
            assert payload["error"]["code"] == "invalid_host"

            assert _invalid_host_denials() >= before + 5

            # The handler never ran: no folder was created, and the
            # loopback authority keeps working, with a port and with
            # a client-presented X-Forwarded-Host nobody consults.
            status, payload = await _raw(
                port,
                "GET /ui/api/folders HTTP/1.1\r\n"
                "Host: localhost:8000\r\n"
                "X-Forwarded-Host: evil.example\r\n"
                "Connection: close\r\n\r\n",
            )
            assert status == 200
            assert payload["folders"] == []
        finally:
            await client.close()

    asyncio.run(run())


def test_foreign_host_outside_the_bypass_is_not_this_gate() -> None:
    """Token mode: a foreign Host reaches identity (401), not 403.

    The allowlist is scoped to the credential-less bypass; other
    modes bind the request by credential, and refusing their
    authorities here would break the public deployment whose
    hostname config does not know.
    """

    async def run() -> None:
        client = TestClient(
            TestServer(
                _app(
                    HttpAuthConfig(
                        api_token="test-token",
                        allow_unauth_local=False,
                        browser_auth_mode="token",
                    )
                )
            )
        )
        await client.start_server()
        try:
            port = client.server.port
            assert port is not None
            status, payload = await _raw(
                port,
                "GET /ui/api/folders HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n",
            )
            assert status == 401
            assert payload["error"]["code"] == "unauthorized"
        finally:
            await client.close()

    asyncio.run(run())
