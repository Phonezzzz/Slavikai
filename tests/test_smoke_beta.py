"""Smoke script auth-boundary checks against a real local HTTP server.

The handler mimics the two server shapes that matter: Cloudflare mode
(Bearer refused by the browser lane, owner surfaces 401 unauthenticated)
and the local bypass (settings opens, owner surfaces 403). Smoke must
pass the first and fail the second -- a bypass server must never look
like a healthy production deployment.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_smoke() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_beta", ROOT / "scripts" / "smoke_beta.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = _load_smoke()


class _Handler(BaseHTTPRequestHandler):
    mode = "cloudflare"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def _send(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        authorized = self.headers.get("Authorization") == "Bearer smoke-token"
        if self.path == "/healthz":
            payload: dict[str, object] = {"status": "ok"}
            if self.mode == "leaky-healthz":
                payload["build_sha"] = "abc123"
            self._send(200, payload)
        elif self.path == "/v1/models":
            self._send(200 if authorized else 401, {"data": []})
        elif self.path == "/ui/api/settings" and self.mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "http://192.0.2.1/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/ui/api/settings":
            # Cloudflare lane: Bearer never authenticates the browser
            # API. Bypass: local identity is owner, settings opens.
            self._send(200 if self.mode == "bypass" else 401, {})
        elif self.path in ("/ui/api/diagnostics", "/ui/api/metrics"):
            # Bypass identity is not verified: 403. No identity: 401.
            self._send(403 if self.mode == "bypass" else 401, {})
        else:
            self._send(404, {})


@pytest.fixture()
def serve(monkeypatch: pytest.MonkeyPatch):
    servers: list[ThreadingHTTPServer] = []

    def _serve(mode: str) -> str:
        handler = type("BoundHandler", (_Handler,), {"mode": mode})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append(server)
        monkeypatch.setattr(smoke, "load_dotenv", lambda **kwargs: None)
        monkeypatch.setenv("SLAVIK_API_TOKEN", "smoke-token")
        monkeypatch.setenv("SLAVIK_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
        return mode

    yield _serve
    for server in servers:
        server.shutdown()
        server.server_close()


def test_smoke_passes_cloudflare_shaped_server(serve) -> None:  # noqa: ANN001
    serve("cloudflare")
    assert smoke.main() == 0


def test_smoke_fails_bypass_shaped_server(serve, capsys: pytest.CaptureFixture) -> None:  # noqa: ANN001
    serve("bypass")
    assert smoke.main() == 1
    err = capsys.readouterr().err
    assert "/ui/api/settings" in err
    assert "/ui/api/diagnostics" in err
    assert "/ui/api/metrics" in err


def test_smoke_fails_when_healthz_leaks_build_identity(serve) -> None:  # noqa: ANN001
    serve("leaky-healthz")
    assert smoke.main() == 1


def test_smoke_refuses_bearer_over_plaintext_http_to_remote(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(smoke, "load_dotenv", lambda **kwargs: None)
    monkeypatch.setenv("SLAVIK_API_TOKEN", "smoke-token")
    monkeypatch.setenv("SLAVIK_BASE_URL", "http://192.0.2.10:8000")
    assert smoke.main() == 2
    assert "plaintext" in capsys.readouterr().err


def test_smoke_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("SLAVIK_API_TOKEN", raising=False)
    assert smoke.main() == 2


def test_smoke_does_not_follow_redirects_with_bearer(serve) -> None:  # noqa: ANN001
    # A redirecting settings endpoint is not the 401 boundary, and the
    # token must not be carried to the redirect target.
    serve("redirect")
    assert smoke.main() == 1
