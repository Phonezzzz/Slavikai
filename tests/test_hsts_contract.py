"""E08 HSTS contract: pin HTTPS only when the request used it.

The deployment terminates TLS at the reverse proxy, so the browser
reaches this origin over HTTPS while the process sees plain HTTP
plus ``X-Forwarded-Proto``.  Nothing emitted
``Strict-Transport-Security`` anywhere, so a downgrade of the
browser-facing hop was never refused by the browser.  Now the
single ``on_response_prepare`` security-headers hook emits exactly
``Strict-Transport-Security: max-age=31536000`` -- only when the
request is effectively HTTPS under the one shared judgement
(``request_is_effectively_https``: TLS terminated here, or the
first ``X-Forwarded-Proto`` list element is ``https``, the same
predicate that sets the ``Secure`` flag on the UI auth cookie).

Deliberately absent: ``includeSubDomains`` (subdomains of the
deployment host are outside this product's control) and
``preload`` (preload-list inclusion is effectively irreversible,
a deployment decision, not an application default).  On plain
HTTP the header is absent so local development does not pin
itself (user agents ignore HSTS over insecure transport anyway),
and a handler-set value never survives in either direction.
Scope limit: aiohttp answers HTTP parser errors before routing,
without the hook; those carry the shared header contract via
handle_error, but the error request has no parsed headers, so
behind the TLS proxy the forwarded scheme is unknown there and
HSTS is not invented on parser errors (direct TLS still pins).
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from multidict import CIMultiDict

from config.http_server_config import HttpAuthConfig
from core.bridge_effect_store import BridgeEffectStore
from core.desktop_policy import DesktopPolicyStore
from core.task_run_storage import TaskRunStore
from server.http import app as http_app
from server.http.common.auth import (
    UI_AUTH_COOKIE,
    _principal_id_from_token,
    _ui_auth_cookie_value,
)
from server.http.common.effective_https import request_is_effectively_https
from server.ui_session_storage import InMemoryUISessionStorage

_HSTS = "max-age=31536000"
TEST_API_TOKEN = "test-api-token"  # noqa: S105 - test fixture value


class _StubAgent:
    pass


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> web.Application:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    monkeypatch.delenv("SLAVIK_EFFECTS_DISABLED", raising=False)
    dist = tmp_path / "ui" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>slavikai</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    owner_principal = _principal_id_from_token(TEST_API_TOKEN)
    return http_app.create_app(
        agent=cast(http_app.AgentProtocol, _StubAgent()),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        task_run_store=TaskRunStore(tmp_path / "task_runs.db"),
        bridge_effect_store=BridgeEffectStore(tmp_path / "bridge_effects.db"),
        desktop_policy_store=DesktopPolicyStore(
            tmp_path / "desktop_approvals.json",
            legacy_subject_principal_id=owner_principal,
        ),
        auth_config=HttpAuthConfig(
            api_token=TEST_API_TOKEN,
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
        effects_disabled=False,
    )


def _cookie_headers() -> dict[str, str]:
    return {"Cookie": f"{UI_AUTH_COOKIE}={_ui_auth_cookie_value(TEST_API_TOKEN)}"}


def _fake_request(*, secure: bool, headers: dict[str, str]) -> web.Request:
    return cast(
        web.Request,
        SimpleNamespace(secure=secure, headers=CIMultiDict(headers)),
    )


def test_predicate_direct_https_and_first_list_element() -> None:
    # TLS terminated by this process: HTTPS whatever the header says.
    assert request_is_effectively_https(_fake_request(secure=True, headers={}))
    assert request_is_effectively_https(
        _fake_request(secure=True, headers={"X-Forwarded-Proto": "http"})
    )
    # Behind the proxy: the first list element is the client-facing
    # scheme; case and surrounding whitespace are tolerated.
    for value in ("https", "HTTPS", " https ", "https, http", "https,http"):
        assert request_is_effectively_https(
            _fake_request(secure=False, headers={"X-Forwarded-Proto": value})
        ), value
    # Anything else is not HTTPS: plain http, a later https hop
    # behind an http client hop, garbage, empty, empty first
    # element, a parameterised token, or no header at all.
    for value in ("http", "http, https", "garbage", "", ", https", "https ; foo", "httpsx"):
        assert not request_is_effectively_https(
            _fake_request(secure=False, headers={"X-Forwarded-Proto": value})
        ), value
    assert not request_is_effectively_https(_fake_request(secure=False, headers={}))


def test_hook_emits_on_direct_https_and_strips_preset_on_http() -> None:
    async def run() -> None:
        response = web.Response(text="ok")
        response.headers.add("Strict-Transport-Security", "max-age=0")
        await http_app._response_security_headers(_fake_request(secure=True, headers={}), response)
        assert response.headers.getall("Strict-Transport-Security", []) == [_HSTS]

        plain = web.Response(text="ok")
        plain.headers.add("Strict-Transport-Security", "max-age=31536000; preload")
        plain.headers.add("Strict-Transport-Security", "max-age=0")
        await http_app._response_security_headers(_fake_request(secure=False, headers={}), plain)
        assert plain.headers.getall("Strict-Transport-Security", []) == []

    asyncio.run(run())


def test_hsts_across_response_classes_and_forwarded_proto_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path, monkeypatch)

    async def _preset(_request: web.Request) -> web.Response:
        # A handler trying to pin harder (or unpin) must lose: the
        # hook is the single point of truth in both directions.
        response = web.json_response({"ok": True})
        response.headers.add(
            "Strict-Transport-Security",
            "max-age=63072000; includeSubDomains; preload",
        )
        response.headers.add("Strict-Transport-Security", "max-age=0")
        return response

    async def _stream(_request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(_request)
        await response.write(b"data: {}\n\n")
        await response.write_eof()
        return response

    app.router.add_get("/ui/api/test-hsts-preset", _preset)
    app.router.add_get("/ui/api/test-hsts-stream", _stream)

    async def run() -> None:
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # Every response class, effectively HTTPS via the proxy
            # header: exactly the one contract value.
            cases: list[tuple[str, str, dict[str, str], int]] = [
                ("GET", "/healthz", {}, 200),
                ("GET", "/ui/api/status", {}, 401),
                ("DELETE", "/ui/api/folders", {"Origin": "https://evil.example"}, 403),
                ("GET", "/no-such-path", {}, 404),
                ("POST", "/healthz", {}, 405),
                ("GET", "/ui", {}, 302),
                ("GET", "/ui/", _cookie_headers(), 200),
                ("GET", "/ui/assets/app.js", _cookie_headers(), 200),
                ("GET", "/ui/api/status", _cookie_headers(), 200),
                ("GET", "/v1/models", {"Authorization": f"Bearer {TEST_API_TOKEN}"}, 200),
                ("GET", "/ui/api/test-hsts-preset", _cookie_headers(), 200),
                ("GET", "/ui/api/test-hsts-stream", _cookie_headers(), 200),
            ]
            for method, path, headers, expected_status in cases:
                for forwarded, expected in (("https", [_HSTS]), (None, [])):
                    request_headers = dict(headers)
                    if forwarded is not None:
                        request_headers["X-Forwarded-Proto"] = forwarded
                    response = await client.request(
                        method, path, headers=request_headers, allow_redirects=False
                    )
                    await response.read()
                    assert response.status == expected_status, (method, path, response.status)
                    assert response.headers.getall("Strict-Transport-Security", []) == expected, (
                        method,
                        path,
                        forwarded,
                    )

            # The forwarded-proto matrix on one plain route: first
            # list element decides, exactly as the cookie flag did.
            matrix: list[tuple[str | None, list[str]]] = [
                ("https", [_HSTS]),
                ("HTTPS", [_HSTS]),
                (" https ", [_HSTS]),
                ("https, http", [_HSTS]),
                ("http", []),
                ("http, https", []),
                ("garbage", []),
                ("", []),
                (", https", []),
                (None, []),
            ]
            for value, expected in matrix:
                headers = {} if value is None else {"X-Forwarded-Proto": value}
                response = await client.get("/healthz", headers=headers)
                await response.read()
                assert response.status == 200
                assert response.headers.getall("Strict-Transport-Security", []) == expected, value

            # Duplicate headers keep the existing first-header
            # semantics of the predicate (headers.get first-wins).
            for values, expected in (
                ([("X-Forwarded-Proto", "https"), ("X-Forwarded-Proto", "http")], [_HSTS]),
                ([("X-Forwarded-Proto", "http"), ("X-Forwarded-Proto", "https")], []),
            ):
                response = await client.get("/healthz", headers=values)
                await response.read()
                assert response.headers.getall("Strict-Transport-Security", []) == expected, values

            # The auth cookie Secure flag follows the same shared
            # predicate, unchanged: set behind an https hop, absent
            # on plain http.
            for forwarded, expect_secure in (("https", True), (None, False)):
                headers = {"Content-Type": "application/json"}
                if forwarded is not None:
                    headers["X-Forwarded-Proto"] = forwarded
                response = await client.post(
                    "/ui/api/auth/login",
                    json={"token": TEST_API_TOKEN},
                    headers=headers,
                )
                await response.read()
                assert response.status == 200, forwarded
                set_cookie = response.headers.get("Set-Cookie", "")
                assert UI_AUTH_COOKIE in set_cookie
                assert ("; Secure" in set_cookie) is expect_secure, set_cookie
        finally:
            await client.close()

    asyncio.run(run())


def _literal_sites(root: Path, needle: str) -> dict[str, int]:
    sites: dict[str, int] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        count = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and needle in node.value.lower()
        )
        if count:
            sites[str(path.relative_to(root))] = count
    return sites


def test_hsts_literal_only_at_the_single_emission_point() -> None:
    """The header name lives in one hook; a handler copy would drift."""
    root = Path(__file__).resolve().parents[1] / "server"
    sites = _literal_sites(root, "strict-transport-security")
    # The scan must not be vacuous: the hook itself names the header.
    assert sites, "empty scan"
    assert set(sites) == {str(Path("http") / "app.py")}, sites


def test_forwarded_proto_judged_only_in_the_shared_helper() -> None:
    """One effectively-https predicate for cookie flag and HSTS."""
    root = Path(__file__).resolve().parents[1] / "server"
    sites = _literal_sites(root, "x-forwarded-proto")
    assert sites, "empty scan"
    # The helper judges it; app.py and singleton_headers.py only
    # name it in prose (docstrings).  No handler re-judges it.
    assert set(sites) == {
        str(Path("http") / "common" / "effective_https.py"),
        str(Path("http") / "app.py"),
        str(Path("http") / "common" / "singleton_headers.py"),
    }, sites
