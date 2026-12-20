"""E08 anti-framing / nosniff contract for every application response.

The UI is a closed owner/member surface behind ambient browser auth
(Cloudflare Access / UI cookie). Nothing in the product embeds it in a
frame (no iframe consumer in ui/src or server/), so every response the
application prepares -- UI index, static assets, API JSON, SSE,
downloads, redirects and router/middleware errors -- must refuse
framing and MIME sniffing:

- ``X-Frame-Options: DENY`` (legacy browsers),
- ``Content-Security-Policy`` with the directives that do not fall
  back to ``default-src`` (``frame-ancestors``, ``base-uri``,
  ``form-action``) forced on every response, plus an explicit
  ``object-src 'none'`` (stronger than any ``default-src 'self'``):
  ``frame-ancestors 'none'`` (modern anti-framing),
  ``base-uri 'none'`` (no injected ``<base>`` may retarget the
  document's relative URLs), ``object-src 'none'`` (no
  ``<object>``/``<embed>`` plugin or external content; the product
  uses neither) and ``form-action 'self'`` (the only forms --
  AuthGate login and the plan panel -- submit same-origin via
  ``onSubmit``/``preventDefault`` with no ``action``, so a form can
  never post this surface's data cross-origin). The resource
  directives are forced from the same audit of what the UI actually
  loads: ``default-src 'self'``; ``script-src 'self'`` (the vite
  bundle has no inline script and no eval, shiki runs on its
  JavaScript regex engine -- the wasm engine compiled an embedded
  module and was the only reason for the wasm eval allowance,
  which is gone, so no wasm compilation is permitted -- and Monaco
  is bundled locally via ``loader.config`` with vite ``?worker``
  workers, so no external origin is named); ``style-src 'self'
  'unsafe-inline'`` (React style attributes, shiki span styles and
  Monaco's injected styles); ``img-src 'self' data: blob:``
  (bundled logo and attachment previews; external images in
  message markdown do not auto-load -- the renderer turns them
  into a click-through placeholder link, so untrusted markdown
  cannot make the viewer's browser contact an arbitrary host,
  leak IP/UA/timing to a tracking pixel, or issue cleartext
  requests to LAN/loopback services);
  ``font-src 'self' data:`` (no webfont of our own, Monaco codicon
  from the local bundle); ``connect-src 'self'`` (fetch and the
  chat EventSource only ever call ``/ui/api``);
  ``media-src 'self' blob: data:`` (TTS playback from a blob URL);
  ``worker-src 'self' blob:`` (Monaco's bundled workers; the
  product registers no worker or service worker of its own);
  ``frame-src 'none'`` and ``manifest-src 'none'`` (no iframe, no
  web app manifest anywhere in the product). Inline script, eval and
  wasm compilation, arbitrary-origin connect/img-less
  exfiltration channels and framing of other documents are refused
  by this set,
- ``X-Content-Type-Options: nosniff``,
- ``Referrer-Policy: no-referrer`` (URLs of this closed surface may
  carry session/path in the query; the browser must not leak even
  the origin to external targets navigated to from the UI),
- ``Permissions-Policy``: the only browser capabilities the product
  uses are the microphone (STT dictation, audio-only getUserMedia),
  clipboard-write and autoplay (TTS playback starts from
  ``Audio.play()`` after an async fetch, so ``autoplay=()`` would
  break it) and cross-origin-isolated (the COEP decision below;
  an empty allowlist would forbid the document being treated as
  cross-origin isolated at all), all ``(self)``; capabilities the
  product never uses
  (camera, geolocation, display-capture, payment, usb, serial,
  bluetooth, hid, midi, magnetometer, gyroscope, accelerometer,
  ambient-light-sensor, battery, idle-detection, local-fonts,
  screen-wake-lock, xr-spatial-tracking, fullscreen,
  picture-in-picture, publickey-credentials-get/-create, and the
  remaining documented capabilities the product never uses:
  clipboard-read (user paste events are not the Clipboard API),
  encrypted-media, web-share, gamepad, speaker-selection,
  storage-access, identity-credentials-get, otp-credentials,
  window-management, attribution-reporting, browsing-topics,
  private-state-token-issuance/-redemption, compute-pressure,
  captured-surface-control, ch-ua-high-entropy-values,
  deferred-fetch/-minimal, language-detector, language-model,
  translator, summarizer,
  on-device-speech-recognition, unload, web-app-installation)
  get an empty allowlist, so script running in this origin cannot
  even request them. There is no iframe consumer to delegate to.
  Honestly not restricted: ``aria-notify`` (an accessibility
  announcement channel, not a powerful capability) and
  ``local-network`` / ``loopback-network`` /
  ``local-network-access`` (the product itself may be served from
  loopback, LAN or Tailscale, so restricting local/loopback
  requests could break its own same-origin API),
- ``Cross-Origin-Opener-Policy: same-origin`` (the document does
  not share a browsing-context group with a cross-origin opener;
  the only ``window.open`` in the UI already nulls ``tab.opener``
  and navigates cross-origin without opener communication),
  ``Cross-Origin-Resource-Policy: same-origin`` (no cross-origin
  no-cors consumer may embed these responses; the UI is served by
  this app and no CORS is offered) and
  ``Cross-Origin-Embedder-Policy: require-corp``. The audit
  behind the value: the document loads no cross-origin
  subresource at all -- script, style, font, connect, media,
  worker and img are ``'self'``/blob/data (Monaco is bundled
  locally, external markdown images are placeholder links), and
  ``frame-src 'none'`` means no cross-origin iframe exists to
  refuse. ``credentialless`` was the earlier value while external
  markdown images still auto-loaded; with that class gone the
  stricter value costs nothing and a future cross-origin embed
  without CORP/CORS fails closed. With COOP ``same-origin`` the
  document is cross-origin isolated where the browser supports
  the value (Safari does not implement COEP and ignores it: no
  isolation there, and no breakage either).

A handler-set weaker value must not survive: the contract is applied
at the single ``on_response_prepare`` point, next to the neutral
``Server`` header. A handler CSP keeps its other directives; only the
forced directives above are rewritten, in every CSP header the
handler set (browsers intersect several CSP headers, so none may be
dropped or left weaker). Scope limit,
same as the Server header: aiohttp answers HTTP parser errors before
routing, without the hook -- those now carry the same contract via
_SecurityHeadersRequestHandler.handle_error (pinned by
tests/test_parser_error_headers_contract.py); only errors the
reverse proxy generates itself remain outside this process.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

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
from server.ui_session_storage import InMemoryUISessionStorage

_PERMISSIONS_POLICY = (
    "microphone=(self), clipboard-write=(self), autoplay=(self), "
    "cross-origin-isolated=(self), "
    "camera=(), geolocation=(), display-capture=(), payment=(), "
    "usb=(), serial=(), bluetooth=(), hid=(), midi=(), "
    "magnetometer=(), gyroscope=(), accelerometer=(), "
    "ambient-light-sensor=(), battery=(), idle-detection=(), "
    "local-fonts=(), screen-wake-lock=(), xr-spatial-tracking=(), "
    "fullscreen=(), picture-in-picture=(), "
    "publickey-credentials-get=(), publickey-credentials-create=(), "
    "clipboard-read=(), encrypted-media=(), web-share=(), gamepad=(), "
    "speaker-selection=(), storage-access=(), "
    "identity-credentials-get=(), otp-credentials=(), "
    "window-management=(), attribution-reporting=(), "
    "browsing-topics=(), private-state-token-issuance=(), "
    "private-state-token-redemption=(), compute-pressure=(), "
    "captured-surface-control=(), ch-ua-high-entropy-values=(), "
    "deferred-fetch=(), deferred-fetch-minimal=(), "
    "language-detector=(), "
    "language-model=(), translator=(), summarizer=(), "
    "on-device-speech-recognition=(), unload=(), "
    "web-app-installation=()"
)

_FORCED_CSP_DIRECTIVES = [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "media-src 'self' blob: data:",
    "worker-src 'self' blob:",
    "frame-src 'none'",
    "manifest-src 'none'",
    "frame-ancestors 'none'",
    "base-uri 'none'",
    "object-src 'none'",
    "form-action 'self'",
]

TEST_API_TOKEN = "framing-headers-test-token"  # noqa: S105 - test fixture


class _StubAgent:
    pass


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> web.Application:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    monkeypatch.delenv("SLAVIK_EFFECTS_DISABLED", raising=False)
    # A built UI in a tmp project root: index + one static asset, so the
    # FileResponse and add_static paths are exercised for real.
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


def _assert_contract(headers: object) -> None:
    get = headers.get  # type: ignore[attr-defined]
    assert get("X-Frame-Options") == "DENY"
    assert get("X-Content-Type-Options") == "nosniff"
    assert headers.getall("Referrer-Policy", []) == ["no-referrer"]
    assert headers.getall("Permissions-Policy", []) == [_PERMISSIONS_POLICY]
    assert headers.getall("Cross-Origin-Opener-Policy", []) == ["same-origin"]
    assert headers.getall("Cross-Origin-Resource-Policy", []) == ["same-origin"]
    assert headers.getall("Cross-Origin-Embedder-Policy", []) == ["require-corp"]
    csp = get("Content-Security-Policy") or ""
    directives = [part.strip() for part in csp.split(";") if part.strip()]
    for forced in _FORCED_CSP_DIRECTIVES:
        name = forced.split(None, 1)[0]
        matching = [d for d in directives if d.split(None, 1)[0].lower() == name]
        assert matching == [forced], csp


def test_every_response_class_refuses_framing_and_sniffing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _make_app(tmp_path, monkeypatch)

    async def _weak_headers(_request: web.Request) -> web.Response:
        # A handler trying to allow framing / sniffing must lose.
        return web.json_response(
            {"ok": True},
            headers={
                "X-Frame-Options": "SAMEORIGIN",
                "X-Content-Type-Options": "sniff",
                "Referrer-Policy": "unsafe-url",
                "Permissions-Policy": "camera=*, geolocation=*",
                "Cross-Origin-Opener-Policy": "unsafe-none",
                "Cross-Origin-Resource-Policy": "cross-origin",
                "Cross-Origin-Embedder-Policy": "unsafe-none",
                "Content-Security-Policy": (
                    "default-src *; script-src * 'unsafe-inline' 'unsafe-eval'; "
                    "style-src *; img-src *; font-src *; connect-src *; "
                    "media-src *; worker-src *; frame-src *; manifest-src *; "
                    "base-uri *; object-src *; form-action *; "
                    "upgrade-insecure-requests"
                ),
            },
        )

    async def _weak_frame_ancestors(_request: web.Request) -> web.Response:
        return web.json_response(
            {"ok": True},
            headers={
                "Content-Security-Policy": "frame-ancestors 'self'; default-src 'self'",
            },
        )

    async def _stream(_request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(_request)
        await response.write(b"data: {}\n\n")
        await response.write_eof()
        return response

    async def _multi_csp(_request: web.Request) -> web.Response:
        # Several CSP headers intersect in browsers; none may be
        # dropped, and a weaker frame-ancestors in any of them loses.
        response = web.json_response({"ok": True})
        response.headers.add("Content-Security-Policy", "script-src *; upgrade-insecure-requests")
        response.headers.add(
            "Content-Security-Policy",
            "frame-ancestors 'self'; form-action *; img-src *",
        )
        return response

    async def _multi_referrer(_request: web.Request) -> web.Response:
        # Duplicate weaker values must collapse to the single policy.
        response = web.json_response({"ok": True})
        response.headers.add("Referrer-Policy", "unsafe-url")
        response.headers.add("Referrer-Policy", "origin")
        response.headers.add("Permissions-Policy", "camera=*")
        response.headers.add("Permissions-Policy", "microphone=*")
        response.headers.add("Cross-Origin-Opener-Policy", "unsafe-none")
        response.headers.add("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
        response.headers.add("Cross-Origin-Resource-Policy", "cross-origin")
        response.headers.add("Cross-Origin-Resource-Policy", "same-site")
        response.headers.add("Cross-Origin-Embedder-Policy", "unsafe-none")
        response.headers.add("Cross-Origin-Embedder-Policy", "require-corp")
        return response

    app.router.add_get("/ui/api/test-multi-referrer", _multi_referrer)
    app.router.add_get("/ui/api/test-multi-csp", _multi_csp)
    app.router.add_get("/ui/api/test-weak-headers", _weak_headers)
    app.router.add_get("/ui/api/test-weak-frame", _weak_frame_ancestors)
    app.router.add_get("/ui/api/test-stream", _stream)

    async def run() -> None:
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            cases: list[tuple[str, str, dict[str, str], int]] = [
                # Public liveness, unauthenticated.
                ("GET", "/healthz", {}, 200),
                # Auth refusal from middleware.
                ("GET", "/ui/api/status", {}, 401),
                # Router errors: unknown path and wrong method.
                ("GET", "/no-such-path", {}, 404),
                ("POST", "/healthz", {}, 405),
                # UI redirect (HTTPFound raised by the handler).
                ("GET", "/ui", {}, 302),
                # UI index FileResponse and a static asset.
                ("GET", "/ui/", _cookie_headers(), 200),
                ("GET", "/ui/assets/app.js", _cookie_headers(), 200),
                # Authenticated API JSON.
                ("GET", "/ui/api/status", _cookie_headers(), 200),
                # Bearer automation lane.
                ("GET", "/v1/models", {"Authorization": f"Bearer {TEST_API_TOKEN}"}, 200),
                # Handler-set weaker values are overwritten / merged.
                ("GET", "/ui/api/test-weak-headers", _cookie_headers(), 200),
                ("GET", "/ui/api/test-weak-frame", _cookie_headers(), 200),
                ("GET", "/ui/api/test-multi-csp", _cookie_headers(), 200),
                ("GET", "/ui/api/test-multi-referrer", _cookie_headers(), 200),
                # Streaming (SSE-shaped) response.
                ("GET", "/ui/api/test-stream", _cookie_headers(), 200),
            ]
            for method, path, headers, expected_status in cases:
                response = await client.request(
                    method, path, headers=headers, allow_redirects=False
                )
                await response.read()
                assert response.status == expected_status, (method, path, response.status)
                _assert_contract(response.headers)
                if path == "/ui/api/test-weak-headers":
                    # Non-forced handler directives survive; every forced
                    # directive was rewritten to the contract value.
                    csp = response.headers.get("Content-Security-Policy") or ""
                    assert "upgrade-insecure-requests" in csp
                    assert "'unsafe-eval'" not in csp
                    assert "script-src *" not in csp
                    assert "connect-src *" not in csp
                if path == "/ui/api/test-multi-csp":
                    csps = response.headers.getall("Content-Security-Policy", [])
                    assert len(csps) == 2, csps
                    assert any("upgrade-insecure-requests" in csp for csp in csps)
                    assert all("script-src *" not in csp for csp in csps)
                    assert all("img-src *" not in csp for csp in csps)
                    for csp in csps:
                        directives = [part.strip() for part in csp.split(";") if part.strip()]
                        for forced in _FORCED_CSP_DIRECTIVES:
                            name = forced.split(None, 1)[0]
                            matching = [
                                d for d in directives if d.split(None, 1)[0].lower() == name
                            ]
                            assert matching == [forced], csp
                if path == "/ui/api/test-weak-frame":
                    csp = response.headers.get("Content-Security-Policy") or ""
                    assert "default-src 'self'" in csp
                    assert "frame-ancestors 'self'" not in csp
                    assert "example.com" not in csp
                    assert "base-uri 'self'" not in csp
                    assert "object-src 'self'" not in csp
        finally:
            await client.close()

    asyncio.run(run())


def test_no_handler_sets_referrer_policy_outside_the_single_hook() -> None:
    """The policy lives in one place; a handler copy would drift."""
    root = Path(__file__).resolve().parents[1] / "server"
    hook = Path("http") / "app.py"
    offenders = [
        str(path.relative_to(root))
        for path in sorted(root.rglob("*.py"))
        if path.relative_to(root) != hook
        and "referrer-policy" in path.read_text(encoding="utf-8").lower()
    ]
    assert offenders == []
    # The scan must not be vacuous: the hook itself names the header.
    assert "referrer-policy" in (root / hook).read_text(encoding="utf-8").lower()


def test_no_handler_sets_permissions_policy_outside_the_single_hook() -> None:
    """Same single-point rule for Permissions-Policy."""
    root = Path(__file__).resolve().parents[1] / "server"
    hook = Path("http") / "app.py"
    offenders = [
        str(path.relative_to(root))
        for path in sorted(root.rglob("*.py"))
        if path.relative_to(root) != hook
        and "permissions-policy" in path.read_text(encoding="utf-8").lower()
    ]
    assert offenders == []
    assert "permissions-policy" in (root / hook).read_text(encoding="utf-8").lower()


def test_no_handler_sets_cross_origin_policies_outside_the_single_hook() -> None:
    """Same single-point rule for COOP/CORP/COEP."""
    root = Path(__file__).resolve().parents[1] / "server"
    hook = Path("http") / "app.py"
    hook_text = (root / hook).read_text(encoding="utf-8").lower()
    for header in (
        "cross-origin-opener-policy",
        "cross-origin-resource-policy",
        "cross-origin-embedder-policy",
    ):
        offenders = [
            str(path.relative_to(root))
            for path in sorted(root.rglob("*.py"))
            if path.relative_to(root) != hook and header in path.read_text(encoding="utf-8").lower()
        ]
        assert offenders == [], header
        assert header in hook_text, header


def test_no_handler_sets_content_security_policy_outside_the_single_hook() -> None:
    """Same single-point rule for Content-Security-Policy."""
    root = Path(__file__).resolve().parents[1] / "server"
    hook = Path("http") / "app.py"
    offenders = [
        str(path.relative_to(root))
        for path in sorted(root.rglob("*.py"))
        if path.relative_to(root) != hook
        and "content-security-policy" in path.read_text(encoding="utf-8").lower()
    ]
    assert offenders == []
    assert "content-security-policy" in (root / hook).read_text(encoding="utf-8").lower()


def test_no_wasm_engine_creeps_back_into_ui_or_csp() -> None:
    """script-src carries no wasm eval allowance: nothing compiles wasm.

    The only wasm consumer was shiki's wasm regex engine; it now runs
    on the JavaScript regex engine. If a future change reintroduces
    the wasm engine or any direct WebAssembly use in ui/src,
    highlighting would break silently under the CSP -- this guard
    fails first and forces the CSP decision to be reopened
    explicitly. An empty scan (ui/src moved) is a failure, not a
    pass. Prose mentions in comments are not code: the scan looks
    for the import specifier, the factory name and the WebAssembly
    API namespace, none of which a comment in this tree contains.
    """
    repo = Path(__file__).resolve().parents[1]
    ui_src = repo / "ui" / "src"
    sources = [
        path
        for path in sorted(ui_src.rglob("*"))
        if path.is_file() and path.suffix in {".ts", ".tsx", ".js", ".jsx"}
    ]
    assert sources, "ui/src scan is empty"
    needles = ("engine/oniguruma", "createOnigurumaEngine", "WebAssembly.")
    offenders = [
        str(path.relative_to(repo))
        for path in sources
        if any(needle in path.read_text(encoding="utf-8") for needle in needles)
    ]
    assert offenders == []
    wasm_assets = [str(path.relative_to(repo)) for path in sorted(ui_src.rglob("*.wasm"))]
    assert wasm_assets == []
    server = repo / "server"
    csp_offenders = [
        str(path.relative_to(repo))
        for path in sorted(server.rglob("*.py"))
        if "wasm-unsafe-eval" in path.read_text(encoding="utf-8")
    ]
    assert csp_offenders == []


def test_no_external_img_allowance_creeps_back_into_csp() -> None:
    """img-src names no network scheme: markdown images do not load.

    External images in message markdown render as a placeholder
    link (ui/src/features/messages/markdown-renderer.tsx), so the
    forced CSP needs no http:/https: img allowance. If a future
    change re-adds one anywhere in server/, untrusted markdown
    regains the tracking / LAN-request channel -- this guard fails
    first and forces the decision to be reopened explicitly. An
    empty scan (the directive moved) is a failure, not a pass.
    """
    import re

    repo = Path(__file__).resolve().parents[1]
    server = repo / "server"
    directives = [
        match.group(0).strip().rstrip(".,")
        for path in sorted(server.rglob("*.py"))
        for match in re.finditer(r"img-src[^\"`;\n]*", path.read_text(encoding="utf-8"))
    ]
    assert directives, "img-src scan is empty"
    assert set(directives) == {"img-src 'self' data: blob:"}, directives
