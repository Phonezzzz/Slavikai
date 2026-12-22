"""Cross-site request forgery contract for ambient-auth API surfaces.

The UI API authenticates by ambient browser state (Cloudflare Access
cookie exchanged for a JWT at the edge, the UI auth cookie, or the
loopback local bypass which needs no credential at all), and the
local bypass also admits the automation surfaces.  A cross-site page
in the owner's browser can therefore POST to these surfaces (form or
``fetch`` no-cors with a ``text/plain`` JSON body, which the handlers
parse regardless of content type) unless the server checks the
browser-attested origin.  Mutations therefore require positive same-origin attestation
(``Origin`` or ``Sec-Fetch-Site: same-origin``) unless the request
carries a Bearer ``Authorization`` header, which a cross-site page
cannot attach; absence of ``Origin`` alone proves nothing about the client.
"""

from __future__ import annotations

import asyncio

from aiohttp.test_utils import TestClient, TestServer
from yarl import URL

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.metrics import metrics_snapshot
from server.ui_session_storage import InMemoryUISessionStorage
from tests.conftest import RAW_NO_ORIGIN_HEADER
from tests.ui_api.fakes import DummyAgent

EVIL_ORIGIN = "https://evil.example"


def _local_bypass_app():
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


def _token_app():
    """Public-authority scenarios run credential-bound, not bypass.

    Under the local bypass a foreign Host authority is refused as
    DNS rebinding before the CSRF guard (see
    test_host_rebinding_contract.py), so the https public-origin
    shapes below -- the Cloudflare deployment's -- are exercised in
    token mode with the UI cookie, where the CSRF guard is the
    deciding check.
    """
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(
            api_token="csrf-test-token",
            allow_unauth_local=False,
            browser_auth_mode="token",
        ),
    )


async def _login_cookie(client: TestClient) -> dict[str, str]:
    login = await client.post(
        "/ui/api/auth/login",
        json={"token": "csrf-test-token"},
        headers={"Origin": str(client.make_url("/")).rstrip("/")},
    )
    assert login.status == 200
    cookie = login.cookies["slavik_ui_auth"].value
    return {"Cookie": f"slavik_ui_auth={cookie}"}


def _invalid_origin_denials() -> int:
    snapshot = metrics_snapshot()
    metrics = snapshot["metrics"]
    assert isinstance(metrics, dict)
    series = metrics["auth_denials_total"]
    assert isinstance(series, list)
    for entry in series:
        assert isinstance(entry, dict)
        labels = entry["labels"]
        assert isinstance(labels, dict)
        if labels.get("reason") == "invalid_origin":
            value = entry["value"]
            assert isinstance(value, int)
            return value
    return 0


def test_cross_site_mutations_are_refused_before_the_handler() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            same_origin = str(client.make_url("/")).rstrip("/")
            before = _invalid_origin_denials()

            # Cross-site browser POST (form / no-cors fetch): refused,
            # and the handler never ran, so no folder exists.
            refused = await client.post(
                "/ui/api/folders",
                json={"name": "csrf-folder"},
                headers={"Origin": EVIL_ORIGIN},
            )
            assert refused.status == 403
            payload = await refused.json()
            assert payload["error"]["code"] == "invalid_origin"
            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []

            # Fetch metadata alone (no Origin) also attests cross-site.
            refused_meta = await client.post(
                "/ui/api/folders",
                json={"name": "csrf-meta"},
                headers={"Sec-Fetch-Site": "cross-site"},
            )
            assert refused_meta.status == 403
            assert (await refused_meta.json())["error"]["code"] == "invalid_origin"

            # A same-site (sibling subdomain) attestation is not
            # same-origin, even with a matching Origin header value.
            refused_same_site = await client.post(
                "/ui/api/folders",
                json={"name": "csrf-same-site"},
                headers={"Origin": same_origin, "Sec-Fetch-Site": "same-site"},
            )
            assert refused_same_site.status == 403

            # Sandboxed / opaque origins serialize as "null".
            refused_null = await client.post(
                "/ui/api/folders",
                json={"name": "csrf-null"},
                headers={"Origin": "null"},
            )
            assert refused_null.status == 403

            # Malformed and path-carrying Origin values never match.
            for bad_origin in ("not a url", f"{same_origin}/path", f"{same_origin}, {EVIL_ORIGIN}"):
                refused_bad = await client.post(
                    "/ui/api/folders",
                    json={"name": "csrf-bad"},
                    headers={"Origin": bad_origin},
                )
                assert refused_bad.status == 403, bad_origin

            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []
            assert _invalid_origin_denials() > before

            # Absence of Origin is not proof of a non-browser client:
            # an unattested ambient-auth mutation is refused, as is
            # Sec-Fetch-Site: none (no same-origin attestation).
            unattested = await client.post(
                "/ui/api/folders",
                json={"name": "no-origin"},
                headers={RAW_NO_ORIGIN_HEADER: "1"},
            )
            assert unattested.status == 403
            assert (await unattested.json())["error"]["code"] == "invalid_origin"
            unattested_none = await client.post(
                "/ui/api/folders",
                json={"name": "fetch-none"},
                headers={"Sec-Fetch-Site": "none"},
            )
            assert unattested_none.status == 403

            # The real UI attests same-origin (Origin and/or fetch
            # metadata) and keeps working.
            created = await client.post(
                "/ui/api/folders",
                json={"name": "ui-folder"},
                headers={"Origin": same_origin, "Sec-Fetch-Site": "same-origin"},
            )
            assert created.status == 200
            created_meta = await client.post(
                "/ui/api/folders",
                json={"name": "meta-folder"},
                headers={"Sec-Fetch-Site": "same-origin"},
            )
            assert created_meta.status == 200
            # A public authority under the credential-less bypass is
            # the DNS-rebinding shape whatever scheme the Origin
            # claims: refused as invalid_host before the CSRF guard.
            # The https public-origin pass lives in the token-mode
            # scenarios below.
            for origin in ("http://example.test", "https://example.test"):
                rebound = await client.post(
                    "/ui/api/folders",
                    json={"name": "rebound-folder"},
                    headers={"Origin": origin, "Host": "example.test"},
                )
                assert rebound.status == 403
                assert (await rebound.json())["error"]["code"] == "invalid_host"

            folders = await (await client.get("/ui/api/folders")).json()
            assert {folder["name"] for folder in folders["folders"]} == {
                "ui-folder",
                "meta-folder",
            }
        finally:
            await client.close()

    asyncio.run(run())


def test_automation_surfaces_refuse_cross_site_mutations_under_local_bypass() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for path, body in (
                ("/v1/chat/completions", {"model": "x", "messages": []}),
                ("/slavik/feedback", {"interaction_id": "x", "rating": "good"}),
                ("/slavik/approve-session", {"session_id": "x"}),
            ):
                refused = await client.post(path, json=body, headers={"Origin": EVIL_ORIGIN})
                assert refused.status == 403, path
                assert (await refused.json())["error"]["code"] == "invalid_origin"
            # Under the local bypass there is no credential, so an
            # unattested automation mutation is refused too.
            unattested = await client.post(
                "/slavik/feedback",
                json={"interaction_id": "missing", "rating": "good", "labels": []},
                headers={RAW_NO_ORIGIN_HEADER: "1"},
            )
            assert unattested.status == 403
            assert (await unattested.json())["error"]["code"] == "invalid_origin"
        finally:
            await client.close()

    asyncio.run(run())


def test_cross_site_fetch_metadata_refuses_ui_api_reads_but_not_navigation() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            # Effectful GET surfaces must not be triggerable cross-site
            # (img/script tags carry ambient auth but no Origin on GET).
            refused = await client.get("/ui/api/status", headers={"Sec-Fetch-Site": "cross-site"})
            assert refused.status == 403
            assert (await refused.json())["error"]["code"] == "invalid_origin"

            refused_origin = await client.get("/ui/api/status", headers={"Origin": EVIL_ORIGIN})
            assert refused_origin.status == 403

            for fetch_site in ("same-origin", "none"):
                allowed = await client.get("/ui/api/status", headers={"Sec-Fetch-Site": fetch_site})
                assert allowed.status == 200, fetch_site

            # Plain navigation / health are not API surfaces.
            health = await client.get("/healthz", headers={"Sec-Fetch-Site": "cross-site"})
            assert health.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_login_and_logout_are_guarded_despite_being_public_paths() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="test-token",
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            for path in ("/ui/api/auth/login", "/ui/api/auth/logout"):
                refused = await client.post(
                    path,
                    json={"token": "test-token"},
                    headers={"Origin": EVIL_ORIGIN},
                )
                assert refused.status == 403, path
                assert (await refused.json())["error"]["code"] == "invalid_origin"
            # Same-origin login still works.
            login = await client.post(
                "/ui/api/auth/login",
                json={"token": "test-token"},
                headers={"Origin": str(client.make_url("/")).rstrip("/")},
            )
            assert login.status == 200
        finally:
            await client.close()

    asyncio.run(run())


def test_bearer_mutations_need_no_origin_attestation() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="test-token",
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # A Bearer Authorization header is the exemption proof: a
            # cross-site page cannot attach it without a CORS
            # preflight this server never grants.
            allowed = await client.post(
                "/slavik/feedback",
                json={"interaction_id": "missing", "rating": "good", "labels": []},
                headers={"Authorization": "Bearer test-token"},
            )
            assert allowed.status != 403
            # Token validity is the auth gate's decision, not the
            # CSRF guard's: a wrong token still gets its 401.
            refused = await client.post(
                "/slavik/feedback",
                json={"interaction_id": "missing", "rating": "good", "labels": []},
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert refused.status == 401
            # Even a Bearer header does not override a browser-
            # attested foreign origin.
            refused_foreign = await client.post(
                "/slavik/feedback",
                json={"interaction_id": "missing", "rating": "good", "labels": []},
                headers={
                    "Authorization": "Bearer test-token",
                    "Origin": EVIL_ORIGIN,
                },
            )
            assert refused_foreign.status == 403
        finally:
            await client.close()

    asyncio.run(run())


def test_respelled_api_paths_never_reach_a_handler_cross_site() -> None:
    """Prefix classification fails closed for respelled paths.

    ``auth_gate_middleware`` classifies by ``request.path`` prefix,
    so a respelling that escapes the prefix must also escape the
    router: spellings that normalize into the guarded prefix are
    refused by the guard (403), the rest 404 before any handler.
    No spelling may create the folder cross-site.
    """

    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for spelling in (
                "/ui//api/folders",
                "/ui/./api/folders",
                "/ui/api/../api/folders",
                "/UI/API/folders",
                "/ui%2Fapi%2Ffolders",
                "%2Fui%2Fapi%2Ffolders",
                "/ui/api%2Ffolders",
                "/v1//chat/completions",
                "/slavik//feedback",
            ):
                refused = await client.post(
                    URL(spelling, encoded=True),
                    json={"name": "respelled"},
                    headers={"Origin": EVIL_ORIGIN},
                )
                assert refused.status in {403, 404}, (spelling, refused.status)
            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []
        finally:
            await client.close()

    asyncio.run(run())


def test_explicit_default_port_is_the_same_origin() -> None:
    """A default port spelled out is not a foreign origin.

    Browsers omit the default port from ``Origin``, but a proxy may
    keep it in ``Host`` (and operator tooling may spell it in
    ``Origin``); refusing that spelling would reject legitimate
    same-origin mutations.  A non-default port is a different
    authority and must still match exactly.
    """

    async def run() -> None:
        client = TestClient(TestServer(_token_app()))
        await client.start_server()
        try:
            cookie = await _login_cookie(client)
            for name, headers in (
                (
                    "host-default-port",
                    {"Origin": "https://example.test", "Host": "example.test:443"},
                ),
                (
                    "origin-default-port",
                    {"Origin": "https://example.test:443", "Host": "example.test"},
                ),
                (
                    "both-default-port",
                    {"Origin": "https://example.test:443", "Host": "example.test:443"},
                ),
            ):
                created = await client.post(
                    "/ui/api/folders", json={"name": name}, headers={**cookie, **headers}
                )
                assert created.status == 200, (name, created.status)
            for name, headers in (
                (
                    "non-default-port-mismatch",
                    {"Origin": "https://example.test:8443", "Host": "example.test"},
                ),
                (
                    "host-non-default-port",
                    {"Origin": "https://example.test", "Host": "example.test:8443"},
                ),
                (
                    "wrong-default-port",
                    {"Origin": "https://example.test:80", "Host": "example.test"},
                ),
            ):
                refused = await client.post(
                    "/ui/api/folders", json={"name": name}, headers={**cookie, **headers}
                )
                assert refused.status == 403, (name, refused.status)
            folders = await (await client.get("/ui/api/folders", headers=cookie)).json()
            assert {folder["name"] for folder in folders["folders"]} == {
                "host-default-port",
                "origin-default-port",
                "both-default-port",
            }
        finally:
            await client.close()

    asyncio.run(run())


def test_malformed_origin_is_refused_typed_never_500() -> None:
    """A scheme-less or otherwise malformed Origin is a 403.

    ``Origin: //example.test`` parses with an authority matching
    Host but is not an absolute URL; serializing its origin raises
    in yarl, which must not turn a malformed header into a 500.
    """

    async def run() -> None:
        client = TestClient(TestServer(_token_app()))
        await client.start_server()
        try:
            cookie = await _login_cookie(client)
            for bad_origin in (
                "//example.test",
                "example.test",
                "https:example.test",
                "ftp://example.test",
                "https://example.test:99999",
            ):
                refused = await client.post(
                    "/ui/api/folders",
                    json={"name": "malformed"},
                    headers={**cookie, "Origin": bad_origin, "Host": "example.test"},
                )
                assert refused.status == 403, (bad_origin, refused.status)
                assert (await refused.json())["error"]["code"] == "invalid_origin"
            folders = await (await client.get("/ui/api/folders", headers=cookie)).json()
            assert folders["folders"] == []
        finally:
            await client.close()

    asyncio.run(run())
