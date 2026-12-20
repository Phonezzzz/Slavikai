"""Typed router refusals (404/405) as a class (E08).

Every handler refusal on the machine surfaces is typed JSON with a
stable ``error.code`` -- except the two refusals no handler produces:
an unmatched path and a matched path with the wrong method answered
with aiohttp's bare ``text/plain`` ``404: Not Found`` /
``405: Method Not Allowed``, so a client parsing ``error.code`` (the
UI, automation lanes) broke on exactly the refusals that say "this
endpoint does not exist / not with that method".  The ``Allow``
header aiohttp sends with a 405 was also nowhere pinned by contract.

The router refusal contract is now closed for the machine surfaces
(``/ui/api/``, ``/v1/``, ``/slavik/``, ``/healthz``): one middleware
turns the router's ``HTTPNotFound`` / ``HTTPMethodNotAllowed`` into
typed JSON (``not_found`` / ``method_not_allowed``), ``Allow`` is
preserved and mirrored in ``details.allow``, and classification uses
the normalized path so respelled API paths (repeated slashes, dot
segments) classify as the surface they spell, like the cache
contract.  Document and static-asset surfaces are honestly outside
the class: they are the browser surface and keep the router's plain
refusal.  Auth and CSRF precedence is unchanged -- an unauthenticated
API request is still refused 401 before routing (route existence does
not leak), and a cross-site mutation is still 403 ``invalid_origin``
even when the method is also wrong.  No CORS is invented: ``OPTIONS``
is a typed 405 naming the allowed methods.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http import app as http_app
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import DummyAgent

_API_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")


def _local_bypass_app():  # type: ignore[no-untyped-def]
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


def test_unmatched_api_paths_are_typed_not_found() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        try:
            for path in (
                "/ui/api/no-such-route",
                "/v1/no-such-route",
                "/slavik/no-such-route",
                "/ui/api",
                # Respelled API paths classify as the surface they
                # spell, like the private-cache contract.
                "/ui//api/no-such-route",
                "/ui/./api/no-such-route",
                "/elsewhere/../ui/api/no-such-route",
            ):
                refused = await client.get(path)
                assert refused.status == 404, path
                assert refused.content_type == "application/json", path
                payload = await refused.json()
                assert payload["error"]["code"] == "not_found", path
                # The client-supplied path is never echoed back.
                assert "no-such-route" not in payload["error"]["message"], path
            # HEAD mirrors GET without a body.
            head = await client.head("/ui/api/no-such-route")
            assert head.status == 404
            assert head.content_type == "application/json"
        finally:
            await client.close()

    asyncio.run(run())


def test_wrong_method_is_typed_with_allow() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        origin = f"http://{client.host}:{client.port}"
        try:
            cases = (
                ("DELETE", "/ui/api/folders", {"GET", "HEAD", "POST"}),
                ("PUT", "/v1/models", {"GET", "HEAD"}),
                ("OPTIONS", "/v1/chat/completions", {"POST"}),
                ("POST", "/healthz", {"GET", "HEAD"}),
                ("PATCH", "/slavik/feedback", {"POST"}),
            )
            for method, path, expected_allow in cases:
                refused = await client.request(method, path, headers={"Origin": origin})
                assert refused.status == 405, (method, path)
                assert refused.content_type == "application/json", (method, path)
                payload = await refused.json()
                assert payload["error"]["code"] == "method_not_allowed", (method, path)
                allow = {
                    item.strip()
                    for item in refused.headers.get("Allow", "").split(",")
                    if item.strip()
                }
                assert allow == expected_allow, (method, path)
                assert set(payload["error"]["details"]["allow"]) == expected_allow, (
                    method,
                    path,
                )
        finally:
            await client.close()

    asyncio.run(run())


def test_every_api_route_refuses_options_typed_with_full_allow() -> None:
    """Inventory: the contract covers the whole registered surface."""

    async def run() -> None:
        app = _local_bypass_app()
        client = TestClient(TestServer(app))
        await client.start_server()
        checked = 0
        try:
            # The same canonical path may be registered as several
            # resources (one per add_* call); Allow names them all.
            by_canonical: dict[str, set[str]] = {}
            for resource in app.router.resources():
                canonical = resource.canonical
                if canonical != "/healthz" and not canonical.startswith(_API_PREFIXES):
                    continue
                by_canonical.setdefault(canonical, set()).update(route.method for route in resource)
            for canonical, methods in sorted(by_canonical.items()):
                if not methods or "OPTIONS" in methods:
                    continue
                path = re.sub(r"\{[^}]+\}", "x", canonical)
                refused = await client.options(path)
                assert refused.status == 405, canonical
                payload = await refused.json()
                assert payload["error"]["code"] == "method_not_allowed", canonical
                allow = {
                    item.strip()
                    for item in refused.headers.get("Allow", "").split(",")
                    if item.strip()
                }
                # Allow names every method registered for the path;
                # a literal path may also match a sibling pattern
                # resource (approvals/reset-invalid vs
                # approvals/{approval_id}), whose methods the router
                # legitimately adds for that concrete path.
                assert methods <= allow, canonical
                assert set(payload["error"]["details"]["allow"]) == allow, canonical
                checked += 1
            # An empty inventory scan is a failure, not a pass.
            assert checked >= 50, checked
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("with_assets", [False, True])
def test_document_and_static_surfaces_keep_the_router_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_assets: bool
) -> None:
    # Keep route registration independent of the developer's local UI build.
    # An unregistered asset prefix is a router miss; a mounted static route
    # returns aiohttp's FileResponse 404 for a missing file.
    monkeypatch.setattr(http_app.api, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    if with_assets:
        assets = tmp_path / "ui" / "dist" / "assets"
        assets.mkdir(parents=True)
        (assets / "present.js").write_text("console.log(1)", encoding="utf-8")

    async def run() -> None:
        client = TestClient(TestServer(_local_bypass_app()))
        await client.start_server()
        origin = f"http://{client.host}:{client.port}"
        try:
            document = await client.get("/no-such-page")
            assert document.status == 404
            assert document.content_type == "text/plain"
            if with_assets:
                present = await client.get("/ui/assets/present.js")
                assert present.status == 200
                assert await present.text() == "console.log(1)"
            static = await client.get("/ui/assets/nope.js")
            assert static.status == 404
            assert static.headers.getall("Cache-Control", []) == ["no-store"]
            if with_assets:
                assert static.content_type != "application/json"
                assert await static.read() == b""
            else:
                assert static.content_type == "text/plain"
            wrong_method = await client.delete("/", headers={"Origin": origin})
            assert wrong_method.status == 405
            assert wrong_method.content_type == "text/plain"
        finally:
            await client.close()

    asyncio.run(run())


def test_auth_and_csrf_precedence_is_unchanged() -> None:
    async def run() -> None:
        app = create_app(
            agent=DummyAgent(),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="sekret-token",
                browser_auth_mode="token",
                owner_email="owner@example.com",
            ),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # Route existence does not leak before auth: matched and
            # unmatched API paths refuse identically.
            for path in ("/ui/api/folders", "/ui/api/no-such-route"):
                refused = await client.get(path)
                assert refused.status == 401, path
                assert (await refused.json())["error"]["code"] == "unauthorized", path
            options = await client.options("/ui/api/folders")
            assert options.status == 401
            # A cross-site mutation is refused as cross-site even
            # when the method is also wrong for the route.
            cross_site = await client.delete(
                "/ui/api/folders", headers={"Origin": "https://evil.example"}
            )
            assert cross_site.status == 403
            assert (await cross_site.json())["error"]["code"] == "invalid_origin"
        finally:
            await client.close()

    asyncio.run(run())
