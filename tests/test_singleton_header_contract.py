"""Duplicate singleton request headers fail closed as a class (E08).

Query duplicates, duplicate ``Content-Type``, duplicate ``If-Match``
and duplicate ``X-Slavik-Session`` already refuse instead of
first-wins.  The remaining singleton headers the server reads --
``Authorization``, ``Cf-Access-Jwt-Assertion``, the UI auth cookie,
``Origin``, ``Sec-Fetch-Site``, ``Idempotency-Key`` and
``Last-Event-ID`` -- were read with ``headers.get``/``cookies.get``,
so a duplicated header silently kept the first value: an ambiguous
credential, origin attestation, attempt identity or replay cursor
was resolved by header order, which a proxy or smuggled request can
reorder.  A duplicate now refuses with the surface's existing typed
code (or, for the replay cursor, the existing resync signal), even
when both occurrences agree.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from multidict import CIMultiDict

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import DummyAgent

REPO_ROOT = Path(__file__).resolve().parents[1]

SINGLETON_HEADERS = {
    "authorization",
    "cf-access-jwt-assertion",
    "origin",
    "sec-fetch-site",
    "idempotency-key",
    "last-event-id",
    "x-slavik-session",
    "content-type",
    "if-match",
    "host",
}


def _app(auth_config: HttpAuthConfig):
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=auth_config,
    )


def test_duplicate_origin_or_fetch_site_refuses_mutation() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app(HttpAuthConfig(api_token="", allow_unauth_local=True))))
        await client.start_server()
        try:
            same_origin = str(client.make_url("/")).rstrip("/")
            for headers, code in (
                (
                    CIMultiDict([("Origin", same_origin), ("Origin", same_origin)]),
                    "invalid_origin",
                ),
                (
                    CIMultiDict([("Origin", same_origin), ("Origin", "https://evil.example")]),
                    "invalid_origin",
                ),
                (
                    CIMultiDict(
                        [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "same-origin")]
                    ),
                    "invalid_origin",
                ),
                (
                    CIMultiDict(
                        [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")]
                    ),
                    "invalid_origin",
                ),
                # A duplicated Host under the bypass is the rebinding
                # guard's refusal, named for the authority itself.
                (
                    CIMultiDict(
                        [
                            ("Origin", same_origin),
                            ("Host", same_origin.split("://", 1)[1]),
                            ("Host", "evil.example"),
                        ]
                    ),
                    "invalid_host",
                ),
            ):
                refused = await client.post(
                    "/ui/api/folders", json={"name": "dup"}, headers=headers
                )
                assert refused.status == 403, headers
                assert (await refused.json())["error"]["code"] == code
            folders = await (await client.get("/ui/api/folders")).json()
            assert folders["folders"] == []
        finally:
            await client.close()

    asyncio.run(run())


def test_duplicate_authorization_is_not_a_credential() -> None:
    async def run() -> None:
        client = TestClient(
            TestServer(
                _app(
                    HttpAuthConfig(
                        api_token="test-api-token",
                        allow_unauth_local=False,
                        browser_auth_mode="token",
                    )
                )
            )
        )
        await client.start_server()
        try:
            single = await client.get(
                "/v1/models", headers={"Authorization": "Bearer test-api-token"}
            )
            assert single.status != 401
            for headers in (
                CIMultiDict(
                    [
                        ("Authorization", "Bearer test-api-token"),
                        ("Authorization", "Bearer test-api-token"),
                    ]
                ),
                CIMultiDict(
                    [
                        ("Authorization", "Bearer test-api-token"),
                        ("Authorization", "Bearer wrong"),
                    ]
                ),
            ):
                refused = await client.get("/v1/models", headers=headers)
                assert refused.status == 401, headers
        finally:
            await client.close()

    asyncio.run(run())


def test_duplicate_idempotency_key_refuses_before_execution() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app(HttpAuthConfig(api_token="", allow_unauth_local=True))))
        await client.start_server()
        try:
            same_origin = str(client.make_url("/")).rstrip("/")
            refused = await client.post(
                "/ui/api/chat/send",
                json={"content": "hello"},
                headers=CIMultiDict(
                    [
                        ("Origin", same_origin),
                        ("Idempotency-Key", "attempt-1"),
                        ("Idempotency-Key", "attempt-1"),
                    ]
                ),
            )
            assert refused.status == 400
            assert (await refused.json())["error"]["code"] == "duplicate_idempotency_key"
            # No session was created as a side effect of the refusal.
            sessions = await (await client.get("/ui/api/sessions")).json()
            assert sessions["sessions"] == []
        finally:
            await client.close()

    asyncio.run(run())


def test_no_singleton_header_first_wins_reads_in_server() -> None:
    """AST guard: singleton headers are read via getall, never .get."""
    offenders: list[str] = []
    scanned = 0
    for path in sorted((REPO_ROOT / "server").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        scanned += 1
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr in {"get", "getall"}):
                continue
            receiver = func.value
            if not (isinstance(receiver, ast.Attribute) and receiver.attr == "headers"):
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            name = node.args[0].value
            if (
                isinstance(name, str)
                and name.casefold() in SINGLETON_HEADERS
                and func.attr == "get"
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno} {name}")
    assert scanned > 0
    assert offenders == []


def test_duplicate_auth_cookie_is_not_a_credential() -> None:
    async def run() -> None:
        client = TestClient(
            TestServer(
                _app(
                    HttpAuthConfig(
                        api_token="test-api-token",
                        allow_unauth_local=False,
                        browser_auth_mode="token",
                    )
                )
            )
        )
        await client.start_server()
        try:
            login = await client.post("/ui/api/auth/login", json={"token": "test-api-token"})
            assert login.status == 200
            cookie_value = login.cookies["slavik_ui_auth"].value
            client.session.cookie_jar.clear()
            single = await client.get(
                "/ui/api/status",
                headers={"Cookie": f"slavik_ui_auth={cookie_value}"},
            )
            assert single.status == 200
            for cookie_header in (
                f"slavik_ui_auth={cookie_value}; slavik_ui_auth={cookie_value}",
                f"slavik_ui_auth={cookie_value}; slavik_ui_auth=wrong",
            ):
                refused = await client.get("/ui/api/status", headers={"Cookie": cookie_header})
                assert refused.status == 401, cookie_header
            # Two Cookie header lines carrying the name once each are
            # the same ambiguity.
            refused = await client.get(
                "/ui/api/status",
                headers=CIMultiDict(
                    [
                        ("Cookie", f"slavik_ui_auth={cookie_value}"),
                        ("Cookie", f"slavik_ui_auth={cookie_value}"),
                    ]
                ),
            )
            assert refused.status == 401
        finally:
            await client.close()

    asyncio.run(run())


def test_duplicate_idempotency_key_refuses_plan_and_v1() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app(HttpAuthConfig(api_token="", allow_unauth_local=True))))
        await client.start_server()
        try:
            same_origin = str(client.make_url("/")).rstrip("/")
            headers = CIMultiDict(
                [
                    ("Origin", same_origin),
                    ("Idempotency-Key", "attempt-1"),
                    ("Idempotency-Key", "attempt-2"),
                ]
            )
            plan = await client.post("/ui/api/plan/execute", json={}, headers=headers)
            assert plan.status == 400
            assert (await plan.json())["error"]["code"] == "duplicate_idempotency_key"
            v1 = await client.post(
                "/v1/chat/completions",
                json={"model": "slavikai", "messages": [{"role": "user", "content": "hi"}]},
                headers=headers,
            )
            assert v1.status == 400
            assert (await v1.json())["error"]["code"] == "duplicate_idempotency_key"
        finally:
            await client.close()

    asyncio.run(run())


def test_duplicate_last_event_id_resyncs_instead_of_replaying() -> None:
    async def run() -> None:
        client = TestClient(TestServer(_app(HttpAuthConfig(api_token="", allow_unauth_local=True))))
        await client.start_server()
        try:
            created = await client.post("/ui/api/sessions")
            assert created.status in {200, 201}
            session_id = (await created.json())["session"]["session_id"]
            response = await client.get(
                f"/ui/api/chat/events/{session_id}",
                headers=CIMultiDict([("Last-Event-ID", "1"), ("Last-Event-ID", "2")]),
            )
            assert response.status == 200
            chunk = await asyncio.wait_for(response.content.read(65536), timeout=5)
            assert b"resync_required" in chunk
            response.close()
        finally:
            await client.close()

    asyncio.run(run())
