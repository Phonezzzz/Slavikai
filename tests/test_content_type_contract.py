"""Content-Type contract for request bodies (E08, slice 28).

The strict JSON parser is the single point every JSON body reader
passes through, but it never looked at ``Content-Type``: a valid JSON
object was accepted under ``text/plain``,
``application/x-www-form-urlencoded`` (the ``curl -d`` default) or no
header at all, while two handlers required ``application/json`` via
``request.content_type`` -- which still admits any ``charset`` for a
UTF-8-only parser.  A present JSON body now requires exactly one
``Content-Type: application/json`` (only ``charset=utf-8`` may ride
along); anything else is a typed 415 before parsing or side effects.
An absent/empty body on ``allow_empty`` handlers keeps working with
no header at all, because the UI sends bodyless POSTs that way.  The
one multipart surface (STT) refuses a non-multipart type with the
same typed 415 instead of a generic 400.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from multidict import CIMultiDict

from server.http.common.json_body import json_object_or_error

ROOT = Path(__file__).resolve().parents[1]


async def _echo(request: web.Request) -> web.Response:
    payload, error = await json_object_or_error(request)
    if error is not None:
        return error
    assert payload is not None
    return web.json_response({"ok": True, "keys": sorted(payload)})


async def _echo_allow_empty(request: web.Request) -> web.Response:
    payload, error = await json_object_or_error(request, allow_empty=True, allow_null=True)
    if error is not None:
        return error
    assert payload is not None
    return web.json_response({"ok": True, "keys": sorted(payload)})


def _app() -> web.Application:
    app = web.Application()
    app.router.add_post("/echo", _echo)
    app.router.add_post("/echo-allow-empty", _echo_allow_empty)
    return app


def test_non_json_content_types_refused_415() -> None:
    asyncio.run(_non_json_checks())


async def _non_json_checks() -> None:
    async with TestClient(TestServer(_app())) as client:
        for headers in (
            {"Content-Type": "text/plain"},
            {"Content-Type": "application/x-www-form-urlencoded"},
            {"Content-Type": "application/vnd.api+json"},
            {"Content-Type": "application/json; charset=windows-1251"},
            {"Content-Type": "application/json; charset=utf-8; charset=windows-1251"},
            {"Content-Type": "application/json; boundary=abc"},
            {"Content-Type": "application/jsonx"},
            {},
        ):
            response = await client.post("/echo", data=b'{"x": 1}', headers=headers)
            assert response.status == 415, (headers, response.status)
            body = await response.json()
            assert body["error"]["code"] == "unsupported_media_type", headers
            assert "x" not in body["error"]["message"]

        duplicate = CIMultiDict(
            [("Content-Type", "application/json"), ("Content-Type", "text/plain")]
        )
        response = await client.post("/echo", data=b'{"x": 1}', headers=duplicate)
        assert response.status == 415
        assert (await response.json())["error"]["code"] == "unsupported_media_type"


def test_json_content_type_spellings_accepted() -> None:
    asyncio.run(_accepted_checks())


async def _accepted_checks() -> None:
    async with TestClient(TestServer(_app())) as client:
        for headers in (
            {"Content-Type": "application/json"},
            {"Content-Type": "application/json; charset=utf-8"},
            {"Content-Type": "application/json; charset=UTF-8"},
            {"Content-Type": 'application/json; charset="utf-8"'},
            {"Content-Type": " Application/JSON ; Charset = utf-8 "},
            {"Content-Type": "application/json;"},
            {"Content-Type": "application/json; charset=utf-8;"},
            {"Content-Type": "application/json;; charset=utf-8"},
        ):
            response = await client.post("/echo", data=b'{"x": 1}', headers=headers)
            assert response.status == 200, (headers, response.status)
            assert (await response.json())["keys"] == ["x"]


def test_empty_body_allow_empty_needs_no_content_type() -> None:
    asyncio.run(_empty_checks())


async def _empty_checks() -> None:
    async with TestClient(TestServer(_app())) as client:
        absent = await client.post("/echo-allow-empty")
        assert absent.status == 200
        assert (await absent.json())["keys"] == []

        whitespace = await client.post(
            "/echo-allow-empty", data=b"  ", headers={"Content-Type": "text/plain"}
        )
        assert whitespace.status == 200

        # A present JSON value under a wrong type still refuses, even
        # on an allow_empty/allow_null handler.
        null_body = await client.post(
            "/echo-allow-empty", data=b"null", headers={"Content-Type": "text/plain"}
        )
        assert null_body.status == 415
        object_body = await client.post(
            "/echo-allow-empty", data=b'{"x": 1}', headers={"Content-Type": "text/plain"}
        )
        assert object_body.status == 415

        # Without allow_empty, an empty body under a wrong type is the
        # same typed 415, not a JSON syntax error.
        empty = await client.post("/echo", data=b"", headers={"Content-Type": "text/plain"})
        assert empty.status == 415
        assert (await empty.json())["error"]["code"] == "unsupported_media_type"


def test_body_readers_go_through_the_single_point() -> None:
    """Guard: no handler reads a body or a Content-Type on its own.

    Every JSON reader passes through ``json_body`` (where the
    contract lives); the single multipart reader is STT.  A new
    ``request.json()``/``request.read()``/``request.content_type``
    outside those points would silently reopen the class.
    """
    http_root = ROOT / "server" / "http"
    files = sorted(http_root.rglob("*.py"))
    assert len(files) > 20, "empty scan must fail, not pass"

    body_reads: list[str] = []
    content_types: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                owner = node.func.value
                if isinstance(owner, ast.Name) and owner.id == "request":
                    if node.func.attr in {"json", "read", "text", "post", "multipart"}:
                        body_reads.append(
                            f"{path.relative_to(ROOT)}:{node.lineno}:{node.func.attr}"
                        )
                if (
                    isinstance(owner, ast.Attribute)
                    and owner.attr == "headers"
                    and isinstance(owner.value, ast.Name)
                    and owner.value.id == "request"
                    and node.func.attr in {"get", "getall"}
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.lower() == "content-type"
                ):
                    content_types.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr in {"content_type", "charset"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "request"
            ):
                content_types.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            if (
                isinstance(node, ast.Attribute)
                and node.attr in {"content", "payload"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "request"
            ):
                body_reads.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.attr}")

    readers = sorted(
        f"{path}:{attr}" for path, _line, attr in (item.rsplit(":", 2) for item in body_reads)
    )
    assert readers == [
        # The one JSON reader parses, and drains a body a gate
        # refused on its declaration (bounded, unparsed) so the
        # typed refusal is deliverable.
        "server/http/common/json_body.py:read",
        "server/http/common/json_body.py:read",
        "server/http/handlers/settings.py:multipart",
    ], body_reads
    # The one place that may look at the declared type is json_body.
    assert {item.rsplit(":", 1)[0] for item in content_types} <= {
        "server/http/common/json_body.py"
    }, content_types
    assert content_types, "guard must see the contract point, not an empty scan"


def test_real_login_route_refuses_text_plain_json() -> None:
    asyncio.run(_login_checks())


async def _login_checks() -> None:
    from config.http_server_config import HttpAuthConfig
    from server.http.common.request_identity import RequestIdentity
    from server.http.handlers.auth import handle_ui_auth_login

    @web.middleware
    async def owner_identity(request, handler):  # type: ignore[no-untyped-def]
        request["request_identity"] = RequestIdentity(
            principal_id="owner-1",
            role="owner",
            auth_method="browser_cookie",
            email=None,
        )
        return await handler(request)

    app = web.Application(middlewares=[owner_identity])
    app["auth_config"] = HttpAuthConfig(api_token="test-token", browser_auth_mode="token")
    app.router.add_post("/ui/api/auth/login", handle_ui_auth_login)
    async with TestClient(TestServer(app)) as client:
        refused = await client.post(
            "/ui/api/auth/login",
            data=b'{"token": "bad"}',
            headers={"Content-Type": "text/plain"},
        )
        assert refused.status == 415
        assert (await refused.json())["error"]["code"] == "unsupported_media_type"


def test_stt_refuses_non_multipart_with_typed_415() -> None:
    asyncio.run(_stt_checks())


async def _stt_checks() -> None:
    from server.http.common.request_identity import RequestIdentity
    from server.http.handlers.settings import handle_ui_stt_transcribe

    @web.middleware
    async def owner_identity(request, handler):  # type: ignore[no-untyped-def]
        request["request_identity"] = RequestIdentity(
            principal_id="owner-1",
            role="owner",
            auth_method="browser_cookie",
            email=None,
        )
        return await handler(request)

    app = web.Application(middlewares=[owner_identity])
    app.router.add_post("/ui/api/stt/transcribe", handle_ui_stt_transcribe)
    async with TestClient(TestServer(app)) as client:
        refused = await client.post(
            "/ui/api/stt/transcribe",
            data=b'{"audio": "x"}',
            headers={"Content-Type": "application/json"},
        )
        assert refused.status == 415
        assert (await refused.json())["error"]["code"] == "unsupported_media_type"


def test_refusal_counted_by_surface_only() -> None:
    asyncio.run(_metric_checks())


async def _metric_checks() -> None:
    from server.metrics import metrics_snapshot

    def series(snapshot: dict) -> dict[str, int]:
        return {
            item["labels"]["surface"]: item["value"]
            for item in snapshot["metrics"]["unsupported_media_type_denials_total"]
        }

    before = series(metrics_snapshot())
    async with TestClient(TestServer(_app())) as client:
        response = await client.post(
            "/echo", data=b'{"x": 1}', headers={"Content-Type": "text/plain"}
        )
        assert response.status == 415
    after = series(metrics_snapshot())
    assert after["other"] == before["other"] + 1
    assert after["ui_api"] == before["ui_api"]
    assert after["automation"] == before["automation"]
