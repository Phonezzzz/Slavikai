from __future__ import annotations

import ast
import asyncio
import math
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http.common.json_body import (
    MAX_JSON_DEPTH,
    StrictJsonError,
    json_object_or_error,
    parse_strict_json_object,
)

ROOT = Path(__file__).resolve().parents[1]

MIGRATED_HANDLERS = (
    "server/http/handlers/auth.py",
    "server/http/handlers/chatgpt_plan.py",
    "server/http/handlers/decision.py",
    "server/http/handlers/desktop.py",
    "server/http/handlers/embeddings.py",
    "server/http/handlers/project.py",
    "server/http/handlers/qualification.py",
    "server/http/handlers/slavik.py",
    "server/http/handlers/workflow.py",
)


def test_valid_object_round_trips() -> None:
    assert parse_strict_json_object(b'{"a": 1, "b": [true, null, "x"], "c": {"d": 1.5}}') == {
        "a": 1,
        "b": [True, None, "x"],
        "c": {"d": 1.5},
    }


@pytest.mark.parametrize(
    "raw",
    [
        b'{"confirm": false, "confirm": true}',
        b'{"a": {"x": 1, "x": 2}}',
        b'{"a": [{"x": 1, "x": 2}]}',
        b'{"a": 1, "\\u0061": 2}',
    ],
)
def test_duplicate_keys_rejected_at_any_depth(raw: bytes) -> None:
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(raw)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"x": NaN}',
        b'{"x": Infinity}',
        b'{"x": -Infinity}',
        b'{"x": 1e999}',
        b'{"x": -1e999}',
        b'{"x": [1e999]}',
    ],
)
def test_non_finite_numbers_rejected(raw: bytes) -> None:
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(raw)


def test_finite_extremes_accepted() -> None:
    parsed = parse_strict_json_object(b'{"x": 1e308, "y": -0.0, "z": 9007199254740993}')
    assert math.isfinite(parsed["x"])  # type: ignore[arg-type]
    assert parsed["z"] == 9007199254740993


@pytest.mark.parametrize(
    "raw",
    [
        b'{"x": "\\ud800"}',
        b'{"x": "\\udfff"}',
        b'{"\\ud800": 1}',
        b'{"x": ["ok", "\\udc00"]}',
    ],
)
def test_lone_surrogates_rejected(raw: bytes) -> None:
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(raw)


def test_valid_surrogate_pair_accepted() -> None:
    assert parse_strict_json_object(b'{"x": "\\ud83d\\ude00"}') == {"x": "\U0001f600"}


def test_depth_bounded() -> None:
    ok = b'{"x": ' + b"[" * (MAX_JSON_DEPTH - 1) + b"1" + b"]" * (MAX_JSON_DEPTH - 1) + b"}"
    parse_strict_json_object(ok)
    too_deep = b'{"x": ' + b"[" * (MAX_JSON_DEPTH + 5) + b"1" + b"]" * (MAX_JSON_DEPTH + 5) + b"}"
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(too_deep)
    # Brackets inside strings do not count.
    assert parse_strict_json_object(b'{"x": "[[[[[[[[[["}') == {"x": "[[[[[[[[[["}


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"   ",
        b"[1, 2]",
        b'"text"',
        b"42",
        b"null",
        b"true",
        b'{"x": 1} trailing',
        b'{"x": 1,}',
        b'\xef\xbb\xbf{"x": 1}',
        '{"x": "\xff"}'.encode("latin-1"),
        b"{x: 1}",
    ],
)
def test_non_object_and_malformed_rejected(raw: bytes) -> None:
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(raw)


def test_utf16_body_rejected() -> None:
    with pytest.raises(StrictJsonError):
        parse_strict_json_object('{"x": 1}'.encode("utf-16"))


async def _echo(request: web.Request) -> web.Response:
    payload, error = await json_object_or_error(request)
    if error is not None:
        return error
    assert payload is not None
    return web.json_response({"ok": True, "keys": sorted(payload)})


def test_http_helper_typed_400_without_reflecting_body() -> None:
    asyncio.run(_http_helper_checks())


async def _http_helper_checks() -> None:
    app = web.Application()
    app.router.add_post("/echo", _echo)
    async with TestClient(TestServer(app)) as client:
        dup = await client.post(
            "/echo",
            data=b'{"confirm": false, "confirm": true}',
            headers={"Content-Type": "application/json"},
        )
        assert dup.status == 400
        body = await dup.json()
        assert body["error"]["code"] == "invalid_json"
        assert "confirm" not in body["error"]["message"]

        nan = await client.post(
            "/echo", data=b'{"x": NaN}', headers={"Content-Type": "application/json"}
        )
        assert nan.status == 400

        ok = await client.post(
            "/echo", data=b'{"confirm": true}', headers={"Content-Type": "application/json"}
        )
        assert ok.status == 200
        assert (await ok.json())["keys"] == ["confirm"]


def test_migrated_handlers_do_not_call_request_json() -> None:
    offenders: list[str] = []
    for relative in MIGRATED_HANDLERS:
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "json"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "request"
            ):
                offenders.append(f"{relative}:{node.lineno}")
    assert offenders == []


def test_real_routes_non_object_and_duplicate_codes() -> None:
    asyncio.run(_real_route_checks())


async def _real_route_checks() -> None:
    # DOT P3 on #496: a valid JSON non-object used to reach the
    # handler's own refusal (auth login 401 unauthorized, embeddings
    # download confirm_required); the strict parser now refuses it
    # first with 400 invalid_json on both real routes. The refusal
    # stays a refusal; the code change is the documented contract.
    from server.http.common.request_identity import RequestIdentity
    from server.http.handlers.auth import handle_ui_auth_login
    from server.http.handlers.embeddings import handle_embeddings_download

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
    app["auth_config"] = HttpAuthConfig(api_token="secret-token", browser_auth_mode="token")
    app.router.add_post("/ui/api/auth/login", handle_ui_auth_login)
    app.router.add_post("/ui/api/embeddings/download", handle_embeddings_download)
    async with TestClient(TestServer(app)) as client:
        for path, raw in (
            ("/ui/api/auth/login", b"[1, 2]"),
            ("/ui/api/auth/login", b'{"token": "bad", "token": "secret-token"}'),
            ("/ui/api/embeddings/download", b"[1, 2]"),
            ("/ui/api/embeddings/download", b'{"confirm": false, "confirm": true}'),
        ):
            response = await client.post(
                path, data=raw, headers={"Content-Type": "application/json"}
            )
            assert response.status == 400, (path, raw, response.status)
            assert (await response.json())["error"]["code"] == "invalid_json"
