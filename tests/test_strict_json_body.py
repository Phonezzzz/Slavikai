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


def test_no_request_body_json_parsing_anywhere_in_server() -> None:
    # Whole class, not a handler list: request.json()/request.text()
    # are the two lenient request-body reads (duplicate keys
    # last-wins, NaN/Infinity accepted, lone surrogates pass), and a
    # bare request.read() outside json_body.py would bypass the
    # strict parser just as surely. Every handler goes through
    # server/http/common/json_body.py instead.
    server_root = ROOT / "server"
    sources = sorted(server_root.rglob("*.py"))
    assert sources, "server/ scan must not be empty"
    offenders: list[str] = []
    for source in sources:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"json", "text", "read"}
                and source != server_root / "http" / "common" / "json_body.py"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "request"
            ):
                offenders.append(f"{source.relative_to(ROOT)}:{node.lineno}")
    assert offenders == []


def test_allow_empty_and_allow_null_are_opt_in() -> None:
    assert parse_strict_json_object(b"", allow_empty=True) is None
    assert parse_strict_json_object(b"  \n", allow_empty=True) is None
    assert parse_strict_json_object(b"null", allow_null=True) is None
    assert parse_strict_json_object(b"{}", allow_empty=True, allow_null=True) == {}
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(b"null", allow_empty=True)
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(b"", allow_null=True)
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(b"[1]", allow_empty=True, allow_null=True)
    with pytest.raises(StrictJsonError):
        parse_strict_json_object(b'{"a": 1, "a": 2}', allow_empty=True, allow_null=True)


def test_migrated_rest_routes_reject_duplicate_keys(tmp_path) -> None:  # type: ignore[no-untyped-def]
    asyncio.run(_migrated_rest_route_checks(tmp_path))


async def _migrated_rest_route_checks(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from server.http.handlers import memory_management
    from server.http.handlers.chat import handle_chat_completions
    from server.http.handlers.plan import _read_expected_plan_cancel_ids
    from server.http.handlers.settings import handle_ui_settings_update
    from server.http.handlers.ui_chat import _read_expected_stream_id

    @web.middleware
    async def principal(request, handler):  # type: ignore[no-untyped-def]
        request["principal_id"] = "owner-1"
        return await handler(request)

    async def plan_cancel_ids(request: web.Request) -> web.Response:
        plan_id, task_id, error = await _read_expected_plan_cancel_ids(request)
        if error is not None:
            return error
        return web.json_response({"plan_id": plan_id, "task_id": task_id})

    async def stream_id(request: web.Request) -> web.Response:
        expected, error = await _read_expected_stream_id(request)
        if error is not None:
            return error
        return web.json_response({"expected_stream_id": expected})

    app = web.Application(middlewares=[principal])
    app["session_store"] = object()
    app["ui_hub"] = object()
    app["auth_config"] = HttpAuthConfig(api_token="secret-token", browser_auth_mode="token")
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_post("/ui/api/settings", handle_ui_settings_update)
    app.router.add_post(
        "/ui/api/memory/delete/confirm", memory_management.handle_memory_delete_confirm
    )
    app.router.add_post("/plan-cancel-ids", plan_cancel_ids)
    app.router.add_post("/stream-id", stream_id)
    original_root = memory_management.api.PROJECT_ROOT
    memory_management.api.PROJECT_ROOT = tmp_path
    try:
        async with TestClient(TestServer(app)) as client:
            cases = (
                # Duplicate model: last-wins used to reach payload
                # validation instead of the typed JSON refusal.
                ("/v1/chat/completions", b'{"model": "a", "model": "b"}', "invalid_json"),
                (
                    "/ui/api/settings",
                    b'{"appearance": {}, "appearance": {}}',
                    "invalid_json",
                ),
                # The confirm flip the strict parser exists for.
                (
                    "/ui/api/memory/delete/confirm",
                    b'{"operation_id": "op-1", "confirm": false, "confirm": true}',
                    "memory_payload_invalid",
                ),
                # Cancel bindings: a duplicated expected id must not
                # silently bind to the last value.
                (
                    "/plan-cancel-ids",
                    b'{"expected_plan_id": "p1", "expected_plan_id": "p2"}',
                    "invalid_request_error",
                ),
                (
                    "/stream-id",
                    b'{"expected_stream_id": "s1", "expected_stream_id": "s2"}',
                    "invalid_request_error",
                ),
                ("/plan-cancel-ids", b'{"expected_plan_id": NaN}', "invalid_request_error"),
                ("/stream-id", b"[1, 2]", "invalid_request_error"),
            )
            for path, raw, code in cases:
                response = await client.post(
                    path, data=raw, headers={"Content-Type": "application/json"}
                )
                assert response.status == 400, (path, raw, response.status)
                assert (await response.json())["error"]["code"] == code, (path, raw)

            # Legacy unnamed cancel: absent body stays legal.
            for path in ("/plan-cancel-ids", "/stream-id"):
                response = await client.post(path)
                assert response.status == 200, (path, response.status)
            ok = await client.post(
                "/stream-id",
                data=b'{"expected_stream_id": "s1"}',
                headers={"Content-Type": "application/json"},
            )
            assert ok.status == 200
            assert (await ok.json())["expected_stream_id"] == "s1"
    finally:
        memory_management.api.PROJECT_ROOT = original_root
