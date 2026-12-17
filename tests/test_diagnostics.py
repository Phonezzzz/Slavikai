from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http import app as http_app
from server.http.common.auth import UI_AUTH_COOKIE, _ui_auth_cookie_value
from server.http.common.request_identity import (
    IdentityMethod,
    IdentityRole,
    RequestIdentity,
)
from server.http.handlers.health import handle_ui_diagnostics
from server.ui_session_storage import InMemoryUISessionStorage
from server.version import VERSION

TEST_API_TOKEN = "diagnostics-test-token"  # noqa: S105 - test fixture


class _Request:
    def __init__(self, app: dict[str, object], identity: RequestIdentity | None) -> None:
        self.app = app
        self._identity = identity

    def get(self, key: str, default: object = None) -> object:
        if key == "request_identity":
            return self._identity
        return default


def _identity(role: IdentityRole, method: IdentityMethod) -> RequestIdentity:
    return RequestIdentity(
        principal_id="principal_secret_id",
        role=role,
        auth_method=method,
        email="owner@example.invalid",
    )


def _diagnostics(
    tmp_path: Path,
    *,
    identity: RequestIdentity | None,
    probe: object = None,
    ui_built: bool = True,
    startup: object = None,
) -> tuple[int, dict, str]:
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    if ui_built:
        (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": startup if startup is not None else {"state": "available"},
    }
    if probe is not None:
        app["workspace_execution_probe"] = probe
    response = asyncio.run(handle_ui_diagnostics(cast(web.Request, _Request(app, identity))))
    payload = json.loads(response.text or "{}")
    return response.status, payload, response.headers.get("Cache-Control", "")


def test_diagnostics_requires_identity(tmp_path: Path) -> None:
    status, payload, _ = _diagnostics(tmp_path, identity=None, probe=lambda: {"state": "available"})
    assert status == 401
    assert payload["error"]["code"] == "unauthorized"


def test_diagnostics_member_forbidden_and_probe_not_run(tmp_path: Path) -> None:
    calls: list[int] = []

    def probe() -> dict[str, str]:
        calls.append(1)
        return {"state": "available"}

    status, payload, _ = _diagnostics(
        tmp_path, identity=_identity("member", "cloudflare_access"), probe=probe
    )
    assert status == 403
    assert payload["error"]["code"] == "owner_required"
    assert calls == []


def test_diagnostics_local_bypass_is_not_verified_identity(tmp_path: Path) -> None:
    calls: list[int] = []

    def probe() -> dict[str, str]:
        calls.append(1)
        return {"state": "available"}

    status, payload, _ = _diagnostics(tmp_path, identity=_identity("owner", "local"), probe=probe)
    assert status == 403
    assert payload["error"]["code"] == "verified_identity_required"
    assert calls == []


def test_diagnostics_owner_current_available(tmp_path: Path) -> None:
    status, payload, cache = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {"state": "available"},
    )
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["checks"] == {
        "ui": "ok",
        "workspace_execution": "available",
        "effects": "enabled",
    }
    assert payload["workspace_execution"] == {
        "startup": {"state": "available", "scope": "startup"},
        "current": {"state": "available", "scope": "current"},
    }
    assert payload["auth"] == {"role": "owner", "method": "cookie"}
    # Build identity lives here, behind verified owner identity -
    # the unauthenticated /healthz payload carries neither field.
    assert payload["version"] == VERSION
    assert cache == "no-store"
    # No principal id or email leaves the process.
    assert "principal_secret_id" not in json.dumps(payload)
    assert "owner@example.invalid" not in json.dumps(payload)


def test_diagnostics_backend_lost_after_startup_is_degraded(tmp_path: Path) -> None:
    status, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cloudflare_access"),
        probe=lambda: {
            "state": "unavailable",
            "step": "staging_pool_check",
            "reason_code": "sandbox_execution_unavailable",
        },
    )
    assert status == 200
    assert payload["status"] == "degraded"
    assert payload["workspace_execution"]["startup"]["state"] == "available"
    assert payload["workspace_execution"]["current"] == {
        "state": "unavailable",
        "scope": "current",
        "step": "staging_pool_check",
        "reason_code": "sandbox_execution_unavailable",
    }


def test_diagnostics_never_publishes_free_form_probe_text(tmp_path: Path) -> None:
    _, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {
            "state": "unavailable",
            "step": "/home/ki/secret path",
            "reason_code": "boom: permission denied",
            "message": "raw exception text",
        },
    )
    assert payload["workspace_execution"]["current"] == {
        "state": "unavailable",
        "scope": "current",
    }
    assert "secret" not in json.dumps(payload)
    assert "boom" not in json.dumps(payload)


def test_diagnostics_probe_failure_is_unknown_not_ok(tmp_path: Path) -> None:
    def probe() -> dict[str, str]:
        raise RuntimeError("secret backend path /home/ki/x")

    _, payload, _ = _diagnostics(tmp_path, identity=_identity("owner", "cookie"), probe=probe)
    assert payload["status"] == "degraded"
    assert payload["workspace_execution"]["current"] == {
        "state": "unknown",
        "scope": "current",
        "reason_code": "probe_failed",
    }
    assert "secret" not in json.dumps(payload)


def test_diagnostics_missing_probe_is_unknown(tmp_path: Path) -> None:
    _, payload, _ = _diagnostics(tmp_path, identity=_identity("owner", "cookie"))
    assert payload["status"] == "degraded"
    assert payload["workspace_execution"]["current"] == {
        "state": "unknown",
        "scope": "current",
        "reason_code": "probe_unavailable",
    }


def test_diagnostics_not_configured_is_ok(tmp_path: Path) -> None:
    _, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {"state": "not_configured"},
        startup={"state": "not_configured"},
    )
    assert payload["status"] == "ok"
    assert payload["checks"]["workspace_execution"] == "not_configured"


def test_diagnostics_ui_not_built_is_degraded(tmp_path: Path) -> None:
    _, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {"state": "available"},
        ui_built=False,
    )
    assert payload["status"] == "degraded"
    assert payload["checks"]["ui"] == "unavailable"


def test_diagnostics_unknown_probe_state_is_degraded(tmp_path: Path) -> None:
    _, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {"state": "mystery"},
    )
    assert payload["status"] == "degraded"
    assert payload["workspace_execution"]["current"] == {
        "state": "unknown",
        "scope": "current",
    }


class _StubAgent:
    pass


def _make_app(auth_config: HttpAuthConfig, monkeypatch) -> web.Application:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)
    return http_app.create_app(
        agent=cast(http_app.AgentProtocol, _StubAgent()),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=auth_config,
    )


def test_diagnostics_route_browser_lane_only(monkeypatch) -> None:
    async def run() -> None:
        app = _make_app(
            HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
            monkeypatch,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            # No identity at all.
            response = await client.get("/ui/api/diagnostics")
            assert response.status == 401
            # Bearer automation lane does not unlock the browser surface.
            response = await client.get(
                "/ui/api/diagnostics",
                headers={"Authorization": f"Bearer {TEST_API_TOKEN}"},
            )
            assert response.status == 401
            # Owner browser cookie unlocks it; current scope is probed.
            response = await client.get(
                "/ui/api/diagnostics",
                cookies={UI_AUTH_COOKIE: _ui_auth_cookie_value(TEST_API_TOKEN)},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload["workspace_execution"]["current"]["scope"] == "current"
            assert payload["workspace_execution"]["startup"]["scope"] == "startup"
            assert payload["auth"] == {"role": "owner", "method": "cookie"}
            assert response.headers.get("Cache-Control") == "no-store"
        finally:
            await client.close()

    asyncio.run(run())


def test_diagnostics_route_local_bypass_forbidden(monkeypatch) -> None:
    async def run() -> None:
        app = _make_app(
            HttpAuthConfig(api_token="", allow_unauth_local=True),
            monkeypatch,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get("/ui/api/diagnostics")
            assert response.status == 403
            payload = await response.json()
            assert payload["error"]["code"] == "verified_identity_required"
        finally:
            await client.close()

    asyncio.run(run())


def test_diagnostics_concurrent_requests_share_one_probe(tmp_path: Path) -> None:
    """DOT P2 2026-12-14: waiters must not each occupy an executor thread."""
    import threading
    import time

    calls = 0
    calls_lock = threading.Lock()

    def probe() -> dict[str, str]:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.2)
        return {"state": "available"}

    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": {"state": "available"},
        "workspace_execution_probe": probe,
    }

    async def run() -> list[int]:
        responses = await asyncio.gather(
            *(
                handle_ui_diagnostics(
                    cast(web.Request, _Request(app, _identity("owner", "cookie")))
                )
                for _ in range(5)
            )
        )
        return [response.status for response in responses]

    assert asyncio.run(run()) == [200] * 5
    assert calls == 1


def test_diagnostics_probe_unknown_timeout_passthrough(tmp_path: Path) -> None:
    _, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {
            "state": "unknown",
            "step": "profile_qualification",
            "reason_code": "probe_timeout",
        },
    )
    current = payload["workspace_execution"]["current"]
    assert current["state"] == "unknown"
    assert current["reason_code"] == "probe_timeout"
    assert payload["status"] == "degraded"


def test_diagnostics_build_sha_only_when_hex(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLAVIK_BUILD_SHA", "7e562dd3c2a4584b92a1c4903fe98dbcf02d4acb")
    status, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {"state": "available"},
    )
    assert status == 200
    assert payload["build_sha"] == "7e562dd3c2a4584b92a1c4903fe98dbcf02d4acb"

    monkeypatch.setenv("SLAVIK_BUILD_SHA", "not-a-sha; rm -rf /")
    _, payload, _ = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        probe=lambda: {"state": "available"},
    )
    assert payload["build_sha"] is None
