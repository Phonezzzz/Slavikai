from __future__ import annotations

import asyncio
import json
import threading
from math import prod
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
from server.http.handlers.health import (
    handle_health,
    handle_ui_diagnostics,
    handle_ui_metrics,
)
from server.metrics import METRIC_DEFINITIONS, MetricsRegistry, metrics_snapshot
from server.ui_session_storage import InMemoryUISessionStorage

TEST_API_TOKEN = "test-metrics-token"  # noqa: S105 - test fixture value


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


def _series(snapshot: dict, metric: str) -> dict[str, int]:
    return {
        next(iter(item["labels"].values())): item["value"] for item in snapshot["metrics"][metric]
    }


def _delta(before: dict, after: dict, metric: str, label_value: str) -> int:
    return _series(after, metric)[label_value] - _series(before, metric)[label_value]


# --- registry contract -------------------------------------------------


def test_registry_snapshot_reports_all_series_as_zero() -> None:
    snapshot = MetricsRegistry().snapshot()
    assert snapshot["scope"] == "process"
    assert snapshot["reset"] == "process_restart"
    assert isinstance(snapshot["started_at"], str)
    # One series per label-value combination, not per label value:
    # a two-label metric contributes the product.
    expected = sum(
        prod(len(values) for values in labels.values()) for labels in METRIC_DEFINITIONS.values()
    )
    total = sum(len(series) for series in snapshot["metrics"].values())
    assert total == expected
    for series in snapshot["metrics"].values():
        for item in series:
            assert item["value"] == 0
            # No identity-bearing label names, ever.
            assert not (set(item["labels"]) & {"principal_id", "run_id", "session_id"})


def test_registry_increment_moves_exactly_one_series() -> None:
    registry = MetricsRegistry()
    registry.increment("auth_denials_total", reason="unauthorized")
    registry.increment("auth_denials_total", reason="unauthorized")
    registry.increment("health_observations_total", status="ok")
    snapshot = registry.snapshot()
    assert _series(snapshot, "auth_denials_total")["unauthorized"] == 2
    assert _series(snapshot, "auth_denials_total")["owner_required"] == 0
    assert _series(snapshot, "health_observations_total") == {"ok": 1, "degraded": 0}


def test_registry_rejects_unregistered_metric_label_and_value() -> None:
    registry = MetricsRegistry()
    with pytest.raises(ValueError, match="unregistered metric"):
        registry.increment("http_requests_total", status="ok")
    with pytest.raises(ValueError, match="labels must be"):
        registry.increment("auth_denials_total")
    with pytest.raises(ValueError, match="labels must be"):
        registry.increment("auth_denials_total", reason="unauthorized", principal_id="p1")
    with pytest.raises(ValueError, match="not registered"):
        registry.increment("auth_denials_total", reason="principal_secret_id")


def test_registry_concurrent_increments_are_exact() -> None:
    registry = MetricsRegistry()

    def bump() -> None:
        for _ in range(250):
            registry.increment("diagnostics_outcomes_total", outcome="available")

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    snapshot = registry.snapshot()
    assert _series(snapshot, "diagnostics_outcomes_total")["available"] == 1000


# --- handler auth boundary ---------------------------------------------


def _metrics(identity: RequestIdentity | None) -> tuple[int, dict, str]:
    request = cast(web.Request, _Request({}, identity))
    response = asyncio.run(handle_ui_metrics(request))
    body = response.body.decode() if isinstance(response.body, bytes) else ""
    return response.status, json.loads(body) if body else {}, body


def test_metrics_handler_denies_without_verified_owner() -> None:
    status, payload, _ = _metrics(None)
    assert status == 401
    assert payload["error"]["code"] == "unauthorized"

    status, payload, _ = _metrics(_identity("member", "cloudflare_access"))
    assert status == 403
    assert payload["error"]["code"] == "owner_required"

    status, payload, _ = _metrics(_identity("owner", "local"))
    assert status == 403
    assert payload["error"]["code"] == "verified_identity_required"

    status, payload, _ = _metrics(_identity("automation", "bearer"))
    assert status == 403
    assert payload["error"]["code"] == "owner_required"


def test_metrics_handler_owner_snapshot_is_sanitized() -> None:
    status, payload, body = _metrics(_identity("owner", "cookie"))
    assert status == 200
    assert payload["scope"] == "process"
    assert payload["reset"] == "process_restart"
    assert set(payload["metrics"]) == set(METRIC_DEFINITIONS)
    for leak in ("principal_secret_id", "owner@example.invalid", "/home/", TEST_API_TOKEN):
        assert leak not in body


# --- counters move on real surfaces ------------------------------------


def test_health_and_diagnostics_outcomes_are_counted(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": {"state": "available"},
        "workspace_execution_probe": lambda: {"state": "available"},
    }
    before = metrics_snapshot()
    asyncio.run(handle_health(cast(web.Request, _Request(app, None))))
    asyncio.run(
        handle_ui_diagnostics(cast(web.Request, _Request(app, _identity("owner", "cookie"))))
    )
    after = metrics_snapshot()
    assert _delta(before, after, "health_observations_total", "ok") == 1
    assert _delta(before, after, "diagnostics_outcomes_total", "available") == 1


def test_diagnostics_unknown_probe_outcome_is_counted(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": {"state": "available"},
        # No probe registered: unknown/probe_unavailable.
    }
    before = metrics_snapshot()
    asyncio.run(
        handle_ui_diagnostics(cast(web.Request, _Request(app, _identity("owner", "cookie"))))
    )
    after = metrics_snapshot()
    assert _delta(before, after, "diagnostics_outcomes_total", "unknown_probe_unavailable") == 1


# --- route integration ---------------------------------------------------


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


def test_metrics_route_browser_lane_only_and_denials_counted(monkeypatch) -> None:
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
            before = metrics_snapshot()
            response = await client.get("/ui/api/metrics")
            assert response.status == 401
            # Bearer automation lane does not unlock the browser surface.
            response = await client.get(
                "/ui/api/metrics",
                headers={"Authorization": f"Bearer {TEST_API_TOKEN}"},
            )
            assert response.status == 401
            after_denials = metrics_snapshot()
            assert _delta(before, after_denials, "auth_denials_total", "unauthorized") == 2
            # Owner browser cookie unlocks it.
            response = await client.get(
                "/ui/api/metrics",
                cookies={UI_AUTH_COOKIE: _ui_auth_cookie_value(TEST_API_TOKEN)},
            )
            assert response.status == 200
            payload = await response.json()
            assert payload["scope"] == "process"
            assert payload["reset"] == "process_restart"
            assert set(payload["metrics"]) == set(METRIC_DEFINITIONS)
            assert response.headers.get("Cache-Control") == "no-store"
        finally:
            await client.close()

    asyncio.run(run())


def test_metrics_route_local_bypass_forbidden(monkeypatch) -> None:
    async def run() -> None:
        app = _make_app(
            HttpAuthConfig(api_token=TEST_API_TOKEN, allow_unauth_local=True),
            monkeypatch,
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            before = metrics_snapshot()
            response = await client.get("/ui/api/metrics")
            assert response.status == 403
            payload = await response.json()
            assert payload["error"]["code"] == "verified_identity_required"
            after = metrics_snapshot()
            assert _delta(before, after, "auth_denials_total", "verified_identity_required") == 1
        finally:
            await client.close()

    asyncio.run(run())
