from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web

from server.http.handlers.health import _sanitized_build_sha, handle_health


class _Request:
    def __init__(self, app: dict[str, object]) -> None:
        self.app = app


def _health(tmp_path: Path, *, ui_built: bool, startup: object) -> tuple[int, dict, str]:
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    if ui_built:
        (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": startup,
    }
    response = asyncio.run(handle_health(cast(web.Request, _Request(app))))
    payload = json.loads(response.text or "{}")
    return response.status, payload, response.headers.get("Cache-Control", "")


def test_health_ok_when_ui_built_and_workspace_available(tmp_path: Path) -> None:
    status, payload, cache = _health(tmp_path, ui_built=True, startup={"state": "available"})
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["ui_built"] is True
    assert payload["checks"] == {
        "ui": "ok",
        "workspace_execution": "available",
        "effects": "enabled",
    }
    assert payload["workspace_execution"] == {"state": "available", "scope": "startup"}
    assert cache == "no-store"


def test_health_ok_when_workspace_not_configured(tmp_path: Path) -> None:
    _, payload, _ = _health(tmp_path, ui_built=True, startup={"state": "not_configured"})
    assert payload["status"] == "ok"
    assert payload["checks"]["workspace_execution"] == "not_configured"


def test_health_ok_when_startup_fact_absent(tmp_path: Path) -> None:
    _, payload, _ = _health(tmp_path, ui_built=True, startup=None)
    assert payload["status"] == "ok"
    assert payload["workspace_execution"] == {"state": "not_configured", "scope": "startup"}


def test_health_degraded_when_ui_not_built_but_still_live(tmp_path: Path) -> None:
    status, payload, _ = _health(tmp_path, ui_built=False, startup={"state": "available"})
    assert status == 200
    assert payload["status"] == "degraded"
    assert payload["ui_built"] is False
    assert payload["checks"]["ui"] == "unavailable"


def test_health_degraded_when_workspace_unavailable(tmp_path: Path) -> None:
    status, payload, _ = _health(
        tmp_path,
        ui_built=True,
        startup={
            "state": "unavailable",
            "step": "profile_qualification",
            "reason_code": "sandbox_execution_unavailable",
        },
    )
    assert status == 200
    assert payload["status"] == "degraded"
    assert payload["workspace_execution"] == {
        "state": "unavailable",
        "scope": "startup",
        "step": "profile_qualification",
        "reason_code": "sandbox_execution_unavailable",
    }


def test_health_never_publishes_free_form_startup_text(tmp_path: Path) -> None:
    _, payload, _ = _health(
        tmp_path,
        ui_built=True,
        startup={
            "state": "unavailable",
            "step": "/home/ki/secret path",
            "reason_code": "boom: permission denied",
            "message": "raw exception text",
        },
    )
    assert payload["workspace_execution"] == {"state": "unavailable", "scope": "startup"}
    assert "secret" not in json.dumps(payload)
    assert "boom" not in json.dumps(payload)


def test_health_unknown_startup_state_is_degraded_not_ok(tmp_path: Path) -> None:
    _, payload, _ = _health(tmp_path, ui_built=True, startup={"state": "mystery"})
    assert payload["status"] == "degraded"
    assert payload["workspace_execution"] == {"state": "unknown", "scope": "startup"}
    assert payload["checks"]["workspace_execution"] == "unknown"


def test_health_never_reports_version_or_build_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unauthenticated surface: no build fingerprint, even when the
    # deployment stamps SLAVIK_BUILD_SHA. Absent keys, not nulls.
    monkeypatch.setenv("SLAVIK_BUILD_SHA", "7e562dd3c2a4584b92a1c4903fe98dbcf02d4acb")
    _, payload, _ = _health(tmp_path, ui_built=True, startup={"state": "available"})
    assert "version" not in payload
    assert "build_sha" not in payload
    assert "7e562dd3" not in json.dumps(payload)


def test_sanitized_build_sha_only_when_hex(monkeypatch: pytest.MonkeyPatch) -> None:
    # The hex filter now guards the owner diagnostics surface.
    monkeypatch.setenv("SLAVIK_BUILD_SHA", "7e562dd3c2a4584b92a1c4903fe98dbcf02d4acb")
    assert _sanitized_build_sha() == "7e562dd3c2a4584b92a1c4903fe98dbcf02d4acb"

    monkeypatch.setenv("SLAVIK_BUILD_SHA", "not-a-sha; rm -rf /")
    assert _sanitized_build_sha() is None

    monkeypatch.delenv("SLAVIK_BUILD_SHA", raising=False)
    assert _sanitized_build_sha() is None
