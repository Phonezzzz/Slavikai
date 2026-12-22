"""Server-side reader of ``host_bridge.desktop.unconfirmed_stop_count``.

The daemon retains desktop kills whose death is not confirmed; slice S
exposes the number as ``unconfirmed_stop_count`` in
``host.desktop.health``. These tests pin the server reader's honesty
rules: a real non-negative integer is the only value, everything else
is ``unknown`` with a null counter, never 0.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

from aiohttp import web

from config.http_server_config import HttpAuthConfig
from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_DESKTOP_STOP_STATE
from server.bridge_client import BridgeCallResult
from server.http import app as http_app
from server.http.common import desktop_health
from server.http.common.desktop_health import (
    STATE_KNOWN,
    STATE_NOT_CONFIGURED,
    STATE_UNKNOWN,
    DesktopHealthReader,
    interpret_desktop_health,
    not_configured,
)
from server.http.common.request_identity import RequestIdentity
from server.http.handlers.health import handle_ui_diagnostics
from server.ui_session_storage import InMemoryUISessionStorage


class _FakeBridge:
    """Stand-in for ``server.bridge_client.BridgeClient`` (acall only)."""

    def __init__(
        self,
        *,
        result: dict[str, object] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, object]] = []

    async def acall(
        self,
        capability: str,
        *,
        request_id: str | None = None,
        principal_id: str | None = None,
        run_id: str | None = None,
        params: dict[str, object] | None = None,
        timeout: float | None = None,
    ) -> BridgeCallResult:
        self.calls.append(
            {
                "capability": capability,
                "principal_id": principal_id,
                "run_id": run_id,
                "params": params,
            }
        )
        if self.error is not None:
            raise self.error
        assert self.result is not None
        # host.desktop.stop_state is not an effect kind: no journal record.
        return BridgeCallResult(result=self.result, record_seq=None, outcome="not_recorded")


def _read(result: dict[str, object]) -> dict[str, object]:
    async def run() -> dict[str, object]:
        bridge = _FakeBridge(result=result)
        outcome = await DesktopHealthReader(bridge).read(principal_id="owner")
        assert bridge.calls == [
            {
                "capability": CAPABILITY_DESKTOP_STOP_STATE,
                "principal_id": "owner",
                "run_id": None,
                "params": {},
            }
        ]
        return outcome.to_payload()

    return asyncio.run(run())


def test_confirmed_counter_is_read_and_reported() -> None:
    payload = _read({"unconfirmed_stop_count": 3})
    assert payload["state"] == STATE_KNOWN
    assert payload["unconfirmed_stop_count"] == 3
    assert payload["reason"] == "ok"
    assert payload["error"] is None


def test_zero_is_a_value_not_an_absence() -> None:
    # A known 0 is an EMPTY retained-stop registry right now. It is
    # not proof that a Run finished or that its tree died.
    payload = _read({"unconfirmed_stop_count": 0})
    assert payload["state"] == STATE_KNOWN
    assert payload["unconfirmed_stop_count"] == 0
    assert payload["reason"] == "ok"


def test_missing_counter_is_malformed_not_zero() -> None:
    payload = _read({"available": True})
    assert payload["state"] == STATE_UNKNOWN
    assert payload["unconfirmed_stop_count"] is None
    assert payload["reason"] == "malformed_result"


def test_non_numeric_counter_is_malformed_not_zero() -> None:
    for raw in ("4", 4.0, None, [4], {"count": 4}):
        payload = _read({"unconfirmed_stop_count": raw})
        assert payload["state"] == STATE_UNKNOWN, raw
        assert payload["unconfirmed_stop_count"] is None, raw
        assert payload["reason"] == "malformed_result", raw


def test_boolean_counter_is_malformed() -> None:
    # True is an int in Python; it must not read as a count of 1.
    for raw in (True, False):
        payload = _read({"unconfirmed_stop_count": raw})
        assert payload["state"] == STATE_UNKNOWN
        assert payload["unconfirmed_stop_count"] is None
        assert payload["reason"] == "malformed_result"


def test_negative_counter_is_malformed() -> None:
    payload = _read({"unconfirmed_stop_count": -1})
    assert payload["state"] == STATE_UNKNOWN
    assert payload["unconfirmed_stop_count"] is None
    assert payload["reason"] == "malformed_result"


def test_huge_counter_is_malformed_not_republished() -> None:
    payload = _read({"unconfirmed_stop_count": 10**400})
    assert payload["state"] == STATE_UNKNOWN
    assert payload["unconfirmed_stop_count"] is None
    assert payload["reason"] == "malformed_result"


def test_interpret_failure_is_unknown_not_a_crash(monkeypatch) -> None:
    # Same class as Gemini #450: an unforeseen answer shape must
    # unknown the counter, never escape into the diagnostics handler.
    def boom(result: dict[str, object]) -> object:
        raise RuntimeError("unforeseen shape: secret")

    monkeypatch.setattr(desktop_health, "interpret_desktop_health", boom)
    payload = _read({"unconfirmed_stop_count": 1})
    assert payload["state"] == STATE_UNKNOWN
    assert payload["unconfirmed_stop_count"] is None
    assert payload["reason"] == "malformed_result"
    assert "secret" not in json.dumps(payload)


def test_lost_answer_is_unknown_not_zero() -> None:
    async def run() -> dict[str, object]:
        bridge = _FakeBridge(error=BridgeClientError("request_timeout", "no answer: secret"))
        outcome = await DesktopHealthReader(bridge).read(principal_id="owner")
        return outcome.to_payload()

    payload = asyncio.run(run())
    assert payload["state"] == STATE_UNKNOWN
    assert payload["unconfirmed_stop_count"] is None
    assert payload["reason"] == "unknown_outcome"
    # Only the machine code travels; the exception text does not.
    assert payload["error"] == "request_timeout"
    assert "secret" not in json.dumps(payload)


def test_missing_socket_transport_failure_is_unknown() -> None:
    async def run() -> dict[str, object]:
        bridge = _FakeBridge(error=FileNotFoundError("socket is gone"))
        outcome = await DesktopHealthReader(bridge).read(principal_id="owner")
        return outcome.to_payload()

    payload = asyncio.run(run())
    assert payload["state"] == STATE_UNKNOWN
    assert payload["unconfirmed_stop_count"] is None
    assert payload["reason"] == "unknown_outcome"
    assert payload["error"] == "transport"


def test_interpret_rejects_nothing_valid() -> None:
    # Direct check of the reader rule on a hand-built answer.
    assert interpret_desktop_health({"unconfirmed_stop_count": 7}).unconfirmed_stop_count == 7
    assert interpret_desktop_health({}).state == STATE_UNKNOWN
    assert not_configured().to_payload()["state"] == STATE_NOT_CONFIGURED


def _identity() -> RequestIdentity:
    return RequestIdentity(
        principal_id="principal_secret_id",
        role="owner",
        auth_method="cookie",
        email="owner@example.invalid",
    )


class _Request:
    def __init__(self, app: dict[str, object], identity: RequestIdentity | None) -> None:
        self.app = app
        self._identity = identity

    def get(self, key: str, default: object = None) -> object:
        if key == "request_identity":
            return self._identity
        return default


def _diagnostics(
    tmp_path: Path,
    *,
    reader: object = None,
) -> dict[str, object]:
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": {"state": "available"},
        "workspace_execution_probe": lambda: {"state": "available"},
    }
    if reader is not None:
        app["desktop_health_reader"] = reader
    response = asyncio.run(handle_ui_diagnostics(cast(web.Request, _Request(app, _identity()))))
    return cast(dict[str, object], json.loads(response.text or "{}"))


def test_reader_uses_the_registry_read_not_health() -> None:
    # DOT P2 #368: health forces the doctor probe and spawns a
    # transient backend, so the reader must call the pure registry
    # read instead.
    _read({"unconfirmed_stop_count": 1})
    assert CAPABILITY_DESKTOP_STOP_STATE == "host.desktop.stop_state"
    assert CAPABILITY_DESKTOP_STOP_STATE != "host.desktop.health"


def test_health_answer_carries_the_counter(tmp_path: Path) -> None:
    payload = _diagnostics(
        tmp_path, reader=DesktopHealthReader(_FakeBridge(result={"unconfirmed_stop_count": 2}))
    )
    desktop = cast(dict[str, object], cast(dict[str, object], payload["host_bridge"])["desktop"])
    assert desktop == {
        "state": STATE_KNOWN,
        "unconfirmed_stop_count": 2,
        "reason": "ok",
        "error": None,
    }
    # Observability only: the status and the checks mirror are untouched.
    assert payload["status"] == "ok"
    assert payload["checks"] == {
        "ui": "ok",
        "workspace_execution": "available",
        "effects": "enabled",
    }


def test_health_answer_reports_unknown_not_zero(tmp_path: Path) -> None:
    payload = _diagnostics(tmp_path, reader=DesktopHealthReader(_FakeBridge(result={})))
    desktop = cast(dict[str, object], cast(dict[str, object], payload["host_bridge"])["desktop"])
    assert desktop["state"] == STATE_UNKNOWN
    assert desktop["unconfirmed_stop_count"] is None
    assert desktop["reason"] == "malformed_result"
    assert payload["status"] == "ok"


def test_health_answer_without_socket_is_not_configured(tmp_path: Path) -> None:
    payload = _diagnostics(tmp_path)
    desktop = cast(dict[str, object], cast(dict[str, object], payload["host_bridge"])["desktop"])
    assert desktop["state"] == STATE_NOT_CONFIGURED
    assert desktop["unconfirmed_stop_count"] is None


def test_app_builds_no_reader_without_a_socket(monkeypatch) -> None:
    # No XDG_RUNTIME_DIR: the server still starts, and the reader is
    # absent, so the surface says not_configured instead of 0.
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert http_app._build_desktop_health_reader({"bridge_effect_store": object()}) is None


def test_server_starts_without_a_bridge_socket(monkeypatch) -> None:
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)

    async def run() -> None:
        from aiohttp.test_utils import TestClient, TestServer

        app = http_app.create_app(
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token="health-counter-token",  # noqa: S106 - test fixture
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            assert app["desktop_health_reader"] is None
            # Slice E04-T05/3: STOP caller exists for workspace processes
            # even without a host-bridge socket, but the bridge is absent.
            caller = app["run_stop_caller"]
            assert caller is not None
            assert caller.bridge_configured is False
            payload = await (await client.get("/healthz")).json()
            assert payload["status"] in {"ok", "degraded"}
        finally:
            await client.close()

    asyncio.run(run())
