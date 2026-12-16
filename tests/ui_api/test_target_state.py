"""Honest browser/bridge target state for the computer environment.

``GET /ui/api/target-state`` serves the existing read-only bridge
stop-registry fact to the UI under the same owner gate as desktop
mode, stamped with the server read time. Members and automation
get an explicit denial and no fact. ``browser`` is an explicit
null until a server-side browser session/lease fact exists (see
docs/refinement/interaction-e06-browser-state-seam.md); the UI
renders unknown rather than inventing a state.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import cast

from aiohttp import web

from host_bridge.protocol import CAPABILITY_DESKTOP_STOP_STATE
from server.bridge_client import BridgeCallResult
from server.http.common.desktop_health import (
    STATE_KNOWN,
    STATE_NOT_CONFIGURED,
    STATE_UNKNOWN,
    DesktopHealthReader,
)
from server.http.common.request_identity import RequestIdentity
from server.http.handlers.health import handle_ui_target_state


class _FakeBridge:
    """Stand-in for ``server.bridge_client.BridgeClient`` (acall only)."""

    def __init__(self, *, result: dict[str, object]) -> None:
        self.result = result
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
        return BridgeCallResult(result=self.result, record_seq=None, outcome="not_recorded")


def _identity(role: str) -> RequestIdentity:
    return RequestIdentity(
        principal_id=f"{role}_principal_id",
        role=role,
        auth_method="cookie",
        email=f"{role}@example.invalid",
    )


class _Request:
    def __init__(self, app: dict[str, object], identity: RequestIdentity | None) -> None:
        self.app = app
        self._identity = identity

    def get(self, key: str, default: object = None) -> object:
        if key == "request_identity":
            return self._identity
        return default


def _target_state(
    *,
    role: str | None = "owner",
    reader: object = None,
) -> tuple[int, dict[str, object], dict[str, str]]:
    app: dict[str, object] = {}
    if reader is not None:
        app["desktop_health_reader"] = reader
    identity = _identity(role) if role is not None else None
    response = asyncio.run(handle_ui_target_state(cast(web.Request, _Request(app, identity))))
    payload = cast(dict[str, object], json.loads(response.text or "{}"))
    return response.status, payload, dict(response.headers)


def test_owner_reads_known_bridge_fact_with_read_time() -> None:
    bridge = _FakeBridge(result={"unconfirmed_stop_count": 0})
    status, payload, headers = _target_state(reader=DesktopHealthReader(bridge))
    assert status == 200
    assert headers.get("Cache-Control") == "no-store"
    assert payload["ok"] is True
    # No server browser fact yet: explicit null, never invented.
    assert payload["browser"] is None
    fact = cast(dict[str, object], payload["bridge"])
    assert fact["state"] == STATE_KNOWN
    assert fact["unconfirmed_stop_count"] == 0
    assert fact["reason"] == "ok"
    assert fact["error"] is None
    # Freshness is a parseable server timestamp, not a client guess.
    read_at = fact["read_at"]
    assert isinstance(read_at, str)
    assert datetime.fromisoformat(read_at).tzinfo is not None
    # The read is the pure registry read under the owner principal:
    # no doctor probe, no spawn, no effect.
    assert bridge.calls == [
        {
            "capability": CAPABILITY_DESKTOP_STOP_STATE,
            "principal_id": "owner_principal_id",
            "run_id": None,
            "params": {},
        }
    ]


def test_owner_unknown_bridge_is_unknown_not_zero() -> None:
    status, payload, _headers = _target_state(reader=DesktopHealthReader(_FakeBridge(result={})))
    assert status == 200
    fact = cast(dict[str, object], payload["bridge"])
    assert fact["state"] == STATE_UNKNOWN
    assert fact["unconfirmed_stop_count"] is None


def test_owner_without_bridge_socket_is_not_configured() -> None:
    status, payload, _headers = _target_state()
    assert status == 200
    fact = cast(dict[str, object], payload["bridge"])
    assert fact["state"] == STATE_NOT_CONFIGURED
    assert fact["unconfirmed_stop_count"] is None
    assert isinstance(fact["read_at"], str)


def test_member_gets_explicit_denial_and_no_fact() -> None:
    bridge = _FakeBridge(result={"unconfirmed_stop_count": 0})
    status, payload, _headers = _target_state(role="member", reader=DesktopHealthReader(bridge))
    assert status == 403
    assert "bridge" not in payload
    assert "browser" not in payload
    # The denial happens before any bridge read.
    assert bridge.calls == []


def test_anonymous_gets_explicit_denial_and_no_fact() -> None:
    status, payload, _headers = _target_state(role=None)
    assert status == 403
    assert "bridge" not in payload
