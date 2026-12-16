"""Honest browser/bridge target state for the computer environment.

``GET /ui/api/target-state`` serves the existing read-only bridge
stop-registry fact and the read-only browser session/lease
projection to the UI behind the verified-owner boundary (the same
gate as diagnostics): the local bypass carries the owner role
elsewhere but is not a verified identity, so it is denied before
any read. Members and automation get an explicit denial and no
fact. Both facts are stamped with the server read time; the browser
fact is scoped to the caller's own profile (seam:
docs/refinement/interaction-e06-browser-state-seam.md).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from typing import cast

from aiohttp import web

from host_bridge.protocol import CAPABILITY_DESKTOP_STOP_STATE
from server.bridge_client import BridgeCallResult
from server.http.common.browser_state import (
    REASON_UNAVAILABLE,
    BrowserStateReader,
)
from server.http.common.desktop_health import (
    STATE_KNOWN,
    STATE_NOT_CONFIGURED,
    STATE_UNKNOWN,
    DesktopHealthReader,
)
from server.http.common.request_identity import RequestIdentity
from server.http.handlers.health import handle_ui_target_state
from shared.models import JSONValue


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


class _RecordingBrowserReader(BrowserStateReader):
    """Browser reader that records calls and serves a fixed fact."""

    def __init__(self, fact: dict[str, JSONValue] | None = None) -> None:
        self.calls: list[dict[str, str]] = []
        self._fact = fact

    def read(self, *, principal_id: str, profile_class: str) -> dict[str, JSONValue]:
        self.calls.append({"principal_id": principal_id, "profile_class": profile_class})
        if self._fact is not None:
            return self._fact
        return super().read(principal_id=principal_id, profile_class=profile_class)


def _identity(
    role: str,
    *,
    auth_method: str = "cookie",
    principal_id: str | None = None,
) -> RequestIdentity:
    return RequestIdentity(
        principal_id=principal_id or f"{role}_principal_id",
        role=role,
        auth_method=auth_method,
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
    identity: RequestIdentity | None = None,
    role: str | None = "owner",
    reader: object = None,
    browser_reader: object = None,
) -> tuple[int, dict[str, object], dict[str, str]]:
    app: dict[str, object] = {}
    if reader is not None:
        app["desktop_health_reader"] = reader
    if browser_reader is not None:
        app["browser_state_reader"] = browser_reader
    resolved = identity if identity is not None else (_identity(role) if role else None)
    response = asyncio.run(handle_ui_target_state(cast(web.Request, _Request(app, resolved))))
    payload = cast(dict[str, object], json.loads(response.text or "{}"))
    return response.status, payload, dict(response.headers)


def test_verified_owner_reads_known_bridge_and_browser_facts() -> None:
    bridge = _FakeBridge(result={"unconfirmed_stop_count": 0})
    # Unique principal: the projection registry is process-wide and
    # this principal has no browser session anywhere in it.
    principal_id = f"owner-{uuid.uuid4().hex}"
    browser_reader = _RecordingBrowserReader()
    status, payload, headers = _target_state(
        identity=_identity("owner", principal_id=principal_id),
        reader=DesktopHealthReader(bridge),
        browser_reader=browser_reader,
    )
    assert status == 200
    assert headers.get("Cache-Control") == "no-store"
    assert payload["ok"] is True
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
            "principal_id": principal_id,
            "run_id": None,
            "params": {},
        }
    ]
    # Browser fact: explicit absent/not_held for the caller's own
    # profile, stamped, never an invented clean state beyond scope.
    browser = cast(dict[str, object], payload["browser"])
    assert browser["state"] == "known"
    assert browser["session"] == "absent"
    assert browser["lease"] == "not_held"
    assert browser["profile_class"] == "owner"
    assert browser["reason"] == "ok"
    browser_read_at = browser["read_at"]
    assert isinstance(browser_read_at, str)
    assert datetime.fromisoformat(browser_read_at).tzinfo is not None
    assert browser_reader.calls == [{"principal_id": principal_id, "profile_class": "owner"}]


def test_verified_owner_browser_fact_is_served_as_projected() -> None:
    projected: dict[str, JSONValue] = {
        "state": "known",
        "session": "present",
        "lease": "held_by_session",
        "profile_class": "owner",
        "reason": "ok",
        "read_at": "2026-12-16T00:00:00+00:00",
    }
    status, payload, _headers = _target_state(
        browser_reader=_RecordingBrowserReader(projected),
    )
    assert status == 200
    assert payload["browser"] == projected


def test_verified_owner_without_browser_reader_gets_explicit_unknown() -> None:
    status, payload, _headers = _target_state()
    assert status == 200
    browser = cast(dict[str, object], payload["browser"])
    assert browser["state"] == "unknown"
    assert browser["session"] == "unknown"
    assert browser["lease"] == "unknown"
    assert browser["reason"] == REASON_UNAVAILABLE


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


def test_local_bypass_owner_is_denied_before_any_read() -> None:
    # DOT P2: the local bypass carries the owner role but is not a
    # verified identity; the same host fact in diagnostics already
    # refuses it, and target-state must too — before reading either
    # the bridge registry or the browser projection.
    bridge = _FakeBridge(result={"unconfirmed_stop_count": 0})
    browser_reader = _RecordingBrowserReader()
    status, payload, _headers = _target_state(
        identity=_identity("owner", auth_method="local"),
        reader=DesktopHealthReader(bridge),
        browser_reader=browser_reader,
    )
    assert status == 403
    assert "bridge" not in payload
    assert "browser" not in payload
    assert bridge.calls == []
    assert browser_reader.calls == []


def test_member_gets_explicit_denial_and_no_fact() -> None:
    bridge = _FakeBridge(result={"unconfirmed_stop_count": 0})
    browser_reader = _RecordingBrowserReader()
    status, payload, _headers = _target_state(
        role="member",
        reader=DesktopHealthReader(bridge),
        browser_reader=browser_reader,
    )
    assert status == 403
    assert "bridge" not in payload
    assert "browser" not in payload
    # The denial happens before any bridge or browser read.
    assert bridge.calls == []
    assert browser_reader.calls == []


def test_automation_gets_explicit_denial_and_no_fact() -> None:
    bridge = _FakeBridge(result={"unconfirmed_stop_count": 0})
    browser_reader = _RecordingBrowserReader()
    status, payload, _headers = _target_state(
        identity=_identity("automation", auth_method="bearer"),
        reader=DesktopHealthReader(bridge),
        browser_reader=browser_reader,
    )
    assert status == 403
    assert "bridge" not in payload
    assert "browser" not in payload
    assert bridge.calls == []
    assert browser_reader.calls == []


def test_anonymous_gets_explicit_denial_and_no_fact() -> None:
    # Same boundary as diagnostics: no identity is 401, not a fact.
    status, payload, _headers = _target_state(role=None)
    assert status == 401
    assert "bridge" not in payload
    assert "browser" not in payload
