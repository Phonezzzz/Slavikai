"""Server-side adoption of ``host.diag.process_list`` (E03-T11 residual).

The verified-owner diagnostics surface carries a principal-scoped
summary of the caller's host processes: counters only (total,
truncated flag, per-state counts of the returned entries). No pid,
process_id, run_id, cmdline, path or principal id ever leaves the
process, and an unreadable answer is ``unknown`` -- never 0.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_DIAG_PROCESS_LIST
from server.bridge_client import BridgeCallResult
from server.http import app as http_app
from server.http.common import host_processes
from server.http.common.host_processes import (
    PROCESS_STATES,
    STATE_KNOWN,
    STATE_NOT_CONFIGURED,
    STATE_UNKNOWN,
    HostProcessesReader,
    interpret_host_processes,
    not_configured,
)
from server.http.common.request_identity import (
    IdentityMethod,
    IdentityRole,
    RequestIdentity,
)
from server.http.handlers.health import handle_ui_diagnostics
from server.ui_session_storage import InMemoryUISessionStorage

TEST_API_TOKEN = "test-token-host-processes"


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
        # host.diag.process_list is read-only: no journal record.
        return BridgeCallResult(result=self.result, record_seq=None, outcome="not_recorded")


def _entry(state: str, **extra: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "process_id": "proc-secret-id",
        "profile_id": "true",
        "state": state,
        "run_id": "run-secret-id",
        "started_at": "2026-12-17T00:00:00+00:00",
        "finished_at": None,
        "exit_code": None,
        "signal": None,
        "pid": 4242,
        "cmdline": "/home/ki/secret --flag",
    }
    entry.update(extra)
    return entry


def _result(*states: str, count: int | None = None, truncated: bool = False) -> dict[str, object]:
    return {
        "processes": [_entry(state) for state in states],
        "count": len(states) if count is None else count,
        "truncated": truncated,
    }


def _read(result: dict[str, object]) -> tuple[dict[str, object], _FakeBridge]:
    bridge = _FakeBridge(result=result)
    outcome = asyncio.run(HostProcessesReader(bridge).read(principal_id="owner-principal"))
    return outcome.to_payload(), bridge


def test_known_summary_counts_by_state_and_scopes_to_principal() -> None:
    payload, bridge = _read(_result("running", "running", "exited", "spawn_failed"))
    assert payload["state"] == STATE_KNOWN
    assert payload["count"] == 4
    assert payload["truncated"] is False
    assert payload["by_state"] == {
        "launching": 0,
        "running": 2,
        "killing": 0,
        "exited": 1,
        "killed": 0,
        "timeout": 0,
        "spawn_failed": 1,
    }
    assert payload["reason"] == "ok"
    assert payload["error"] is None
    # Envelope principal is the caller; no scope="all", no run_id.
    assert bridge.calls == [
        {
            "capability": CAPABILITY_DIAG_PROCESS_LIST,
            "principal_id": "owner-principal",
            "run_id": None,
            "params": {},
        }
    ]
    assert CAPABILITY_DIAG_PROCESS_LIST == "host.diag.process_list"
    # Counters only: nothing identifying leaves the process.
    dumped = json.dumps(payload)
    for secret in (
        "proc-secret-id",
        "run-secret-id",
        "4242",
        "cmdline",
        "/home/ki",
        "owner-principal",
    ):
        assert secret not in dumped


def test_zero_is_a_value_not_an_absence() -> None:
    payload, _ = _read(_result())
    assert payload["state"] == STATE_KNOWN
    assert payload["count"] == 0
    assert payload["truncated"] is False
    assert payload["by_state"] == {state: 0 for state in PROCESS_STATES}


def test_truncated_summary_is_honest() -> None:
    # count keeps the total; by_state counts only the returned entries.
    payload, _ = _read(_result("running", "exited", count=40, truncated=True))
    assert payload["state"] == STATE_KNOWN
    assert payload["count"] == 40
    assert payload["truncated"] is True
    by_state = cast(dict[str, int], payload["by_state"])
    assert sum(by_state.values()) == 2
    assert by_state["running"] == 1
    assert by_state["exited"] == 1


@pytest.mark.parametrize(
    "result",
    [
        {"processes": [], "count": True, "truncated": False},  # bool count
        {"processes": [], "count": False, "truncated": False},
        {"processes": [], "count": -1, "truncated": False},  # negative
        {"processes": [], "count": "2", "truncated": False},
        {"processes": [], "count": 2.0, "truncated": False},
        {"count": 0, "truncated": False},  # processes missing
        {"processes": {}, "count": 0, "truncated": False},  # not a list
        {"processes": "running", "count": 1, "truncated": False},
        {"processes": [_entry("running")], "count": 0, "truncated": False},  # count < len
        {"processes": [], "count": 0, "truncated": "no"},  # truncated not bool
        {"processes": [], "count": 0, "truncated": 0},
        {"processes": [], "count": 0},  # truncated missing
        {"processes": [_entry("mystery")], "count": 1, "truncated": False},  # unknown state
        {"processes": [_entry("")], "count": 1, "truncated": False},
        {"processes": [{"state": None}], "count": 1, "truncated": False},
        {"processes": [{}], "count": 1, "truncated": False},  # state missing
        {"processes": ["running"], "count": 1, "truncated": False},  # entry not a dict
        {"processes": [None], "count": 1, "truncated": False},
        # Inconsistent with the daemon contract: untruncated means the
        # list is complete; truncated means entries were dropped.
        {"processes": [_entry("running")], "count": 3, "truncated": False},
        {"processes": [_entry("running")], "count": 1, "truncated": True},
    ],
)
def test_malformed_result_is_unknown_not_zero(result: dict[str, object]) -> None:
    payload, _ = _read(result)
    assert payload["state"] == STATE_UNKNOWN
    assert payload["count"] is None
    assert payload["truncated"] is None
    assert payload["by_state"] is None
    assert payload["reason"] == "malformed_result"
    assert payload["error"] is None


def test_lost_answer_is_unknown_not_zero() -> None:
    bridge = _FakeBridge(error=BridgeClientError("request_timeout", "no answer: secret"))
    outcome = asyncio.run(HostProcessesReader(bridge).read(principal_id="owner"))
    payload = outcome.to_payload()
    assert payload["state"] == STATE_UNKNOWN
    assert payload["count"] is None
    assert payload["reason"] == "unknown_outcome"
    # Only the machine code travels; the exception text does not.
    assert payload["error"] == "request_timeout"
    assert "secret" not in json.dumps(payload)


def test_huge_count_is_malformed_not_republished() -> None:
    payload, _ = _read(_result(count=10**400, truncated=True))
    assert payload["state"] == STATE_UNKNOWN
    assert payload["count"] is None
    assert payload["reason"] == "malformed_result"


def test_interpret_failure_is_unknown_not_a_crash(monkeypatch) -> None:
    # Same class as Gemini #450: an unforeseen answer shape must
    # unknown the summary, never escape into the diagnostics handler.
    def boom(result: dict[str, object]) -> object:
        raise RuntimeError("unforeseen shape: secret")

    monkeypatch.setattr(host_processes, "interpret_host_processes", boom)
    payload, _ = _read(_result("running"))
    assert payload["state"] == STATE_UNKNOWN
    assert payload["count"] is None
    assert payload["reason"] == "malformed_result"
    assert "secret" not in json.dumps(payload)


def test_transport_failure_is_unknown_not_zero() -> None:
    bridge = _FakeBridge(error=FileNotFoundError("socket is gone: /home/ki/secret"))
    outcome = asyncio.run(HostProcessesReader(bridge).read(principal_id="owner"))
    payload = outcome.to_payload()
    assert payload["state"] == STATE_UNKNOWN
    assert payload["count"] is None
    assert payload["reason"] == "unknown_outcome"
    assert payload["error"] == "transport"
    assert "secret" not in json.dumps(payload)


def test_interpret_and_not_configured_shapes() -> None:
    assert interpret_host_processes(_result("killed")).count == 1
    assert interpret_host_processes({}).state == STATE_UNKNOWN
    payload = not_configured().to_payload()
    assert payload["state"] == STATE_NOT_CONFIGURED
    assert payload["count"] is None
    assert payload["by_state"] is None


# --- diagnostics handler ----------------------------------------------------


def _identity(role: IdentityRole, method: IdentityMethod) -> RequestIdentity:
    return RequestIdentity(
        principal_id="principal_secret_id",
        role=role,
        auth_method=method,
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
    identity: RequestIdentity | None,
    reader: object = None,
    effects_disabled: bool = False,
) -> tuple[int, dict[str, object]]:
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": {"state": "available"},
        "workspace_execution_probe": lambda: {"state": "available"},
        "effects_disabled": effects_disabled,
    }
    if reader is not None:
        app["host_processes_reader"] = reader
    response = asyncio.run(handle_ui_diagnostics(cast(web.Request, _Request(app, identity))))
    return response.status, cast(dict[str, object], json.loads(response.text or "{}"))


def _host_processes(payload: dict[str, object]) -> dict[str, object]:
    return cast(
        dict[str, object], cast(dict[str, object], payload["host_bridge"])["host_processes"]
    )


def test_diagnostics_carries_host_process_summary(tmp_path: Path) -> None:
    bridge = _FakeBridge(result=_result("running", "exited", "exited"))
    status, payload = _diagnostics(
        tmp_path, identity=_identity("owner", "cookie"), reader=HostProcessesReader(bridge)
    )
    assert status == 200
    summary = _host_processes(payload)
    assert summary["state"] == STATE_KNOWN
    assert summary["count"] == 3
    assert cast(dict[str, int], summary["by_state"])["exited"] == 2
    # The envelope principal is the calling owner principal.
    assert bridge.calls[0]["principal_id"] == "principal_secret_id"
    assert bridge.calls[0]["params"] == {}
    assert bridge.calls[0]["run_id"] is None
    # Observability only: status/checks are untouched, no identifiers leak.
    assert payload["status"] == "ok"
    assert payload["checks"] == {
        "ui": "ok",
        "workspace_execution": "available",
        "effects": "enabled",
    }
    dumped = json.dumps(payload)
    for secret in ("principal_secret_id", "proc-secret-id", "run-secret-id", "cmdline"):
        assert secret not in dumped


def test_diagnostics_without_socket_is_not_configured(tmp_path: Path) -> None:
    status, payload = _diagnostics(tmp_path, identity=_identity("owner", "cookie"))
    assert status == 200
    summary = _host_processes(payload)
    assert summary["state"] == STATE_NOT_CONFIGURED
    assert summary["count"] is None
    assert payload["status"] == "ok"


def test_diagnostics_effects_disabled_never_calls_bridge(tmp_path: Path) -> None:
    bridge = _FakeBridge(result=_result("running"))
    status, payload = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        reader=HostProcessesReader(bridge),
        effects_disabled=True,
    )
    assert status == 200
    summary = _host_processes(payload)
    assert summary["state"] == STATE_UNKNOWN
    assert summary["count"] is None
    assert summary["reason"] == "effects_disabled"
    assert bridge.calls == []


@pytest.mark.parametrize(
    ("identity", "status"),
    [
        (None, 401),
        (_identity("member", "cloudflare_access"), 403),
        (_identity("owner", "local"), 403),
    ],
)
def test_diagnostics_denied_callers_get_no_fact_and_no_bridge_call(
    tmp_path: Path, identity: RequestIdentity | None, status: int
) -> None:
    bridge = _FakeBridge(result=_result("running"))
    got_status, payload = _diagnostics(
        tmp_path, identity=identity, reader=HostProcessesReader(bridge)
    )
    assert got_status == status
    assert "host_bridge" not in payload
    assert bridge.calls == []


def test_diagnostics_bearer_lane_gets_no_fact_and_no_bridge_call(monkeypatch) -> None:
    monkeypatch.setattr(http_app, "_load_project_dotenv", lambda: None)
    monkeypatch.setattr(http_app, "load_model_configs", lambda: None)

    class _StubAgent:
        pass

    async def run() -> None:
        app = http_app.create_app(
            agent=cast(http_app.AgentProtocol, _StubAgent()),
            max_request_bytes=1_000_000,
            ui_storage=InMemoryUISessionStorage(),
            auth_config=HttpAuthConfig(
                api_token=TEST_API_TOKEN,
                allow_unauth_local=False,
                browser_auth_mode="token",
            ),
        )
        bridge = _FakeBridge(result=_result("running"))
        app["host_processes_reader"] = HostProcessesReader(bridge)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            response = await client.get(
                "/ui/api/diagnostics",
                headers={"Authorization": f"Bearer {TEST_API_TOKEN}"},
            )
            assert response.status == 401
            payload = await response.json()
            assert "host_bridge" not in payload
            assert bridge.calls == []
        finally:
            await client.close()

    asyncio.run(run())


def test_app_builds_no_reader_without_a_socket(monkeypatch) -> None:
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert http_app._build_host_processes_reader({"bridge_effect_store": object()}) is None
