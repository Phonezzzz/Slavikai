"""Server-side adoption of the remaining ``host.diag.*`` (E03-T11).

The verified-owner diagnostics surface carries allowlist summaries of
``host.diag.service_status`` / ``disk`` / ``host`` next to the
principal-scoped process summary: stable codes and counters only.
No hostname, pid, unit name, root id, path or principal id ever
leaves the process, each section fails independently to ``unknown``
(never an invented value), and the summary is observability only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from aiohttp import web

from host_bridge.client import BridgeClientError
from host_bridge.protocol import (
    CAPABILITY_DIAG_DISK,
    CAPABILITY_DIAG_HOST,
    CAPABILITY_DIAG_SERVICE_STATUS,
)
from server.bridge_client import BridgeCallResult
from server.http import app as http_app
from server.http.common import host_diag
from server.http.common.host_diag import (
    STATE_KNOWN,
    STATE_NOT_CONFIGURED,
    STATE_UNKNOWN,
    HostDiagReader,
    effects_disabled,
    interpret_disk,
    interpret_host,
    interpret_service_status,
    not_configured,
)
from server.http.common.request_identity import (
    IdentityMethod,
    IdentityRole,
    RequestIdentity,
)
from server.http.handlers.health import handle_ui_diagnostics


class _FakeBridge:
    """Stand-in for ``server.bridge_client.BridgeClient`` (acall only)."""

    def __init__(
        self,
        *,
        results: dict[str, dict[str, object]] | None = None,
        errors: dict[str, Exception] | None = None,
        rendezvous: bool = False,
    ) -> None:
        self.results = results or {}
        self.errors = errors or {}
        self.rendezvous = rendezvous
        self.calls: list[dict[str, object]] = []
        self._started = 0
        self._all_started = asyncio.Event()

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
        if self.rendezvous:
            # Every call waits until all three have started: a
            # sequential reader deadlocks here and times out.
            self._started += 1
            if self._started == 3:
                self._all_started.set()
            await asyncio.wait_for(self._all_started.wait(), timeout=5.0)
        error = self.errors.get(capability)
        if error is not None:
            raise error
        # host.diag.* is read-only: no journal record.
        return BridgeCallResult(
            result=self.results[capability], record_seq=None, outcome="not_recorded"
        )


def _service_result(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "service": "slavikai-host-bridge",
        "daemon": {
            "pid": 4242,
            "started_at": "2026-12-17T00:00:00+00:00",
            "uptime_s": 3661.5,
            "protocol": 1,
            "bridge": "0.1.0",
        },
        "process_available": True,
        "unit": {
            "name": "slavikai-host-bridge.service",
            "active_state": "active",
            "sub_state": "running",
            "restarts": 2,
        },
    }
    result.update(overrides)
    return result


def _disk_result(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "disks": [
            {
                "root_id": "secret-root-id",
                "total_bytes": 1000,
                "used_bytes": 400,
                "free_bytes": 500,
            },
            {
                "root_id": "other-secret-root",
                "total_bytes": None,
                "used_bytes": None,
                "free_bytes": None,
            },
            {
                "root_id": "third-root",
                "total_bytes": 2000,
                "used_bytes": 1900,
                "free_bytes": 100,
            },
        ],
        "count": 3,
        "truncated": False,
    }
    result.update(overrides)
    return result


def _host_result(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "hostname": "secret-hostname",
        "os": {"sysname": "Linux", "release": "6.8.0-secret", "machine": "x86_64"},
        "cpu_count": 8,
        "load_average": [0.5, 1.0, 2],
        "memory": {"total_bytes": 16000, "available_bytes": 4000},
        "uptime_s": 86400.25,
    }
    result.update(overrides)
    return result


def _all_results() -> dict[str, dict[str, object]]:
    return {
        CAPABILITY_DIAG_SERVICE_STATUS: _service_result(),
        CAPABILITY_DIAG_DISK: _disk_result(),
        CAPABILITY_DIAG_HOST: _host_result(),
    }


# --- interpreters: known -----------------------------------------------------


def test_service_summary_is_allowlist_only() -> None:
    payload = interpret_service_status(_service_result())
    assert payload == {
        "state": STATE_KNOWN,
        "reason": "ok",
        "error": None,
        "process_available": True,
        "daemon_uptime_s": 3661.5,
        "protocol_version": 1,
        "bridge_version": "0.1.0",
        "unit": {"active_state": "active", "sub_state": "running", "restarts": 2},
    }
    dumped = json.dumps(payload)
    for secret in ("4242", "started_at", "slavikai-host-bridge.service"):
        assert secret not in dumped


def test_service_long_semver_bridge_version_is_known() -> None:
    version = "0.1.0-beta.1+sha.a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
    payload = interpret_service_status(_service_result(daemon=_daemon(bridge=version)))
    assert payload["state"] == STATE_KNOWN
    assert payload["bridge_version"] == version
    too_long = "0.1.0+" + "a" * 200
    payload = interpret_service_status(_service_result(daemon=_daemon(bridge=too_long)))
    assert payload["state"] == STATE_UNKNOWN
    assert payload["reason"] == "malformed_result"


def test_service_unit_null_is_a_known_degradation() -> None:
    payload = interpret_service_status(_service_result(unit=None, process_available=False))
    assert payload["state"] == STATE_KNOWN
    assert payload["unit"] is None
    assert payload["process_available"] is False


def test_disk_summary_counts_without_root_ids() -> None:
    payload = interpret_disk(_disk_result())
    assert payload == {
        "state": STATE_KNOWN,
        "reason": "ok",
        "error": None,
        "root_count": 3,
        "readable_count": 2,
        "truncated": False,
        # Lowest free fraction among readable roots (100/2000).
        "min_free_fraction": 0.05,
    }
    assert "secret-root" not in json.dumps(payload)


def test_disk_zero_roots_is_a_value() -> None:
    payload = interpret_disk({"disks": [], "count": 0, "truncated": False})
    assert payload["state"] == STATE_KNOWN
    assert payload["root_count"] == 0
    assert payload["readable_count"] == 0
    assert payload["min_free_fraction"] is None


def test_disk_truncated_min_free_fraction_is_not_claimed() -> None:
    # Trimmed roots might hold the real minimum: the fraction over the
    # returned prefix must not pose as the global minimum.
    result = _disk_result(count=40, truncated=True)
    payload = interpret_disk(result)
    assert payload["state"] == STATE_KNOWN
    assert payload["root_count"] == 40
    assert payload["readable_count"] == 2
    assert payload["truncated"] is True
    assert payload["min_free_fraction"] is None


def test_disk_no_readable_root_min_free_fraction_is_null() -> None:
    result = {
        "disks": [
            {
                "root_id": "a",
                "total_bytes": None,
                "used_bytes": None,
                "free_bytes": None,
            }
        ],
        "count": 1,
        "truncated": False,
    }
    payload = interpret_disk(result)
    assert payload["state"] == STATE_KNOWN
    assert payload["readable_count"] == 0
    assert payload["min_free_fraction"] is None


def test_host_summary_is_allowlist_only() -> None:
    payload = interpret_host(_host_result())
    assert payload == {
        "state": STATE_KNOWN,
        "reason": "ok",
        "error": None,
        "cpu_count": 8,
        "load_average": [0.5, 1.0, 2.0],
        "memory": {"total_bytes": 16000, "available_bytes": 4000},
        "uptime_s": 86400.25,
    }
    dumped = json.dumps(payload)
    for secret in ("secret-hostname", "6.8.0-secret", "x86_64", "Linux"):
        assert secret not in dumped


def test_host_degraded_fields_stay_null_not_unknown() -> None:
    # The daemon degrades unavailable sources to null and still
    # answers ok; the summary keeps that shape instead of inventing
    # values or discarding the whole section.
    payload = interpret_host(
        _host_result(cpu_count=None, load_average=None, memory=None, uptime_s=None)
    )
    assert payload["state"] == STATE_KNOWN
    assert payload["cpu_count"] is None
    assert payload["load_average"] is None
    assert payload["memory"] is None
    assert payload["uptime_s"] is None


# --- interpreters: malformed -------------------------------------------------


def _daemon(**overrides: object) -> dict[str, object]:
    daemon: dict[str, object] = {
        "pid": 4242,
        "started_at": "2026-12-17T00:00:00+00:00",
        "uptime_s": 10.0,
        "protocol": 1,
        "bridge": "0.1.0",
    }
    daemon.update(overrides)
    return daemon


def _unit(**overrides: object) -> dict[str, object]:
    unit: dict[str, object] = {
        "name": "slavikai-host-bridge.service",
        "active_state": "active",
        "sub_state": "running",
        "restarts": 0,
    }
    unit.update(overrides)
    return unit


@pytest.mark.parametrize(
    "result",
    [
        {},
        _service_result(service="other-service"),
        _service_result(service=None),
        _service_result(daemon=None),
        _service_result(daemon=_daemon(uptime_s=-1.0)),
        _service_result(daemon=_daemon(uptime_s=float("inf"))),
        _service_result(daemon=_daemon(uptime_s=float("nan"))),
        _service_result(daemon=_daemon(uptime_s=True)),
        _service_result(daemon=_daemon(uptime_s="10")),
        _service_result(daemon=_daemon(protocol=0)),
        _service_result(daemon=_daemon(protocol=True)),
        _service_result(daemon=_daemon(protocol="1")),
        _service_result(daemon=_daemon(bridge="")),
        _service_result(daemon=_daemon(bridge="0.1.0 /home/ki/secret")),
        _service_result(daemon=_daemon(bridge=None)),
        _service_result(process_available="yes"),
        _service_result(process_available=None),
        _service_result(unit="active"),
        _service_result(unit=_unit(name="other.service")),
        _service_result(unit=_unit(active_state="mystery")),
        _service_result(unit=_unit(active_state="")),
        _service_result(unit=_unit(sub_state="Running Now")),
        _service_result(unit=_unit(sub_state="")),
        _service_result(unit=_unit(restarts=-1)),
        _service_result(unit=_unit(restarts=True)),
        _service_result(unit=_unit(restarts=1.5)),
    ],
)
def test_service_malformed_is_unknown(result: dict[str, object]) -> None:
    payload = interpret_service_status(result)
    assert payload["state"] == STATE_UNKNOWN
    assert payload["reason"] == "malformed_result"
    assert payload["error"] is None
    assert payload["process_available"] is None
    assert payload["daemon_uptime_s"] is None
    assert payload["protocol_version"] is None
    assert payload["bridge_version"] is None
    assert payload["unit"] is None


def _disk_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "root_id": "root-a",
        "total_bytes": 1000,
        "used_bytes": 400,
        "free_bytes": 500,
    }
    entry.update(overrides)
    return entry


@pytest.mark.parametrize(
    "result",
    [
        {},
        {"disks": [], "count": True, "truncated": False},
        {"disks": [], "count": -1, "truncated": False},
        {"disks": [], "count": 0, "truncated": "no"},
        {"disks": {}, "count": 0, "truncated": False},
        {"disks": [_disk_entry()], "count": 0, "truncated": False},
        {"disks": [_disk_entry()], "count": 3, "truncated": False},
        {"disks": [_disk_entry()], "count": 1, "truncated": True},
        {"disks": ["root-a"], "count": 1, "truncated": False},
        {"disks": [_disk_entry(root_id="")], "count": 1, "truncated": False},
        {"disks": [_disk_entry(root_id=None)], "count": 1, "truncated": False},
        # Duplicate root ids: the daemon registry is unique by id.
        {
            "disks": [_disk_entry(), _disk_entry()],
            "count": 2,
            "truncated": False,
        },
        # Partial nulls are not the daemon's degradation shape.
        {"disks": [_disk_entry(free_bytes=None)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(total_bytes=None)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(total_bytes=0)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(total_bytes=-5)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(used_bytes=1001)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(free_bytes=1001)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(used_bytes=True)], "count": 1, "truncated": False},
        {"disks": [_disk_entry(used_bytes=1.5)], "count": 1, "truncated": False},
    ],
)
def test_disk_malformed_is_unknown(result: dict[str, object]) -> None:
    payload = interpret_disk(result)
    assert payload["state"] == STATE_UNKNOWN
    assert payload["reason"] == "malformed_result"
    assert payload["root_count"] is None
    assert payload["readable_count"] is None
    assert payload["truncated"] is None
    assert payload["min_free_fraction"] is None


@pytest.mark.parametrize(
    "result",
    [
        {},
        _host_result(cpu_count=0),
        _host_result(cpu_count=-2),
        _host_result(cpu_count=True),
        _host_result(cpu_count="8"),
        _host_result(load_average=[0.5, 1.0]),
        _host_result(load_average=[0.5, 1.0, 2.0, 3.0]),
        _host_result(load_average=[0.5, -1.0, 2.0]),
        _host_result(load_average=[0.5, float("inf"), 2.0]),
        _host_result(load_average=[0.5, True, 2.0]),
        _host_result(load_average="0.5"),
        _host_result(memory="16G"),
        _host_result(memory={"total_bytes": 0, "available_bytes": 0}),
        _host_result(memory={"total_bytes": 100, "available_bytes": 101}),
        _host_result(memory={"total_bytes": 100, "available_bytes": -1}),
        _host_result(memory={"total_bytes": True, "available_bytes": 0}),
        _host_result(memory={"total_bytes": 100}),
        _host_result(uptime_s=-1.0),
        _host_result(uptime_s=float("nan")),
        _host_result(uptime_s=True),
        _host_result(uptime_s="86400"),
    ],
)
def test_host_malformed_is_unknown(result: dict[str, object]) -> None:
    payload = interpret_host(result)
    assert payload["state"] == STATE_UNKNOWN
    assert payload["reason"] == "malformed_result"
    assert payload["cpu_count"] is None
    assert payload["load_average"] is None
    assert payload["memory"] is None
    assert payload["uptime_s"] is None


def test_huge_numbers_are_malformed_not_a_crash() -> None:
    # float(10**400) raises OverflowError; an absurd daemon number
    # must degrade its section to malformed_result, never escape
    # into the diagnostics handler as a 500. Same class for every
    # integer field: counts/bytes/restarts/versions are int64-bounded.
    huge = 10**400
    assert (
        interpret_service_status(_service_result(daemon=_daemon(uptime_s=huge)))["state"]
        == STATE_UNKNOWN
    )
    assert (
        interpret_service_status(_service_result(daemon=_daemon(protocol=huge)))["state"]
        == STATE_UNKNOWN
    )
    assert (
        interpret_service_status(_service_result(unit=_unit(restarts=huge)))["state"]
        == STATE_UNKNOWN
    )
    assert interpret_disk({"disks": [], "count": huge, "truncated": True})["state"] == STATE_UNKNOWN
    assert (
        interpret_disk({"disks": [_disk_entry(total_bytes=huge)], "count": 1, "truncated": False})[
            "state"
        ]
        == STATE_UNKNOWN
    )
    assert interpret_host(_host_result(cpu_count=huge))["state"] == STATE_UNKNOWN
    assert interpret_host(_host_result(load_average=[huge, 0.0, 0.0]))["state"] == STATE_UNKNOWN
    assert interpret_host(_host_result(uptime_s=huge))["state"] == STATE_UNKNOWN
    assert (
        interpret_host(_host_result(memory={"total_bytes": huge, "available_bytes": 0}))["state"]
        == STATE_UNKNOWN
    )


def test_is_int_covers_full_signed_64_bit_range() -> None:
    assert host_diag._is_int(-(2**63))
    assert host_diag._is_int(2**63 - 1)
    assert not host_diag._is_int(-(2**63) - 1)
    assert not host_diag._is_int(2**63)
    assert not host_diag._is_int(True)


def test_host_missing_fields_are_malformed_not_degraded() -> None:
    # Degradation is an explicit null from the daemon; a missing key
    # is a shape the daemon never sends.
    result = _host_result()
    del result["cpu_count"]
    assert interpret_host(result)["state"] == STATE_UNKNOWN
    result = _service_result()
    del result["unit"]
    assert interpret_service_status(result)["state"] == STATE_UNKNOWN
    result = _disk_result()
    del result["truncated"]
    assert interpret_disk(result)["state"] == STATE_UNKNOWN


# --- reader ------------------------------------------------------------------


def test_reader_calls_all_three_scoped_to_principal() -> None:
    bridge = _FakeBridge(results=_all_results())
    payloads = asyncio.run(HostDiagReader(bridge).read(principal_id="owner-principal"))
    assert set(payloads) == {"service", "disk", "host"}
    assert all(payload["state"] == STATE_KNOWN for payload in payloads.values())
    assert {call["capability"] for call in bridge.calls} == {
        CAPABILITY_DIAG_SERVICE_STATUS,
        CAPABILITY_DIAG_DISK,
        CAPABILITY_DIAG_HOST,
    }
    for call in bridge.calls:
        assert call["principal_id"] == "owner-principal"
        assert call["run_id"] is None
        assert call["params"] == {}
    dumped = json.dumps(payloads)
    for secret in ("secret-hostname", "secret-root", "4242", "owner-principal"):
        assert secret not in dumped


def test_reader_calls_run_concurrently() -> None:
    bridge = _FakeBridge(results=_all_results(), rendezvous=True)
    payloads = asyncio.run(HostDiagReader(bridge).read(principal_id="owner"))
    assert all(payload["state"] == STATE_KNOWN for payload in payloads.values())


def test_reader_one_failure_does_not_mask_the_others() -> None:
    bridge = _FakeBridge(
        results=_all_results(),
        errors={CAPABILITY_DIAG_DISK: BridgeClientError("request_timeout", "no answer: secret")},
    )
    payloads = asyncio.run(HostDiagReader(bridge).read(principal_id="owner"))
    assert payloads["service"]["state"] == STATE_KNOWN
    assert payloads["host"]["state"] == STATE_KNOWN
    assert payloads["disk"]["state"] == STATE_UNKNOWN
    assert payloads["disk"]["reason"] == "unknown_outcome"
    assert payloads["disk"]["error"] == "request_timeout"
    assert payloads["disk"]["root_count"] is None
    assert "secret" not in json.dumps(payloads)


def test_reader_transport_failure_is_unknown() -> None:
    bridge = _FakeBridge(
        results=_all_results(),
        errors={CAPABILITY_DIAG_HOST: FileNotFoundError("socket gone: /home/ki/secret")},
    )
    payloads = asyncio.run(HostDiagReader(bridge).read(principal_id="owner"))
    assert payloads["host"]["state"] == STATE_UNKNOWN
    assert payloads["host"]["reason"] == "unknown_outcome"
    assert payloads["host"]["error"] == "transport"
    assert payloads["service"]["state"] == STATE_KNOWN
    assert "secret" not in json.dumps(payloads)


def test_reader_interpret_failure_unknowns_only_its_section(monkeypatch) -> None:
    # An answer shape the interpreter did not foresee must not escape
    # into the diagnostics handler (Gemini #450): only its section
    # goes unknown/malformed, the others still answer.
    def boom(result: dict[str, object]) -> dict[str, object]:
        raise RuntimeError("unforeseen shape: secret")

    monkeypatch.setattr(host_diag, "interpret_disk", boom)
    bridge = _FakeBridge(results=_all_results())
    payloads = asyncio.run(HostDiagReader(bridge).read(principal_id="owner"))
    assert payloads["disk"]["state"] == STATE_UNKNOWN
    assert payloads["disk"]["reason"] == "malformed_result"
    assert payloads["service"]["state"] == STATE_KNOWN
    assert payloads["host"]["state"] == STATE_KNOWN
    assert "secret" not in json.dumps(payloads)


def test_not_configured_and_effects_disabled_shapes() -> None:
    for payloads, state, reason in (
        (not_configured(), STATE_NOT_CONFIGURED, "bridge_not_configured"),
        (effects_disabled(), STATE_UNKNOWN, "effects_disabled"),
    ):
        assert set(payloads) == {"service", "disk", "host"}
        for payload in payloads.values():
            assert payload["state"] == state
            assert payload["reason"] == reason
            assert payload["error"] is None
        assert payloads["service"]["unit"] is None
        assert payloads["disk"]["root_count"] is None
        assert payloads["host"]["cpu_count"] is None


# --- diagnostics handler -----------------------------------------------------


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
    effects_disabled_mode: bool = False,
) -> tuple[int, dict[str, object]]:
    dist = tmp_path / "dist"
    dist.mkdir(exist_ok=True)
    (dist / "index.html").write_text("<html></html>", encoding="utf-8")
    app: dict[str, object] = {
        "ui_dist_path": dist,
        "workspace_execution_startup": {"state": "available"},
        "workspace_execution_probe": lambda: {"state": "available"},
        "effects_disabled": effects_disabled_mode,
    }
    if reader is not None:
        app["host_diag_reader"] = reader
    response = asyncio.run(handle_ui_diagnostics(cast(web.Request, _Request(app, identity))))
    return response.status, cast(dict[str, object], json.loads(response.text or "{}"))


def _host_bridge(payload: dict[str, object]) -> dict[str, dict[str, object]]:
    return cast(dict[str, dict[str, object]], payload["host_bridge"])


def test_diagnostics_carries_host_diag_summaries(tmp_path: Path) -> None:
    bridge = _FakeBridge(results=_all_results())
    status, payload = _diagnostics(
        tmp_path, identity=_identity("owner", "cookie"), reader=HostDiagReader(bridge)
    )
    assert status == 200
    host_bridge = _host_bridge(payload)
    assert host_bridge["service"]["state"] == STATE_KNOWN
    assert host_bridge["disk"]["root_count"] == 3
    assert host_bridge["host"]["cpu_count"] == 8
    # Existing sections keep their shape.
    assert host_bridge["desktop"]["state"] == STATE_NOT_CONFIGURED
    assert host_bridge["host_processes"]["state"] == STATE_NOT_CONFIGURED
    assert {call["principal_id"] for call in bridge.calls} == {"principal_secret_id"}
    # Observability only: status/checks are untouched, no identifiers leak.
    assert payload["status"] == "ok"
    assert payload["checks"] == {
        "ui": "ok",
        "workspace_execution": "available",
        "effects": "enabled",
    }
    dumped = json.dumps(payload)
    for secret in ("principal_secret_id", "secret-hostname", "secret-root", "4242"):
        assert secret not in dumped


def test_diagnostics_without_socket_is_not_configured(tmp_path: Path) -> None:
    status, payload = _diagnostics(tmp_path, identity=_identity("owner", "cookie"))
    assert status == 200
    host_bridge = _host_bridge(payload)
    for section in ("service", "disk", "host"):
        assert host_bridge[section]["state"] == STATE_NOT_CONFIGURED
    assert payload["status"] == "ok"


def test_diagnostics_effects_disabled_never_calls_bridge(tmp_path: Path) -> None:
    bridge = _FakeBridge(results=_all_results())
    status, payload = _diagnostics(
        tmp_path,
        identity=_identity("owner", "cookie"),
        reader=HostDiagReader(bridge),
        effects_disabled_mode=True,
    )
    assert status == 200
    host_bridge = _host_bridge(payload)
    for section in ("service", "disk", "host"):
        assert host_bridge[section]["state"] == STATE_UNKNOWN
        assert host_bridge[section]["reason"] == "effects_disabled"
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
    bridge = _FakeBridge(results=_all_results())
    got_status, payload = _diagnostics(tmp_path, identity=identity, reader=HostDiagReader(bridge))
    assert got_status == status
    assert "host_bridge" not in payload
    assert bridge.calls == []


def test_app_builds_no_reader_without_a_socket(monkeypatch) -> None:
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert http_app._build_host_diag_reader({"bridge_effect_store": object()}) is None
