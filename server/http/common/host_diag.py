"""Server-side consumer of ``host.diag.service_status``/``disk``/``host``.

The daemon-side diagnostics (E03-T07) shipped without a server-side
consumer; ``host.diag.process_list`` was adopted first (principal-
scoped counters under ``host_bridge.host_processes``). This module
adopts the remaining three capabilities for the same verified-owner
diagnostics surface, as allowlist summaries only:

- ``service``: process-subsystem availability, daemon uptime and
  protocol/bridge versions, and the systemd unit's active/sub state
  plus restart count when the daemon proved the unit is its own
  instance. No pid, unit name or start timestamp is published.
- ``disk``: root count, how many returned roots were readable, the
  truncation flag and the lowest free fraction among readable roots
  (only when the list is complete -- a trimmed prefix must not pose
  as the global minimum). No root id or byte count is published, so
  roots sharing one filesystem are never summed into a fake total.
- ``host``: cpu count, load average, memory totals and uptime. No
  hostname or OS/kernel identification is published.

Rules mirror ``server/http/common/host_processes.py``:

- the socket path is resolved once at application startup; no socket
  means no reader, and every section says ``not_configured``;
- the calls go through ``server.bridge_client.BridgeClient`` with
  the calling verified owner as the envelope principal and empty
  params (no ``root_id`` selection, nothing model-controlled).
  ``host.diag.*`` is read-only, so nothing is journaled and nothing
  is retried. The three calls run concurrently: ``service_status``
  and ``disk`` each carry a daemon-side budget of up to 2 s, and a
  sequential reader would stack them on every diagnostics request;
- each section fails independently: a malformed answer, a lost
  answer or a transport failure makes that section ``unknown`` with
  null values -- never an invented value and never a reason to hide
  the sections that did answer. The daemon's own degradation (a
  ``unit``/``load_average``/``memory`` of explicit ``null``) is a
  known answer with null fields, not an unknown section; a missing
  key is a shape the daemon never sends and stays malformed;
- the summaries are observability only. No approval, policy or
  cancellation decision reads them, and they never change the
  diagnostics status or checks.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Callable
from typing import TypeGuard

from host_bridge.client import BridgeClientError
from host_bridge.protocol import (
    CAPABILITY_DIAG_DISK,
    CAPABILITY_DIAG_HOST,
    CAPABILITY_DIAG_SERVICE_STATUS,
)
from server.bridge_client import BridgeClient
from server.observability import log_event
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")

# Structured-log component per capability: capability names carry
# dots and are not machine codes, so the log contract gets this
# closed mapping instead of the raw capability string.
_LOG_COMPONENTS = {
    CAPABILITY_DIAG_SERVICE_STATUS: "host_diag_service",
    CAPABILITY_DIAG_DISK: "host_diag_disk",
    CAPABILITY_DIAG_HOST: "host_diag_host",
}

STATE_KNOWN = "known"
STATE_UNKNOWN = "unknown"
STATE_NOT_CONFIGURED = "not_configured"

REASON_OK = "ok"
REASON_MALFORMED = "malformed_result"
REASON_UNKNOWN = "unknown_outcome"
REASON_NOT_CONFIGURED = "bridge_not_configured"
REASON_EFFECTS_DISABLED = "effects_disabled"

# Machine-only transport error code: the exception text (socket
# path, daemon message) is neither published nor logged -- only
# stable codes travel (E08 log contract, same rule as desktop_health).
ERROR_TRANSPORT = "transport"

# The only service/unit the daemon reports (host_bridge/diag.py). A
# different name is not our daemon's answer about itself; it is a
# malformed result, never republished.
_SERVICE_NAME = "slavikai-host-bridge"
_UNIT_NAME = "slavikai-host-bridge.service"

# systemd ActiveState is a closed set; SubState is unit-type specific,
# so it is constrained to a machine-code shape instead of an enum the
# daemon could legitimately outgrow. Anything else is malformed:
# publishing an unrecognized daemon string would break the
# stable-codes rule of the diagnostics surface.
_ACTIVE_STATES = frozenset(
    {
        "active",
        "reloading",
        "inactive",
        "failed",
        "activating",
        "deactivating",
        "maintenance",
    }
)
_SUB_STATE_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,63}$")
# SemVer with build metadata (0.1.0-beta.1+sha.<hash>) legitimately
# exceeds 32 chars; the bound only keeps free-form text out.
_BRIDGE_VERSION_PATTERN = re.compile(r"^[0-9A-Za-z][0-9A-Za-z.+-]{0,127}$")

Payload = dict[str, JSONValue]


# Every integer the daemon reports (counts, byte sizes, restarts,
# versions) fits in a signed 64-bit word; anything larger is a
# malformed answer, not a value to republish.
_MAX_INT = 2**63 - 1


def _is_int(value: object) -> TypeGuard[int]:
    """A real, bounded integer; ``type(...) is int`` keeps bool out."""
    return type(value) is int and -_MAX_INT - 1 <= value <= _MAX_INT


def _is_nonnegative_number(value: object) -> TypeGuard[int | float]:
    """A finite, non-negative int/float; bool is not a measurement.

    An int too large for float (``10**309`` and beyond) is malformed,
    never an OverflowError escaping into the diagnostics handler.
    """
    if type(value) not in (int, float):
        return False
    try:
        number = float(value)  # type: ignore[arg-type]
    except OverflowError:
        return False
    return math.isfinite(number) and number >= 0.0


def _service_payload(
    *,
    state: str,
    reason: str,
    error: str | None = None,
    process_available: bool | None = None,
    daemon_uptime_s: float | None = None,
    protocol_version: int | None = None,
    bridge_version: str | None = None,
    unit: dict[str, JSONValue] | None = None,
) -> Payload:
    return {
        "state": state,
        "reason": reason,
        "error": error,
        "process_available": process_available,
        "daemon_uptime_s": daemon_uptime_s,
        "protocol_version": protocol_version,
        "bridge_version": bridge_version,
        "unit": unit,
    }


def _disk_payload(
    *,
    state: str,
    reason: str,
    error: str | None = None,
    root_count: int | None = None,
    readable_count: int | None = None,
    truncated: bool | None = None,
    min_free_fraction: float | None = None,
) -> Payload:
    return {
        "state": state,
        "reason": reason,
        "error": error,
        "root_count": root_count,
        "readable_count": readable_count,
        "truncated": truncated,
        "min_free_fraction": min_free_fraction,
    }


def _host_payload(
    *,
    state: str,
    reason: str,
    error: str | None = None,
    cpu_count: int | None = None,
    load_average: list[float] | None = None,
    memory: dict[str, JSONValue] | None = None,
    uptime_s: float | None = None,
) -> Payload:
    return {
        "state": state,
        "reason": reason,
        "error": error,
        "cpu_count": cpu_count,
        "load_average": load_average,
        "memory": memory,
        "uptime_s": uptime_s,
    }


def interpret_service_status(result: dict[str, object]) -> Payload:
    """Summarize a ``host.diag.service_status`` result, codes only.

    Only the daemon's documented shape is a value. ``unit: null`` is
    the daemon's known degradation (no systemd proof of its own
    instance) and stays known; a missing key is malformed. The pid,
    unit name and start timestamp are never read into the payload.
    """
    malformed = _service_payload(state=STATE_UNKNOWN, reason=REASON_MALFORMED)
    if result.get("service") != _SERVICE_NAME:
        return malformed
    daemon = result.get("daemon")
    if not isinstance(daemon, dict):
        return malformed
    uptime_s = daemon.get("uptime_s")
    protocol = daemon.get("protocol")
    bridge = daemon.get("bridge")
    if not _is_nonnegative_number(uptime_s):
        return malformed
    if not _is_int(protocol) or protocol < 1:
        return malformed
    if not isinstance(bridge, str) or not _BRIDGE_VERSION_PATTERN.fullmatch(bridge):
        return malformed
    process_available = result.get("process_available")
    if type(process_available) is not bool:
        return malformed
    if "unit" not in result:
        return malformed
    raw_unit = result["unit"]
    unit: dict[str, JSONValue] | None = None
    if raw_unit is not None:
        if not isinstance(raw_unit, dict) or raw_unit.get("name") != _UNIT_NAME:
            return malformed
        active_state = raw_unit.get("active_state")
        sub_state = raw_unit.get("sub_state")
        restarts = raw_unit.get("restarts")
        if not isinstance(active_state, str) or active_state not in _ACTIVE_STATES:
            return malformed
        if not isinstance(sub_state, str) or not _SUB_STATE_PATTERN.fullmatch(sub_state):
            return malformed
        if not _is_int(restarts) or restarts < 0:
            return malformed
        unit = {
            "active_state": active_state,
            "sub_state": sub_state,
            "restarts": restarts,
        }
    return _service_payload(
        state=STATE_KNOWN,
        reason=REASON_OK,
        process_available=process_available,
        daemon_uptime_s=float(uptime_s),
        protocol_version=protocol,
        bridge_version=bridge,
        unit=unit,
    )


def interpret_disk(result: dict[str, object]) -> Payload:
    """Summarize a ``host.diag.disk`` result, counters only.

    ``count`` keeps the total number of roots and ``truncated`` marks
    frame-budget trimming, exactly like ``process_list``;
    ``readable_count`` counts the returned roots whose numbers the
    daemon could read (an unreadable root degrades to all-null
    numbers -- partial nulls are malformed). ``min_free_fraction``
    is the lowest ``free/total`` among readable roots, claimed only
    for a complete list: with trimming, a dropped root might hold
    the real minimum. Root ids are validated for shape and
    uniqueness but never published.
    """
    malformed = _disk_payload(state=STATE_UNKNOWN, reason=REASON_MALFORMED)
    count = result.get("count")
    disks = result.get("disks")
    truncated = result.get("truncated")
    if not _is_int(count) or count < 0:
        return malformed
    if not isinstance(disks, list) or type(truncated) is not bool:
        return malformed
    if count < len(disks):
        return malformed
    if truncated != (count > len(disks)):
        return malformed
    seen_root_ids: set[str] = set()
    readable_count = 0
    min_free_fraction: float | None = None
    for entry in disks:
        if not isinstance(entry, dict):
            return malformed
        root_id = entry.get("root_id")
        if not isinstance(root_id, str) or not root_id or root_id in seen_root_ids:
            return malformed
        seen_root_ids.add(root_id)
        total = entry.get("total_bytes")
        used = entry.get("used_bytes")
        free = entry.get("free_bytes")
        if total is None and used is None and free is None:
            continue  # the daemon's per-root degradation
        if not (_is_int(total) and _is_int(used) and _is_int(free)):
            return malformed
        total_i, used_i, free_i = total, used, free
        if total_i <= 0 or not 0 <= used_i <= total_i or not 0 <= free_i <= total_i:
            return malformed
        readable_count += 1
        fraction = free_i / total_i
        if min_free_fraction is None or fraction < min_free_fraction:
            min_free_fraction = fraction
    if truncated:
        min_free_fraction = None
    return _disk_payload(
        state=STATE_KNOWN,
        reason=REASON_OK,
        root_count=count,
        readable_count=readable_count,
        truncated=truncated,
        min_free_fraction=min_free_fraction,
    )


def interpret_host(result: dict[str, object]) -> Payload:
    """Summarize a ``host.diag.host`` result, measurements only.

    Explicit nulls are the daemon's per-source degradation and stay
    known; missing keys are malformed. Hostname and OS identification
    are never read into the payload.
    """
    malformed = _host_payload(state=STATE_UNKNOWN, reason=REASON_MALFORMED)
    for key in ("cpu_count", "load_average", "memory", "uptime_s"):
        if key not in result:
            return malformed
    cpu_count = result["cpu_count"]
    if cpu_count is not None and (not _is_int(cpu_count) or cpu_count < 1):
        return malformed
    raw_load = result["load_average"]
    load_average: list[float] | None = None
    if raw_load is not None:
        if not isinstance(raw_load, list) or len(raw_load) != 3:
            return malformed
        if not all(_is_nonnegative_number(value) for value in raw_load):
            return malformed
        load_average = [float(value) for value in raw_load]
    raw_memory = result["memory"]
    memory: dict[str, JSONValue] | None = None
    if raw_memory is not None:
        if not isinstance(raw_memory, dict):
            return malformed
        total = raw_memory.get("total_bytes")
        available = raw_memory.get("available_bytes")
        if not (_is_int(total) and _is_int(available)):
            return malformed
        total_i, available_i = total, available
        if total_i <= 0 or not 0 <= available_i <= total_i:
            return malformed
        memory = {"total_bytes": total_i, "available_bytes": available_i}
    uptime_s = result["uptime_s"]
    if uptime_s is not None and not _is_nonnegative_number(uptime_s):
        return malformed
    return _host_payload(
        state=STATE_KNOWN,
        reason=REASON_OK,
        cpu_count=cpu_count,
        load_average=load_average,
        memory=memory,
        uptime_s=None if uptime_s is None else float(uptime_s),
    )


def not_configured() -> dict[str, Payload]:
    """No bridge socket at startup: no section is available."""
    return {
        "service": _service_payload(state=STATE_NOT_CONFIGURED, reason=REASON_NOT_CONFIGURED),
        "disk": _disk_payload(state=STATE_NOT_CONFIGURED, reason=REASON_NOT_CONFIGURED),
        "host": _host_payload(state=STATE_NOT_CONFIGURED, reason=REASON_NOT_CONFIGURED),
    }


def effects_disabled() -> dict[str, Payload]:
    """Effects-disabled boot: the bridge is not called at all.

    Every section stays unknown with null values -- the mode proves
    nothing about the host, it only refuses to ask.
    """
    return {
        "service": _service_payload(state=STATE_UNKNOWN, reason=REASON_EFFECTS_DISABLED),
        "disk": _disk_payload(state=STATE_UNKNOWN, reason=REASON_EFFECTS_DISABLED),
        "host": _host_payload(state=STATE_UNKNOWN, reason=REASON_EFFECTS_DISABLED),
    }


def _unknown(builder: Callable[..., Payload], *, error: str | None = None) -> Payload:
    return builder(state=STATE_UNKNOWN, reason=REASON_UNKNOWN, error=error)


class HostDiagReader:
    """Reads the service/disk/host summaries for diagnostics."""

    def __init__(self, bridge: BridgeClient) -> None:
        self._bridge = bridge

    async def read(self, *, principal_id: str) -> dict[str, Payload]:
        """Read all three summaries for ``principal_id``; never raises.

        The principal goes in the envelope and params stay empty, so
        nothing about the request is model- or caller-controlled.
        The calls run concurrently (each daemon-side budget is up to
        2 s) and fail independently: one lost answer unknowns only
        its own section. The bridge client applies the shared
        capability deadline, so a hung daemon surfaces as
        ``request_timeout`` (unknown), not as a request that waits
        forever.
        """
        service, disk, host = await asyncio.gather(
            self._read_one(
                CAPABILITY_DIAG_SERVICE_STATUS,
                principal_id=principal_id,
                interpret=interpret_service_status,
                builder=_service_payload,
            ),
            self._read_one(
                CAPABILITY_DIAG_DISK,
                principal_id=principal_id,
                interpret=interpret_disk,
                builder=_disk_payload,
            ),
            self._read_one(
                CAPABILITY_DIAG_HOST,
                principal_id=principal_id,
                interpret=interpret_host,
                builder=_host_payload,
            ),
        )
        return {"service": service, "disk": disk, "host": host}

    async def _read_one(
        self,
        capability: str,
        *,
        principal_id: str,
        interpret: Callable[[dict[str, object]], Payload],
        builder: Callable[..., Payload],
    ) -> Payload:
        try:
            call = await self._bridge.acall(
                capability,
                principal_id=principal_id,
                params={},
            )
        except BridgeClientError as exc:
            # A read-only capability is never journaled, so an error
            # here says nothing about the daemon's state either way.
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_failed",
                "Host bridge diagnostics read failed",
                component=_LOG_COMPONENTS.get(capability, "host_diag"),
                state="unknown",
                reason_code=exc.code,
            )
            return _unknown(builder, error=exc.code)
        except OSError:
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_failed",
                "Host bridge diagnostics transport failure",
                component=_LOG_COMPONENTS.get(capability, "host_diag"),
                state="unknown",
                reason_code=ERROR_TRANSPORT,
            )
            return _unknown(builder, error=ERROR_TRANSPORT)
        try:
            return interpret(call.result)
        except Exception:  # noqa: BLE001 - a section must fail closed, not 500
            # The interpreters validate every field, but an answer
            # shape nobody foresaw must unknown only its own section,
            # never fail the whole diagnostics request (Gemini #450).
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_malformed",
                "Host bridge diagnostics answer could not be interpreted",
                component=_LOG_COMPONENTS.get(capability, "host_diag"),
                state="unknown",
                reason_code=REASON_MALFORMED,
                exc_info=True,
            )
            return builder(state=STATE_UNKNOWN, reason=REASON_MALFORMED)
