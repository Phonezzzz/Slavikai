"""Server-side consumer of ``host.diag.process_list`` (E03-T11 residual).

The daemon-side scoped diagnostics default shipped without a
server-side consumer: ``host.diag.process_list`` is principal-scoped
by default (envelope principal, all of that principal's runs), the
whole registry needs the explicit trusted-context marker
``scope="all"``, and a principal-less request is refused
(``principal_required``). This module is the adoption: the
verified-owner diagnostics surface reads a principal-scoped summary
of the caller's own host processes.

Only counters leave the process: the total ``count``, the
``truncated`` flag and per-state counts of the returned entries.
No pid, process_id, run_id, cmdline, path, principal id or daemon
error message is ever published. The envelope principal is the
calling owner principal taken from the verified request identity;
``scope="all"`` is never sent and no ``run_id`` is given, so the
daemon answers exactly the caller's records. Attribution is not
authentication (ADR-0013 section 4): the authority here is the
verified-owner gate in front of the diagnostics handler, and the
principal only scopes the daemon's answer.

Rules mirror ``server/http/common/desktop_health.py``:

- the socket path is resolved once at application startup; no socket
  means no reader, and the surface says ``not_configured``;
- the call goes through ``server.bridge_client.BridgeClient``.
  ``host.diag.process_list`` is read-only, so it is journaled neither
  on success nor on error, and nothing is retried;
- an unreadable answer is ``unknown``, never 0: a malformed result
  (non-integer/boolean/negative count, processes not a list, count
  below the list length, truncated not a boolean, a broken entry or
  a state outside the daemon's closed set, or count/truncated
  inconsistent with each other) is ``malformed_result``; a lost
  answer, a timeout or a transport failure is ``unknown_outcome``;
- the summary is observability only. No approval, policy or
  cancellation decision reads it, and it never changes the
  diagnostics status or checks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_DIAG_PROCESS_LIST
from server.bridge_client import BridgeClient
from server.observability import log_event
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")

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

# The daemon's closed process-state set (host_bridge/process.py
# record states). A state outside it is a malformed result, never an
# invented bucket: publishing an unrecognized daemon string would
# break the stable-codes rule of the diagnostics surface.
PROCESS_STATES: tuple[str, ...] = (
    "launching",
    "running",
    "killing",
    "exited",
    "killed",
    "timeout",
    "spawn_failed",
)


@dataclass(frozen=True, slots=True)
class HostProcessesOutcome:
    """One host-process summary read: counters plus how well known.

    ``count``/``truncated``/``by_state`` are None whenever ``state``
    is not ``known`` -- no value is invented for an unknown answer.
    When ``known``, ``count`` is the total number of the caller's
    matching records and ``by_state`` counts only the entries the
    daemon returned; ``truncated`` says the daemon trimmed the list
    to its frame budget, so the per-state counts may sum to less
    than ``count``.
    """

    state: str
    count: int | None
    truncated: bool | None
    by_state: dict[str, int] | None
    reason: str
    error: str | None = None

    def to_payload(self) -> dict[str, JSONValue]:
        by_state: dict[str, JSONValue] | None = (
            None if self.by_state is None else dict(self.by_state)
        )
        return {
            "state": self.state,
            "count": self.count,
            "truncated": self.truncated,
            "by_state": by_state,
            "reason": self.reason,
            "error": self.error,
        }


def not_configured() -> HostProcessesOutcome:
    """No bridge socket at startup: the summary is not available."""
    return HostProcessesOutcome(
        state=STATE_NOT_CONFIGURED,
        count=None,
        truncated=None,
        by_state=None,
        reason=REASON_NOT_CONFIGURED,
    )


def effects_disabled() -> HostProcessesOutcome:
    """Effects-disabled boot: the bridge is not called at all.

    The summary stays unknown with null counters -- the mode proves
    nothing about host processes, it only refuses to ask.
    """
    return HostProcessesOutcome(
        state=STATE_UNKNOWN,
        count=None,
        truncated=None,
        by_state=None,
        reason=REASON_EFFECTS_DISABLED,
    )


def _unknown(reason: str, *, error: str | None = None) -> HostProcessesOutcome:
    return HostProcessesOutcome(
        state=STATE_UNKNOWN,
        count=None,
        truncated=None,
        by_state=None,
        reason=reason,
        error=error,
    )


def interpret_host_processes(result: dict[str, object]) -> HostProcessesOutcome:
    """Summarize a ``host.diag.process_list`` result, counters only.

    Only the daemon's documented shape is a value: ``count`` a real
    non-negative integer (``type(...) is int`` keeps bool out),
    ``processes`` a list of entries whose ``state`` is in the closed
    set, ``truncated`` a real boolean, and count/truncated consistent
    with the list (untruncated means complete, truncated means the
    daemon dropped entries, so count exceeds the list length).
    Anything else is ``malformed_result`` -- never a partial summary
    and never 0. Entry fields other than ``state`` are not read, so
    identifiers in the daemon answer cannot leak through here.
    """
    count = result.get("count")
    processes = result.get("processes")
    truncated = result.get("truncated")
    if type(count) is not int or not 0 <= count <= 2**63 - 1:
        return _unknown(REASON_MALFORMED)
    if not isinstance(processes, list) or type(truncated) is not bool:
        return _unknown(REASON_MALFORMED)
    if count < len(processes):
        return _unknown(REASON_MALFORMED)
    if truncated != (count > len(processes)):
        return _unknown(REASON_MALFORMED)
    by_state = {state: 0 for state in PROCESS_STATES}
    for entry in processes:
        if not isinstance(entry, dict):
            return _unknown(REASON_MALFORMED)
        state = entry.get("state")
        if not isinstance(state, str) or state not in by_state:
            return _unknown(REASON_MALFORMED)
        by_state[state] += 1
    return HostProcessesOutcome(
        state=STATE_KNOWN,
        count=count,
        truncated=truncated,
        by_state=by_state,
        reason=REASON_OK,
    )


class HostProcessesReader:
    """Reads the caller's principal-scoped host-process summary."""

    def __init__(self, bridge: BridgeClient) -> None:
        self._bridge = bridge

    async def read(self, *, principal_id: str) -> HostProcessesOutcome:
        """Read the summary for ``principal_id``; never raises.

        The principal goes in the envelope and params stay empty:
        no ``scope="all"`` (the trusted-context whole-registry
        marker) and no ``run_id``, so the daemon scopes the answer
        to this principal's records across all its runs. The bridge
        client applies the shared capability deadline, so a hung
        daemon surfaces as ``request_timeout`` (unknown), not as a
        request that waits forever.
        """
        try:
            call = await self._bridge.acall(
                CAPABILITY_DIAG_PROCESS_LIST,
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
                "Host bridge process list read failed",
                component="host_processes",
                state="unknown",
                reason_code=exc.code,
            )
            return _unknown(REASON_UNKNOWN, error=exc.code)
        except OSError:
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_failed",
                "Host bridge process list transport failure",
                component="host_processes",
                state="unknown",
                reason_code=ERROR_TRANSPORT,
            )
            return _unknown(REASON_UNKNOWN, error=ERROR_TRANSPORT)
        try:
            return interpret_host_processes(call.result)
        except Exception:  # noqa: BLE001 - diagnostics must fail closed, not 500
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_malformed",
                "Host bridge process list answer could not be interpreted",
                component="host_processes",
                state="unknown",
                reason_code=REASON_MALFORMED,
                exc_info=True,
            )
            return _unknown(REASON_MALFORMED)
