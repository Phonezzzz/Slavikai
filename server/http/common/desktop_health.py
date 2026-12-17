"""Server-side reader of the daemon's desktop STOP counter.

The daemon retains desktop kills whose death is NOT confirmed
(possibly-live CUL trees, slice S). DOT P2 on #368 found that reading
the number through ``host.desktop.health`` was wrong: health forces the
doctor probe, which reserves a live-backend slot and spawns a
transient backend, and that spawn can itself be retained as an
unconfirmed stop — the read created the processes it reported on.

The reader therefore calls ``host.desktop.stop_state`` instead: a
registry read under the service lock, with no doctor, no spawn, no
STOP and no effect (``host_bridge/desktop.py::stop_state``). It is a
read-only diagnostic, so an operator needs no new authority for it.

This module adds the caller, under the same rules as
``server/http/common/run_stop.py``:

- the socket path is resolved once at application startup; no socket
  means no reader, and the server runs exactly as before;
- the call goes through ``server.bridge_client.BridgeClient`` (the
  effect-journal seam, no retry). ``host.desktop.health`` is not an
  effect kind, so the call is journaled neither on success nor on
  error, and nothing is retried;
- an unreadable counter is ``unknown``, never 0: a missing,
  non-integer, boolean or negative value is ``malformed_result``; a
  lost answer, a timeout or a transport failure is ``unknown_outcome``.
  Unknown never turns into "everything is clean";
- the counter is observability only. No approval, policy or
  cancellation decision reads it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_DESKTOP_STOP_STATE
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
# stable codes travel (E08 log contract, same rule as run_stop.py).
ERROR_TRANSPORT = "transport"


@dataclass(frozen=True, slots=True)
class DesktopHealthOutcome:
    """One desktop health read: the counter plus how well it is known.

    ``unconfirmed_stop_count`` is None whenever ``state`` is not
    ``known`` — no value is invented for an unknown answer.
    """

    state: str
    unconfirmed_stop_count: int | None
    reason: str
    error: str | None = None

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "state": self.state,
            "unconfirmed_stop_count": self.unconfirmed_stop_count,
            "reason": self.reason,
            "error": self.error,
        }


def not_configured() -> DesktopHealthOutcome:
    """No bridge socket at startup: the counter is simply not available."""
    return DesktopHealthOutcome(
        state=STATE_NOT_CONFIGURED,
        unconfirmed_stop_count=None,
        reason=REASON_NOT_CONFIGURED,
    )


def effects_disabled() -> DesktopHealthOutcome:
    """Effects-disabled boot: the bridge is not called at all.

    The counter stays unknown with a null value -- the mode proves
    nothing about retained desktop kills, it only refuses to ask.
    """
    return DesktopHealthOutcome(
        state=STATE_UNKNOWN,
        unconfirmed_stop_count=None,
        reason=REASON_EFFECTS_DISABLED,
    )


def _unknown(reason: str, *, error: str | None = None) -> DesktopHealthOutcome:
    return DesktopHealthOutcome(
        state=STATE_UNKNOWN,
        unconfirmed_stop_count=None,
        reason=reason,
        error=error,
    )


def interpret_desktop_health(result: dict[str, object]) -> DesktopHealthOutcome:
    """Read ``unconfirmed_stop_count`` without turning anything into 0.

    Only a real non-negative integer is a value. ``bool`` is rejected
    on purpose (``True`` is an ``int`` in Python and must not be read
    as a count of 1), and so are strings, floats and negatives.
    """
    count = result.get("unconfirmed_stop_count")
    # ``type(...) is int`` (not isinstance) keeps bool out. A known 0
    # means an empty registry right now, never a completed Run.
    if type(count) is not int or not 0 <= count <= 2**63 - 1:
        return _unknown(REASON_MALFORMED)
    return DesktopHealthOutcome(
        state=STATE_KNOWN,
        unconfirmed_stop_count=count,
        reason=REASON_OK,
    )


class DesktopHealthReader:
    """Reads the daemon's retained-unconfirmed-STOP counter."""

    def __init__(self, bridge: BridgeClient) -> None:
        self._bridge = bridge

    async def read(self, *, principal_id: str | None = None) -> DesktopHealthOutcome:
        """Read the registry counter; never raises.

        The bridge client applies the shared capability deadline, so a
        hung daemon surfaces as ``request_timeout`` (unknown), not as a
        request that waits forever. Nothing about the read is a
        signal that the whole Run stopped: a known ``0`` says the
        retained-stop registry is empty at this moment, nothing more.
        """
        try:
            call = await self._bridge.acall(
                CAPABILITY_DESKTOP_STOP_STATE,
                principal_id=principal_id,
                params={},
            )
        except BridgeClientError as exc:
            # Unknown outcome unless the journal proved nothing ran.
            # A read-only capability is never journaled, so an error
            # here says nothing about the daemon's state either way.
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_failed",
                "Host bridge desktop stop state read failed",
                component="desktop_health",
                state="unknown",
                reason_code=exc.code,
            )
            return _unknown(REASON_UNKNOWN, error=exc.code)
        except OSError:
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_failed",
                "Host bridge desktop stop state transport failure",
                component="desktop_health",
                state="unknown",
                reason_code=ERROR_TRANSPORT,
            )
            return _unknown(REASON_UNKNOWN, error=ERROR_TRANSPORT)
        try:
            return interpret_desktop_health(call.result)
        except Exception:  # noqa: BLE001 - diagnostics must fail closed, not 500
            log_event(
                logger,
                logging.WARNING,
                "host_bridge.read_malformed",
                "Host bridge desktop stop state answer could not be interpreted",
                component="desktop_health",
                state="unknown",
                reason_code=REASON_MALFORMED,
                exc_info=True,
            )
            return _unknown(REASON_MALFORMED)
