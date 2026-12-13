"""Server-side caller of ``host.process.stop`` (K-10, #358 seam item 4).

``docs/refinement/interaction-stop-ttl-seam.md`` names this gap: the
daemon already answers a Run STOP with a typed settlement —
``desktop: {stopped, unconfirmed}`` plus a top-level ``unconfirmed``
that ORs the process and desktop outcomes — but the server had no
caller, so that typed result and its effect never reached the cancel
API or the client.

This module adds the caller. It keeps the daemon's own fields
verbatim and never turns a timeout, a refusal or an absent record
into a success:

- ``settled`` is True only for a CONFIRMED stop (``desktop.stopped``
  is True and no ``unconfirmed`` flag) — the same rule the daemon
  applies, and TD 2026-12-12 variant B: TTL expiry is retention, not
  proof of death.
- a refusal, an unknown outcome (lost answer) and a malformed result
  are all unconfirmed; ``reason`` says which one it was.
- when no bridge is configured, or the run has no desktop identity,
  nothing is attempted: ``attempted: False`` states that honestly
  instead of claiming a stop that was never requested.

The mutating call goes through ``server.bridge_client.BridgeClient``,
so the effect journal records it exactly like any other bridge
mutation (E03-T08) and a lost answer is recorded as ``unknown``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_PROCESS_STOP
from server.bridge_client import BridgeClient
from shared.models import JSONValue

REASON_SETTLED = "settled"
REASON_UNCONFIRMED = "unconfirmed_stop"
REASON_REFUSED = "stop_refused"
REASON_UNKNOWN = "unknown_outcome"
REASON_MALFORMED = "malformed_result"
REASON_NO_RUN = "no_active_run"
REASON_NOT_CONFIGURED = "bridge_not_configured"
REASON_LOOKUP_FAILED = "run_lookup_failed"

# Lost-answer codes from ``host_bridge.client``: the daemon may or may
# not have stopped the tree, so the outcome is unknown, never settled.
_UNKNOWN_OUTCOME_CODES = frozenset({"request_timeout", "connection_closed", "malformed_response"})


@dataclass(frozen=True, slots=True)
class RunStopOutcome:
    """Typed settlement of one Run STOP, plus the daemon's own fields."""

    run_id: str | None
    attempted: bool
    settled: bool
    unconfirmed: bool
    reason: str
    desktop: dict[str, JSONValue] | None = None
    error: str | None = None
    effect_seq: int | None = None
    effect_outcome: str | None = None

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "run_id": self.run_id,
            "attempted": self.attempted,
            "settled": self.settled,
            "unconfirmed": self.unconfirmed,
            "reason": self.reason,
            "desktop": dict(self.desktop) if self.desktop is not None else None,
            "error": self.error,
            "effect_seq": self.effect_seq,
            "effect_outcome": self.effect_outcome,
        }


def not_attempted(run_id: str | None, reason: str) -> RunStopOutcome:
    """No STOP was sent: nothing is claimed about the run's trees."""
    return RunStopOutcome(
        run_id=run_id,
        attempted=False,
        settled=False,
        unconfirmed=False,
        reason=reason,
    )


def interpret_stop_result(
    run_id: str,
    result: dict[str, object],
    *,
    effect_seq: int | None = None,
    effect_outcome: str | None = None,
) -> RunStopOutcome:
    """Read the daemon's typed STOP result without inventing success.

    ``desktop`` is copied verbatim so a client sees exactly what the
    daemon said (``stopped: False`` + ``unconfirmed: True`` included).
    A result without a well-formed ``desktop`` block cannot prove a
    confirmed settlement: it is ``malformed_result`` and unconfirmed.
    """
    desktop_raw = result.get("desktop")
    desktop = (
        {str(key): cast(JSONValue, value) for key, value in desktop_raw.items()}
        if isinstance(desktop_raw, dict)
        else None
    )
    if desktop is None or not isinstance(desktop.get("stopped"), bool):
        return RunStopOutcome(
            run_id=run_id,
            attempted=True,
            settled=False,
            unconfirmed=True,
            reason=REASON_MALFORMED,
            desktop=desktop,
            effect_seq=effect_seq,
            effect_outcome=effect_outcome,
        )
    stopped = desktop.get("stopped") is True
    unconfirmed_flag = result.get("unconfirmed") is True or desktop.get("unconfirmed") is True
    settled = stopped and not unconfirmed_flag
    return RunStopOutcome(
        run_id=run_id,
        attempted=True,
        settled=settled,
        unconfirmed=not settled,
        reason=REASON_SETTLED if settled else REASON_UNCONFIRMED,
        desktop=desktop,
        effect_seq=effect_seq,
        effect_outcome=effect_outcome,
    )


class RunStopCaller:
    """Calls ``host.process.stop`` for one ``(principal, run)`` pair."""

    def __init__(self, bridge: BridgeClient) -> None:
        self._bridge = bridge

    async def stop(self, *, principal_id: str | None, run_id: str | None) -> RunStopOutcome:
        """Stop the run's host processes; never raises."""
        if not isinstance(run_id, str) or not run_id:
            return not_attempted(None, REASON_NO_RUN)
        try:
            call = await self._bridge.acall(
                CAPABILITY_PROCESS_STOP,
                principal_id=principal_id,
                run_id=run_id,
                params={"run_id": run_id},
            )
        except BridgeClientError as exc:
            return RunStopOutcome(
                run_id=run_id,
                attempted=True,
                settled=False,
                unconfirmed=True,
                reason=REASON_UNKNOWN if exc.code in _UNKNOWN_OUTCOME_CODES else REASON_REFUSED,
                error=f"{exc.code}: {exc}",
            )
        except OSError as exc:
            # The socket is missing or unreachable: nothing was sent,
            # and nothing is known about the tree — unconfirmed.
            return RunStopOutcome(
                run_id=run_id,
                attempted=True,
                settled=False,
                unconfirmed=True,
                reason=REASON_UNKNOWN,
                error=f"transport: {exc}",
            )
        return interpret_stop_result(
            run_id,
            call.result,
            effect_seq=call.record_seq,
            effect_outcome=call.outcome,
        )
