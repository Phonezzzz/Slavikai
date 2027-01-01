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

- ``covers`` names every scope the settlement speaks about:
  ``host_bridge_processes`` for the Host Bridge trees and
  ``workspace_processes`` for the durable workspace-process registry.
- ``settled`` is True only when every configured scope is confirmed:
  the bridge part (when a bridge is configured) must be a CONFIRMED
  stop (``desktop.stopped`` is True and no ``unconfirmed`` flag) and
  the workspace part must have every census target confirmed. A
  complete empty workspace census (no workspace processes exist) has
  nothing to stop and does not make the outcome unconfirmed.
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

import asyncio
import logging
from dataclasses import dataclass
from typing import cast

from core.bridge_effect_recorder import OUTCOME_NO_EFFECT, OUTCOME_UNKNOWN
from core.run_state_stop import RunStopError, stop_fence_for
from core.workspace_process_registry import WorkspaceProcessRegistry
from core.workspace_process_service import stop_workspace_processes
from host_bridge.client import BridgeClientError
from host_bridge.protocol import CAPABILITY_PROCESS_STOP, ERROR_BRIDGE_ERROR
from server.bridge_client import BridgeClient
from server.observability import correlation_fields, log_event
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")

REASON_SETTLED = "settled"
REASON_UNCONFIRMED = "unconfirmed_stop"
REASON_REFUSED = "stop_refused"
REASON_UNKNOWN = "unknown_outcome"
REASON_MALFORMED = "malformed_result"
REASON_NO_BOUND_RUN = "no_bound_run"
REASON_NOT_CONFIGURED = "bridge_not_configured"

# Review #362 P2 (Codex): a bridge STOP settles only the trees the
# Host Bridge owns. Production Desktop tools run locally
# (DesktopLaunchTool/DesktopProcessTool), outside the bridge, and
# DesktopRuntime reports their cleanup separately
# (DesktopRunOutcome.cleanup_failure). A bridge-scoped confirmation
# is therefore never a Run-level one: never announce ``true`` for the
# whole Run. Since E04-T05 slice 3 the caller also settles durable
# workspace processes; ``covers`` lists every scope of the outcome.
BRIDGE_STOP_SCOPE = "host_bridge_processes"
WORKSPACE_STOP_SCOPE = "workspace_processes"
STOP_SCOPE = BRIDGE_STOP_SCOPE

# Machine-only transport error code: the exception text (socket
# path, daemon message) is neither published nor logged -- only
# stable codes travel (E08 log contract; review P2).
ERROR_TRANSPORT = "transport"

# Lost-answer codes from ``host_bridge.client``: the daemon may or may
# not have stopped the tree, so the outcome is unknown, never settled.
# ``internal_error`` is an unexpected dispatch exception, raised after
# the handler may already have mutated state (host_bridge/daemon.py).
# ``bridge_error`` is the client fallback for an unregistered wire
# code (DOT P2 #455): it proves nothing about whether the STOP took
# effect, so it must stay unknown, never a confirmed refusal -- the
# same classification the effect journal applies (unclassified code
# is unknown, never no_effect). The broker codes (E03-T11 9.2) are
# the same shape one seam deeper: a broker timeout / lost connection
# / dead CUL / failed systemctl primitive after dispatch proves
# nothing about whether the target tree is gone, so if one ever
# reaches this boundary it stays unknown, never a refusal.
_UNKNOWN_OUTCOME_CODES = frozenset(
    {
        "request_timeout",
        "connection_closed",
        "malformed_response",
        "internal_error",
        "broker_outcome_unknown",
        "broker_timeout",
        "broker_unavailable",
        "cul_exited",
        "cul_protocol",
        "cul_timeout",
        "systemctl_failed",
        ERROR_BRIDGE_ERROR,
    }
)


@dataclass(frozen=True, slots=True)
class RunStopOutcome:
    """Typed settlement of one Run STOP across its configured scopes.

    ``covers`` lists the scopes this outcome speaks about:
    ``host_bridge_processes`` (Host Bridge trees) and/or
    ``workspace_processes`` (durable workspace-process registry).
    ``settled`` is True only when every configured scope is confirmed:
    the bridge confirmed every tree it owns (when configured) and every
    workspace-process census target is confirmed. A complete empty
    workspace census has no targets to stop and never turns a confirmed
    bridge result unconfirmed. It is still not proof that the whole Run
    stopped. A canonical local Desktop cancellation speaks only about
    ``local_desktop_cleanup``: the exact owned resource close and tracked
    unverified-launch rollback receipt, not committed effects or any
    Host Bridge/workspace process census. The scopes are never combined
    by assuming an absent census confirms local cleanup.
    """

    run_id: str | None
    attempted: bool
    settled: bool
    unconfirmed: bool
    reason: str
    desktop: dict[str, JSONValue] | None = None
    error: str | None = None
    effect_seq: int | None = None
    effect_outcome: str | None = None
    # Durable workspace-process STOP settlement (UnifiedStop over TaskRunStore
    # and WorkspaceProcessRegistry); None when no registry/store is wired.
    workspace_processes: dict[str, JSONValue] | None = None
    covers: tuple[str, ...] = (BRIDGE_STOP_SCOPE,)
    local_desktop_cleanup: dict[str, JSONValue] | None = None

    def to_payload(self) -> dict[str, JSONValue]:
        return {
            "run_id": self.run_id,
            "covers": list(self.covers),
            "attempted": self.attempted,
            "settled": self.settled,
            "unconfirmed": self.unconfirmed,
            "reason": self.reason,
            "desktop": dict(self.desktop) if self.desktop is not None else None,
            "error": self.error,
            "effect_seq": self.effect_seq,
            "effect_outcome": self.effect_outcome,
            "workspace_processes": (
                dict(self.workspace_processes) if self.workspace_processes is not None else None
            ),
            **(
                {"local_desktop_cleanup": dict(self.local_desktop_cleanup)}
                if self.local_desktop_cleanup is not None
                else {}
            ),
        }


def not_attempted(
    run_id: str | None,
    reason: str,
    *,
    covers: tuple[str, ...] = (BRIDGE_STOP_SCOPE,),
) -> RunStopOutcome:
    """No STOP was sent: nothing is claimed about the run's trees."""
    return RunStopOutcome(
        run_id=run_id,
        attempted=False,
        settled=False,
        unconfirmed=False,
        reason=reason,
        covers=covers,
    )


def interpret_stop_result(
    run_id: str,
    result: dict[str, object],
    *,
    effect_seq: int | None = None,
    effect_outcome: str | None = None,
) -> RunStopOutcome:
    """Read the daemon's typed STOP result without inventing success.

    Review P2: a settlement is claimed ONLY when the answer carries
    every required field with its exact type — the echo of the
    requested ``run_id``, a boolean top-level ``unconfirmed`` and a
    ``desktop`` block with boolean ``stopped`` and ``unconfirmed``.
    An older/unknown answer shape, a missing flag or a different run
    is ``malformed_result`` (unconfirmed), never a confirmed stop.
    The ``desktop`` block is copied verbatim for the caller.
    """
    desktop_raw = result.get("desktop")
    desktop = (
        {str(key): cast(JSONValue, value) for key, value in desktop_raw.items()}
        if isinstance(desktop_raw, dict)
        else None
    )
    settled = False
    well_formed = _well_formed_stop_result(run_id, result, desktop_raw)
    if well_formed:
        assert isinstance(desktop_raw, dict)
        settled = (
            desktop_raw.get("stopped") is True
            and result.get("unconfirmed") is False
            and desktop_raw.get("unconfirmed") is False
        )
    return RunStopOutcome(
        run_id=run_id,
        attempted=True,
        settled=settled,
        unconfirmed=not settled,
        reason=(
            REASON_SETTLED if settled else (REASON_UNCONFIRMED if well_formed else REASON_MALFORMED)
        ),
        desktop=desktop,
        effect_seq=effect_seq,
        effect_outcome=effect_outcome,
        covers=(BRIDGE_STOP_SCOPE,),
    )


def _well_formed_stop_result(run_id: str, result: dict[str, object], desktop: object) -> bool:
    """Every required STOP field present, typed and bound to this run."""
    returned_run = result.get("run_id")
    if not isinstance(returned_run, str) or returned_run != run_id:
        return False
    top_unconfirmed = result.get("unconfirmed")
    if not isinstance(top_unconfirmed, bool):
        return False
    if not isinstance(desktop, dict):
        return False
    return isinstance(desktop.get("stopped"), bool) and isinstance(desktop.get("unconfirmed"), bool)


def _failure_reason(exc: BridgeClientError) -> str:
    """Unknown outcome unless the journal proved no mutation happened.

    Review #362 P2 (Codex): the recorded classification wins over the
    error code — a daemon ``internal_error`` is raised after an
    unexpected dispatch exception and is recorded as ``unknown``, so
    calling it a refusal would understate the risk.
    """
    recorded = getattr(exc, "outcome", None)
    if recorded == OUTCOME_UNKNOWN:
        return REASON_UNKNOWN
    if recorded == OUTCOME_NO_EFFECT:
        return REASON_REFUSED
    return REASON_UNKNOWN if exc.code in _UNKNOWN_OUTCOME_CODES else REASON_REFUSED


def _log_stop_failed(run_id: str | None, *, reason_code: str) -> None:
    """Structured STOP-failure record; run_id only when it is opaque.

    The message is static here, not a caller parameter, so no caller
    can interpolate daemon or exception text into the record; the
    transport/bridge distinction travels in ``reason_code``.
    """
    log_event(
        logger,
        logging.WARNING,
        "host_bridge.stop_failed",
        "Host bridge STOP failed",
        component="run_stop",
        state="unconfirmed",
        reason_code=reason_code,
        **correlation_fields(run_id=run_id),
    )


class RunStopCaller:
    """Stops one ``(principal, run)`` pair: host bridge and workspace processes.

    The durable TaskRunStore and the single server WorkspaceProcessRegistry
    are passed from the application seams (``app["task_run_store"]`` and
    ``app["workspace_process_registry"]``), never from module-level state.
    Queue-free workspace enumeration and kill run in a worker thread, so the
    HTTP event loop is not blocked.
    """

    def __init__(
        self,
        bridge: BridgeClient | None,
        *,
        task_run_store: object | None = None,
        process_registry: WorkspaceProcessRegistry | None = None,
    ) -> None:
        if process_registry is not None and not isinstance(
            process_registry, WorkspaceProcessRegistry
        ):
            raise TypeError("process_registry must be a WorkspaceProcessRegistry")
        self._bridge = bridge
        self._task_run_store = task_run_store
        self._process_registry = process_registry

    @property
    def bridge_configured(self) -> bool:
        return self._bridge is not None

    @property
    def workspace_stop_configured(self) -> bool:
        return self._task_run_store is not None and self._process_registry is not None

    def _configured_covers(self) -> tuple[str, ...]:
        scopes: list[str] = []
        if self._bridge is not None:
            scopes.append(BRIDGE_STOP_SCOPE)
        if self.workspace_stop_configured:
            scopes.append(WORKSPACE_STOP_SCOPE)
        return tuple(scopes)

    async def stop(self, *, principal_id: str | None, run_id: str | None) -> RunStopOutcome:
        """Stop the run's host and workspace processes; never raises."""
        covers = self._configured_covers()
        if not isinstance(run_id, str) or not run_id:
            return not_attempted(None, REASON_NO_BOUND_RUN, covers=covers)
        workspace_payload, workspace_settled, workspace_unconfirmed = await self._stop_workspace(
            principal_id, run_id
        )
        bridge_outcome: RunStopOutcome | None = None
        if self._bridge is not None:
            bridge_outcome = await self._stop_bridge(principal_id, run_id)
        if bridge_outcome is None:
            if workspace_payload is None:
                return not_attempted(run_id, REASON_NOT_CONFIGURED, covers=covers)
            return RunStopOutcome(
                run_id=run_id,
                attempted=True,
                settled=workspace_settled,
                unconfirmed=workspace_unconfirmed,
                reason=REASON_SETTLED if workspace_settled else REASON_UNCONFIRMED,
                workspace_processes=workspace_payload,
                covers=covers,
            )
        if workspace_payload is None:
            return bridge_outcome
        settled = bridge_outcome.settled and workspace_settled
        unconfirmed = not settled
        if bridge_outcome.unconfirmed:
            reason = bridge_outcome.reason
        elif not workspace_settled:
            reason = REASON_UNCONFIRMED
        else:
            reason = REASON_SETTLED
        return RunStopOutcome(
            run_id=run_id,
            attempted=True,
            settled=settled,
            unconfirmed=unconfirmed,
            reason=reason,
            desktop=bridge_outcome.desktop,
            error=bridge_outcome.error,
            effect_seq=bridge_outcome.effect_seq,
            effect_outcome=bridge_outcome.effect_outcome,
            workspace_processes=workspace_payload,
            covers=covers,
        )

    async def _stop_workspace(
        self, principal_id: str | None, run_id: str
    ) -> tuple[dict[str, JSONValue] | None, bool, bool]:
        if not self.workspace_stop_configured:
            return None, False, False
        if not isinstance(principal_id, str) or not principal_id:
            return (
                {
                    "requested": False,
                    "stopped": False,
                    "unconfirmed": True,
                    "reason_code": "principal_missing",
                    "expected_targets": [],
                    "targets": [],
                    "census_complete": False,
                },
                False,
                True,
            )
        registry = cast(WorkspaceProcessRegistry, self._process_registry)

        def _run() -> dict[str, JSONValue]:
            try:
                fence = stop_fence_for(self._task_run_store)
                if fence is None:
                    raise RunStopError("run_stop_store_missing")
                result = stop_workspace_processes(fence, registry, principal_id, run_id)
            except Exception as exc:  # noqa: BLE001 - an unreadable STOP is unconfirmed
                log_event(
                    logger,
                    logging.WARNING,
                    "workspace_process.stop_failed",
                    "Workspace process STOP failed",
                    component="run_stop",
                    state="unconfirmed",
                    reason_code="workspace_stop_failed",
                    **correlation_fields(run_id=run_id),
                )
                return {
                    "requested": False,
                    "stopped": False,
                    "unconfirmed": True,
                    "reason_code": "workspace_stop_failed",
                    "error_type": type(exc).__name__,
                    "expected_targets": [],
                    "targets": [],
                    "census_complete": False,
                }
            payload = result.to_payload()
            return cast(dict[str, JSONValue], payload)

        payload = await asyncio.to_thread(_run)
        # A complete census with no targets has no workspace process to stop:
        # the durable fence is written, and it must not turn a confirmed STOP
        # unconfirmed. An unread census or a real pending target stays
        # unconfirmed (census_complete is False or a target is not confirmed).
        empty_complete_census = (
            payload.get("census_complete") is True
            and payload.get("pending_dispatches") == 0
            and payload.get("pending_provider_attempts") == 0
            and payload.get("expected_targets") == []
            and payload.get("targets") == []
        )
        if empty_complete_census:
            return payload, True, False
        settled = payload.get("stopped") is True and payload.get("unconfirmed") is False
        return payload, settled, not settled

    async def _stop_bridge(self, principal_id: str | None, run_id: str) -> RunStopOutcome:
        bridge = self._bridge
        assert bridge is not None
        try:
            call = await bridge.acall(
                CAPABILITY_PROCESS_STOP,
                principal_id=principal_id,
                run_id=run_id,
                params={"run_id": run_id},
            )
        except BridgeClientError as exc:
            # Review P2 + E08: the machine code travels, the text
            # goes nowhere -- not the response, not the log.
            _log_stop_failed(run_id, reason_code=exc.code)
            return RunStopOutcome(
                run_id=run_id,
                attempted=True,
                settled=False,
                unconfirmed=True,
                reason=_failure_reason(exc),
                error=exc.code,
            )
        except OSError:
            # The socket is missing or unreachable: nothing was sent,
            # and nothing is known about the tree — unconfirmed.
            _log_stop_failed(run_id, reason_code=ERROR_TRANSPORT)
            return RunStopOutcome(
                run_id=run_id,
                attempted=True,
                settled=False,
                unconfirmed=True,
                reason=REASON_UNKNOWN,
                error=ERROR_TRANSPORT,
            )
        return interpret_stop_result(
            run_id,
            call.result,
            effect_seq=call.record_seq,
            effect_outcome=call.outcome,
        )
