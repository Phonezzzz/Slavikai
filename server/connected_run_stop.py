"""Durable STOP for a connected run, with no Host Bridge/local fallback."""

from __future__ import annotations

import asyncio
from typing import cast

from core.run_state_stop import RunStopResult, StopTargetReport, StopTargetState, UnifiedStop
from core.task_run_storage import TaskRunStore
from server.connected_executor import ConnectedExecutorRouter
from server.http.common.run_stop import RunStopOutcome
from server.ui_hub import UIHub
from shared.models import JSONValue
from shared.task_run import RunScope

_TARGET = "connected_executor"


async def fence_connected_run(
    store: TaskRunStore,
    *,
    principal_id: str,
    session_id: str,
    run_id: str,
) -> None:
    """Commit the exact scoped STOP admission without waiting for any device/model."""
    await asyncio.to_thread(store.get, RunScope(principal_id, session_id), run_id)
    await asyncio.to_thread(
        UnifiedStop(store).stop, principal_id, run_id, expected_targets=(_TARGET,)
    )


def _outcome(run_id: str, status: RunStopResult) -> RunStopOutcome:
    return RunStopOutcome(
        run_id,
        True,
        status.stopped,
        not status.stopped,
        "settled" if status.stopped else "connected_stop_unconfirmed",
        workspace_processes=cast(dict[str, JSONValue], status.to_payload()),
        covers=(_TARGET,),
    )


async def stop_connected_run(
    store: TaskRunStore,
    hub: UIHub,
    router: ConnectedExecutorRouter | None,
    *,
    principal_id: str,
    session_id: str,
    run_id: str,
) -> RunStopOutcome:
    def uncertain(reason: str, *, attempted: bool = True) -> RunStopOutcome:
        return RunStopOutcome(run_id, attempted, False, True, reason, covers=(_TARGET,))

    try:
        await asyncio.to_thread(store.get, RunScope(principal_id, session_id), run_id)
    except Exception:
        return uncertain("connected_run_scope_unavailable", attempted=False)
    fence = UnifiedStop(store)
    try:
        # Permanently stop new admission even when the device is offline.
        await fence_connected_run(
            store, principal_id=principal_id, session_id=session_id, run_id=run_id
        )
        pin = hub.connected_project_pin_now(principal_id, session_id)
        binding = (
            router.binding(principal_id, pin.project_id) if router is not None and pin else None
        )
        if router is None or pin is None or binding is None or pin.binding_id != binding.digest:
            return uncertain("connected_project_unavailable")
        # A previously confirmed exact device fence is sticky; refresh the
        # aggregate census (not the physical stop) after provider settlement.
        status = await asyncio.to_thread(fence.status, principal_id, run_id)
        if any(
            target.target == _TARGET
            and target.state == StopTargetState.CONFIRMED
            and target.evidence == f"device_fence:{binding.digest}"
            for target in status.targets
        ):
            return _outcome(run_id, status)
        reply = await router.stop(binding, run_id)
        # Only an exact authenticated device receipt with the durable fence
        # and a settled target may become a confirmed STOP. Pending server
        # admission still prevents the census from being confirmed.
        if (
            not reply.ok
            or reply.data.get("state") != "stopped"
            or reply.data.get("fence") is not True
        ):
            return uncertain("connected_stop_unconfirmed")
        report = StopTargetReport(
            _TARGET, StopTargetState.CONFIRMED, f"device_fence:{binding.digest}"
        )
        status = await asyncio.to_thread(
            fence.stop, principal_id, run_id, (report,), expected_targets=(_TARGET,)
        )
        return _outcome(run_id, status)
    except Exception:
        return uncertain("connected_stop_unconfirmed")
