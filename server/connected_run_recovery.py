"""Recover a trusted receipt, not a command, after connection loss."""

from __future__ import annotations

import asyncio

from core.task_run_storage import TaskRunStore
from server.connected_executor import ConnectedExecutorRouter
from server.ui_hub import UIHub
from shared.models import JSONValue
from shared.task_run import RunScope, canonical_json, sha256_hex


async def reconcile_connected_run(
    store: TaskRunStore,
    hub: UIHub,
    router: ConnectedExecutorRouter | None,
    *,
    principal_id: str,
    session_id: str,
    run_id: str,
) -> dict[str, JSONValue]:
    base: dict[str, JSONValue] = {"run_id": run_id, "automatic_replay": False}
    try:
        run = await asyncio.to_thread(store.get, RunScope(principal_id, session_id), run_id)
    except Exception:
        return {**base, "status": "run_unavailable"}
    base["run_state"] = run.state.value
    try:
        permit = await asyncio.to_thread(store.pending_tool_dispatch, principal_id, run_id)
        if permit is None:
            return {**base, "status": "no_pending_dispatch"}
        pin = hub.connected_project_pin_now(principal_id, session_id)
        binding = (
            router.binding(principal_id, pin.project_id) if router is not None and pin else None
        )
        if router is None or pin is None or binding is None or pin.binding_id != binding.digest:
            return {**base, "status": "receipt_unconfirmed"}
        result = await router.lookup_receipt(binding, run_id, permit)
        metadata = result.meta or {}
        started = metadata.get("execution_started", True if result.ok else None)
        if type(started) is not bool or (
            started is True and metadata.get("execution_review_required") is True
        ):
            return {**base, "status": "receipt_unconfirmed"}
        if metadata.get("reason_code") in {
            "executor_binding_mismatch",
            "executor_operation_mismatch",
            "executor_receipt_missing",
        }:
            return {**base, "status": "receipt_unconfirmed"}
        digest = sha256_hex(
            canonical_json(
                {"ok": result.ok, "data": result.data, "error": result.error, "meta": result.meta}
            )
        )
        await asyncio.to_thread(store.finish_tool_dispatch, principal_id, run_id, permit, digest)
        # A live worker may already be awaiting this precise artifact receipt.
        # This explicit user action can unblock it, never a restarted worker or
        # a different run. The durable ledger remains the authority.
        current = await asyncio.to_thread(store.get, run.scope, run_id)
        delivered = False
        signal = getattr(router, "signal_reconciled_receipt", None)
        if (
            callable(signal)
            and current.state.value == "running"
            and hub.connected_project_pin_now(principal_id, session_id) == pin
        ):
            delivered = bool(signal(binding, session_id, run_id, permit, result))
        # No state transition or command replay is authorized here.
        return {
            **base,
            "status": "receipt_observed",
            "operation_id": permit,
            "receipt_sha256": digest,
            "result_ok": result.ok,
            "execution_started": started,
            "live_waiter_signalled": delivered,
        }
    except Exception:
        return {**base, "status": "receipt_unconfirmed"}
