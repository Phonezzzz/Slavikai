"""Independent regression for STOP while provider receipt is pending."""

import asyncio

from core.run_state_stop import StopTargetReport, StopTargetState, UnifiedStop
from tests.test_connected_provider_budget import SCOPE, _response, _run, _setup


def test_stop_after_reservation_never_settles_before_receipt(tmp_path, monkeypatch):
    store, run_id = _setup(tmp_path)
    observed = []

    async def wire(*args, **kwargs):
        fence = UnifiedStop(store)
        status = fence.stop(
            SCOPE.principal_id,
            run_id,
            (
                StopTargetReport(
                    "connected_executor", StopTargetState.CONFIRMED, "synthetic device receipt"
                ),
            ),
            expected_targets=("connected_executor",),
        )
        observed.append(status)
        assert status.pending_provider_attempts == 1
        assert not status.stopped
        assert not store.run_targets_reconciled(SCOPE, run_id)
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    _run(tmp_path, store, run_id, cap=4096, token=asyncio.Event())
    assert len(observed) == 1
    assert store.run_provider_budget_status(SCOPE, run_id)["pending_attempts"] == 0
    assert store.run_stop_status(SCOPE.principal_id, run_id).stopped
