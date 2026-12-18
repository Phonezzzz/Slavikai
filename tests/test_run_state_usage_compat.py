"""E05-T05 follow-up: reading historical continuation model_usage records.

#475 made LLMUsage and RunContinuationState require total >= prompt + completion.
Continuation records persisted before the provider-usage consistency rejection
(f4a03118) could hold a provider total below that sum. Reading such a record
must not reject the whole continuation; the counter is normalized to the
conservative lower bound while new values keep the strict #475 invariant.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from core.auto_preset import AutoPresetRunner
from core.mwv.models import StopReasonCode
from core.task_run_storage import TaskRunStore
from llm.types import LLMUsage
from shared.task_run import (
    CONTINUATION_SCHEMA_VERSION,
    RunContinuationState,
    RunStateCorruptError,
    canonical_json,
    sha256_hex,
)
from shared.tool_capture import CaptureBinding
from tests.test_run_state_recovery import _pause
from tests.test_run_state_resume_findings import _record_grant_for_current_pause


def _payload(model_usage: object = (2, 2, 0, 10, 5, 15)) -> dict[str, object]:
    state = RunContinuationState(
        schema_version=CONTINUATION_SCHEMA_VERSION,
        pending_subject=None,
        operation_ids=(),
        observation_ids=(),
        next_step=0,
        model_usage=model_usage,  # type: ignore[arg-type]
    )
    return state.to_payload()


def test_historical_understated_total_is_read_with_conservative_total() -> None:
    legacy = _payload()
    legacy["model_usage"] = [2, 2, 0, 10, 5, 12]

    restored = RunContinuationState.from_payload(legacy)

    # type, length and non-negative checks stay; only total is raised to the
    # conservative lower bound prompt + completion, never lowered.
    assert restored.model_usage == (2, 2, 0, 10, 5, 15)
    assert LLMUsage(10, 5, 15).total_tokens == 15


@pytest.mark.parametrize(
    ("usage", "match"),
    [
        ([2, 2, 0, 10, 5, 12, 0], "ожидалось 6 значений"),
        ([2, 2, 0, 10, 5, "12"], "ожидался список целых"),
        ([2, 2, 0, 10, 5, True], "ожидался список целых"),
        ([2, 2, 0, -1, 5, 4], "ожидались 6 неотрицательных"),
        ([2, 2, 0, 10, 5, -1], "ожидались 6 неотрицательных"),
    ],
)
def test_historical_usage_type_length_and_negative_checks_stay_strict(
    usage: object, match: str
) -> None:
    payload = _payload()
    payload["model_usage"] = usage

    with pytest.raises(RunStateCorruptError, match=match):
        RunContinuationState.from_payload(payload)


def test_new_continuation_and_llm_usage_keep_strict_total_invariant() -> None:
    with pytest.raises(RunStateCorruptError, match="total < prompt"):
        _payload(model_usage=(2, 2, 0, 10, 5, 12))
    with pytest.raises(ValueError, match="total_tokens must cover prompt\\+completion"):
        LLMUsage(10, 5, 12)


def _append_legacy_usage_continuation(
    store: TaskRunStore,
    run_id: str,
    *,
    model_usage: tuple[int, int, int, int, int, int],
    max_model_tokens: int,
) -> None:
    with sqlite3.connect(store.path) as conn:
        row = conn.execute(
            "SELECT version, schema_version, payload FROM run_state_records "
            "WHERE task_run_id = ? AND kind = 'continuation' "
            "ORDER BY version DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        assert row is not None
        version, schema_version, raw = row
        payload = json.loads(raw)
        payload["model_usage"] = list(model_usage)
        payload["max_model_tokens"] = max_model_tokens
        text = canonical_json(payload)
        conn.execute(
            "INSERT INTO run_state_records "
            "(task_run_id, kind, version, schema_version, payload, payload_sha256, created_at) "
            "VALUES (?, 'continuation', ?, ?, ?, ?, ?)",
            (
                run_id,
                version + 1,
                schema_version,
                text,
                sha256_hex(text),
                "2026-12-17T00:00:00+00:00",
            ),
        )
        conn.commit()


def test_historical_understated_total_resumes_once_and_keeps_conservative_budget(
    tmp_path: Path,
) -> None:
    agent, store, binding, scope, _preset, executed = _pause(tmp_path)
    run_id = binding.run.task_run_id
    # Old record: total 12 is below prompt 10 + completion 5. The token limit
    # 15 is reachable only after the conservative normalization (15 >= 15).
    _append_legacy_usage_continuation(
        store, run_id, model_usage=(2, 2, 0, 10, 5, 12), max_model_tokens=15
    )
    _record_grant_for_current_pause(store, scope, run_id)

    state = store.run_state(scope, run_id)
    assert state.continuation is not None
    assert state.continuation.model_usage == (2, 2, 0, 10, 5, 15)

    runner = AutoPresetRunner(agent, workspace_root=tmp_path)
    outcome = runner.resume_durable(
        CaptureBinding(TaskRunStore(store.path), store.get(scope, run_id))
    )

    assert executed == ["pending_network"]
    # The next model request is refused by the restored token budget because
    # total was raised (not lowered) to prompt + completion.
    assert outcome.stop_reason_code is StopReasonCode.BUDGET_EXHAUSTED
    after = store.run_state(scope, run_id)
    assert after.continuation is not None
    assert after.continuation.claimed is True
    assert after.continuation.model_usage == (2, 2, 0, 10, 5, 15)
