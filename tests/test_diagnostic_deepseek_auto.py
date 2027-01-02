from __future__ import annotations

import json
from dataclasses import replace

import pytest

from core.task_run_storage import TaskRunStore
from llm.diagnostic_deepseek_auto import (
    DiagnosticDeepSeekBrain,
    DiagnosticRefused,
    SyntheticDeepSeekAutoGate,
    SyntheticReply,
)
from llm.retry import ProviderRequestError
from llm.types import ModelConfig
from shared.models import LLMMessage
from shared.task_run import RunScope, RunState, TransitionAuthority

CONFIG = ModelConfig(
    provider="deepseek",
    model="deepseek-flash",
    context_limit_source="verified_capability",
    context_limit_tokens=1_048_576,
    input_budget_chars=65_536,
    max_tokens=4096,
)


def reply(*, text="done", call=None, model="deepseek-flash", usage=None, identity="synthetic-1"):
    msg = {"role": "assistant", "content": text}
    if call:
        msg["tool_calls"] = [call]
    return SyntheticReply(
        200,
        json.dumps(
            {
                "id": identity,
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {"index": 0, "finish_reason": "tool_calls" if call else "stop", "message": msg}
                ],
                "usage": usage
                if usage is not None
                else {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
        ).encode(),
    )


def _bind(tmp_path, transport):
    store = TaskRunStore(tmp_path / "runs.db")
    scope = RunScope("synthetic-owner", "synthetic-session")
    run = store.admit(
        scope, request_key="one", goal="fixture", mode="auto", request_fingerprint="a" * 64
    )
    gate = SyntheticDeepSeekAutoGate(
        scope=scope,
        session_incarnation="fixture-incarnation",
        config=CONFIG,
        workspace_root=tmp_path,
        transport=transport,
    )
    binding = gate.enroll(store, run, "fixture-incarnation", CONFIG, tmp_path, current=lambda: True)
    run = store.transition(
        scope,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    return store, run, binding


def test_request_count_four_no_replay_and_exact_pending_before_transport(tmp_path):
    captured = []

    def transport(body, **kwargs):
        status = store.run_provider_budget_status(run.scope, run.task_run_id)
        assert status["pending_attempts"] == 1
        data = json.loads(body)
        assert data["thinking"] == {"type": "disabled"} and data["stream"] is False
        assert data["max_tokens"] == 4096
        captured.append(body)
        return reply(identity=f"synthetic-{len(captured)}")

    store, run, binding = _bind(tmp_path, transport)
    brain = DiagnosticDeepSeekBrain(binding, store)
    for _ in range(4):
        result = brain.generate_for_run(
            [LLMMessage(role="user", content="synthetic")], CONFIG, [], None
        )
        assert result.usage.total_tokens == 12
    with pytest.raises(RuntimeError):
        brain.generate_for_run([LLMMessage(role="user", content="synthetic")], CONFIG, [], None)
    status = store.run_provider_budget_status(run.scope, run.task_run_id)
    assert status["unit"] == "requests" and status["observed_amount"] == 4
    assert status["remaining_amount"] == 0 and len(captured) == 4


@pytest.mark.parametrize(
    "bad",
    [
        reply(model="other"),
        reply(usage={"prompt_tokens": 10, "completion_tokens": 4097, "total_tokens": 4107}),
        reply(
            call={
                "id": "call",
                "type": "function",
                "function": {"name": "workspace_write", "arguments": "{}"},
            }
        ),
        SyntheticReply(503, b"{}"),
    ],
)
def test_unqualified_response_stays_pending_and_blocks_next(tmp_path, bad):
    count = []

    def transport(body, **kwargs):
        count.append(body)
        return bad

    store, run, binding = _bind(tmp_path, transport)
    brain = DiagnosticDeepSeekBrain(binding, store)
    messages = [LLMMessage(role="user", content="fixture")]
    with pytest.raises(ProviderRequestError) as error:
        brain.generate_for_run(messages, CONFIG, [], None)
    assert error.value.outcome_unknown
    with pytest.raises(RuntimeError):
        brain.generate_for_run(messages, CONFIG, [], None)
    assert store.run_provider_budget_status(run.scope, run.task_run_id)["pending_attempts"] == 1
    assert len(count) == 1


def test_input_route_and_stop_refuse_before_transport(tmp_path):
    store, run, binding = _bind(
        tmp_path, lambda *args, **kwargs: pytest.fail("unexpected transport")
    )
    brain = DiagnosticDeepSeekBrain(binding, store)
    with pytest.raises(DiagnosticRefused):
        brain.generate_for_run([LLMMessage(role="user", content="x" * 65536)], CONFIG, [], None)
    with pytest.raises(DiagnosticRefused):
        brain.generate_for_run(
            [LLMMessage(role="user", content="x")], replace(CONFIG, model="alias"), [], None
        )
    store.request_run_stop(run.scope.principal_id, run.task_run_id)
    with pytest.raises(RuntimeError):
        brain.generate_for_run([LLMMessage(role="user", content="x")], CONFIG, [], None)
    assert store.run_provider_budget_status(run.scope, run.task_run_id)["attempt_count"] == 0


def test_response_identity_replay_stays_pending(tmp_path):
    store, run, binding = _bind(tmp_path, lambda *a, **k: reply())
    brain = DiagnosticDeepSeekBrain(binding, store)
    messages = [LLMMessage(role="user", content="synthetic")]
    brain.generate_for_run(messages, CONFIG, [], None)
    with pytest.raises(ProviderRequestError):
        brain.generate_for_run(messages, CONFIG, [], None)
    status = store.run_provider_budget_status(run.scope, run.task_run_id)
    assert status["observed_amount"] == 1 and status["pending_attempts"] == 1


def test_durable_stop_during_response_blocks_result_after_truthful_settlement(tmp_path):
    from llm.cancellation import GenerationCancelled

    def transport(body, **kwargs):
        store.request_run_stop(run.scope.principal_id, run.task_run_id)
        return reply()

    store, run, binding = _bind(tmp_path, transport)
    brain = DiagnosticDeepSeekBrain(binding, store)
    messages = [LLMMessage("user", "fixture")]
    with pytest.raises(GenerationCancelled):
        brain.generate_for_run(messages, CONFIG, [], None)
    ledger = store.run_provider_budget_status(run.scope, run.task_run_id)
    assert ledger["observed_amount"] == 1 and ledger["pending_attempts"] == 0
    assert store.run_stop_requested(run.scope.principal_id, run.task_run_id)
    with pytest.raises(DiagnosticRefused):
        brain.generate_for_run(messages, CONFIG, [], None)
