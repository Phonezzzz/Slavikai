"""Synthetic injected text transport; no provider credentials or network."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from uuid import uuid4

import pytest

from core.task_run_storage import TaskRunStore
from llm.dormant_deepseek_text import (
    DeepSeekSyntheticRoute,
    DormantDeepSeekTextAdapter,
    DormantTextError,
    SyntheticDeepSeekReply,
    SyntheticNotSent,
    prepare_synthetic_deepseek_text,
)
from shared.models import LLMMessage
from shared.provider_budget import ProviderBudgetEnvelope, ProviderBudgetUnit
from shared.task_run import RunScope, RunState, TransitionAuthority

SCOPE = RunScope("owner", "session")
MESSAGES = (LLMMessage(role="user", content="synthetic π private request"),)


def success(**overrides) -> SyntheticDeepSeekReply:
    payload = {
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "synthetic result"},
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }
    payload.update(overrides)
    return SyntheticDeepSeekReply(200, json.dumps(payload).encode())


def fixture(
    path: Path,
    transport,
    *,
    route=None,
    max_attempts=1,
    unit=ProviderBudgetUnit.TOKENS,
    deadline=None,
    cap=None,
    cancellation=lambda: False,
    clock=monotonic,
    wall=lambda: datetime.now(UTC),
):
    route = route or DeepSeekSyntheticRoute(max_output_tokens=32, input_budget_bytes=512)
    request = prepare_synthetic_deepseek_text(route, MESSAGES)
    store = TaskRunStore(path)
    run = store.admit(
        SCOPE, request_key=uuid4().hex, goal="synthetic", mode="auto", request_fingerprint="a" * 64
    )
    env = ProviderBudgetEnvelope(
        SCOPE,
        run.task_run_id,
        run.attempt_id,
        route.route_digest,
        unit,
        request.reserved_tokens if cap is None else cap,
        max_attempts,
        (deadline or (datetime.now(UTC) + timedelta(minutes=1))).isoformat(),
    )
    store.enroll_provider_budget(SCOPE, run.task_run_id, expected_version=0, envelope=env)
    running = store.transition(
        SCOPE,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="synthetic_start",
    )
    adapter = DormantDeepSeekTextAdapter(
        store=store,
        route=route,
        envelope=env,
        expected_request_digest=request.request_digest,
        original_monotonic_deadline=clock() + 30,
        transport=transport,
        cancelled=cancellation,
        monotonic_clock=clock,
        wall_clock=wall,
    )
    return store, running, env, request, adapter


def test_exact_bytes_and_single_observed_attempt_no_raw_persistence(tmp_path: Path):
    calls = []

    def send(wire):
        calls.append(wire)
        return success()

    store, run, env, request, adapter = fixture(tmp_path / "run.db", send)
    result = adapter.generate_text(MESSAGES)
    assert result.text == "synthetic result"
    assert result.usage.total_tokens == 15
    assert len(calls) == 1
    wire = calls[0]
    assert wire.endpoint == "https://api.deepseek.com/chat/completions"
    assert wire.body == request.body
    assert wire.request_digest == hashlib.sha256(wire.body).hexdigest() == request.request_digest
    body = json.loads(wire.body)
    assert body == {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": MESSAGES[0].content}],
        "thinking": {"type": "disabled"},
        "max_tokens": 32,
        "stream": False,
    }
    assert request.reserved_tokens == len(wire.body) + 32
    ledger = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert ledger["observed_amount"] == 15 and ledger["pending_attempts"] == 0
    assert ledger["attempt_count"] == 1
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    assert len(calls) == 1
    with sqlite3.connect(store.path) as conn:
        row = conn.execute(
            "SELECT request_digest,receipt_digest FROM run_provider_attempts"
        ).fetchone()
        assert row == (request.request_digest, result.receipt_digest)
        dump = "\n".join(conn.iterdump())
    assert MESSAGES[0].content not in dump
    assert "synthetic result" not in dump
    assert "synthetic result" not in repr(result)


@pytest.mark.parametrize(
    "kind",
    [
        "changed_request",
        "tools",
        "reasoning",
        "too_long",
        "wrong_unit",
        "two_attempts",
        "small_cap",
    ],
)
def test_invalid_input_or_enrollment_never_invokes_stub(tmp_path: Path, kind: str):
    calls = []
    kwargs = (
        {"unit": ProviderBudgetUnit.EUR_MICROS}
        if kind == "wrong_unit"
        else (
            {"max_attempts": 2}
            if kind == "two_attempts"
            else ({"cap": 1} if kind == "small_cap" else {})
        )
    )
    store, run, _, _, adapter = fixture(
        tmp_path / "run.db", lambda wire: calls.append(wire), **kwargs
    )
    messages = MESSAGES
    if kind == "changed_request":
        messages = (LLMMessage(role="user", content="different"),)
    elif kind == "tools":
        messages = (LLMMessage(role="user", content="same", tool_calls=[]),)
    elif kind == "reasoning":
        messages = (LLMMessage(role="user", content="same", reasoning_content=""),)
    elif kind == "too_long":
        messages = (LLMMessage(role="user", content="π" * 600),)
    with pytest.raises(DormantTextError):
        adapter.generate_text(messages)
    assert calls == []
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["attempt_count"] == 0


@pytest.mark.parametrize(
    ("response", "settled"),
    [
        (success(model="foreign-model"), False),
        (success(object="chat.completion.chunk"), False),
        (success(usage={"prompt_tokens": 12, "completion_tokens": 3}), False),
        (success(usage={"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 99}), False),
        (success(usage={"prompt_tokens": True, "completion_tokens": 3, "total_tokens": 4}), False),
        (success(usage={"prompt_tokens": 12, "completion_tokens": 99, "total_tokens": 111}), False),
        (
            success(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "partial"},
                    }
                ]
            ),
            True,
        ),
        (
            success(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "user", "content": "wrong"},
                    }
                ]
            ),
            True,
        ),
        (
            success(
                choices=[
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "wrong", "tool_calls": [{}]},
                    }
                ]
            ),
            True,
        ),
        (SyntheticDeepSeekReply(200, b'{"object":"chat.completion","object":"duplicate"}'), False),
        (SyntheticDeepSeekReply(503, b"unknown"), False),
    ],
)
def test_invalid_reply_no_text_and_only_authoritative_usage_settlement(
    tmp_path: Path, response, settled
):
    calls = []

    def send(wire):
        calls.append(wire)
        return response

    store, run, _, _, adapter = fixture(tmp_path / "run.db", send)
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    ledger = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert ledger["pending_attempts"] == (0 if settled else 1)
    assert ledger["observed_amount"] == (15 if settled else 0)
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "response",
    [
        SyntheticDeepSeekReply(425, b"refused"),
        SyntheticDeepSeekReply(429, b"refused"),
        SyntheticNotSent(),
    ],
)
def test_explicit_refusal_charges_full_reservation_without_retry(tmp_path: Path, response):
    calls = []

    def send(wire):
        calls.append(wire)
        return response

    store, run, _, request, adapter = fixture(tmp_path / "run.db", send)
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    ledger = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert ledger["conservatively_charged_amount"] == request.reserved_tokens
    assert ledger["pending_attempts"] == 0
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    assert len(calls) == 1


def test_stop_before_and_between_reservation_and_stub(tmp_path: Path, monkeypatch):
    calls = []
    store, run, _, _, adapter = fixture(tmp_path / "before.db", lambda wire: calls.append(wire))
    store.request_run_stop(SCOPE.principal_id, run.task_run_id)
    with pytest.raises(DormantTextError, match="run_stop_fence_active"):
        adapter.generate_text(MESSAGES)
    assert not calls
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["attempt_count"] == 0

    store, run, _, request, adapter = fixture(
        tmp_path / "between.db", lambda wire: calls.append(wire)
    )
    original = store.reserve_provider_attempt

    def stopped_after_reserve(*args, **kwargs):
        permit = original(*args, **kwargs)
        store.request_run_stop(SCOPE.principal_id, run.task_run_id)
        return permit

    monkeypatch.setattr(store, "reserve_provider_attempt", stopped_after_reserve)
    with pytest.raises(DormantTextError, match="run_stop_fence_active"):
        adapter.generate_text(MESSAGES)
    assert not calls
    status = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert status["attempt_count"] == 1 and status["pending_attempts"] == 0
    assert status["conservatively_charged_amount"] == request.reserved_tokens


def test_stop_during_stub_settles_observed_usage_but_never_returns_text(tmp_path: Path):
    calls = []

    def send(wire):
        calls.append(wire)
        store.request_run_stop(SCOPE.principal_id, run.task_run_id)
        return success()

    store, run, _, _, adapter = fixture(tmp_path / "run.db", send)
    with pytest.raises(DormantTextError, match="run_stop_fence_active"):
        adapter.generate_text(MESSAGES)
    ledger = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert ledger["observed_amount"] == 15 and ledger["pending_attempts"] == 0
    assert store.run_stop_requested(SCOPE.principal_id, run.task_run_id)
    assert len(calls) == 1


@pytest.mark.parametrize("clock_kind", ["wall", "monotonic"])
def test_original_deadline_after_reservation_refuses_without_call(
    tmp_path: Path, monkeypatch, clock_kind
):
    calls = []
    mono = [100.0]
    wall = [datetime.now(UTC)]
    store, run, env, request, adapter = fixture(
        tmp_path / "run.db",
        lambda wire: calls.append(wire),
        clock=lambda: mono[0],
        wall=lambda: wall[0],
    )
    original = store.reserve_provider_attempt

    def expires(*args, **kwargs):
        permit = original(*args, **kwargs)
        if clock_kind == "wall":
            wall[0] = datetime.fromisoformat(env.deadline_at)
        else:
            mono[0] = adapter.original_monotonic_deadline
            # Wall rollback cannot undo the original elapsed deadline.
            wall[0] -= timedelta(minutes=5)
        return permit

    monkeypatch.setattr(store, "reserve_provider_attempt", expires)
    with pytest.raises(DormantTextError, match="model_budget_deadline_exhausted"):
        adapter.generate_text(MESSAGES)
    assert not calls
    ledger = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert ledger["conservatively_charged_amount"] == request.reserved_tokens
    assert ledger["pending_attempts"] == 0


@pytest.mark.parametrize("clock_kind", ["wall", "monotonic"])
def test_late_authoritative_receipt_settled_but_no_text(tmp_path: Path, clock_kind):
    calls = []
    mono = [100.0]
    wall = [datetime.now(UTC)]

    def send(wire):
        calls.append(wire)
        if clock_kind == "wall":
            wall[0] = datetime.fromisoformat(env.deadline_at)
        else:
            mono[0] = adapter.original_monotonic_deadline
        return success()

    store, run, env, _, adapter = fixture(
        tmp_path / "run.db", send, clock=lambda: mono[0], wall=lambda: wall[0]
    )
    with pytest.raises(DormantTextError, match="model_budget_deadline_exhausted"):
        adapter.generate_text(MESSAGES)
    assert len(calls) == 1
    ledger = store.run_provider_budget_status(SCOPE, run.task_run_id)
    assert ledger["observed_amount"] == 15 and ledger["pending_attempts"] == 0


def test_invalid_clock_or_cancel_never_reserves(tmp_path: Path):
    calls = []
    store, run, _, _, adapter = fixture(tmp_path / "run.db", lambda wire: calls.append(wire))
    for variant in (
        replace(adapter, original_monotonic_deadline=float("nan")),
        replace(adapter, monotonic_clock=lambda: 10**400),
        replace(adapter, cancelled=lambda: True),
        replace(adapter, wall_clock=lambda: datetime.now()),
    ):
        with pytest.raises(DormantTextError):
            variant.generate_text(MESSAGES)
    assert not calls
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["attempt_count"] == 0


def test_unknown_stub_exception_and_settlement_failure_leave_pending(tmp_path: Path, monkeypatch):
    calls = []

    def unknown(wire):
        calls.append(wire)
        raise RuntimeError("synthetic private raw diagnostic")

    store, run, _, _, adapter = fixture(tmp_path / "unknown.db", unknown)
    with pytest.raises(DormantTextError, match="text_response_unknown") as err:
        adapter.generate_text(MESSAGES)
    assert err.value.__suppress_context__
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["pending_attempts"] == 1
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    assert len(calls) == 1

    def send(wire):
        calls.append(wire)
        return success()

    store, run, _, _, adapter = fixture(tmp_path / "settlement.db", send)

    def failed_settlement(*args, **kwargs):
        raise OSError("synthetic disk unavailable")

    monkeypatch.setattr(store, "finish_provider_attempt", failed_settlement)
    with pytest.raises(DormantTextError, match="model_budget_store_unavailable"):
        adapter.generate_text(MESSAGES)
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["pending_attempts"] == 1
    with pytest.raises(DormantTextError):
        adapter.generate_text(MESSAGES)
    assert len(calls) == 2


def test_exact_route_digest_and_immutable_enrollment(tmp_path: Path):
    calls = []
    store, run, env, _, adapter = fixture(tmp_path / "run.db", lambda wire: calls.append(wire))
    alternate = DeepSeekSyntheticRoute(max_output_tokens=16, input_budget_bytes=512)
    other_request = prepare_synthetic_deepseek_text(alternate, MESSAGES)
    # Caller-provided route/envelope pair cannot change the actual enrolled route.
    forged = replace(
        adapter,
        route=alternate,
        envelope=replace(env, route_digest=alternate.route_digest),
        expected_request_digest=other_request.request_digest,
    )
    with pytest.raises(DormantTextError, match="model_budget_route_changed"):
        forged.generate_text(MESSAGES)
    assert not calls
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["attempt_count"] == 0


def test_two_concurrent_calls_only_one_stub_invocation(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()
    calls = []

    def send(wire):
        calls.append(wire)
        entered.set()
        assert release.wait(5)
        return success()

    store, run, _, _, adapter = fixture(tmp_path / "run.db", send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(adapter.generate_text, MESSAGES)
        try:
            assert entered.wait(5)
            second = pool.submit(adapter.generate_text, MESSAGES)
            with pytest.raises(DormantTextError):
                second.result(timeout=5)
        finally:
            release.set()
        assert first.result(timeout=5).text == "synthetic result"
    assert len(calls) == 1
    assert store.run_provider_budget_status(SCOPE, run.task_run_id)["attempt_count"] == 1


def test_escaped_bytes_and_invalid_shapes_are_bounded():
    route = DeepSeekSyntheticRoute(max_output_tokens=32, input_budget_bytes=512)
    for malformed in (
        (),
        (LLMMessage(role="assistant", content="wrong final role"),),
        (LLMMessage(role="tool", content="tool"),),
        (LLMMessage(role="user", content="\ud800"),),
        tuple(LLMMessage(role="user", content="x") for _ in range(97)),
        (LLMMessage(role="user", content="π" * 100),),
    ):
        with pytest.raises(DormantTextError):
            prepare_synthetic_deepseek_text(route, malformed)
    with pytest.raises(DormantTextError):
        DeepSeekSyntheticRoute(max_output_tokens=True, input_budget_bytes=512)
    with pytest.raises(DormantTextError):
        DeepSeekSyntheticRoute(max_output_tokens=32, input_budget_bytes=65_537)
