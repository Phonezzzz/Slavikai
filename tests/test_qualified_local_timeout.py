"""Measured local coding latency requires a deadline-bounded, opt-in timeout."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

import pytest
import requests

from core.task_run_storage import TaskRunStore
from llm.local_http_brain import LocalHttpBrain
from llm.retry import ProviderRequestError
from llm.run_budget_guard import ModelBudgetRefused, RunProviderBudget, bind_provider_budget
from llm.types import ModelConfig
from shared.models import LLMMessage
from shared.task_run import RunScope, RunState, TransitionAuthority

SCOPE = RunScope("fixture", "coding-timeout")
CONFIG = ModelConfig(
    "local",
    "qwen3:8b",
    base_url="http://127.0.0.1:11439/api/chat",
    max_tokens=1024,
    reasoning_effort="instant",
    thinking_enabled=False,
    context_limit_tokens=8192,
    input_budget_chars=12000,
    context_limit_source="verified_capability",
)
MESSAGES = [LLMMessage(role="user", content="inert")]


def _store(path):
    store = TaskRunStore(path / "runs.db")
    run = store.admit(
        SCOPE, request_key="one", goal="inert", mode="auto", request_fingerprint="e" * 64
    )
    store.transition(
        SCOPE,
        run.task_run_id,
        expected_version=0,
        state=RunState.RUNNING,
        authority=TransitionAuthority.RUNTIME,
        reason_code="started",
    )
    return store, run.task_run_id


def _response(status=200):
    response = requests.Response()
    response.status_code = status
    response._content = (
        b'{"model":"qwen3:8b","done":true,"done_reason":"stop",'
        b'"message":{"role":"assistant","content":"ok"},"prompt_eval_count":60,"eval_count":40}'
    )
    response._content_consumed = True
    response.headers["Content-Type"] = "application/json"
    return response


@pytest.mark.parametrize(
    "remaining,expected",
    [(150, 90), (50.7, 49), (5.7, 4), (None, 30)],
)
def test_connected_qualified_timeout_bounded_by_original_deadline(
    tmp_path, monkeypatch, remaining, expected
):
    store, run_id = _store(tmp_path)
    now = time.monotonic()
    deadline = None if remaining is None else now + remaining
    token = asyncio.Event()
    guard = RunProviderBudget(store, SCOPE, run_id, 8192, token.is_set, deadline)
    timeouts = []

    async def wire(url, headers, payload, timeout):
        assert store.run_provider_budget_status(SCOPE, run_id)["pending_attempts"] == 1
        timeouts.append(timeout)
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    # Pin only the local timeout clock, not the asyncio or admission clock.
    monkeypatch.setattr("llm.local_http_brain.monotonic", lambda: now, raising=False)
    with bind_provider_budget(guard):
        result = LocalHttpBrain(CONFIG, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, CONFIG, [], token
        )
    assert result.usage.total_tokens == 100
    assert timeouts == [expected]
    assert store.run_provider_budget_status(SCOPE, run_id)["pending_attempts"] == 0


@pytest.mark.parametrize(
    "config",
    [
        replace(CONFIG, reasoning_effort=None),
        replace(CONFIG, thinking_enabled=True),
        replace(CONFIG, model="other-local"),
    ],
)
def test_guarded_non_opt_in_refuses_before_transport(tmp_path, monkeypatch, config):
    store, run_id = _store(tmp_path)
    token = asyncio.Event()
    guard = RunProviderBudget(store, SCOPE, run_id, 8192, token.is_set, time.monotonic() + 150)
    calls = []

    async def wire(url, headers, payload, timeout):
        calls.append(timeout)
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    with (
        bind_provider_budget(guard),
        pytest.raises(ModelBudgetRefused, match="model_budget_route_unqualified"),
    ):
        LocalHttpBrain(config, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, config, [], token
        )
    assert calls == []


def test_unguarded_local_keeps_default_timeout(monkeypatch):
    calls = []

    async def wire(url, headers, payload, timeout):
        calls.append(timeout)
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    LocalHttpBrain(CONFIG, api_key_provider=lambda: None).generate_cancellable(
        MESSAGES, CONFIG, asyncio.Event(), max_attempts=1
    )
    assert calls == [30]


def test_too_little_deadline_refused_before_transport_and_reservation(tmp_path, monkeypatch):
    store, run_id = _store(tmp_path)
    now = time.monotonic()
    token = asyncio.Event()
    guard = RunProviderBudget(store, SCOPE, run_id, 8192, token.is_set, now + 1.5)

    async def wire(*args, **kwargs):
        pytest.fail("deadline too short: wire must not start")

    monkeypatch.setattr("llm.provider_http._post", wire)
    monkeypatch.setattr("llm.local_http_brain.monotonic", lambda: now, raising=False)
    with (
        bind_provider_budget(guard),
        pytest.raises(ModelBudgetRefused, match="runtime_budget_exhausted"),
    ):
        LocalHttpBrain(CONFIG, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, CONFIG, [], token
        )
    assert guard.wire_attempts == 0
    assert store.run_provider_budget_status(SCOPE, run_id)["attempt_count"] == 0


def test_native_refused_attempt_never_retried(tmp_path, monkeypatch):
    store, run_id = _store(tmp_path)
    now = time.monotonic()
    token = asyncio.Event()
    guard = RunProviderBudget(store, SCOPE, run_id, 16384, token.is_set, now + 70)
    calls = []
    time_advance = [0.0]

    async def wire(url, headers, payload, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            time_advance[0] = 50
            raise requests.HTTPError("refused", response=_response(429))
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    monkeypatch.setattr(
        "llm.local_http_brain.monotonic", lambda: now + time_advance[0], raising=False
    )
    with bind_provider_budget(guard), pytest.raises(ProviderRequestError):
        LocalHttpBrain(CONFIG, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, CONFIG, [], token
        )
    assert calls == [69]
    status = store.run_provider_budget_status(SCOPE, run_id)
    assert status["attempt_count"] == 1 and status["pending_attempts"] == 0


def test_deadline_exhausted_after_reservation_settles_without_wire(tmp_path, monkeypatch):
    store, run_id = _store(tmp_path)
    now = time.monotonic()
    token = asyncio.Event()
    guard = RunProviderBudget(store, SCOPE, run_id, 8192, token.is_set, now + 5)
    times = iter((now, now + 4.5))

    async def wire(*args, **kwargs):
        pytest.fail("remaining deadline exhausted during reservation")

    monkeypatch.setattr("llm.provider_http._post", wire)
    monkeypatch.setattr("llm.local_http_brain.monotonic", lambda: next(times), raising=False)
    with (
        bind_provider_budget(guard),
        pytest.raises(ModelBudgetRefused, match="runtime_budget_exhausted"),
    ):
        LocalHttpBrain(CONFIG, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, CONFIG, [], token
        )
    status = store.run_provider_budget_status(SCOPE, run_id)
    assert status["pending_attempts"] == 0 and status["remaining_tokens"] == 0


def test_extended_read_timeout_still_unknown_and_never_replayed(tmp_path, monkeypatch):
    store, run_id = _store(tmp_path)
    token = asyncio.Event()
    guard = RunProviderBudget(store, SCOPE, run_id, 16384, token.is_set, time.monotonic() + 150)
    timeouts = []

    async def wire(url, headers, payload, timeout):
        timeouts.append(timeout)
        raise requests.ReadTimeout("unknown")

    monkeypatch.setattr("llm.provider_http._post", wire)
    with bind_provider_budget(guard), pytest.raises(ProviderRequestError) as failed:
        LocalHttpBrain(CONFIG, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, CONFIG, [], token
        )
    assert failed.value.outcome_unknown
    assert timeouts == [90]
    status = store.run_provider_budget_status(SCOPE, run_id)
    assert status["attempt_count"] == 1 and status["pending_attempts"] == 1


def test_absolute_attempt_deadline_cancels_wait_even_with_larger_timeout(monkeypatch):
    from llm.provider_http import post_plain_completion

    calls = []

    async def wire(url, headers, payload, timeout):
        calls.append(timeout)
        await asyncio.sleep(0.5)
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    with pytest.raises(ProviderRequestError) as failed:
        post_plain_completion(
            url=CONFIG.base_url,
            headers_provider=lambda: {},
            payload={"model": CONFIG.model},
            provider="local",
            timeout=90,
            cancellation_token=asyncio.Event(),
            max_attempts=1,
            attempt_deadline=time.monotonic() + 0.1,
        )
    assert failed.value.outcome_unknown
    assert calls == [90]


def test_elapsed_absolute_attempt_deadline_never_enters_wire(monkeypatch):
    from llm.provider_http import post_plain_completion

    async def wire(*args, **kwargs):
        pytest.fail("original wall deadline already elapsed")

    monkeypatch.setattr("llm.provider_http._post", wire)
    with pytest.raises(ProviderRequestError) as failed:
        post_plain_completion(
            url=CONFIG.base_url,
            headers_provider=lambda: {},
            payload={"model": CONFIG.model},
            provider="local",
            timeout=90,
            cancellation_token=asyncio.Event(),
            max_attempts=1,
            attempt_deadline=time.monotonic() - 0.1,
        )
    assert failed.value.dispatch_state == "not_sent"


@pytest.mark.parametrize(
    "output,context,remaining,expected",
    [
        (2048, 8192, 360, 270),
        (2048, 8192, 170.8, 169),
        (2048, 8192, 51.8, 50),
        (2048, 8192, None, 30),
        (1024, 8192, 360, 90),
        (2048, 16384, 360, 90),
    ],
)
def test_only_qualified_native_2048_timeout_extended_with_original_deadline(
    tmp_path, monkeypatch, output, context, remaining, expected
):
    cfg = replace(CONFIG, max_tokens=output, context_limit_tokens=context)
    store, run_id = _store(tmp_path)
    now = time.monotonic()
    token = asyncio.Event()
    deadline = None if remaining is None else now + remaining
    guard = RunProviderBudget(store, SCOPE, run_id, context, token.is_set, deadline)
    observed = []

    async def wire(url, headers, payload, timeout):
        assert payload["options"]["num_ctx"] == context
        assert payload["options"]["num_predict"] == output
        assert payload["truncate"] is False and payload["shift"] is False
        assert store.run_provider_budget_status(SCOPE, run_id)["reserved_tokens"] == context
        observed.append(timeout)
        return _response()

    monkeypatch.setattr("llm.provider_http._post", wire)
    monkeypatch.setattr("llm.local_http_brain.monotonic", lambda: now)
    with bind_provider_budget(guard):
        result = LocalHttpBrain(cfg, api_key_provider=lambda: None).generate_for_run(
            MESSAGES, cfg, [], token
        )
    assert result.usage.total_tokens == 100
    assert observed == [expected] and guard.wire_attempts == 1
