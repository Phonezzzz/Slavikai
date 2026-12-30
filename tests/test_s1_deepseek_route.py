"""S1 qualified DeepSeek Flash route; synthetic mocked HTTP, zero paid calls."""

from __future__ import annotations

from dataclasses import replace

import pytest
import requests

from llm.deepseek_brain import DeepSeekBrain
from llm.run_budget_guard import (
    ModelBudgetRefused,
    RunProviderBudget,
    bind_provider_budget,
    qualified_deepseek_route,
)
from llm.types import LLMMessage, ModelConfig
from shared.task_run import RunScope

CONFIG = ModelConfig(
    provider="deepseek",
    model="deepseek-flash",
    thinking_enabled=False,
    max_tokens=4096,
    context_limit_tokens=1_048_576,
    context_limit_source="verified_capability",
    input_budget_chars=65_536,
)
SCOPE = RunScope("alice", "session")


class _Authority:
    def __init__(self) -> None:
        self.reserved: list[dict] = []
        self.finished: list[dict] = []

    def reserve_provider_attempt(
        self, scope, task_run_id, *, route_digest, token_cap, reserved_tokens
    ):
        self.reserved.append(
            {
                "route_digest": route_digest,
                "token_cap": token_cap,
                "reserved_tokens": reserved_tokens,
            }
        )
        return f"attempt-{len(self.reserved)}"

    def finish_provider_attempt(self, scope, task_run_id, attempt_id, *, reported_tokens):
        self.finished.append({"attempt_id": attempt_id, "reported_tokens": reported_tokens})


def _guard(authority: _Authority, cap: int = 1_048_576) -> RunProviderBudget:
    return RunProviderBudget(authority, SCOPE, "run-1", cap)


def _payload(config: ModelConfig = CONFIG) -> dict:
    brain = DeepSeekBrain(api_key="sk-test")
    payload = brain.prepare_provider_payload([LLMMessage(role="user", content="hi")], config)
    assert payload is not None
    return payload


def test_qualified_exact_route() -> None:
    assert qualified_deepseek_route(CONFIG) is True
    assert qualified_deepseek_route(None) is False


@pytest.mark.parametrize(
    "config",
    [
        replace(CONFIG, provider="local"),
        replace(CONFIG, model="deepseek-v4-flash"),
        replace(CONFIG, base_url="https://example.invalid/v1"),
        replace(CONFIG, extra_headers={"X-Test": "1"}),
        replace(CONFIG, thinking_enabled=True),
        replace(CONFIG, reasoning_effort="low"),
        replace(CONFIG, web_search_enabled=True),
        replace(CONFIG, context_limit_tokens=1_000_000),
        replace(CONFIG, context_limit_source="route_configuration"),
        replace(CONFIG, max_tokens=4097),
        replace(CONFIG, max_tokens=None),
        replace(CONFIG, input_budget_chars=65_537),
        replace(CONFIG, input_budget_chars=None),
    ],
)
def test_unqualified_variants(config: ModelConfig) -> None:
    assert qualified_deepseek_route(config) is False


def test_reserve_bound_is_wire_chars_plus_output() -> None:
    from llm.prompt_budget import measure_provider_payload

    authority = _Authority()
    guard = _guard(authority)
    payload = _payload()
    attempt = guard.reserve_deepseek(CONFIG, payload)
    assert attempt == "attempt-1"
    expected = measure_provider_payload(payload).payload_chars + 4096
    assert authority.reserved[0]["reserved_tokens"] == expected
    assert guard.wire_attempts == 1


def test_reserve_refuses_unqualified_and_over_budget_before_wire() -> None:
    authority = _Authority()
    guard = _guard(authority)
    with pytest.raises(ModelBudgetRefused, match="model_budget_route_unqualified"):
        guard.reserve_deepseek(replace(CONFIG, model="deepseek-v4-flash"), _payload())
    tight = replace(CONFIG, input_budget_chars=10)
    with pytest.raises(ModelBudgetRefused, match="model_input_budget_exhausted"):
        guard.reserve_deepseek(tight, _payload(tight))
    assert authority.reserved == []
    assert guard.wire_attempts == 0


def _response(status: int = 200, usage: dict | None = None) -> requests.Response:
    import json

    body = {
        "choices": [{"message": {"content": "ok", "role": "assistant"}, "finish_reason": "stop"}],
    }
    if usage is not None:
        body["usage"] = usage
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    response._content_consumed = True
    response.headers["Content-Type"] = "application/json"
    return response


def test_brain_observed_usage_single_attempt(monkeypatch) -> None:
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _response(usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    monkeypatch.setattr(requests, "post", fake_post)
    authority = _Authority()
    brain = DeepSeekBrain(api_key="sk-test")
    with bind_provider_budget(_guard(authority)):
        result = brain.generate([LLMMessage(role="user", content="hi")], config=CONFIG)
    assert result.text == "ok"
    assert len(calls) == 1
    assert calls[0][0] == "https://api.deepseek.com/chat/completions"
    assert calls[0][1]["json"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in calls[0][1]["json"]
    assert authority.finished == [{"attempt_id": "attempt-1", "reported_tokens": 15}]


def test_brain_unknown_usage_keeps_reservation(monkeypatch) -> None:
    monkeypatch.setattr(requests, "post", lambda url, **kw: _response(usage=None))
    authority = _Authority()
    brain = DeepSeekBrain(api_key="sk-test")
    with (
        bind_provider_budget(_guard(authority)),
        pytest.raises(ModelBudgetRefused, match="model_usage_unknown"),
    ):
        brain.generate([LLMMessage(role="user", content="hi")], config=CONFIG)
    assert len(authority.reserved) == 1
    assert authority.finished == []


def test_brain_admission_refusal_charges_reservation_no_retry(monkeypatch) -> None:
    calls = []

    def fake_post(url, **kwargs):
        calls.append(url)
        return _response(status=429)

    monkeypatch.setattr(requests, "post", fake_post)
    authority = _Authority()
    brain = DeepSeekBrain(api_key="sk-test")
    with bind_provider_budget(_guard(authority)), pytest.raises(RuntimeError):
        brain.generate([LLMMessage(role="user", content="hi")], config=CONFIG)
    assert len(calls) == 1
    assert authority.finished == [{"attempt_id": "attempt-1", "reported_tokens": None}]


def test_brain_unqualified_never_reaches_wire(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(requests, "post", lambda url, **kw: calls.append(url))
    authority = _Authority()
    brain = DeepSeekBrain(api_key="sk-test")
    with (
        bind_provider_budget(_guard(authority)),
        pytest.raises(ModelBudgetRefused, match="model_budget_route_unqualified"),
    ):
        brain.generate(
            [LLMMessage(role="user", content="hi")],
            config=replace(CONFIG, model="deepseek-v4-flash"),
        )
    assert calls == []
    assert authority.reserved == []


def test_brain_stream_refused_under_budget() -> None:
    authority = _Authority()
    brain = DeepSeekBrain(api_key="sk-test")
    with (
        bind_provider_budget(_guard(authority)),
        pytest.raises(ModelBudgetRefused, match="model_budget_stream_unqualified"),
    ):
        list(brain.generate_stream_events([LLMMessage(role="user", content="hi")], config=CONFIG))
