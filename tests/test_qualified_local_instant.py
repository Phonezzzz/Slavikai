"""One explicit local route's instant mode; never alter other provider defaults."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
import requests

from llm.local_http_brain import LocalHttpBrain
from llm.route_contract import SessionRouteOptions, effective_route_options
from llm.stream_model import Usage
from llm.types import ModelConfig, ToolSpec
from shared.models import LLMMessage

ENDPOINT = "http://127.0.0.1:11439/v1/chat/completions"
MESSAGES = [LLMMessage(role="user", content="inert")]
TOOLS = [ToolSpec(name="inert", description="No host action")]


def _config(**kwargs: object) -> ModelConfig:
    values: dict[str, object] = {
        "provider": "local",
        "model": "qwen3:8b",
        "base_url": ENDPOINT,
        "thinking_enabled": False,
        "reasoning_effort": "instant",
        "context_limit_source": "verified_capability",
        "context_limit_tokens": 8192,
        "input_budget_chars": 12000,
        "max_tokens": 256,
    }
    values.update(kwargs)
    return ModelConfig(**values)  # type: ignore[arg-type]


def test_opt_in_payload_and_effective_projection():
    cfg = _config()
    brain = LocalHttpBrain(cfg, api_key_provider=lambda: None)
    prepared = brain.prepare_provider_payload(MESSAGES, tools=TOOLS)
    streamed = brain.prepare_provider_payload(MESSAGES, tools=TOOLS, stream=True)
    assert prepared is not None and streamed is not None
    assert prepared["reasoning_effort"] == "none"
    assert prepared["max_tokens"] == 256
    assert "stream_options" not in prepared
    assert streamed["reasoning_effort"] == "none"
    assert streamed["max_tokens"] == 256
    assert streamed["stream_options"] == {"include_usage": True}
    view = effective_route_options(cfg)
    assert view.effective_effort == "instant"
    assert view.effective_thinking == "sent"
    assert view.effective_thinking_enabled is False
    assert view.matches_request
    session_view = effective_route_options(
        replace(cfg, reasoning_effort=None),
        SessionRouteOptions(reasoning_effort="instant", thinking_enabled=False),
    )
    assert session_view == view


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "another-local-model"},
        {"reasoning_effort": None},
        {"reasoning_effort": "high"},
        {"thinking_enabled": True},
        {"context_limit_source": "route_configuration"},
        {"base_url": "https://example.invalid/v1/chat/completions"},
        {"base_url": None},
        {"base_url": "http://127.0.0.1:11439/other"},
        {"base_url": "http://127.0.0.1:11439/v1/chat/completions?fallback=1"},
        {"provider": "custom-" + "0" * 32},
    ],
)
def test_non_opt_in_defaults_unchanged(kwargs):
    cfg = _config(**kwargs)
    brain = LocalHttpBrain(cfg, api_key_provider=lambda: None)
    for stream in (False, True):
        payload = brain.prepare_provider_payload(MESSAGES, stream=stream)
        assert payload is not None
        assert payload["max_tokens"] == 256
        assert "reasoning_effort" not in payload
        assert "stream_options" not in payload
    view = effective_route_options(cfg)
    assert view.capabilities.effort == "not_sent"


def test_direct_endpoint_override_does_not_inherit_opt_in():
    cfg = _config()
    brain = LocalHttpBrain(cfg, base_url="https://elsewhere.invalid/v1/chat/completions")
    payload = brain.prepare_provider_payload(MESSAGES, stream=True)
    assert payload is not None
    assert "reasoning_effort" not in payload and "stream_options" not in payload


def test_exact_measured_payload_sent_sync_cancellable_and_stream(monkeypatch):
    cfg = _config()
    brain = LocalHttpBrain(cfg, api_key_provider=lambda: None)
    observed = []

    def fixture_response() -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        response._content = (
            b'{"choices":[{"message":{"content":"ok"}}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}'
        )
        return response

    def fake_sync(url, **kwargs):
        observed.append((url, kwargs["json"], kwargs["allow_redirects"]))
        return fixture_response()

    def fake_cancellable(**kwargs):
        observed.append((kwargs["url"], kwargs["payload"], False))
        assert kwargs["max_attempts"] == 1
        return fixture_response()

    def fake_stream(**kwargs):
        observed.append((kwargs["url"], kwargs["payload"], False))
        yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}'
        yield (
            'data: {"choices":[],"usage":{"prompt_tokens":10,'
            '"completion_tokens":2,"total_tokens":12}}'
        )
        yield "data: [DONE]"

    monkeypatch.setattr("llm.local_http_brain.requests.post", fake_sync)
    monkeypatch.setattr("llm.local_http_brain.post_plain_completion", fake_cancellable)
    monkeypatch.setattr("llm.local_http_brain.post_stream_lines", fake_stream)
    sync = brain.generate(MESSAGES, tools=TOOLS)
    cancellable = brain.generate_cancellable(
        MESSAGES, cfg, asyncio.Event(), tools=TOOLS, max_attempts=1
    )
    events = list(brain.generate_stream_events(MESSAGES, tools=TOOLS))
    assert sync.usage is not None and sync.usage.total_tokens == 12
    assert cancellable.usage is not None and cancellable.usage.total_tokens == 12
    assert [event.usage.total_tokens for event in events if isinstance(event, Usage)] == [12]
    plain = brain.prepare_provider_payload(MESSAGES, tools=TOOLS)
    stream = brain.prepare_provider_payload(MESSAGES, tools=TOOLS, stream=True)
    assert observed == [
        (ENDPOINT, plain, False),
        (ENDPOINT, plain, False),
        (ENDPOINT, stream, False),
    ]
    assert plain is not None and plain["reasoning_effort"] == "none"
    assert stream is not None and stream["stream_options"] == {"include_usage": True}
