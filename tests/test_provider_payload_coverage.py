"""Slice 24: prepare_provider_payload coverage for every brain.

Payload builders are shared with the send paths, prepare never calls a
credential handle or the network, unsupported native tools yield None
(payload not exposed) instead of an approximate rebuild, and the budget
measure recognises every output-reserve field name with an explicit
unknown/within/over verdict.
"""

from __future__ import annotations

from typing import cast

import pytest

from llm.capabilities import NativeToolQualification
from llm.chatgpt_plan import ChatGPTPlan
from llm.chatgpt_plan_brain import ChatGPTPlanBrain
from llm.inception_brain import InceptionBrain
from llm.local_http_brain import LocalHttpBrain
from llm.openrouter_brain import OpenRouterBrain
from llm.prompt_budget import measure_provider_payload
from llm.types import ModelConfig, ToolSpec
from llm.xai_brain import XAiBrain
from shared.models import LLMMessage

MESSAGES = [LLMMessage(role="user", content="hello")]
TOOL = ToolSpec(name="echo", description="Echo", parameters_schema={"type": "object"})


def _forbidden_credential() -> str:
    raise AssertionError("prepare_provider_payload must not call credential handle")


def _config(provider: str, **overrides: object) -> ModelConfig:
    values: dict[str, object] = {
        "provider": provider,
        "model": "model-x",
        "temperature": 0.5,
        "top_p": 0.9,
        "max_tokens": 123,
        "system_prompt": "Be brief",
    }
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "brain_factory",
    [
        lambda cfg: OpenRouterBrain(
            api_key=None, default_config=cfg, api_key_provider=_forbidden_credential
        ),
        lambda cfg: InceptionBrain(
            api_key=None, default_config=cfg, api_key_provider=_forbidden_credential
        ),
        lambda cfg: XAiBrain(
            api_key=None, default_config=cfg, api_key_provider=_forbidden_credential
        ),
    ],
)
def test_chat_brains_expose_exact_payload_without_credential(brain_factory) -> None:
    brain = brain_factory(_config("provider-x"))

    payload = brain.prepare_provider_payload(MESSAGES)
    assert payload is not None
    assert payload["model"] == "model-x"
    assert payload["max_tokens"] == 123
    assert "stream" not in payload or payload["stream"] is False
    messages = payload["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "Be brief"}
    assert messages[-1] == {"role": "user", "content": "hello"}

    streamed = brain.prepare_provider_payload(MESSAGES, stream=True)
    assert streamed is not None
    assert streamed["stream"] is True

    # Unsupported native tools: payload not exposed, never approximated.
    assert brain.prepare_provider_payload(MESSAGES, tools=[TOOL]) is None


def test_xai_web_search_payload_is_responses_shape() -> None:
    brain = XAiBrain(
        api_key=None,
        default_config=_config("xai", web_search_enabled=True),
        api_key_provider=_forbidden_credential,
    )
    payload = brain.prepare_provider_payload(MESSAGES, stream=True)
    assert payload is not None
    assert payload["tools"] == [{"type": "web_search"}]
    assert "input" in payload
    assert "messages" not in payload


def test_chatgpt_plan_payload_without_grant_or_token() -> None:
    provider = "chatgpt-plan-" + "a" * 32
    config = _config(provider)
    brain = ChatGPTPlanBrain(cast(ChatGPTPlan, object()), "owner@example.test", config)

    payload = brain.prepare_provider_payload(MESSAGES, tools=[TOOL])
    assert payload is not None
    assert payload["model"] == "model-x"
    assert payload["instructions"] == "Be brief"
    tools = payload["tools"]
    assert isinstance(tools, list)
    namespace = tools[0]
    assert isinstance(namespace, dict)
    nested = namespace["tools"]
    assert isinstance(nested, list)
    assert nested[0]["name"] == "echo"

    # Route mismatch: payload not exposed instead of a wrong-route rebuild.
    other = _config("chatgpt-plan-" + "b" * 32)
    assert brain.prepare_provider_payload(MESSAGES, config=other) is None


@pytest.mark.parametrize(
    "reserve_key", ["max_tokens", "max_output_tokens", "max_completion_tokens"]
)
def test_measure_recognises_output_reserve_aliases(reserve_key: str) -> None:
    report = measure_provider_payload(
        {"messages": [{"role": "user", "content": "hi"}], reserve_key: 42}
    )
    assert report.output_reserve_tokens == 42
    assert report.output_reserve_state == "known"
    assert report.budget_verdict == "unknown"
    assert report.over_budget is None


def test_measure_budget_verdict_tri_state_and_unknown_reserve() -> None:
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    unknown = measure_provider_payload(payload)
    assert unknown.output_reserve_tokens is None
    assert unknown.output_reserve_state == "unknown"
    assert unknown.budget_verdict == "unknown"

    within = measure_provider_payload(payload, budget_chars=10_000)
    assert within.budget_verdict == "within"
    assert within.over_budget is False

    over = measure_provider_payload(payload, budget_chars=1)
    assert over.budget_verdict == "over"
    assert over.over_budget is True
    assert over.breakdown()["budget_verdict"] == "over"

    # Non-positive / bool reserve values are unknown, not a fake reserve.
    bogus = measure_provider_payload({**payload, "max_output_tokens": True})
    assert bogus.output_reserve_tokens is None


def test_local_prepare_never_calls_credential_and_hides_unsupported_tools() -> None:
    """Slice 45: Local в coverage, forbidden credential, tools None."""
    cfg = _config("local")
    brain = LocalHttpBrain(
        default_config=cfg, native_tools=False, api_key_provider=_forbidden_credential
    )
    assert brain.prepare_provider_payload(MESSAGES, cfg, tools=[TOOL]) is None
    payload = brain.prepare_provider_payload(MESSAGES, cfg)
    assert payload is not None and payload["model"] == "model-x"


def test_local_qualified_prepare_returns_none_without_credential() -> None:
    cfg = _config("local")
    brain = LocalHttpBrain(
        default_config=cfg,
        qualification=NativeToolQualification("binding", lambda: True),
        api_key_provider=_forbidden_credential,
    )
    assert brain.prepare_provider_payload(MESSAGES, cfg, tools=[TOOL]) is None
    assert brain.prepare_provider_payload(MESSAGES, cfg, stream=True) is None
    assert brain.prepare_provider_payload(MESSAGES, cfg) is not None
