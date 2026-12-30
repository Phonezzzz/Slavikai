"""Strict native Ollama S1 route contracts, inert provider only."""

from dataclasses import replace

import pytest

from llm.local_http_brain import LocalHttpBrain
from llm.types import ModelConfig, ToolSpec
from shared.models import LLMMessage

CONFIG = ModelConfig(
    "local",
    "qwen3:8b",
    base_url="http://127.0.0.1:11439/api/chat",
    thinking_enabled=False,
    reasoning_effort="instant",
    max_tokens=1024,
    context_limit_tokens=8192,
    context_limit_source="verified_capability",
    input_budget_chars=40000,
)


def test_native_request_disables_all_context_loss_and_pins_both_token_caps():
    body = LocalHttpBrain(CONFIG).prepare_provider_payload(
        [LLMMessage(role="user", content="goal")], CONFIG, [ToolSpec("read", "read")], stream=True
    )
    assert body is not None
    assert body["truncate"] is False and body["shift"] is False and body["think"] is False
    assert body["stream"] is False
    assert body["options"]["num_ctx"] == 8192
    assert body["options"]["num_predict"] == 1024
    assert "max_tokens" not in body and "reasoning_effort" not in body
    assert body["tools"][0]["function"]["name"] == "read"


def test_legacy_openai_body_kept_unchanged():
    legacy = replace(CONFIG, base_url="http://127.0.0.1:11439/v1/chat/completions")
    body = LocalHttpBrain(legacy).prepare_provider_payload(
        [LLMMessage(role="user", content="goal")], legacy
    )
    assert body is not None and body["max_tokens"] == 1024 and body["reasoning_effort"] == "none"
    assert "truncate" not in body and "shift" not in body


def test_native_ids_are_unique_and_results_match_exact_name():
    from llm.ollama_native import native_messages, parse_native_result
    from tests.s1_native_fixture import native_reply

    data = native_reply(
        {
            "content": "",
            "tool_calls": [
                {"function": {"name": "read", "arguments": {"path": "a"}}},
                {"function": {"name": "read", "arguments": {"path": "b"}}},
            ],
        }
    )
    result = parse_native_result(data, CONFIG)
    first, second = result.tool_calls
    assert first.id != second.id
    assert first.arguments == {"path": "a"} and second.arguments == {"path": "b"}
    assert result.usage.total_tokens == 220
    assistant = LLMMessage(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in result.tool_calls
        ],
    )
    mapped = native_messages(
        [
            assistant,
            LLMMessage(role="tool", content="A", tool_call_id=first.id),
            LLMMessage(role="tool", content="B", tool_call_id=second.id),
        ]
    )
    assert mapped[0]["tool_calls"][1]["function"]["arguments"] == {"path": "b"}
    assert mapped[1]["tool_call_id"] == first.id and mapped[1]["tool_name"] == "read"
    assert mapped[2]["tool_call_id"] == second.id
    from llm.ollama_native import NativeOllamaProtocolError

    with pytest.raises(NativeOllamaProtocolError, match="missing native tool result"):
        native_messages([assistant])
    with pytest.raises(NativeOllamaProtocolError, match="unmatched native tool result"):
        native_messages([LLMMessage(role="tool", content="unrelated", tool_call_id="missing")])


@pytest.mark.parametrize(
    "patch",
    [
        {"done": False},
        {"model": "other"},
        {"done_reason": "unknown"},
        {"prompt_eval_count": None},
        {"eval_count": True},
        {"prompt_eval_count": 0},
        {"message": {"content": "", "role": "assistant", "thinking": "unexpected"}},
        {
            "message": {
                "content": "",
                "role": "assistant",
                "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}],
            }
        },
    ],
)
def test_malformed_native_completion_fails_closed(patch):
    from llm.ollama_native import NativeOllamaProtocolError, parse_native_result
    from tests.s1_native_fixture import native_reply

    data = native_reply({"content": "ok"})
    data.update(patch)
    with pytest.raises(NativeOllamaProtocolError):
        parse_native_result(data, CONFIG)


def test_native_oversize_or_incomplete_reply_never_exposes_tool(tmp_path, monkeypatch):
    import asyncio
    import json

    from llm.run_budget_guard import ModelBudgetRefused, RunProviderBudget, bind_provider_budget
    from tests.s1_native_fixture import native_reply
    from tests.test_qualified_local_timeout import SCOPE, _response, _store

    store, run_id = _store(tmp_path)
    guard = RunProviderBudget(store, SCOPE, run_id, 8192)
    response = _response()
    response._content = json.dumps(
        native_reply(
            {
                "content": "",
                "tool_calls": [{"function": {"name": "write", "arguments": {"path": "synthetic"}}}],
            },
            completion=1024,
            reason="length",
        )
    ).encode()
    sent = []

    async def transport(*args, **kwargs):
        sent.append(args)
        return response

    monkeypatch.setattr("llm.provider_http._post", transport)
    with (
        bind_provider_budget(guard),
        pytest.raises(ModelBudgetRefused, match="model_completion_truncated"),
    ):
        LocalHttpBrain(CONFIG).generate_for_run(
            [LLMMessage(role="user", content="goal")],
            CONFIG,
            [ToolSpec("write", "write")],
            asyncio.Event(),
        )
    assert len(sent) == 1
    snapshot = store.run_provider_budget_status(SCOPE, run_id)
    assert snapshot["pending_attempts"] == 0 and snapshot["reported_tokens"] == 1224


@pytest.mark.parametrize(
    "patch",
    [
        {"truncate": True},
        {"shift": True},
        {"think": True},
        {"stream": True},
        {"options": {"num_ctx": 4096, "num_predict": 1024}},
        {"options": {"num_ctx": 8192, "num_predict": 2048}},
    ],
)
def test_guard_rejects_context_loss_or_wrong_numeric_cap_before_reserve(tmp_path, patch):
    from llm.run_budget_guard import ModelBudgetRefused, RunProviderBudget
    from tests.test_qualified_local_timeout import SCOPE, _store

    store, run_id = _store(tmp_path)
    guard = RunProviderBudget(store, SCOPE, run_id, 8192)
    payload = LocalHttpBrain(CONFIG).prepare_provider_payload(
        [LLMMessage(role="user", content="goal")], CONFIG
    )
    payload.update(patch)
    with pytest.raises(ModelBudgetRefused, match="model_budget_route_unqualified"):
        guard.reserve_local(CONFIG, CONFIG.base_url, payload)
    assert guard.wire_attempts == 0
    assert store.run_provider_budget_status(SCOPE, run_id)["attempt_count"] == 0


def test_guard_refuses_legacy_openai_even_with_valid_context_cap(tmp_path):
    from llm.run_budget_guard import ModelBudgetRefused, RunProviderBudget
    from tests.test_qualified_local_timeout import SCOPE, _store

    store, run_id = _store(tmp_path)
    guard = RunProviderBudget(store, SCOPE, run_id, 8192)
    legacy = replace(CONFIG, base_url="http://127.0.0.1:11439/v1/chat/completions")
    payload = LocalHttpBrain(legacy).prepare_provider_payload(
        [LLMMessage(role="user", content="goal")], legacy
    )
    with pytest.raises(ModelBudgetRefused, match="model_budget_route_unqualified"):
        guard.reserve_local(legacy, legacy.base_url, payload)
    assert guard.wire_attempts == 0
