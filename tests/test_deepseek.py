from __future__ import annotations

import json

import pytest
import requests

from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from llm.brain_factory import create_brain
from llm.deepseek_brain import DeepSeekBrain
from llm.stream_model import Done, TextDelta
from llm.types import LLMMessage, ModelConfig, ToolSpec
from shared.models import ToolRequest, ToolResult
from tools.tool_registry import ToolRegistry

DEEPSEEK_CONFIG = ModelConfig(provider="deepseek", model="deepseek-v4-flash")


def test_create_brain_deepseek(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    brain = create_brain(DEEPSEEK_CONFIG)
    assert isinstance(brain, DeepSeekBrain)
    assert brain.api_key == "sk-test"


def test_deepseek_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    brain = DeepSeekBrain(default_config=DEEPSEEK_CONFIG)
    try:
        brain.generate([LLMMessage(role="user", content="test")])
    except RuntimeError as exc:
        assert "deepseek_api_key" in str(exc).lower()
        return
    raise AssertionError("Expected RuntimeError was not raised.")


@pytest.mark.parametrize(
    ("enabled", "requested", "expected"),
    [
        (False, None, None),
        (True, "low", "low"),
        (True, "medium", "high"),
        (True, "max", "max"),
        (False, "high", None),
    ],
)
def test_deepseek_generate_payload(monkeypatch, enabled, requested, expected) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    capture: list[dict] = []

    def fake_post(url, **kwargs):  # noqa: ARG001
        capture.append({"url": url, "json": kwargs.get("json"), "headers": kwargs.get("headers")})

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return {
                    "choices": [
                        {
                            "message": {"content": "OK", "role": "assistant"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                }

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    brain = DeepSeekBrain()
    cfg = ModelConfig(
        provider="deepseek",
        model=DEEPSEEK_CONFIG.model,
        thinking_enabled=enabled,
        reasoning_effort=requested,
        reasoning_summary=True,
    )
    result = brain.generate([LLMMessage(role="user", content="hi")], config=cfg)

    assert result.text == "OK"
    assert result.usage is not None
    assert result.usage.total_tokens == 2
    assert len(capture) == 1
    assert capture[0]["url"] == "https://api.deepseek.com/chat/completions"
    assert capture[0]["headers"]["Authorization"] == "Bearer sk-test"
    assert capture[0]["json"]["model"] == "deepseek-v4-flash"
    assert capture[0]["json"]["temperature"] == 0.7
    assert capture[0]["json"]["thinking"] == {"type": "enabled" if enabled else "disabled"}
    assert capture[0]["json"].get("reasoning_effort") == expected
    assert "reasoning_summary" not in capture[0]["json"]


def test_deepseek_parses_text_reasoning_usage(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    def fake_post(url, **kwargs):  # noqa: ARG001
        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "42",
                                "reasoning_content": "The answer is the meaning of life.",
                                "role": "assistant",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                }

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    brain = DeepSeekBrain()
    cfg = DEEPSEEK_CONFIG
    result = brain.generate([LLMMessage(role="user", content="what is 6*7")], config=cfg)

    assert result.text == "42"
    assert result.reasoning == "The answer is the meaning of life."
    assert result.usage is not None
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.total_tokens == 15


def test_deepseek_parses_native_tool_calls(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    def fake_post(url, **kwargs):  # noqa: ARG001
        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"London"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    tool_spec = ToolSpec(
        name="get_weather",
        description="Get weather for a city",
        parameters_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    brain = DeepSeekBrain()
    result = brain.generate(
        [LLMMessage(role="user", content="weather London")],
        config=DEEPSEEK_CONFIG,
        tools=[tool_spec],
    )

    assert result.text == ""
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == {"city": "London"}


def test_deepseek_streaming(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    chunks = [
        'data: {"choices":[{"delta":{"content":"Hello"},"index":0}]}\n\n',
        'data: {"choices":[{"delta":{"content":" world"},"index":0}]}\n\n',
        "data: [DONE]\n\n",
    ]

    class FakeStreamResponse:
        status_code = 200
        encoding = "utf-8"

        def __init__(self) -> None:
            self._lines = chunks

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, chunk_size: int = 65536):  # noqa: ARG002
            for line in self._lines:
                yield line.encode("utf-8")

    monkeypatch.setattr(requests, "post", lambda *a, **kw: FakeStreamResponse())
    brain = DeepSeekBrain()
    events = list(
        brain.generate_stream_events(
            [LLMMessage(role="user", content="hello")],
            config=DEEPSEEK_CONFIG,
        )
    )
    assert [event.text for event in events if isinstance(event, TextDelta)] == [
        "Hello",
        " world",
    ]
    assert isinstance(events[-1], Done)


def test_deepseek_provider_exposed_in_settings() -> None:
    from server.http.common.ui_settings import (
        API_KEY_SETTINGS_PROVIDERS,
        PROVIDER_API_KEY_ENV,
        SUPPORTED_MODEL_PROVIDERS,
    )

    assert "deepseek" in SUPPORTED_MODEL_PROVIDERS
    assert "deepseek" in API_KEY_SETTINGS_PROVIDERS
    assert PROVIDER_API_KEY_ENV.get("deepseek") == "DEEPSEEK_API_KEY"


def test_deepseek_models_exposed_in_model_picker() -> None:
    from server.http.common.ui_settings import (
        SUPPORTED_MODEL_PROVIDERS,
        _build_model_config,
        _provider_models_endpoint,
    )

    assert "deepseek" in SUPPORTED_MODEL_PROVIDERS
    config = _build_model_config("deepseek", "deepseek-v4-pro")
    assert config.provider == "deepseek"
    assert config.model == "deepseek-v4-pro"
    endpoint = _provider_models_endpoint("deepseek")
    assert endpoint == "https://api.deepseek.com/models"


def test_deepseek_thinking_enabled(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    capture: dict[str, object] = {}

    def fake_post(url, **kwargs):  # noqa: ARG001
        nonlocal capture
        capture["json"] = kwargs.get("json", {})

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return {
                    "choices": [
                        {
                            "message": {"content": "thinking-enabled", "role": "assistant"},
                            "finish_reason": "stop",
                        }
                    ],
                }

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    cfg = ModelConfig(provider="deepseek", model="deepseek-v4-pro", thinking_enabled=True)
    brain = DeepSeekBrain(default_config=cfg)
    result = brain.generate([LLMMessage(role="user", content="think")])
    assert result.text == "thinking-enabled"
    payload = capture.get("json", {})
    assert isinstance(payload, dict)
    assert payload.get("thinking") == {"type": "enabled"}


def test_deepseek_thinking_disabled(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    capture: dict[str, object] = {}

    def fake_post(url, **kwargs):  # noqa: ARG001
        nonlocal capture
        capture["json"] = kwargs.get("json", {})

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                return {
                    "choices": [
                        {
                            "message": {"content": "thinking-disabled", "role": "assistant"},
                            "finish_reason": "stop",
                        }
                    ],
                }

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    cfg = ModelConfig(provider="deepseek", model="deepseek-v4-pro", thinking_enabled=False)
    brain = DeepSeekBrain(default_config=cfg)
    result = brain.generate([LLMMessage(role="user", content="no think")])
    assert result.text == "thinking-disabled"
    payload = capture.get("json", {})
    assert isinstance(payload, dict)
    assert payload.get("thinking") == {"type": "disabled"}


def test_deepseek_thinking_in_stream(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    capture: dict[str, object] = {}

    def fake_post(url, **kwargs):  # noqa: ARG001
        nonlocal capture
        capture["json"] = kwargs.get("json", {})

        class FakeStreamResponse:
            status_code = 200
            encoding = "utf-8"

            def raise_for_status(self) -> None:
                pass

            def iter_content(self, chunk_size: int = 65536):  # noqa: ARG002
                return iter([])

        return FakeStreamResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    cfg = ModelConfig(provider="deepseek", model="deepseek-v4-pro", thinking_enabled=True)
    brain = DeepSeekBrain(default_config=cfg)
    list(brain.generate_stream_events([LLMMessage(role="user", content="think")]))
    payload = capture.get("json", {})
    assert isinstance(payload, dict)
    assert payload.get("thinking") == {"type": "enabled"}
    assert payload.get("stream") is True


class _EchoTool:
    def handle(self, request: ToolRequest) -> ToolResult:
        return ToolResult.success({"echo": json.dumps(request.args)})


def test_deepseek_e2e_tool_loop(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    call_count = [0]
    captured_requests: list[dict] = []

    def fake_post(url, **kwargs):  # noqa: ARG001
        call_count[0] += 1
        captured_requests.append(dict(kwargs.get("json", {})))

        class FakeResponse:
            status_code = 200
            encoding = "utf-8"

            @staticmethod
            def json():
                idx = call_count[0]
                if idx == 1:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "Let me check the weather.",
                                    "reasoning_content": "User asked about weather.",
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_xyz",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": '{"city":"Paris"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                    }
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "Weather in Paris is sunny.",
                                "role": "assistant",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }

            @staticmethod
            def raise_for_status():
                pass

        return FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)

    tool_spec = ToolSpec(
        name="get_weather",
        description="Get weather for a city",
        parameters_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )

    brain = DeepSeekBrain(default_config=DEEPSEEK_CONFIG)
    registry = ToolRegistry()
    registry.register("get_weather", _EchoTool().handle)
    gateway = ToolGateway(registry=registry)
    loop = AgentToolLoop(max_iterations=3)

    result = loop.run(
        brain=brain,
        gateway=gateway,
        messages=[LLMMessage(role="user", content="weather Paris?")],
        tools=[tool_spec],
    )

    assert result.text == "Weather in Paris is sunny."
    assert result.iterations == 2
    assert len(result.tool_calls) == 1
    assert len(captured_requests) == 2

    second_req = captured_requests[1]
    messages = second_req.get("messages")
    assert isinstance(messages, list)
    assert len(messages) >= 2

    assistant_msg = None
    tool_msg = None
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls"):
            assistant_msg = msg
        if isinstance(msg, dict) and msg.get("role") == "tool":
            tool_msg = msg

    assert assistant_msg is not None
    assert assistant_msg.get("reasoning_content") == "User asked about weather."
    tc = assistant_msg["tool_calls"]
    assert isinstance(tc, list)
    assert len(tc) == 1
    assert tc[0]["function"]["name"] == "get_weather"

    assert tool_msg is not None
    assert tool_msg.get("tool_call_id") == "call_xyz"


def test_malformed_tool_arguments_rejected() -> None:
    import pytest

    from llm.deepseek_brain import _parse_tool_calls
    from llm.local_http_brain import ChatResponseError
    from llm.local_http_brain import _parse_tool_calls as local_parse

    bad = {"tool_calls": [{"id": "1", "function": {"name": "write", "arguments": "{bad"}}]}
    with pytest.raises(RuntimeError):
        _parse_tool_calls(bad)  # type: ignore[arg-type]
    with pytest.raises(ChatResponseError):
        local_parse(bad)  # type: ignore[arg-type]


def test_message_content_to_text_no_fabricated_repr() -> None:
    from llm.content_text import message_content_to_text

    assert message_content_to_text("hello") == "hello"
    assert message_content_to_text(None) == ""
    assert message_content_to_text(42) == ""
    assert message_content_to_text({"text": "x"}) == ""
    assert (
        message_content_to_text([{"type": "text", "text": "a"}, "b", {"type": "image_url"}]) == "ab"
    )
