"""Explicit S1 native Ollama route, with no silent context loss.

Ollama v0.32.9 OpenAI compatibility drops truncate/shift options. Native
chat exposes both controls. Only the exact previously qualified local model
family/route is eligible; a URL alone is not model-service attestation.
"""

from __future__ import annotations

import json
from urllib.parse import urlsplit
from uuid import uuid4

from llm.stream_model import MAX_PENDING_TOOL_CALLS, validate_sync_result
from llm.strict_json import loads_strict
from llm.types import LLMResult, LLMUsage, ModelConfig, ToolCall
from shared.models import JSONValue, LLMMessage


class NativeOllamaProtocolError(RuntimeError):
    pass


def native_ollama_route(config: ModelConfig, endpoint: str) -> bool:
    if (
        config.provider != "local"
        or config.model != "qwen3:8b"
        or config.reasoning_effort != "instant"
        or config.thinking_enabled
        or config.context_limit_source != "verified_capability"
        or type(config.context_limit_tokens) is not int
        or type(config.max_tokens) is not int
        or not 1 <= config.max_tokens < config.context_limit_tokens
        or config.base_url != endpoint
    ):
        return False
    try:
        parsed = urlsplit(endpoint)
        return (
            parsed.scheme == "http"
            and parsed.hostname in {"127.0.0.1", "::1"}
            and parsed.port is not None
            and parsed.path == "/api/chat"
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return False


def native_messages(messages: list[LLMMessage]) -> list[JSONValue]:
    result: list[JSONValue] = []
    names: dict[str, str] = {}
    for message in messages:
        if message.responses_items:
            raise NativeOllamaProtocolError("unsupported native history")
        item: dict[str, JSONValue] = {"role": message.role, "content": message.content}
        if message.reasoning_content:
            item["thinking"] = message.reasoning_content
        if message.tool_calls is not None:
            if message.role != "assistant" or len(message.tool_calls) > MAX_PENDING_TOOL_CALLS:
                raise NativeOllamaProtocolError("invalid native assistant history")
            calls: list[JSONValue] = []
            for call in message.tool_calls:
                identity = call.get("id")
                fn = call.get("function")
                if (
                    not isinstance(identity, str)
                    or not identity
                    or identity in names
                    or not isinstance(fn, dict)
                    or not isinstance(fn.get("name"), str)
                    or not fn["name"]
                ):
                    raise NativeOllamaProtocolError("invalid native tool identity")
                name = str(fn["name"])
                args = fn.get("arguments")
                if isinstance(args, str):
                    args = loads_strict(args)
                if not isinstance(args, dict):
                    raise NativeOllamaProtocolError("invalid native tool arguments")
                names[identity] = name
                calls.append({"id": identity, "function": {"name": name, "arguments": args}})
            item["tool_calls"] = calls
        if message.role == "tool":
            identity = message.tool_call_id
            if identity is None or identity not in names:
                raise NativeOllamaProtocolError("unmatched native tool result")
            item["tool_call_id"] = identity
            item["tool_name"] = names.pop(identity)
        elif message.tool_call_id is not None:
            raise NativeOllamaProtocolError("unexpected native tool result identity")
        result.append(item)
    if names:
        raise NativeOllamaProtocolError("missing native tool result")
    return result


def parse_native_result(data: object, config: ModelConfig) -> LLMResult:
    if (
        not isinstance(data, dict)
        or data.get("model") != config.model
        or data.get("done") is not True
    ):
        raise NativeOllamaProtocolError("invalid or incomplete Ollama completion")
    if data.get("done_reason") not in ("stop", "length"):
        raise NativeOllamaProtocolError("unrecognized Ollama completion reason")
    message = data.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise NativeOllamaProtocolError("invalid Ollama assistant message")
    content = message.get("content")
    if not isinstance(content, str) or message.get("thinking") not in (None, ""):
        raise NativeOllamaProtocolError("unexpected Ollama response content or thinking")
    raw_calls = message.get("tool_calls", [])
    if not isinstance(raw_calls, list) or len(raw_calls) > MAX_PENDING_TOOL_CALLS:
        raise NativeOllamaProtocolError("invalid Ollama tool calls")
    calls: list[ToolCall] = []
    # Native IDs are optional. Allocate a unique runtime identity once on
    # receipt; the stored normalized history preserves it for matching results.
    for item in raw_calls:
        fn = item.get("function") if isinstance(item, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise NativeOllamaProtocolError("invalid Ollama tool call name")
        args = fn.get("arguments")
        if not isinstance(args, dict):
            raise NativeOllamaProtocolError("invalid Ollama tool call arguments")
        calls.append(
            ToolCall(
                id=f"ollama-{uuid4().hex}",
                name=fn["name"],
                arguments=args,
                raw_arguments=json.dumps(args, ensure_ascii=False, allow_nan=False),
            )
        )
    prompt, completion = data.get("prompt_eval_count"), data.get("eval_count")
    if type(prompt) is not int or type(completion) is not int or prompt <= 0 or completion < 0:
        raise NativeOllamaProtocolError("unconfirmed Ollama token accounting")
    usage = LLMUsage(prompt, completion, prompt + completion)
    validate_sync_result(content, None, calls)
    return LLMResult(text=content, usage=usage, tool_calls=calls, raw=data)
