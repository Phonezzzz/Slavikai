from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Iterator
from typing import Final

import requests

from llm.brain_base import Brain
from llm.cancellation import (
    bind_cancellation_resource,
    cancellation_requested,
    iter_cancellable,
)
from llm.content_text import message_to_text
from llm.retry import (
    RetryPolicy,
    _classify_request_error,
    reject_redirect,
    request_with_retry,
    response_json_or_unknown,
    stream_events_or_unknown,
)
from llm.route_contract import deepseek_wire_effort
from llm.run_budget_guard import ModelBudgetRefused, current_provider_budget
from llm.stream_model import (
    MAX_PENDING_TOOL_CALLS,
    StreamEvent,
    SyncResultTooLarge,
    iter_bounded_stream_lines,
    iter_openai_sse_events,
    validate_sync_result,
)
from llm.strict_json import loads_strict
from llm.types import LLMResult, ModelConfig, ToolCall, ToolSpec
from llm.usage import parse_reported_usage
from shared.models import JSONValue, LLMMessage

DEEPSEEK_ENDPOINT: Final[str] = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODELS_ENDPOINT: Final[str] = "https://api.deepseek.com/models"
DEFAULT_TIMEOUT: Final[int] = 30


def _parse_tool_arguments(value: JSONValue) -> dict[str, JSONValue]:
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("invalid tool arguments")
    try:
        parsed = loads_strict(value)
    except json.JSONDecodeError as exc:
        raise RuntimeError("invalid tool arguments") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("invalid tool arguments")
    return {str(key): item for key, item in parsed.items()}


def _parse_tool_calls(message: dict[str, JSONValue]) -> list[ToolCall]:
    calls_raw = message.get("tool_calls")
    if calls_raw is None:
        return []
    if not isinstance(calls_raw, list):
        raise RuntimeError("invalid tool_calls")
    if len(calls_raw) > MAX_PENDING_TOOL_CALLS:
        raise RuntimeError("provider result tool calls exceed limit")
    calls: list[ToolCall] = []
    for index, item in enumerate(calls_raw):
        if not isinstance(item, dict):
            raise RuntimeError("invalid tool call")
        function_raw = item.get("function")
        if not isinstance(function_raw, dict):
            raise RuntimeError("invalid tool call")
        name_raw = function_raw.get("name")
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise RuntimeError("invalid tool call")
        raw_arguments = function_raw.get("arguments")
        arguments = _parse_tool_arguments(raw_arguments)
        call_id_raw = item.get("id")
        call_id = (
            call_id_raw.strip() if isinstance(call_id_raw, str) and call_id_raw.strip() else ""
        )
        calls.append(
            ToolCall(
                id=call_id or f"deepseek-tool-call-{index}",
                name=name_raw.strip(),
                arguments=arguments,
                raw_arguments=raw_arguments if isinstance(raw_arguments, str) else None,
            )
        )
    return calls


def _tool_spec_to_provider_dict(tool: ToolSpec) -> dict[str, JSONValue]:
    parameters: dict[str, JSONValue] = tool.parameters_schema or {
        "type": "object",
        "properties": {},
    }
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": parameters,
        },
    }


class DeepSeekBrain(Brain):
    """Прямой клиент DeepSeek API (OpenAI-compatible)."""

    supports_native_tools = True
    supports_streaming_tools = True

    def __init__(
        self,
        api_key: str | None = None,
        default_config: ModelConfig | None = None,
        api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        # With a bounded credential handle the raw key is never
        # stored and the env fallback must not refill it: the
        # handle re-gates delegation on every provider request.
        self._api_key_provider = api_key_provider
        self.api_key = (
            None if api_key_provider is not None else (api_key or os.getenv("DEEPSEEK_API_KEY"))
        )
        self.default_config = default_config

    def _current_api_key(self) -> str | None:
        if self._api_key_provider is not None:
            return self._api_key_provider()
        return self.api_key

    def _resolve_config(self, override: ModelConfig | None) -> ModelConfig:
        if override:
            return override
        if self.default_config:
            return self.default_config
        raise RuntimeError(
            "DeepSeekBrain: нужен ModelConfig (передайте или задайте default_config)."
        )

    def _build_headers(self) -> dict[str, str]:
        api_key = self._current_api_key()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY не задан.")
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    def _inject_system(self, messages: list[LLMMessage], config: ModelConfig) -> list[LLMMessage]:
        system_messages: list[LLMMessage] = []
        if config.system_prompt:
            system_messages.append(LLMMessage(role="system", content=config.system_prompt))
        if not system_messages:
            return messages
        return [*system_messages, *messages]

    def _build_thinking(self, config: ModelConfig) -> dict[str, JSONValue] | None:
        if config.thinking_enabled:
            return {"type": "enabled"}
        return {"type": "disabled"}

    def _build_payload(
        self,
        messages: list[LLMMessage],
        cfg: ModelConfig,
        *,
        tools: list[ToolSpec] | None,
        stream: bool,
    ) -> dict[str, JSONValue]:
        """Единственное место сборки тела запроса DeepSeek.

        Используется и отправкой (``generate``/``generate_stream_events``),
        и ``prepare_provider_payload`` для замера бюджета.
        """
        payload: dict[str, JSONValue] = {
            "model": cfg.model,
            "messages": [
                message.to_provider_dict() for message in self._inject_system(messages, cfg)
            ],
            "temperature": cfg.temperature,
        }
        thinking = self._build_thinking(cfg)
        if thinking is not None:
            payload["thinking"] = thinking
        effort = deepseek_wire_effort(cfg)
        if effort is not None:
            payload["reasoning_effort"] = effort
        if tools:
            payload["tools"] = [_tool_spec_to_provider_dict(tool) for tool in tools]
            payload["tool_choice"] = "auto"
        if cfg.max_tokens is not None:
            payload["max_tokens"] = cfg.max_tokens
        if cfg.top_p is not None:
            payload["top_p"] = cfg.top_p
        if stream:
            payload["stream"] = True
        return payload

    def prepare_provider_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, JSONValue] | None:
        try:
            cfg = self._resolve_config(config)
        except RuntimeError:
            return None
        return self._build_payload(messages, cfg, tools=tools, stream=stream)

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        cfg = self._resolve_config(config)
        payload = self._build_payload(messages, cfg, tools=tools, stream=False)
        budget = current_provider_budget()
        attempt: str | None = None

        def send_request() -> requests.Response:
            nonlocal attempt
            headers = self._build_headers()
            if budget is not None:
                # Durable pre-wire reservation; unqualified route or
                # exhausted budget refuses before any wire attempt.
                attempt = budget.reserve_deepseek(cfg, payload)
            try:
                response = requests.post(
                    DEEPSEEK_ENDPOINT,
                    json=payload,
                    headers=headers,
                    timeout=DEFAULT_TIMEOUT,
                    stream=True,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                if (
                    budget is not None
                    and attempt is not None
                    and _classify_request_error(exc).dispatch_state == "not_sent"
                ):
                    budget.finish_refused(attempt)
                # unknown_sent keeps the reservation outstanding: the
                # outcome is unknown and must never auto-repeat.
                raise
            if budget is not None and attempt is not None and response.status_code in {425, 429}:
                # Admission refusal: charge the full reservation anyway,
                # so a later attempt cannot grow spend past the cap.
                try:
                    budget.finish_refused(attempt)
                except Exception:
                    response.close()
                    raise
            return response

        # Headers inside the retry operation: the credential handle
        # re-gates delegation before every attempt, not just the first.
        # Under a Run budget the qualified route gets exactly one wire
        # attempt: no retry, no fallback to another route.
        response = request_with_retry(
            send_request,
            provider="deepseek",
            policy=RetryPolicy(max_attempts=1) if budget is not None else None,
        )
        data_json = response_json_or_unknown(response, provider="deepseek")
        if not isinstance(data_json, dict):
            raise RuntimeError("Некорректный ответ DeepSeek API.")
        data: dict[str, JSONValue] = data_json
        choices_raw = data.get("choices")
        if not isinstance(choices_raw, list) or not choices_raw:
            raise RuntimeError("Пустой ответ DeepSeek API.")
        first_choice = choices_raw[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("Некорректный формат choices.")
        message_raw = first_choice.get("message")
        if not isinstance(message_raw, dict):
            raise RuntimeError("Некорректный формат message.")
        content = message_to_text(message_raw)
        tool_calls = _parse_tool_calls(message_raw)
        reasoning_raw = message_raw.get("reasoning_content")
        reasoning = (
            str(reasoning_raw).strip()
            if isinstance(reasoning_raw, str) and reasoning_raw.strip()
            else None
        )

        usage = parse_reported_usage(data.get("usage"), provider="deepseek")
        try:
            validate_sync_result(content, reasoning, tool_calls)
        except SyncResultTooLarge as exc:
            raise RuntimeError(str(exc)) from exc
        if budget is not None:
            if attempt is None:
                raise ModelBudgetRefused("model_budget_route_unqualified")
            # Observed usage only; missing/over-limit usage is unknown
            # and leaves the reservation outstanding.
            budget.finish_observed(attempt, cfg, usage)

        return LLMResult(
            text=content,
            reasoning=reasoning,
            usage=usage,
            raw=data,
            tool_calls=tool_calls,
        )

    def generate_stream_events(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        cancellation_token: asyncio.Event | None = None,
    ) -> Iterator[StreamEvent]:
        if cancellation_requested(cancellation_token):
            yield from iter_cancellable((), cancellation_token=cancellation_token)
            return
        if current_provider_budget() is not None:
            # Streaming does not share the strict wire reservation yet;
            # never silently substitute an unbudgeted route.
            raise ModelBudgetRefused("model_budget_stream_unqualified")
        cfg = self._resolve_config(config)
        headers = self._build_headers()
        payload = self._build_payload(messages, cfg, tools=tools, stream=True)

        response = requests.post(
            DEEPSEEK_ENDPOINT,
            json=payload,
            headers=headers,
            timeout=DEFAULT_TIMEOUT,
            stream=True,
            allow_redirects=False,
        )
        with bind_cancellation_resource(cancellation_token, response):
            response.raise_for_status()
            reject_redirect(response)
            yield from iter_cancellable(
                stream_events_or_unknown(
                    iter_openai_sse_events(
                        iter_bounded_stream_lines(response.iter_content(chunk_size=65536)),
                        provider="deepseek",
                    ),
                    provider="deepseek",
                    status_code=response.status_code,
                ),
                cancellation_token=cancellation_token,
            )
