from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Callable, Generator, Iterator
from contextlib import closing
from time import monotonic
from typing import Final

import requests

from config.system_prompts import THINKING_PROMPT
from llm.brain_base import Brain
from llm.cancellation import (
    GenerationCancelled,
    cancellation_requested,
    iter_cancellable,
)
from llm.capabilities import CapabilityEvidence, NativeToolCapability, NativeToolQualification
from llm.content_text import message_to_text
from llm.ollama_native import native_messages, native_ollama_route, parse_native_result
from llm.provider_http import post_plain_completion, post_stream_lines, proxies_for_provider_url
from llm.retry import (
    RetryPolicy,
    _classify_request_error,
    reject_redirect,
    request_with_retry,
    response_json_or_unknown,
)
from llm.route_contract import local_wire_instant
from llm.run_budget_guard import ModelBudgetRefused, current_provider_budget
from llm.stream_model import (
    MAX_PENDING_TOOL_CALLS,
    Done,
    StreamEvent,
    SyncResultTooLarge,
    iter_openai_sse_events,
    stream_events_from_result,
    validate_sync_result,
)
from llm.strict_json import loads_strict, response_json_strict
from llm.types import LLMResult, ModelConfig, ToolCall, ToolSpec, is_custom_provider_id
from llm.usage import parse_reported_usage
from shared.models import JSONValue, LLMMessage

DEFAULT_LOCAL_ENDPOINT: Final[str] = "http://localhost:11434/v1/chat/completions"
DEFAULT_TIMEOUT: Final[int] = 30
# Measured coding-size local generation may exceed the old default. Only
# the explicitly qualified connected instant route may borrow this extra time.
QUALIFIED_CONNECTED_TIMEOUT: Final[int] = 90
# Qwen3:8b at ctx8192 actually decoded the 512-token cap in 58.9s.
# One exact native 2048-cap attempt needs room for ~233s under the
# same measured throughput. Never extend another route or Run deadline.
QUALIFIED_NATIVE_2048_TIMEOUT: Final[int] = 270


class ChatResponseError(RuntimeError):
    """Успешный HTTP response не соответствует chat completion protocol."""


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


def _inject_local_system(messages: list[LLMMessage], config: ModelConfig) -> list[LLMMessage]:
    system_messages: list[LLMMessage] = []
    if config.thinking_enabled:
        system_messages.append(LLMMessage(role="system", content=THINKING_PROMPT))
    if config.system_prompt:
        system_messages.append(LLMMessage(role="system", content=config.system_prompt))
    if not system_messages:
        return messages
    return [*system_messages, *messages]


def build_local_request_payload(
    cfg: ModelConfig,
    messages: list[LLMMessage],
    tools: list[ToolSpec] | None,
    *,
    endpoint: str,
    stream: bool = False,
) -> dict[str, JSONValue]:
    """Pure chat JSON builder shared by transport and context admission."""
    if native_ollama_route(cfg, endpoint):
        options: dict[str, JSONValue] = {
            "num_ctx": cfg.context_limit_tokens,
            "num_predict": cfg.max_tokens,
            "temperature": cfg.temperature,
        }
        if cfg.top_p is not None:
            options["top_p"] = cfg.top_p
        native: dict[str, JSONValue] = {
            "model": cfg.model,
            "messages": native_messages(_inject_local_system(messages, cfg)),
            "options": options,
            "stream": False,
            "think": False,
            "truncate": False,
            "shift": False,
        }
        if tools:
            native["tools"] = [_tool_spec_to_provider_dict(tool) for tool in tools]
        return native
    payload: dict[str, JSONValue] = {
        "model": cfg.model,
        "messages": [message.to_provider_dict() for message in _inject_local_system(messages, cfg)],
        "temperature": cfg.temperature,
    }
    if tools:
        payload["tools"] = [_tool_spec_to_provider_dict(tool) for tool in tools]
        payload["tool_choice"] = "auto"
    if cfg.max_tokens is not None:
        payload["max_tokens"] = cfg.max_tokens
    if cfg.top_p is not None:
        payload["top_p"] = cfg.top_p
    wire_instant = local_wire_instant(cfg, endpoint=endpoint)
    if wire_instant is not None:
        payload["reasoning_effort"] = wire_instant
    if stream:
        payload["stream"] = True
        if wire_instant is not None:
            payload["stream_options"] = {"include_usage": True}
    return payload


def _parse_tool_calls(message: dict[str, JSONValue]) -> list[ToolCall]:
    calls_raw = message.get("tool_calls")
    if calls_raw is None:
        return []
    if not isinstance(calls_raw, list):
        raise ChatResponseError("invalid tool_calls")
    if len(calls_raw) > MAX_PENDING_TOOL_CALLS:
        raise ChatResponseError("provider result tool calls exceed limit")
    calls: list[ToolCall] = []
    for index, item in enumerate(calls_raw):
        if not isinstance(item, dict):
            raise ChatResponseError("invalid tool call")
        function_raw = item.get("function")
        if not isinstance(function_raw, dict):
            raise ChatResponseError("invalid tool call")
        name_raw = function_raw.get("name")
        if not isinstance(name_raw, str) or not name_raw.strip():
            raise ChatResponseError("invalid tool call")
        raw_arguments = function_raw.get("arguments")
        arguments = _parse_tool_arguments(raw_arguments)
        call_id_raw = item.get("id")
        call_id = (
            call_id_raw.strip() if isinstance(call_id_raw, str) and call_id_raw.strip() else ""
        )
        calls.append(
            ToolCall(
                id=call_id or f"local-tool-call-{index}",
                name=name_raw.strip(),
                arguments=arguments,
                raw_arguments=raw_arguments if isinstance(raw_arguments, str) else None,
            )
        )
    return calls


def _parse_tool_arguments(value: JSONValue) -> dict[str, JSONValue]:
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    if not isinstance(value, str) or not value.strip():
        raise ChatResponseError("invalid tool arguments")
    try:
        parsed = loads_strict(value)
    except json.JSONDecodeError as exc:
        raise ChatResponseError("invalid tool arguments") from exc
    if not isinstance(parsed, dict):
        raise ChatResponseError("invalid tool arguments")
    return {str(key): item for key, item in parsed.items()}


def _parse_chat_result(data_json: object) -> LLMResult:
    if not isinstance(data_json, dict):
        raise ChatResponseError("Некорректный ответ локального LLM.")
    data: dict[str, JSONValue] = data_json
    choices_raw = data.get("choices")
    if not isinstance(choices_raw, list) or not choices_raw:
        raise ChatResponseError("Пустой ответ локального LLM.")
    first_choice = choices_raw[0]
    if not isinstance(first_choice, dict):
        raise ChatResponseError("Некорректный формат choices.")
    message_raw = first_choice.get("message")
    if not isinstance(message_raw, dict):
        raise ChatResponseError("Некорректный формат message.")
    content = message_to_text(message_raw)
    tool_calls = _parse_tool_calls(message_raw)
    reasoning_raw = message_raw.get("reasoning")
    reasoning = (
        str(reasoning_raw).strip()
        if isinstance(reasoning_raw, str) and reasoning_raw.strip()
        else None
    )

    usage = parse_reported_usage(data.get("usage"), provider="local")
    try:
        validate_sync_result(content, reasoning, tool_calls)
    except SyncResultTooLarge as exc:
        raise ChatResponseError(str(exc)) from exc

    return LLMResult(
        text=content,
        reasoning=reasoning,
        usage=usage,
        raw=data,
        tool_calls=tool_calls,
    )


class LocalHttpBrain(Brain):
    """Клиент для локальных LLM-эндпоинтов совместимых с OpenAI API (Ollama/LM Studio/MSTI)."""

    supports_native_tools = True
    supports_streaming_tools = True

    def __init__(
        self,
        default_config: ModelConfig,
        base_url: str | None = None,
        api_key: str | None = None,
        native_tools: bool = True,
        qualification: NativeToolQualification | None = None,
        api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self.supports_native_tools = native_tools
        self.supports_streaming_tools = native_tools
        self.default_config = default_config
        self._qualification = qualification
        self.base_url = (
            base_url
            or default_config.base_url
            or os.getenv("LOCAL_LLM_URL")
            or DEFAULT_LOCAL_ENDPOINT
        )
        # Bounded credential handle: no raw key stored, no embedded/
        # env refill; the handle re-gates on every provider request.
        self._api_key_provider = api_key_provider
        self.api_key = None if api_key_provider is not None else (api_key or default_config.api_key)
        if (
            self.api_key is None
            and api_key_provider is None
            and not is_custom_provider_id(default_config.provider)
        ):
            self.api_key = os.getenv("LOCAL_LLM_API_KEY")

    def request_binding(self, config: ModelConfig | None = None) -> str:
        cfg = self._resolve_config(config)
        material = [cfg.provider, cfg.model, self.base_url, cfg.base_url, self._build_headers(cfg)]
        return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()

    def native_tool_capability(self) -> NativeToolCapability:
        return self.native_tool_capability_for()

    def can_stream_native_tools(self) -> bool:
        return (
            not native_ollama_route(self.default_config, self.base_url)
            and self.native_tool_capability().allowed
        )

    def native_tool_capability_for(self, config: ModelConfig | None = None) -> NativeToolCapability:
        if self._qualification is not None:
            if self._qualification.valid_for(self.request_binding(config)):
                return NativeToolCapability(
                    adapter=CapabilityEvidence("supported", "adapter_declaration"),
                    model=CapabilityEvidence(self._qualification.state, "inert_protocol_v1"),
                    eligibility=(
                        "qualified" if self._qualification.state == "supported" else "unsupported"
                    ),
                )
        elif self.supports_native_tools:
            return super().native_tool_capability()
        return NativeToolCapability(
            adapter=CapabilityEvidence(state="supported", source="adapter_declaration"),
            model=CapabilityEvidence(state="unknown", source="not_observed"),
            eligibility="unqualified",
        )

    def _resolve_config(self, override: ModelConfig | None) -> ModelConfig:
        if override:
            return override
        return self.default_config

    def _build_headers(self, config: ModelConfig) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        api_key = self._api_key_provider() if self._api_key_provider is not None else self.api_key
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        headers.update(config.extra_headers)
        return headers

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        if tools and not self.native_tool_capability_for(config).allowed:
            raise RuntimeError("native_tools_required")
        cfg = self._resolve_config(config)
        payload = self._build_chat_payload(cfg, messages, tools)
        # Never send the API key through a system proxy for loopback providers.
        proxies = proxies_for_provider_url(self.base_url)

        budget = current_provider_budget()
        attempt: str | None = None

        def send_request() -> requests.Response:
            nonlocal attempt
            # Built per attempt: handle re-gates before each retry. Reserve
            # only immediately before the real transport sends this payload.
            headers = self._build_headers(cfg)
            if budget is not None:
                attempt = budget.reserve_local(cfg, self.base_url, payload)
            try:
                response = requests.post(
                    self.base_url,
                    json=payload,
                    headers=headers,
                    timeout=DEFAULT_TIMEOUT,
                    stream=True,
                    allow_redirects=False,
                    proxies=proxies,
                )
            except requests.RequestException as exc:
                if (
                    budget is not None
                    and attempt is not None
                    and _classify_request_error(exc).dispatch_state == "not_sent"
                ):
                    budget.finish_refused(attempt)
                raise
            if budget is not None and attempt is not None and response.status_code in {425, 429}:
                # Existing retry contract recognizes these admission refusals.
                # Charge full reservation anyway, so retries cannot grow spend.
                try:
                    budget.finish_refused(attempt)
                except Exception:
                    response.close()
                    raise
            reject_redirect(response)
            return response

        native = native_ollama_route(cfg, self.base_url)
        response = request_with_retry(
            send_request,
            provider=cfg.provider,
            policy=RetryPolicy(max_attempts=1) if native else None,
        )
        result = self._parse_result(response_json_or_unknown(response, provider=cfg.provider), cfg)
        if budget is not None and attempt is not None:
            budget.finish_observed(attempt, cfg, result.usage)
        self._check_native_completion(result, cfg)
        return result

    def _parse_result(self, data: object, cfg: ModelConfig) -> LLMResult:
        if native_ollama_route(cfg, self.base_url):
            return parse_native_result(data, cfg)
        return _parse_chat_result(data)

    def _check_native_completion(self, result: LLMResult, cfg: ModelConfig) -> None:
        if (
            native_ollama_route(cfg, self.base_url)
            and result.raw is not None
            and result.raw.get("done_reason") == "length"
        ):
            raise ModelBudgetRefused("model_completion_truncated")

    def _build_chat_payload(
        self,
        cfg: ModelConfig,
        messages: list[LLMMessage],
        tools: list[ToolSpec] | None,
        *,
        stream: bool = False,
    ) -> dict[str, JSONValue]:
        """Единственное место сборки тела chat-запроса.

        Используется и отправкой, и ``prepare_provider_payload`` для замера
        бюджета, поэтому замер не расходится с отправленным JSON.
        """
        return build_local_request_payload(
            cfg, messages, tools, endpoint=self.base_url, stream=stream
        )

    def _uses_sse_stream(self, config: ModelConfig | None) -> bool:
        """Единственное решение о SSE: только квалифицированный endpoint.

        Неqualification означает, что SSE не подтверждён, поэтому stream-chat
        идёт plain completion без поля ``stream``. Это же решение использует
        ``prepare_provider_payload``, поэтому замер совпадает с отправкой.
        """
        if native_ollama_route(self._resolve_config(config), self.base_url):
            return False
        return self.native_tool_capability_for(config).allowed

    def prepare_provider_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, JSONValue] | None:
        cfg = self._resolve_config(config)
        if cfg is None:
            return None
        # Measure-only проба не вызывает credential handle: при
        # qualification точный payload (tools/stream) без проверки
        # binding неизвестен — честный None, а не вызов handle.
        if self._qualification is not None and (tools or stream):
            return None
        if tools and not self.supports_native_tools:
            return None
        effective_stream = stream and self.supports_native_tools
        return self._build_chat_payload(cfg, messages, tools, stream=effective_stream)

    def generate_stream_events(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        cancellation_token: asyncio.Event | None = None,
    ) -> Generator[StreamEvent, None, None]:
        if tools and not self.native_tool_capability_for(config).allowed:
            raise RuntimeError("native_tools_required")
        if not self._uses_sse_stream(config):
            # Unqualified dynamic endpoint: SSE support is not verified, so
            # never claim native streaming. Use a plain (non-SSE) chat
            # completion, cancellable through the standard token, and convert
            # it into stream events.
            yield from self._stream_events_from_plain_completion(
                messages,
                config=config,
                cancellation_token=cancellation_token,
                tools=tools,
            )
            return
        if cancellation_requested(cancellation_token):
            yield from iter_cancellable((), cancellation_token=cancellation_token)
            return
        cfg = self._resolve_config(config)
        headers = self._build_headers(cfg)
        payload = self._build_chat_payload(
            cfg, messages, tools, stream=self._uses_sse_stream(config)
        )

        try:
            with closing(
                post_stream_lines(
                    url=self.base_url,
                    payload=payload,
                    headers=headers,
                    timeout=DEFAULT_TIMEOUT,
                    cancellation_token=cancellation_token,
                )
            ) as lines:
                yield from iter_cancellable(
                    iter_openai_sse_events(lines, provider="local"),
                    cancellation_token=cancellation_token,
                )
        except GenerationCancelled:
            yield Done(finish_reason="cancelled")

    def _stream_events_from_plain_completion(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None,
        cancellation_token: asyncio.Event | None,
        tools: list[ToolSpec] | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream events for dynamic endpoints without verified SSE support.

        Runs a plain (non-streaming) chat completion through the standard
        cancellation token and converts the result into stream events.
        """
        if cancellation_requested(cancellation_token):
            yield Done(finish_reason="cancelled")
            return
        try:
            result = self.generate_cancellable(
                messages, config=config, cancellation_token=cancellation_token, tools=tools
            )
        except GenerationCancelled:
            yield Done(finish_reason="cancelled")
            return
        # Результат завершён и известен (с usage): replay не labelled
        # cancelled, даже если отмена запрошена во время запроса.
        yield from stream_events_from_result(result)

    def generate_for_run(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None,
        tools: list[ToolSpec],
        cancellation_token: asyncio.Event | None,
    ) -> LLMResult:
        # Activate cancellable transport only for the specifically guarded S1
        # run; preserve the existing local/non-connected execution contract.
        if current_provider_budget() is not None and cancellation_token is not None:
            return self.generate_cancellable(messages, config, cancellation_token, tools)
        return self.generate(messages, config=config, tools=tools)

    def generate_cancellable(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None,
        cancellation_token: asyncio.Event | None,
        tools: list[ToolSpec] | None = None,
        max_attempts: int = 3,
    ) -> LLMResult:
        if tools and not self.native_tool_capability_for(config).allowed:
            raise RuntimeError("native_tools_required")
        cfg = self._resolve_config(config)
        if cancellation_token is None:
            return self.generate(messages, config=config, tools=tools)
        payload = self._build_chat_payload(cfg, messages, tools)
        budget = current_provider_budget()
        attempt: str | None = None
        qualified_deadline = (
            budget.expires_at_monotonic
            if budget is not None
            and (
                local_wire_instant(cfg, endpoint=self.base_url) is not None
                or native_ollama_route(cfg, self.base_url)
            )
            else None
        )

        def bounded_timeout() -> int | None:
            if qualified_deadline is None:
                return None
            # aiohttp may round total timeout up to the next second. Leave a
            # whole second of margin within the original monotonic deadline.
            remaining = int(qualified_deadline - monotonic()) - 1
            if remaining < 1:
                raise ModelBudgetRefused("runtime_budget_exhausted")
            ceiling = (
                QUALIFIED_NATIVE_2048_TIMEOUT
                if native_ollama_route(cfg, self.base_url)
                and cfg.context_limit_tokens == 8192
                and cfg.max_tokens == 2048
                else QUALIFIED_CONNECTED_TIMEOUT
            )
            return min(ceiling, remaining)

        def reserve() -> int | None:
            nonlocal attempt
            if budget is None:
                return None
            bounded_timeout()  # refuse too-short deadline before admission
            attempt = budget.reserve_local(cfg, self.base_url, payload)
            try:
                # The durable DB reservation can take time. Recompute just
                # before each wire attempt, including a known-safe retry.
                return bounded_timeout()
            except ModelBudgetRefused:
                # No transport invoked yet; conservatively charge and settle
                # the unused reservation, rather than invent unknown work.
                budget.finish_refused(attempt)
                raise

        def failed(exc: requests.RequestException) -> None:
            if budget is not None and attempt is not None:
                failure = _classify_request_error(exc)
                if failure.dispatch_state == "not_sent" or failure.status_code in {425, 429}:
                    budget.finish_refused(attempt)

        response = post_plain_completion(
            url=self.base_url,
            headers_provider=lambda: self._build_headers(cfg),
            payload=payload,
            provider=cfg.provider,
            timeout=DEFAULT_TIMEOUT,
            cancellation_token=cancellation_token,
            max_attempts=1 if native_ollama_route(cfg, self.base_url) else max_attempts,
            before_attempt=reserve if budget is not None else None,
            attempt_failed=failed if budget is not None else None,
            attempt_deadline=qualified_deadline,
        )
        result = self._parse_result(response_json_strict(response), cfg)
        if budget is not None and attempt is not None:
            budget.finish_observed(attempt, cfg, result.usage)
        self._check_native_completion(result, cfg)
        return result

    def _inject_system(self, messages: list[LLMMessage], config: ModelConfig) -> list[LLMMessage]:
        return _inject_local_system(messages, config)
