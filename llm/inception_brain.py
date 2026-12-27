from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Iterator
from typing import Final

import requests

from config.system_prompts import THINKING_PROMPT
from llm.brain_base import Brain
from llm.cancellation import (
    bind_cancellation_resource,
    cancellation_requested,
    iter_cancellable,
)
from llm.content_text import message_to_text
from llm.retry import (
    reject_redirect,
    request_with_retry,
    response_json_or_unknown,
    stream_events_or_unknown,
)
from llm.stream_model import (
    StreamEvent,
    StreamTextMode,
    SyncResultTooLarge,
    iter_bounded_stream_lines,
    iter_openai_sse_events,
    validate_sync_result,
)
from llm.types import (
    LLMResult,
    ModelConfig,
    ToolSpec,
)
from llm.usage import parse_reported_usage
from shared.models import JSONValue, LLMMessage

DEFAULT_API_BASE: Final[str] = "https://api.inceptionlabs.ai/v1"
DEFAULT_TIMEOUT: Final[int] = 30


def _build_completions_endpoint(base_url: str) -> str:
    normalized = base_url.strip()
    if not normalized:
        normalized = DEFAULT_API_BASE
    if normalized.endswith("/chat/completions"):
        return normalized
    return f"{normalized.rstrip('/')}/chat/completions"


class InceptionBrain(Brain):
    """Клиент Inception (OpenAI-compatible chat completions)."""

    def __init__(
        self,
        api_key: str | None,
        default_config: ModelConfig,
        api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        # Bounded credential handle: raw key never stored, env
        # fallback must not refill it; handle re-gates per request.
        self._api_key_provider = api_key_provider
        self.api_key = (
            None if api_key_provider is not None else (api_key or os.getenv("INCEPTION_API_KEY"))
        )
        self.default_config = default_config
        configured_base = (
            default_config.base_url or os.getenv("INCEPTION_API_URL") or DEFAULT_API_BASE
        )
        self.base_url = _build_completions_endpoint(configured_base)

    def _current_api_key(self) -> str | None:
        if self._api_key_provider is not None:
            return self._api_key_provider()
        return self.api_key

    def _resolve_config(self, override: ModelConfig | None) -> ModelConfig:
        if override:
            return override
        return self.default_config

    def _build_headers(self, config: ModelConfig) -> dict[str, str]:
        api_key = self._current_api_key()
        if not api_key:
            raise RuntimeError("Не задан Inception API key (env INCEPTION_API_KEY).")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers.update(config.extra_headers)
        return headers

    def _build_reasoning_payload(self, config: ModelConfig) -> dict[str, JSONValue]:
        effort = (
            config.reasoning_effort
            if config.reasoning_effort in ("low", "medium", "high")
            else "instant"
        )
        summary = True if config.reasoning_summary is None else bool(config.reasoning_summary)
        summary_wait = (
            False if config.reasoning_summary_wait is None else bool(config.reasoning_summary_wait)
        )
        return {
            "reasoning_effort": effort,
            "reasoning_summary": summary,
            "reasoning_summary_wait": summary_wait,
        }

    def _build_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig,
        *,
        stream: bool,
    ) -> dict[str, JSONValue]:
        payload: dict[str, JSONValue] = {
            "model": config.model,
            "messages": [
                message.to_provider_dict() for message in self._inject_system(messages, config)
            ],
            "temperature": config.temperature,
            "stream": stream,
            **self._build_reasoning_payload(config),
        }
        if config.max_tokens is not None:
            payload["max_tokens"] = config.max_tokens
        if config.top_p is not None:
            payload["top_p"] = config.top_p
        if config.diffusing is not None:
            payload["diffusing"] = bool(config.diffusing)
        return payload

    def prepare_provider_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, JSONValue] | None:
        if tools:
            return None
        return self._build_payload(messages, self._resolve_config(config), stream=stream)

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        if tools:
            raise RuntimeError("Inception provider does not support native tools.")
        cfg = self._resolve_config(config)
        payload = self._build_payload(messages, cfg, stream=False)
        response = request_with_retry(
            lambda: requests.post(
                self.base_url,
                json=payload,
                headers=self._build_headers(cfg),
                timeout=DEFAULT_TIMEOUT,
                stream=True,
                allow_redirects=False,
            ),
            provider="inception",
        )
        data_json = response_json_or_unknown(response, provider="inception")
        if not isinstance(data_json, dict):
            raise RuntimeError("Некорректный ответ Inception.")
        data: dict[str, JSONValue] = data_json
        choices_raw = data.get("choices")
        if not isinstance(choices_raw, list) or not choices_raw:
            raise RuntimeError("Пустой или некорректный ответ Inception.")
        first_choice = choices_raw[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("Некорректный формат choices.")
        message_raw = first_choice.get("message")
        if not isinstance(message_raw, dict):
            raise RuntimeError("Некорректный формат message.")
        content = message_to_text(message_raw)
        reasoning_raw = message_raw.get("reasoning")
        reasoning = (
            str(reasoning_raw).strip()
            if isinstance(reasoning_raw, str) and reasoning_raw.strip()
            else None
        )

        usage = parse_reported_usage(data.get("usage"), provider="inception")
        try:
            validate_sync_result(content, reasoning, [])
        except SyncResultTooLarge as exc:
            raise RuntimeError(str(exc)) from exc

        return LLMResult(text=content, reasoning=reasoning, usage=usage, raw=data)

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
        if tools:
            raise RuntimeError("Inception provider does not support native tools.")
        cfg = self._resolve_config(config)
        headers = self._build_headers(cfg)
        payload = self._build_payload(messages, cfg, stream=True)
        stream_mode: StreamTextMode = "replace" if cfg.diffusing else "append"
        response = requests.post(
            self.base_url,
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
                        text_mode=stream_mode,
                        provider="inception",
                    ),
                    provider="inception",
                    status_code=response.status_code,
                ),
                cancellation_token=cancellation_token,
            )

    def _inject_system(self, messages: list[LLMMessage], config: ModelConfig) -> list[LLMMessage]:
        system_messages: list[LLMMessage] = []
        if config.thinking_enabled:
            system_messages.append(LLMMessage(role="system", content=THINKING_PROMPT))
        if config.system_prompt:
            system_messages.append(LLMMessage(role="system", content=config.system_prompt))
        if not system_messages:
            return messages
        return [*system_messages, *messages]
