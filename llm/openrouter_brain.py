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
    SyncResultTooLarge,
    iter_bounded_stream_lines,
    iter_openai_sse_events,
    validate_sync_result,
)
from llm.types import LLMResult, ModelConfig, ToolSpec
from llm.usage import parse_reported_usage
from shared.models import JSONValue, LLMMessage

OPENROUTER_ENDPOINT: Final[str] = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TIMEOUT: Final[int] = 30


class OpenRouterBrain(Brain):
    """Клиент OpenRouter, совместимый с интерфейсом Brain."""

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
            None if api_key_provider is not None else (api_key or os.getenv("OPENROUTER_API_KEY"))
        )
        self.default_config = default_config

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
            raise RuntimeError("Не задан OpenRouter API key (env OPENROUTER_API_KEY).")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers.update(config.extra_headers)
        return headers

    def _build_payload(
        self, messages: list[LLMMessage], cfg: ModelConfig, *, stream: bool
    ) -> dict[str, JSONValue]:
        """Единственное место сборки тела запроса OpenRouter.

        Используется отправкой и ``prepare_provider_payload``; credential
        handle здесь не вызывается, сети нет.
        """
        payload: dict[str, JSONValue] = {
            "model": cfg.model,
            "messages": [
                message.to_provider_dict() for message in self._inject_system(messages, cfg)
            ],
            "temperature": cfg.temperature,
        }
        if stream:
            payload["stream"] = True
        if cfg.max_tokens is not None:
            payload["max_tokens"] = cfg.max_tokens
        if cfg.top_p is not None:
            payload["top_p"] = cfg.top_p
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
            raise RuntimeError(
                "OpenRouter provider is debug-only and does not support native tools."
            )
        cfg = self._resolve_config(config)
        payload = self._build_payload(messages, cfg, stream=False)

        response = request_with_retry(
            lambda: requests.post(
                OPENROUTER_ENDPOINT,
                json=payload,
                headers=self._build_headers(cfg),
                timeout=DEFAULT_TIMEOUT,
                stream=True,
                allow_redirects=False,
            ),
            provider="openrouter",
        )
        data_json = response_json_or_unknown(response, provider="openrouter")
        if not isinstance(data_json, dict):
            raise RuntimeError("Некорректный ответ OpenRouter.")
        data: dict[str, JSONValue] = data_json
        choices_raw = data.get("choices")
        if not isinstance(choices_raw, list) or not choices_raw:
            raise RuntimeError("Пустой или некорректный ответ OpenRouter.")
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

        usage = parse_reported_usage(data.get("usage"), provider="openrouter")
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
            raise RuntimeError(
                "OpenRouter provider is debug-only and does not support native tools."
            )
        cfg = self._resolve_config(config)
        headers = self._build_headers(cfg)
        payload = self._build_payload(messages, cfg, stream=True)

        response = requests.post(
            OPENROUTER_ENDPOINT,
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
                        provider="openrouter",
                    ),
                    provider="openrouter",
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
