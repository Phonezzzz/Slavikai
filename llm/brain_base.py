from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator

from llm.cancellation import cancellation_requested
from llm.capabilities import CapabilityEvidence, NativeToolCapability
from llm.stream_model import Done, StreamEvent, stream_events_from_result
from llm.types import LLMResult, ModelConfig, ToolSpec
from shared.models import JSONValue, LLMMessage


def message_content_to_text(value: JSONValue) -> str:
    """Provider message content -> text without fabricating reprs.

    str content passes through; list content (OpenAI parts format)
    joins str parts and dict parts' text fields; anything else
    (None, numbers, dicts) is empty, never str(value) like "None"
    or "[{'type': 'text', ...}]".
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


class Brain(ABC):
    """Абстракция для всех моделей (OpenRouter, xAI, Local)."""

    supports_native_tools: bool = False
    supports_streaming_tools: bool = False

    def can_stream_native_tools(self) -> bool:
        return self.supports_streaming_tools and self.native_tool_capability().allowed

    def native_tool_capability(self) -> NativeToolCapability:
        return NativeToolCapability(
            adapter=CapabilityEvidence(
                state="supported" if self.supports_native_tools else "unsupported",
                source="adapter_declaration",
            ),
            model=CapabilityEvidence(state="unknown", source="not_observed"),
            eligibility="legacy_adapter" if self.supports_native_tools else "unsupported",
        )

    @abstractmethod
    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        """Сгенерировать ответ на основе списка сообщений."""
        raise NotImplementedError

    def generate_for_run(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None,
        tools: list[ToolSpec],
        cancellation_token: asyncio.Event | None,
    ) -> LLMResult:
        return self.generate(messages, config=config, tools=tools)

    def tool_dispatch_guard(self, config: ModelConfig | None) -> Callable[[], None] | None:
        """Return a grant check bound to the provider route of this tool loop, if needed."""
        return None

    def prepare_provider_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, JSONValue] | None:
        """Точное тело запроса, которое этот brain отправит провайдеру.

        Тот же builder используют ``generate``/``generate_stream_events``,
        поэтому замер по этому объекту не расходится с отправленным JSON.
        ``None`` — адаптер не раскрывает тело; замер фиксируется как
        недоступный, а не пересчитывается приблизительной оценкой.
        """
        return None

    def generate_stream_events(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        cancellation_token: asyncio.Event | None = None,
    ) -> Iterator[StreamEvent]:
        """Типизированный fallback для провайдеров без нативного стриминга."""
        if cancellation_requested(cancellation_token):
            yield Done(finish_reason="cancelled")
            return
        if tools is None:
            result = self.generate(messages, config=config)
        else:
            result = self.generate(messages, config=config, tools=tools)
        # Результат завершён и известен (с usage): replay не labelled
        # cancelled, даже если отмена запрошена во время generate.
        yield from stream_events_from_result(result)

    def generate_stream(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        cancellation_token: asyncio.Event | None = None,
    ) -> Iterator[StreamEvent]:
        """Каноническая точка входа в потоковую генерацию."""
        yield from self.generate_stream_events(
            messages,
            config=config,
            tools=tools,
            cancellation_token=cancellation_token,
        )
