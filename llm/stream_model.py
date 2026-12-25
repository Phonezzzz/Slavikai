from __future__ import annotations

import codecs
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Literal

from llm.content_text import message_content_to_text
from llm.strict_json import loads_strict
from llm.types import LLMResult, LLMUsage, ToolCall
from llm.usage import parse_reported_usage
from shared.models import JSONValue, ToolResult

StreamTextMode = Literal["append", "replace"]

# Границы накопления потокового ответа провайдера. Провайдер (включая
# custom/local endpoint) не должен иметь возможности неограниченно
# наращивать память агента одним потоком: размер одного SSE-события,
# число одновременно незавершённых tool calls, накопленные аргументы
# одного вызова и всех вызовов, длина id/name. Нарушение — терминальная
# типизированная ошибка потока, а не молчаливая обрезка: обрезанные
# аргументы фабриковали бы tool call, которого провайдер не отправлял.
MAX_STREAM_EVENT_CHARS = 4 * 1024 * 1024
MAX_PENDING_TOOL_CALLS = 256
MAX_TOOL_ARGUMENTS_CHARS = 4 * 1024 * 1024
MAX_TOTAL_TOOL_ARGUMENTS_CHARS = 16 * 1024 * 1024
MAX_TOTAL_TEXT_CHARS = 16 * 1024 * 1024
MAX_TOOL_IDENTITY_CHARS = 1024
# Суммарный объём сырого потока: без него бесконечные keepalive/
# пустые события никогда не завершают поток (read timeout
# сбрасывается каждым байтом), хотя текст и аргументы ограничены.
MAX_STREAM_TOTAL_CHARS = 64 * 1024 * 1024
# Транспортная граница одной строки: адаптер отклоняет событие
# больше MAX_STREAM_EVENT_CHARS, но только после того, как строка
# материализована. Без границы на накоплении строки провайдер,
# не отправляющий newline, наращивает память до адаптера.
# Запас покрывает префикс "data:" и пробелы вокруг события.
MAX_STREAM_LINE_CHARS = MAX_STREAM_EVENT_CHARS + 4096


class SyncResultTooLarge(Exception):
    """Sync-ответ провайдера превысил семантические границы stream."""


def validate_sync_result(
    text: str,
    reasoning: str | None,
    tool_calls: list[ToolCall],
) -> None:
    """Те же семантические границы, что у stream, для sync-ответа.

    Тело sync-ответа ограничено транспортом (64 MiB), но без этой
    проверки один ответ превращается в десятки тысяч ToolCall или
    текст, который стримом был бы терминально отклонён: контракт не
    должен зависеть от транспорта. Нарушение — ошибка, не обрезка.
    """
    if len(text) + len(reasoning or "") > MAX_TOTAL_TEXT_CHARS:
        raise SyncResultTooLarge("provider result text exceeds limit")
    if len(tool_calls) > MAX_PENDING_TOOL_CALLS:
        raise SyncResultTooLarge("provider result tool calls exceed limit")
    total_arguments = 0
    for call in tool_calls:
        if len(call.id) > MAX_TOOL_IDENTITY_CHARS or len(call.name) > MAX_TOOL_IDENTITY_CHARS:
            raise SyncResultTooLarge("provider tool identity exceeds limit")
        raw = call.raw_arguments
        size = (
            len(raw)
            if raw is not None
            else len(json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":")))
        )
        if size > MAX_TOOL_ARGUMENTS_CHARS:
            raise SyncResultTooLarge("provider tool arguments exceed limit")
        total_arguments += size
        if total_arguments > MAX_TOTAL_TOOL_ARGUMENTS_CHARS:
            raise SyncResultTooLarge("provider tool arguments exceed limit")


class StreamLineTooLong(Exception):
    """Строка потока провайдера превысила транспортную границу."""


def iter_bounded_stream_lines(
    chunks: Iterable[bytes],
    *,
    max_line_chars: int | None = None,
) -> Iterator[str]:
    """Строки из байтовых чанков с границей накопления одной строки.

    В отличие от requests.iter_lines, незавершённая строка не
    накапливается без предела: превышение границы — терминальный
    StreamLineTooLong, а не молчаливая обрезка события.
    """
    cap = MAX_STREAM_LINE_CHARS if max_line_chars is None else max_line_chars
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    for chunk in chunks:
        if not chunk:
            continue
        text = pending + decoder.decode(chunk)
        # SSE framing: CRLF, LF и одиночный CR — терминаторы строки.
        # CR на границе чанка откладывается: он может быть первой
        # половиной CRLF, а cap не должен считать его содержимым.
        suffix = "\r" if text.endswith("\r") else ""
        if suffix:
            text = text[:-1]
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        pending = lines.pop() + suffix
        for line in lines:
            if len(line) > cap:
                raise StreamLineTooLong
            yield line
        if len(pending) - len(suffix) > cap:
            raise StreamLineTooLong
    pending += decoder.decode(b"", final=True)
    if pending:
        line = pending.removesuffix("\r")
        if len(line) > cap:
            raise StreamLineTooLong
        yield line


class _StreamLimitExceeded(Exception):
    """Поток провайдера превысил границу накопления адаптера."""


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Базовый тип всех событий потока LLM."""


@dataclass(frozen=True, slots=True)
class TextDelta(StreamEvent):
    text: str
    mode: StreamTextMode = "append"
    meta: dict[str, JSONValue] | None = None


@dataclass(frozen=True, slots=True)
class ToolCallStarted(StreamEvent):
    call_id: str
    name: str
    index: int


@dataclass(frozen=True, slots=True)
class ToolCallArgumentsDelta(StreamEvent):
    call_id: str
    delta: str
    index: int


@dataclass(frozen=True, slots=True)
class ToolCallCompleted(StreamEvent):
    call: ToolCall
    result: ToolResult | None = None


@dataclass(frozen=True, slots=True)
class Usage(StreamEvent):
    usage: LLMUsage


@dataclass(frozen=True, slots=True)
class Error(StreamEvent):
    message: str
    code: str = "stream_error"
    # Typed provider classification (llm/route_contract
    # TypedProviderError.to_ui_dict) when the producer proved it;
    # None means unclassified -- consumers must not invent a code
    # from the message or the raw provider code.
    typed_error: dict[str, JSONValue] | None = None


@dataclass(frozen=True, slots=True)
class Done(StreamEvent):
    finish_reason: str | None = None
    responses_items: tuple[dict[str, JSONValue], ...] = field(default=(), repr=False)


@dataclass(slots=True)
class _PendingToolCall:
    index: int
    call_id: str = ""
    name: str = ""
    raw_arguments: str = ""
    started: bool = False
    completed: bool = False

    def resolved_id(self) -> str:
        return self.call_id or f"tool-call-{self.index}"


class OpenAIStreamEventAdapter:
    """Преобразует OpenAI-совместимый поток в типизированные события."""

    def __init__(
        self, *, text_mode: StreamTextMode = "append", provider: str | None = None
    ) -> None:
        self.text_mode = text_mode
        self.provider = provider
        self._pending_calls: dict[int, _PendingToolCall] = {}
        self._total_arguments_chars = 0
        self._total_text_chars = 0
        self._finish_reason: str | None = None
        self._terminal_error = False

    def feed(self, payload: dict[str, JSONValue]) -> list[StreamEvent]:
        if self._terminal_error:
            return []
        provider_error = _provider_error(payload)
        if provider_error is not None:
            self._terminal_error = True
            return [Error(message=provider_error, code="provider_stream_error")]

        events: list[StreamEvent] = []
        choices_raw = payload.get("choices")
        try:
            if isinstance(choices_raw, list):
                for choice in choices_raw:
                    if not isinstance(choice, dict):
                        continue
                    delta_raw = choice.get("delta")
                    if isinstance(delta_raw, dict):
                        text = message_content_to_text(delta_raw.get("content"))
                        if not text:
                            refusal_raw = delta_raw.get("refusal")
                            text = refusal_raw if isinstance(refusal_raw, str) else ""
                        if text:
                            # append: downstream накапливает сумму; replace:
                            # событие — полный текст, суммирование дало бы
                            # false-positive, достаточно границы одного текста.
                            if self.text_mode == "append":
                                if self._total_text_chars + len(text) > MAX_TOTAL_TEXT_CHARS:
                                    raise _StreamLimitExceeded
                                self._total_text_chars += len(text)
                            elif len(text) > MAX_TOTAL_TEXT_CHARS:
                                raise _StreamLimitExceeded
                            events.append(TextDelta(text=text, mode=self.text_mode))
                        tool_calls_raw = delta_raw.get("tool_calls")
                        if isinstance(tool_calls_raw, list):
                            self._feed_tool_calls(tool_calls_raw, events)
                    finish_reason_raw = choice.get("finish_reason")
                    if isinstance(finish_reason_raw, str) and finish_reason_raw:
                        self._finish_reason = finish_reason_raw
        except _StreamLimitExceeded:
            self._terminal_error = True
            events.append(
                Error(
                    message="Поток провайдера превысил границу накопления ответа.",
                    code="stream_limit_exceeded",
                )
            )
            return events

        usage = parse_reported_usage(payload.get("usage"), provider=self.provider)
        if usage is not None:
            events.append(Usage(usage=usage))
        return events

    @property
    def completed(self) -> bool:
        """Провайдер заявил завершение: finish_reason или terminal error."""
        return self._terminal_error or self._finish_reason is not None

    def finish(self, *, incomplete: bool = False) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if incomplete and not self.completed:
            # EOF без [DONE] и без finish_reason: поток оборвался,
            # исход неизвестен — не маскируем это завершённым Done.
            self._terminal_error = True
            events.append(
                Error(
                    message="Поток провайдера завершился без terminal-события.",
                    code="stream_incomplete",
                )
            )
        if not self._terminal_error:
            for index in sorted(self._pending_calls):
                pending = self._pending_calls[index]
                if pending.completed:
                    continue
                if not pending.name:
                    events.append(
                        Error(
                            message=(
                                f"У вызова инструмента {pending.resolved_id()} "
                                "отсутствует имя функции."
                            ),
                            code="invalid_tool_call",
                        )
                    )
                    self._terminal_error = True
                    break
                if not pending.started:
                    events.append(
                        ToolCallStarted(
                            call_id=pending.resolved_id(),
                            name=pending.name,
                            index=pending.index,
                        )
                    )
                    pending.started = True
                try:
                    arguments = _parse_tool_arguments(pending.raw_arguments)
                except ValueError as exc:
                    events.append(Error(message=str(exc), code="invalid_tool_arguments"))
                    self._terminal_error = True
                    break
                pending.completed = True
                events.append(
                    ToolCallCompleted(
                        call=ToolCall(
                            id=pending.resolved_id(),
                            name=pending.name,
                            arguments=arguments,
                            raw_arguments=pending.raw_arguments or None,
                        )
                    )
                )
        events.append(Done(finish_reason="error" if self._terminal_error else self._finish_reason))
        return events

    def _feed_tool_calls(self, tool_calls: list[JSONValue], events: list[StreamEvent]) -> None:
        for fallback_index, item in enumerate(tool_calls):
            if not isinstance(item, dict):
                continue
            index_raw = item.get("index")
            index = index_raw if type(index_raw) is int and index_raw >= 0 else fallback_index
            pending = self._pending_calls.get(index)
            if pending is None:
                if len(self._pending_calls) >= MAX_PENDING_TOOL_CALLS:
                    raise _StreamLimitExceeded
                pending = _PendingToolCall(index=index)
                self._pending_calls[index] = pending
            call_id_raw = item.get("id")
            if isinstance(call_id_raw, str) and call_id_raw:
                merged_id = _merge_stream_fragment(pending.call_id, call_id_raw)
                if len(merged_id) > MAX_TOOL_IDENTITY_CHARS:
                    raise _StreamLimitExceeded
                pending.call_id = merged_id
            function_raw = item.get("function")
            if not isinstance(function_raw, dict):
                continue
            name_raw = function_raw.get("name")
            if isinstance(name_raw, str) and name_raw:
                merged_name = _merge_stream_fragment(pending.name, name_raw)
                if len(merged_name) > MAX_TOOL_IDENTITY_CHARS:
                    raise _StreamLimitExceeded
                pending.name = merged_name
            if pending.name and not pending.started:
                events.append(
                    ToolCallStarted(
                        call_id=pending.resolved_id(),
                        name=pending.name,
                        index=pending.index,
                    )
                )
                pending.started = True
            arguments_raw = function_raw.get("arguments")
            if isinstance(arguments_raw, str) and arguments_raw:
                if (
                    len(pending.raw_arguments) + len(arguments_raw) > MAX_TOOL_ARGUMENTS_CHARS
                    or self._total_arguments_chars + len(arguments_raw)
                    > MAX_TOTAL_TOOL_ARGUMENTS_CHARS
                ):
                    raise _StreamLimitExceeded
                pending.raw_arguments += arguments_raw
                self._total_arguments_chars += len(arguments_raw)
                events.append(
                    ToolCallArgumentsDelta(
                        call_id=pending.resolved_id(),
                        delta=arguments_raw,
                        index=pending.index,
                    )
                )


def iter_openai_sse_events(
    raw_lines: Iterable[str | bytes],
    *,
    text_mode: StreamTextMode = "append",
    provider: str | None = None,
) -> Iterator[StreamEvent]:
    adapter = OpenAIStreamEventAdapter(text_mode=text_mode, provider=provider)
    try:
        yield from _iter_sse_events(adapter, raw_lines)
    except StreamLineTooLong:
        yield Error(
            message="Строка потока провайдера превышает допустимый размер.",
            code="stream_limit_exceeded",
        )
        yield Done(finish_reason="error")


def _iter_sse_events(
    adapter: OpenAIStreamEventAdapter,
    raw_lines: Iterable[str | bytes],
) -> Iterator[StreamEvent]:
    total_chars = 0
    for raw_line in raw_lines:
        line = (
            raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        )
        total_chars += len(line)
        if total_chars > MAX_STREAM_TOTAL_CHARS:
            yield Error(
                message="Поток провайдера превысил границу суммарного объёма.",
                code="stream_limit_exceeded",
            )
            yield Done(finish_reason="error")
            return
        normalized = line.strip()
        if len(normalized) > MAX_STREAM_EVENT_CHARS + 64:
            yield Error(
                message="Событие потока провайдера превышает допустимый размер.",
                code="stream_limit_exceeded",
            )
            yield Done(finish_reason="error")
            return
        if not normalized or normalized.startswith(":") or not normalized.startswith("data:"):
            continue
        data_part = normalized.removeprefix("data:").strip()
        if not data_part:
            continue
        if len(data_part) > MAX_STREAM_EVENT_CHARS:
            yield Error(
                message="Событие потока провайдера превышает допустимый размер.",
                code="stream_limit_exceeded",
            )
            yield Done(finish_reason="error")
            return
        if data_part == "[DONE]":
            yield from adapter.finish()
            return
        try:
            parsed_json = loads_strict(data_part)
        except json.JSONDecodeError as exc:
            yield Error(
                message=f"Некорректный JSON в потоке: {exc.msg}",
                code="invalid_stream_json",
            )
            yield Done(finish_reason="error")
            return
        if not isinstance(parsed_json, dict):
            yield Error(
                message="Событие потока должно быть JSON-объектом.",
                code="invalid_stream_payload",
            )
            yield Done(finish_reason="error")
            return
        payload: dict[str, JSONValue] = parsed_json
        events = adapter.feed(payload)
        yield from events
        if any(isinstance(event, Error) for event in events):
            yield from adapter.finish()
            return
    yield from adapter.finish(incomplete=True)


def stream_events_from_result(
    result: LLMResult,
    *,
    chunk_size: int = 80,
) -> Iterator[StreamEvent]:
    normalized_chunk_size = max(1, chunk_size)
    for index in range(0, len(result.text), normalized_chunk_size):
        yield TextDelta(text=result.text[index : index + normalized_chunk_size])
    for index, call in enumerate(result.tool_calls):
        yield ToolCallStarted(call_id=call.id, name=call.name, index=index)
        raw_arguments = call.raw_arguments
        if raw_arguments is None:
            raw_arguments = json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":"))
        if raw_arguments:
            yield ToolCallArgumentsDelta(call_id=call.id, delta=raw_arguments, index=index)
        yield ToolCallCompleted(call=call)
    if result.usage is not None:
        yield Usage(usage=result.usage)
    yield Done()


def _provider_error(payload: dict[str, JSONValue]) -> str | None:
    error_raw = payload.get("error")
    if isinstance(error_raw, str) and error_raw.strip():
        return error_raw.strip()
    if not isinstance(error_raw, dict):
        return None
    message_raw = error_raw.get("message")
    if isinstance(message_raw, str) and message_raw.strip():
        return message_raw.strip()
    return json.dumps(error_raw, ensure_ascii=False, sort_keys=True)


def _parse_tool_arguments(raw_arguments: str) -> dict[str, JSONValue]:
    if not raw_arguments.strip():
        return {}
    try:
        parsed_json = loads_strict(raw_arguments)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Некорректные JSON-аргументы потокового вызова инструмента: {exc.msg}"
        ) from exc
    if not isinstance(parsed_json, dict):
        raise ValueError("Аргументы потокового вызова инструмента должны быть JSON-объектом.")
    return {str(key): value for key, value in parsed_json.items()}


def _merge_stream_fragment(current: str, fragment: str) -> str:
    if not current:
        return fragment
    if fragment == current:
        return current
    return f"{current}{fragment}"
