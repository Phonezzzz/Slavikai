"""Стабильность cache prefix prompt assembly (Intelligence Engine, Slice 6).

Чистое измерение и конструкция на фикстурах; в runtime НЕ подключено и
порядок сборки prompt не меняет. Включение требует transform-seam от
Execution и capability-gate провайдера (Slice 3: cache control нигде не
отправляется, поддержка live не проверена).

Фактический порядок сборки сегодня (по коду):
1. Brain инжектит system prompt модели в начало (``_inject_system``;
   OpenRouter добавляет ещё THINKING_PROMPT перед ним).
2. ``core/agent_memory.py::_build_context_messages`` prepend-ит ОДНО
   system-сообщение со слотами памяти, склеенными ``"\\n\\n"``, в фиксированном
   кодом порядке: pinned_atoms, session_summary, legacy_notes, feedback,
   prefs, canonical_memory, vectors_code, vectors_docs, workspace_file.
3. История клиента (response preferences вставляются user-сообщением перед
   последним сообщением).
4. Policy/web-search system добавляется в КОНЕЦ списка
   (``_prepare_web_search_context``).
5. Tool schemas уходят отдельным полем payload в порядке вызывающей
   стороны — сортировки в runtime нет.

Что ломает стабильность префикса между ходами:
- слоты стоят ПЕРЕД историей, а canonical_memory/vectors зависят от
  запроса, legacy_notes/feedback/workspace_file меняются между ходами:
  любое изменение раннего слота сдвигает весь последующий префикс,
  включая неизменную историю;
- пустой слот просто отсутствует, поэтому набор слотов (и длина префикса)
  плавает;
- timestamps/даты внутри слотов меняются даже при том же смысле;
- порядок tool schemas не зафиксирован сортировкой: перестановка тех же
  схем ломает префикс так же, как изменение текста.

Единица измерения — CHARS, не токены (как Slice 1, DOT P2): это оценка
общего префикса для диагностики, не token admission и не гарантия
cache hit у провайдера (токенизация и границы cache-блоков провайдерские).
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from llm.types import ToolSpec
from shared.models import JSONValue

SegmentKind = Literal["system", "memory_slot", "history", "tool_schemas", "policy", "other"]
DivergenceCause = Literal[
    "identical",
    "append_only",
    "truncated",
    "segment_changed",
    "segment_added",
    "segment_removed",
    "segment_reordered",
    "tool_order_changed",
]

_KINDS = {"system", "memory_slot", "history", "tool_schemas", "policy", "other"}

#: Маркеры volatile-контента: ISO timestamp / дата. Их присутствие в
#: изменившемся сегменте — подсказка причины, не доказательство.
_VOLATILE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso_timestamp", re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")),
    ("iso_date", re.compile(r"\d{4}-\d{2}-\d{2}")),
)


@dataclass(frozen=True)
class PrefixSegment:
    """Один сегмент префикса в порядке отправки.

    ``stable`` — декларация вызывающей стороны: сегмент не должен меняться
    между ходами (system prompt, фиксированные policy, tool schemas).
    Модуль декларацию не проверяет по смыслу, только использует для
    разделения stable/volatile в конструкторе.
    """

    name: str
    kind: SegmentKind
    text: str
    stable: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("PrefixSegment.name должен быть непустым")
        if self.kind not in _KINDS:
            raise ValueError(f"PrefixSegment.kind недопустим: {self.kind!r}")


@dataclass(frozen=True)
class PrefixSnapshot:
    """Снимок префикса одного запроса: сегменты в порядке отправки."""

    segments: tuple[PrefixSegment, ...]

    @property
    def text(self) -> str:
        return "".join(segment.text for segment in self.segments)

    @property
    def total_chars(self) -> int:
        return sum(len(segment.text) for segment in self.segments)


@dataclass(frozen=True)
class PrefixStabilityReport:
    """Сравнение двух последовательных запросов. Только данные, chars."""

    common_prefix_chars: int
    previous_total_chars: int
    current_total_chars: int
    cause: DivergenceCause
    divergence_segment: str | None
    divergence_kind: SegmentKind | None
    volatile_markers: tuple[str, ...] = ()
    unit: Literal["chars"] = "chars"

    @property
    def current_reuse_ratio(self) -> float:
        """Доля текущего префикса, совпадающая с предыдущим (0..1)."""
        if self.current_total_chars == 0:
            return 1.0
        return self.common_prefix_chars / self.current_total_chars


def serialize_tool_schemas(
    tools: Sequence[ToolSpec] | None,
    *,
    sort_by_name: bool = False,
) -> str:
    """Детерминированная сериализация tool schemas для префикса.

    Форма — та же OpenAI-function обёртка, что в ``llm/prompt_budget.py``;
    ключи сортируются (``sort_keys=True``), чтобы порядок ключей в
    parameters_schema не ломал префикс. Порядок самих схем по умолчанию
    сохраняется как у вызывающей стороны (так сегодня уходит в runtime —
    перестановка видна в измерении); ``sort_by_name=True`` — канонический
    порядок конструктора стабильного префикса.
    """
    if not tools:
        return ""
    ordered = sorted(tools, key=lambda tool: tool.name) if sort_by_name else list(tools)
    parts: list[str] = []
    for tool in ordered:
        parameters: dict[str, JSONValue] = tool.parameters_schema or {
            "type": "object",
            "properties": {},
        }
        payload: dict[str, JSONValue] = {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": parameters,
            },
        }
        parts.append(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def tool_schemas_segment(
    tools: Sequence[ToolSpec] | None,
    *,
    sort_by_name: bool = False,
) -> PrefixSegment:
    return PrefixSegment(
        name="tool_schemas",
        kind="tool_schemas",
        text=serialize_tool_schemas(tools, sort_by_name=sort_by_name),
        stable=True,
    )


def find_volatile_markers(text: str) -> tuple[str, ...]:
    """Имена volatile-паттернов (timestamps/даты), найденных в тексте."""
    found: list[str] = []
    for name, pattern in _VOLATILE_PATTERNS:
        if pattern.search(text):
            found.append(name)
            if name == "iso_timestamp":
                break  # timestamp уже включает дату, не дублируем
    return tuple(found)


def compare_prefixes(
    previous: PrefixSnapshot,
    current: PrefixSnapshot,
) -> PrefixStabilityReport:
    """Общий префикс двух запросов в chars + классификация расхождения."""
    prev_text = previous.text
    curr_text = current.text
    common = 0
    for prev_char, curr_char in zip(prev_text, curr_text, strict=False):
        if prev_char != curr_char:
            break
        common += 1

    def report(
        cause: DivergenceCause,
        divergence_segment: str | None = None,
        divergence_kind: SegmentKind | None = None,
        volatile_markers: tuple[str, ...] = (),
    ) -> PrefixStabilityReport:
        return PrefixStabilityReport(
            common_prefix_chars=common,
            previous_total_chars=previous.total_chars,
            current_total_chars=current.total_chars,
            cause=cause,
            divergence_segment=divergence_segment,
            divergence_kind=divergence_kind,
            volatile_markers=volatile_markers,
        )

    if prev_text == curr_text:
        return report("identical")
    if curr_text.startswith(prev_text):
        return report("append_only")
    if prev_text.startswith(curr_text):
        return report("truncated")

    prev_names = [segment.name for segment in previous.segments]
    curr_names = [segment.name for segment in current.segments]
    index = _first_diverging_segment(previous, current)
    segment = current.segments[index] if index < len(current.segments) else None
    prev_segment = previous.segments[index] if index < len(previous.segments) else None
    markers: tuple[str, ...] = ()
    for candidate in (prev_segment, segment):
        if candidate is not None:
            markers = find_volatile_markers(candidate.text)
            if markers:
                break

    # Структурное изменение списка сегментов определяется раньше
    # специального сравнения tool schemas: иначе удаление слота перед
    # tool_schemas сравнивало бы текст слота со схемами по индексу.
    cause: DivergenceCause
    if sorted(prev_names) == sorted(curr_names) and prev_names != curr_names:
        cause = "segment_reordered"
    elif segment is not None and segment.name not in prev_names:
        cause = "segment_added"
    elif prev_segment is not None and prev_segment.name not in curr_names:
        cause = "segment_removed"
    elif (
        segment is not None
        and prev_segment is not None
        and segment.kind == "tool_schemas"
        and prev_segment.kind == "tool_schemas"
        and segment.name == prev_segment.name
    ):
        prev_tools = set(prev_segment.text.splitlines())
        curr_tools = set(segment.text.splitlines())
        cause = "tool_order_changed" if prev_tools == curr_tools else "segment_changed"
    else:
        cause = "segment_changed"

    # Для удаления расходящийся сегмент — удалённый (предыдущий), а не тот,
    # что сдвинулся на его индекс в текущем списке.
    if cause == "segment_removed":
        diverging = prev_segment
    else:
        diverging = segment if segment is not None else prev_segment
    return report(
        cause,
        divergence_segment=diverging.name if diverging else None,
        divergence_kind=diverging.kind if diverging else None,
        volatile_markers=markers,
    )


def _first_diverging_segment(previous: PrefixSnapshot, current: PrefixSnapshot) -> int:
    for index, (prev_segment, curr_segment) in enumerate(
        zip(previous.segments, current.segments, strict=False)
    ):
        if prev_segment.name != curr_segment.name or prev_segment.text != curr_segment.text:
            return index
    return min(len(previous.segments), len(current.segments))


def partition_stable_volatile(
    segments: Sequence[PrefixSegment],
) -> tuple[tuple[PrefixSegment, ...], tuple[PrefixSegment, ...]]:
    """Разделить сегменты на stable/volatile, сохраняя порядок внутри групп."""
    stable = tuple(segment for segment in segments if segment.stable)
    volatile = tuple(segment for segment in segments if not segment.stable)
    return stable, volatile


def order_for_prefix_stability(
    segments: Sequence[PrefixSegment],
) -> tuple[PrefixSegment, ...]:
    """Конструктор стабильного префикса: stable сегменты первыми.

    Относительный порядок внутри stable и внутри volatile сохраняется.
    Это ТОЛЬКО конструкция на фикстурах: перестановка сегментов меняет
    prompt для модели (слоты перед историей и т.д.), поэтому применять к
    runtime без transform-seam, capability-gate и отдельной приёмки нельзя.
    """
    stable, volatile = partition_stable_volatile(segments)
    return (*stable, *volatile)
