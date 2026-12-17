"""Working set: свежие tool results целиком, старые крупные — stub (Slice 4).

Назначение
----------
Чистая функция представления истории перед отправкой провайдеру: самые
свежие результаты инструментов сохраняются целиком (рабочий набор), а
старые крупные ``tool`` сообщения заменяются stub'ом с метаданными.
В отличие от ``llm.history_compaction`` сообщения НЕ выбрасываются:
структура истории, порядок и tool-пары (``tool_call_id``) сохраняются,
поэтому результат остаётся валидным для провайдера.

Что это НЕ делает
-----------------
- Не подключается к runtime: seam ``on_before_generate`` принадлежит
  Execution (E07-T01, measure-only), а источник ``budget_chars`` —
  открытый контракт K-13 (TD). Этот модуль — механизм на фикстурах.
- Не суммаризирует: stub несёт только метаданные (индекс, инструмент,
  размер), без эксцерптов контента — нет переноса инструкций и нет
  повышения доверия к данным. Модель обязана читать stub как явную
  запись о недоступности полного результата и при необходимости
  перечитать источник инструментом, а не угадывать содержимое.
- Не определяет политику: ``budget_chars`` — обязательный явный
  аргумент вызывающей стороны, как в compaction/budget модулях.
- Не трогает preserved set: system, первое user и явные
  ``preserve_indices`` никогда не stub'ятся.

Алгоритм
--------
Если история влезает в бюджет — no-op. Иначе кандидаты (tool вне
preserved, размер >= ``min_stub_chars``, stub строго меньше оригинала)
stub'ятся от старых к свежим, пока суммарный размер не влезет в бюджет:
свежий хвост кандидатов остаётся полным рабочим набором. Если даже
после stub'ов бюджет превышен — ``over_budget=True`` явно в отчёте,
preserved и структура не теряются молча.

Единица — chars через ``llm.prompt_budget.message_chars`` (один счётчик).
Формат stub версионирован (``WORKING_SET_FORMAT_VERSION``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from llm.history_compaction import is_compaction_stub
from llm.prompt_budget import BudgetUnit, message_chars
from shared.models import LLMMessage

WORKING_SET_FORMAT_VERSION = 1
STUB_PREFIX = "[WORKING SET STUB v1]"
DEFAULT_MIN_STUB_CHARS = 512


@dataclass(frozen=True)
class WorkingSetReport:
    """Результат working set. Только данные; политику решает вызывающий."""

    version: int
    budget_chars: int
    original_chars: int
    result_chars: int
    stubbed_indices: tuple[int, ...]
    stubbed_tool_names: tuple[str, ...]
    over_budget: bool
    unit: BudgetUnit = "chars"


@dataclass(frozen=True)
class WorkingSetResult:
    messages: tuple[LLMMessage, ...]
    report: WorkingSetReport


def _tool_names_by_call_id(messages: Sequence[LLMMessage]) -> dict[str, str]:
    names: dict[str, str] = {}
    for message in messages:
        for call in message.tool_calls or ():
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            function = call.get("function")
            name = function.get("name") if isinstance(function, dict) else None
            if isinstance(call_id, str) and call_id and isinstance(name, str) and name:
                names[call_id] = name
    return names


def _tool_name(names: dict[str, str], tool_call_id: str | None) -> str | None:
    if not tool_call_id:
        return None
    return names.get(tool_call_id)


def _stub_content(index: int, tool_name: str | None, original_chars: int) -> str:
    tool = tool_name or "unknown"
    return (
        f"{STUB_PREFIX} tool result at history index {index} (tool={tool}, "
        f"original_chars={original_chars}) omitted from working set; "
        "re-read the source with a tool if its content is needed. "
        "This stub is a record of omission, not a summary or instruction."
    )


def apply_working_set(
    messages: Sequence[LLMMessage],
    *,
    budget_chars: int,
    preserve_indices: Iterable[int] = (),
    min_stub_chars: int = DEFAULT_MIN_STUB_CHARS,
) -> WorkingSetResult:
    """Привести историю к бюджету, stub'ив старые крупные tool results.

    Raises:
        ValueError: бюджет/min_stub не положительны, preserve_indices вне
            диапазона, content не str (через message_chars).
    """
    if isinstance(budget_chars, bool) or not isinstance(budget_chars, int) or budget_chars <= 0:
        raise ValueError("budget_chars must be a positive int")
    if (
        isinstance(min_stub_chars, bool)
        or not isinstance(min_stub_chars, int)
        or min_stub_chars <= 0
    ):
        raise ValueError("min_stub_chars must be a positive int")
    preserved: set[int] = set()
    for index in preserve_indices:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(messages):
            raise ValueError(f"preserve index out of range: {index!r}")
        preserved.add(index)
    first_user_seen = False
    for index, message in enumerate(messages):
        if message.role == "system":
            preserved.add(index)
        elif message.role == "user" and not first_user_seen and not is_compaction_stub(message):
            preserved.add(index)
            first_user_seen = True

    sizes = [message_chars(message) for message in messages]
    original_chars = sum(sizes)
    if original_chars <= budget_chars:
        return WorkingSetResult(
            messages=tuple(messages),
            report=WorkingSetReport(
                version=WORKING_SET_FORMAT_VERSION,
                budget_chars=budget_chars,
                original_chars=original_chars,
                result_chars=original_chars,
                stubbed_indices=(),
                stubbed_tool_names=(),
                over_budget=False,
            ),
        )

    names = _tool_names_by_call_id(messages)
    candidates: list[tuple[int, str, int]] = []  # index, stub content, saving
    for index, message in enumerate(messages):
        if message.role != "tool" or index in preserved:
            continue
        if sizes[index] < min_stub_chars:
            continue
        tool_name = _tool_name(names, message.tool_call_id)
        stub = _stub_content(index, tool_name, sizes[index])
        stub_chars = message_chars(replace(message, content=stub))
        if stub_chars < sizes[index]:
            candidates.append((index, stub, sizes[index] - stub_chars))

    result = list(messages)
    result_chars = original_chars
    stubbed: list[int] = []
    for index, stub, saving in candidates:
        if result_chars <= budget_chars:
            break
        result[index] = replace(messages[index], content=stub)
        result_chars -= saving
        stubbed.append(index)

    stubbed_names = tuple(
        sorted({_tool_name(names, messages[i].tool_call_id) or "unknown" for i in stubbed})
    )
    return WorkingSetResult(
        messages=tuple(result),
        report=WorkingSetReport(
            version=WORKING_SET_FORMAT_VERSION,
            budget_chars=budget_chars,
            original_chars=original_chars,
            result_chars=result_chars,
            stubbed_indices=tuple(stubbed),
            stubbed_tool_names=stubbed_names,
            over_budget=result_chars > budget_chars,
        ),
    )
