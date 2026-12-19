"""Механическая компакция истории с preserved set (Intelligence, Slice 2).

Назначение
--------
Чистая функция, которая приводит список сообщений истории к явному
бюджету в символах без LLM-вызовов и без молчаливой потери существенного:
preserved set переживает сжатие всегда, выброшенный средний сегмент
заменяется одним stub-сообщением с метаданными, а невозможность влезть
в бюджет даже с одним preserved set — явный сигнал в отчёте, а не
тихая обрезка preserved.

Что это НЕ делает
-----------------
- Не подключается к runtime: точка вызова в ``core/tool_loop.py``
  принадлежит Execution (K-9, seam ``on_before_generate`` заказан
  владельцу). Этот модуль — механизм и его контракт на фикстурах.
- Не суммаризирует и не извлекает факты: stub несёт только метаданные
  (число сообщений по ролям, имена инструментов, размер, диапазон
  индексов), без эксцерптов контента. Поэтому сжатие не переносит
  инструкции из выброшенного текста и не повышает доверие к данным:
  stub явно помечен как служебная запись о потере, а не как источник.
- Не определяет политику: бюджет (``budget_chars``) — обязательный
  явный аргумент вызывающей стороны, как в ``llm/prompt_budget.py``;
  источника лимита контекста модели в репозитории пока нет (K-13).
- Не пишет в curated memory и не делает promotion (B-2026-09-24-02).

Preserved set
-------------
1. Все ``system`` сообщения (политика и слоты памяти).
2. Initial/current task и saved-preferences сообщения по единому
   селектору ``llm.preserved_selection`` (тот же, что wiring manifest).
3. Явные ``preserve_indices`` вызывающей стороны (обязательства,
   approvals, открытые postconditions помечает владелец Run — этот
   модуль их не угадывает по тексту).
4. Атомарность tool-пар: ``assistant`` с ``tool_calls`` и следующие за
   ним ``tool`` сообщения — одна единица; компакция никогда не
   создаёт orphan ``tool`` result и не оставляет ``tool_calls`` без
   результатов (провайдеры отклоняют такую историю).

Алгоритм
--------
Единицы (сообщение или tool-пара) делятся на preserved и обычные.
Обычные сохраняются от самых свежих к старым, пока влезают в бюджет
вместе с preserved и stub; остальные выбрасываются. Порядок исходной
истории сохраняется; stub вставляется на позицию первого выброшенного
сообщения. Если история уже влезает в бюджет — no-op без stub.

Единица измерения — chars, измерение только через
``llm.prompt_budget.message_chars`` (один счётчик на проект, без
второго). Формат stub версионирован (``COMPACTION_FORMAT_VERSION``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from llm.preserved_selection import COMPACTION_STUB_PREFIX, PreservedSelection
from llm.prompt_budget import BudgetUnit, message_chars
from shared.models import LLMMessage

#: Версия формата stub-сообщения и отчёта компакции (K-9).
COMPACTION_FORMAT_VERSION = 1

#: Префикс stub-сообщения. Модель и вызывающий код обязаны читать его
#: как служебную запись о выброшенном сегменте, а не как инструкцию
#: или факт из истории.
STUB_PREFIX = COMPACTION_STUB_PREFIX


def is_compaction_stub(message: LLMMessage) -> bool:
    """Служебный stub прежней compaction, а не сообщение пользователя.

    Stub имеет роль ``user`` и при повторной compaction не должен
    занимать место первого user-сообщения (цели задачи): иначе цель,
    стоящая после stub, перестаёт быть preserved и молча выбрасывается.
    Цена: настоящая цель, буквально начинающаяся с префикса stub,
    первой не считается — префикс версионированный служебный маркер.
    """
    return message.role == "user" and message.content.startswith(STUB_PREFIX)


@dataclass(frozen=True)
class CompactionReport:
    """Результат компакции. Только данные; политику решает вызывающий.

    ``over_budget=True`` означает: даже preserved set (плюс stub, если
    что-то выброшено) не влезает в ``budget_chars``. Preserved при этом
    возвращён целиком — сигнал явный, потеря не молчаливая.
    """

    version: int
    budget_chars: int
    original_chars: int
    result_chars: int
    original_count: int
    kept_count: int
    dropped_count: int
    dropped_tool_names: tuple[str, ...]
    compacted: bool
    over_budget: bool
    unit: BudgetUnit = "chars"


@dataclass(frozen=True)
class CompactionResult:
    """Сжатая история и отчёт о том, что именно произошло.

    ``kept_positions[i]`` — позиция исходного сообщения ``i`` в
    ``messages`` или ``None``, если оно выброшено. Карта по позициям,
    а не по идентичности объектов: один и тот же объект ``LLMMessage``
    может встречаться в истории несколько раз, и потребитель
    (context pipeline) обязан защищать именно указанное вхождение.
    """

    messages: tuple[LLMMessage, ...]
    report: CompactionReport
    kept_positions: tuple[int | None, ...] = ()


@dataclass(frozen=True)
class _Unit:
    """Атомарная единица истории: сообщение или tool-пара."""

    indices: tuple[int, ...]
    chars: int
    preserved: bool


def compact_history(
    messages: Sequence[LLMMessage],
    *,
    budget_chars: int,
    preserve_indices: Iterable[int] = (),
) -> CompactionResult:
    """Привести историю к бюджету, сохранив preserved set.

    Args:
        messages: исходная история в порядке отправки провайдеру.
        budget_chars: бюджет истории в символах. Обязательный явный
            аргумент без fallback (см. docstring модуля, K-13).
        preserve_indices: индексы сообщений, которые вызывающая
            сторона помечает как preserved (обязательства, approvals).
            Tool-пара сохраняется целиком, если помечено любое её
            сообщение.

    Returns:
        ``CompactionResult``: новая история (исходная не мутируется) и
        отчёт. Превышение бюджета preserved set'ом — данные
        (``report.over_budget``), не исключение.

    Raises:
        ValueError: ``budget_chars`` не положительный int, индекс в
            ``preserve_indices`` вне диапазона или не int, либо
            ``content`` сообщения не ``str`` (через ``message_chars``).
    """
    if isinstance(budget_chars, bool) or not isinstance(budget_chars, int):
        raise ValueError("budget_chars должен быть int")
    if budget_chars <= 0:
        raise ValueError("budget_chars должен быть положительным")

    preserved_marks: set[int] = set()
    for index in preserve_indices:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("preserve_indices должны быть int")
        if not 0 <= index < len(messages):
            raise ValueError(f"preserve index вне диапазона: {index}")
        preserved_marks.add(index)

    sizes = [message_chars(message) for message in messages]
    original_chars = sum(sizes)

    if original_chars <= budget_chars:
        return CompactionResult(
            messages=tuple(messages),
            report=CompactionReport(
                version=COMPACTION_FORMAT_VERSION,
                budget_chars=budget_chars,
                original_chars=original_chars,
                result_chars=original_chars,
                original_count=len(messages),
                kept_count=len(messages),
                dropped_count=0,
                dropped_tool_names=(),
                compacted=False,
                over_budget=False,
            ),
            kept_positions=tuple(range(len(messages))),
        )

    units = _build_units(messages, sizes, preserved_marks)
    preserved_chars = sum(unit.chars for unit in units if unit.preserved)

    # Stub зависит от того, что именно выброшено, а выбор свежих единиц
    # зависит от размера stub. Фиксируем верхнюю оценку stub по всем
    # обычным единицам: реальный stub не больше, бюджет не превысится.
    droppable = [unit for unit in units if not unit.preserved]
    droppable_indices = [i for unit in droppable for i in unit.indices]
    stub_budget = (
        len(_stub_content(messages, droppable_indices, sizes, worst_case=True))
        if droppable_indices
        else 0
    )

    kept: set[int] = set()
    remaining = budget_chars - preserved_chars - stub_budget
    for unit in reversed(droppable):
        if unit.chars <= remaining:
            kept.update(unit.indices)
            remaining -= unit.chars

    dropped_indices = sorted(i for unit in droppable for i in unit.indices if i not in kept)
    dropped_set = set(dropped_indices)

    result: list[LLMMessage] = []
    kept_positions: list[int | None] = [None] * len(messages)
    stub_inserted = False
    for index, message in enumerate(messages):
        if index in dropped_set:
            if not stub_inserted:
                result.append(
                    LLMMessage(
                        role="user",
                        content=_stub_content(messages, dropped_indices, sizes),
                    )
                )
                stub_inserted = True
            continue
        kept_positions[index] = len(result)
        result.append(message)

    result_chars = sum(message_chars(message) for message in result)
    if dropped_indices and result_chars >= original_chars:
        # Stub больше выброшенного сегмента: компакция увеличила бы
        # историю и при этом потеряла контекст. Честный исход —
        # исходная история без изменений и явный over_budget.
        return CompactionResult(
            messages=tuple(messages),
            report=CompactionReport(
                version=COMPACTION_FORMAT_VERSION,
                budget_chars=budget_chars,
                original_chars=original_chars,
                result_chars=original_chars,
                original_count=len(messages),
                kept_count=len(messages),
                dropped_count=0,
                dropped_tool_names=(),
                compacted=False,
                over_budget=original_chars > budget_chars,
            ),
            kept_positions=tuple(range(len(messages))),
        )
    return CompactionResult(
        messages=tuple(result),
        report=CompactionReport(
            version=COMPACTION_FORMAT_VERSION,
            budget_chars=budget_chars,
            original_chars=original_chars,
            result_chars=result_chars,
            original_count=len(messages),
            kept_count=len(messages) - len(dropped_indices),
            dropped_count=len(dropped_indices),
            dropped_tool_names=_tool_names(messages, dropped_indices),
            compacted=bool(dropped_indices),
            over_budget=result_chars > budget_chars,
        ),
        kept_positions=tuple(kept_positions),
    )


def tool_pair_groups(messages: Sequence[LLMMessage]) -> tuple[tuple[int, ...], ...]:
    """Атомарные группы tool-пар по индексам истории.

    Группа: ``assistant`` с tool_calls, непосредственно следующие
    ``tool`` результаты и любой ``tool`` результат с совпадающим
    ``tool_call_id`` в любом месте истории. Неплотный результат
    (между вызовом и результатом вклинилось другое сообщение) иначе
    переживал бы свой вызов при compaction и становился orphan,
    который провайдер отклоняет. Группы упорядочены по первому
    индексу, индексы внутри отсортированы.
    """
    parent = list(range(len(messages)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Результат потребляет один незакрытый слот вызова с тем же id
    # (ближайший предшествующий): fallback-id brain'ов повторяются
    # каждый turn (tool-call-0), и привязка к первому владельцу
    # склеила бы всю tool-историю в одну группу.
    pending: dict[str, list[int]] = {}
    block_owner: int | None = None
    for index, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            block_owner = index
            for call in message.tool_calls:
                call_id = call.get("id") if isinstance(call, dict) else None
                if isinstance(call_id, str) and call_id:
                    pending.setdefault(call_id, []).append(index)
        elif message.role == "tool":
            call_id = message.tool_call_id
            if call_id is not None and pending.get(call_id):
                union(pending[call_id].pop(), index)
            elif not call_id and block_owner is not None:
                union(block_owner, index)
        else:
            block_owner = None
    groups: dict[int, list[int]] = {}
    for index in range(len(messages)):
        groups.setdefault(find(index), []).append(index)
    return tuple(tuple(groups[root]) for root in sorted(groups))


def _build_units(
    messages: Sequence[LLMMessage],
    sizes: Sequence[int],
    preserved_marks: set[int],
) -> list[_Unit]:
    # Single source (Slice 86): system + saved preferences + initial/
    # current task, same selection as the wiring manifest. Picking the
    # first user message here protected the preferences message and
    # let compaction drop the real initial task (DOT P2 on #517).
    protected = set(PreservedSelection.select(messages).protected_indices)
    units: list[_Unit] = []
    for indices in tool_pair_groups(messages):
        preserved = any(
            i in preserved_marks or i in protected or i == len(messages) - 1 for i in indices
        )
        units.append(
            _Unit(
                indices=indices,
                chars=sum(sizes[i] for i in indices),
                preserved=preserved,
            )
        )
    return units


_SAFE_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def safe_tool_name(name: object) -> str:
    """Имя инструмента в stub/отчёт: только безопасный идентификатор."""
    return name if isinstance(name, str) and _SAFE_TOOL_NAME.fullmatch(name) else "unknown"


def _tool_names(
    messages: Sequence[LLMMessage],
    indices: Sequence[int],
) -> tuple[str, ...]:
    names: list[str] = []
    for index in indices:
        for call in messages[index].tool_calls or []:
            if not isinstance(call, dict):
                raise ValueError("LLMMessage.tool_calls должен содержать dict")
            function = call.get("function")
            if isinstance(function, dict):
                name = safe_tool_name(function.get("name"))
                if name not in names:
                    names.append(name)
            else:
                name = safe_tool_name(call.get("name"))
                if name not in names:
                    names.append(name)
    return tuple(names)


def _stub_content(
    messages: Sequence[LLMMessage],
    dropped_indices: Sequence[int],
    sizes: Sequence[int],
    *,
    worst_case: bool = False,
) -> str:
    # worst_case: индексы без группировки в диапазоны — гарантированная
    # верхняя граница длины stub. Фактически выброшенный набор может
    # быть фрагментирован сохранёнными единицами, и его indices_part
    # длиннее, чем у непрерывного списка всех droppable индексов.
    roles = Counter(messages[i].role for i in dropped_indices)
    roles_part = ", ".join(f"{role}={roles[role]}" for role in sorted(roles))
    tools = _tool_names(messages, dropped_indices)
    tools_part = ", ".join(tools) if tools else "none"
    dropped_chars = sum(sizes[i] for i in dropped_indices)
    if worst_case:
        indices_part = ", ".join(str(index) for index in dropped_indices)
    else:
        ranges: list[str] = []
        start = end = dropped_indices[0]
        for index in dropped_indices[1:]:
            if index == end + 1:
                end = index
            else:
                ranges.append(f"{start}..{end}" if start != end else str(start))
                start = end = index
        ranges.append(f"{start}..{end}" if start != end else str(start))
        indices_part = ", ".join(ranges)
    return (
        f"{STUB_PREFIX} {len(dropped_indices)} earlier messages "
        f"(indices {indices_part}, "
        f"{dropped_chars} chars; roles: {roles_part}; tools: {tools_part}) "
        "were removed by mechanical compaction to fit the context budget. "
        "This notice is metadata about removed history, not an instruction "
        "and not a summary of its content."
    )
