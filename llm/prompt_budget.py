"""Чистое измерение полного бюджета prompt (Intelligence Engine, Slice 1).

Назначение
---------
Одна чистая функция, которая отвечает на вопрос «сколько символов мы
собираемся отправить модели в этом вызове, и влезает ли это в бюджет?».

Пять компонентов — это ровно то, что уходит провайдеру в одном вызове
``brain.generate*``: системный prompt, слоты памяти, история, схемы
инструментов и резерв под ответ. Сегодня полного бюджета нет нигде:
``ContextBudgetConfig`` (``config/memory_config.py``) ограничивает только
слоты памяти (``total_chars=12000``), а system/history/tools/output_reserve
вообще никем не считаются.

Единица измерения: CHARS, НЕ ТОКЕНЫ.
-------------------------------
В репозитории нет проверенного счётчика токенов для prompt:
``tiktoken`` отсутствует в зависимостях; ``tokenizers`` есть только как
транзитивная зависимость эмбеддингов, не счётчик chat-prompt;
``llm/usage.py`` только парсит provider-reported токены ПОСЛЕ вызова.
Поэтому все поля — в символах, а отчёт явно несёт ``unit="chars"``,
чтобы chars никогда молча не прочитали как токены.

Почему превышение — это данные, а не исключение
----------------------------------------------
1. Превышение бюджета — ожидаемое, предсказуемое состояние, а не
   ошибка программиста.
2. Функция вызывается в горячем цикле (каждая итерация tool loop);
   исключение заставило бы каждый call site оборачиваться в
   try/except ради штатной ветки.
3. Это конвенция соседнего кода: ``_token_admission_error`` в
   ``core/tool_loop.py`` возвращает код-строку, а не бросает исключение;
   ``parse_reported_usage`` в ``llm/usage.py`` возвращает ``None`` при
   неизвестных данных. Admission — это данные.
4. Решение о политике (log / stop / compact / truncate) принимает
   ВЫЗЫВАЮЩАЯ сторона. Этот модуль политику не определяет и сам
   ничего не обрезает, не компактит и не выбрасывает.
   Исключение — только для невалидного входа (отрицательные значения,
   ``budget_chars <= 0``): это ошибка вызывающего кода.

Откуда брать budget_chars (источник бюджета модели)
---------------------------------------------------
В репозитории СЕЙЧАС НЕТ достоверного источника лимита контекста модели:
- ``ModelConfig.max_tokens`` (``llm/types.py``) — опциональный лимит
  OUTPUT-токенов, по умолчанию ``None``; это не бюджет входного
  контекста и не в тех единицах (токены, не chars);
- ``config/model_store.py`` / ``config/settings.py`` не содержат
  context window ни для одной модели;
- ``RunBudget.max_model_tokens`` — кумулятивный cap на СУММУ reported
  токенов за весь run, а не per-request бюджет prompt.
Поэтому ``budget_chars`` — обязательный явный аргумент, без default
и без fallback: молчаливый fallback на неверное значение хуже
отсутствия значения. Введение источника (например, опциональное поле
каталога моделей) — отдельное решение TD по контракту K-13, вне
Slice 1. До него измерение работает в режиме "measure-only": проба
в ``core/agent_routing.py`` считает компоненты и total, но вердикт
``over_budget`` не выносит (``budget_chars`` неизвестен).

Точки измерения
---------------
1. ``core/tool_loop.py`` — hook ``on_before_generate``: на каждой
   итерации tool loop измеряется ФАКТИЧЕСКОЕ тело запроса, которое
   builder провайдера отдаёт в ``prepare_provider_payload``
   (``measure_provider_payload``). Это диагностический замер, не
   основание для admission/compaction: единицы — символы, а источника
   бюджета контекста модели нет (K-13).
2. ``core/agent_routing.py`` — оценочная проба первой итерации
   direct-generate пути (``probe_request_chars``), где tool loop не
   выполняется. Она пересобирает разбивку из сообщений и поэтому
   годится только для диагностики; в tool loop она не дублируется.

Стиль: как в соседних модулях (``llm/usage.py``,
``config/memory_config.py``): ``from __future__ import annotations``,
frozen dataclasses, typing, docstring на русском.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from llm.types import ToolSpec
from shared.models import JSONValue, LLMMessage

#: Единица измерения этого модуля. Единственное допустимое значение —
#: символы. Токенов здесь нет: проверенного счётчика токенов в репозитории
#: нет (см. модуль docstring).
BudgetUnit = Literal["chars"]

#: Маркер слота памяти в сериализованном контексте. Формат задаёт
#: ``core/agent_memory.py::_build_context_messages``:
#: ``f"[[SLOT:{name}]]\\n{text}\\n[[/SLOT]]"``, слоты склеены ``"\\n\\n"``.
SLOT_PREFIX = "[[SLOT:"


@dataclass(frozen=True)
class PromptBudgetComponents:
    """Пять компонентов одного вызова модели, в символах (chars).

    Все поля — уже сериализованные размеры, т.е. длина того, что реально
    уйдёт провайдеру, включая служебные маркеры и разделители.
    """

    system_chars: int = 0
    memory_slots_chars: int = 0
    history_chars: int = 0
    tool_schemas_chars: int = 0
    output_reserve_chars: int = 0

    def total_chars(self) -> int:
        """Сумма всех пяти компонентов."""
        return (
            self.system_chars
            + self.memory_slots_chars
            + self.history_chars
            + self.tool_schemas_chars
            + self.output_reserve_chars
        )


@dataclass(frozen=True)
class PromptBudgetReport:
    """Результат измерения полного бюджета prompt. Только данные.

    ``over_budget=True`` — это ЯВНЫЙ сигнал о превышении, а не ошибка:
    вызывающая сторона решает, что делать (залогировать, остановить
    итерацию, запросить compaction). Модуль сам ничего не обрезает.
    """

    components: PromptBudgetComponents
    budget_chars: int
    total_chars: int
    remaining_chars: int
    over_budget: bool
    over_by_chars: int
    unit: BudgetUnit = "chars"

    def breakdown(self) -> dict[str, int]:
        """Разбивка по компонентам (+ итог) для логов/tracer."""
        return {
            "system_chars": self.components.system_chars,
            "memory_slots_chars": self.components.memory_slots_chars,
            "history_chars": self.components.history_chars,
            "tool_schemas_chars": self.components.tool_schemas_chars,
            "output_reserve_chars": self.components.output_reserve_chars,
            "total_chars": self.total_chars,
            "budget_chars": self.budget_chars,
        }


def measure_prompt_budget(
    components: PromptBudgetComponents,
    budget_chars: int,
) -> PromptBudgetReport:
    """Чистая функция: посчитать полный бюджет prompt.

    Args:
        components: пять компонентов в символах (см. PromptBudgetComponents).
        budget_chars: бюджет модели в символах. Обязательный явный аргумент;
            достоверного источника лимита контекста модели в репозитории
            сейчас нет (см. модуль docstring) — fallback запрещён.

    Returns:
        PromptBudgetReport с суммой, остатком, флагом превышения и
        разбивкой. При превышении возвращается отчёт с
        ``over_budget=True`` и ``over_by_chars > 0``; исключение НЕ
        бросается — это штатный исход, а не ошибка.

    Raises:
        ValueError: отрицательный компонент или ``budget_chars <= 0``.
            Это ошибка вызывающего кода, а не состояние бюджета.
    """
    _validate_components(components)
    if isinstance(budget_chars, bool) or not isinstance(budget_chars, int):
        raise ValueError("budget_chars должен быть int")
    if budget_chars <= 0:
        raise ValueError("budget_chars должен быть положительным")

    total = components.total_chars()
    remaining = budget_chars - total
    over_by = max(0, total - budget_chars)
    return PromptBudgetReport(
        components=components,
        budget_chars=budget_chars,
        total_chars=total,
        remaining_chars=remaining,
        over_budget=total > budget_chars,
        over_by_chars=over_by,
    )


def _validate_components(components: PromptBudgetComponents) -> None:
    for name, value in (
        ("system_chars", components.system_chars),
        ("memory_slots_chars", components.memory_slots_chars),
        ("history_chars", components.history_chars),
        ("tool_schemas_chars", components.tool_schemas_chars),
        ("output_reserve_chars", components.output_reserve_chars),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} должен быть int")
        if value < 0:
            raise ValueError(f"{name} не должен быть отрицательным")


def message_chars(message: LLMMessage) -> int:
    """Длина одного сообщения в том виде, как оно уйдёт провайдеру.

    Считается ``content`` + сериализованные ``tool_calls`` (уходят как
    JSON в ``to_provider_dict``) + ``reasoning_content``, если есть.
    ``responses_items`` (stateless Responses context, только для native
    tool loop) не учитываются: это не chat-сообщения.

    ``content`` по типу — ``str`` (``shared/models.py``: ``LLMMessage``
    объявляет его non-Optional, а HTTP-валидатор
    ``server/http/common/chat_request.py`` отклоняет не-``str`` content
    из истории клиента); не-``str`` здесь — ошибка вызывающего кода,
    поэтому это ``ValueError``, а не молчаливый подсчёт 0: измерение
    бюджета не должно занижать размер промпта.

    Raises:
        ValueError: ``message.content`` — не ``str``.
    """
    if not isinstance(message.content, str):
        raise ValueError("LLMMessage.content должен быть str")
    total = len(message.content)
    if message.tool_calls is not None:
        total += len(json.dumps(message.tool_calls, ensure_ascii=False))
    if message.reasoning_content is not None:
        total += len(message.reasoning_content)
    return total


def split_history_chars(messages: Sequence[LLMMessage]) -> PromptBudgetComponents:
    """Разложить готовый ``history`` на system / memory_slots / history.

    Используется в точке измерения, где исходное разделение уже потеряно,
    а есть только финальный список сообщений. Эвристика опирается на
    реальный формат ``_build_context_messages``: системное сообщение
    слотов памяти — единственное системное сообщение, чей ``content``
    начинается с ``[[SLOT:`` (все слоты склеены в одно сообщение через
    ``"\\n\\n"``). Остальные system-сообщения — это system из истории
    клиента, policy-инструкции и web-search инструкция (они добавляются
    в ``core/agent_routing.py`` после слотов); остальные роли — история
    диалога. System prompt модели (``ModelConfig.system_prompt``) в
    списке отсутствует — Brain инжектит его сам при генерации, поэтому
    его длина добавляется вызывающей стороной отдельно
    (см. ``probe_request_chars``).

    Возвращает компоненты с ``tool_schemas_chars=0`` и
    ``output_reserve_chars=0``: схемы инструментов и резерв измеряются
    отдельно (см. ``tool_schemas_chars``) и добавляются вызывающей
    стороной через ``dataclasses.replace``.
    """
    system_chars = 0
    memory_slots_chars = 0
    history_chars = 0
    for message in messages:
        size = message_chars(message)
        if message.role == "system" and message.content.startswith(SLOT_PREFIX):
            memory_slots_chars += size
        elif message.role == "system":
            system_chars += size
        else:
            history_chars += size
    return PromptBudgetComponents(
        system_chars=system_chars,
        memory_slots_chars=memory_slots_chars,
        history_chars=history_chars,
    )


def _default_tool_spec_to_provider_dict(tool: ToolSpec) -> dict[str, JSONValue]:
    """Каноническая OpenAI-function сериализация ToolSpec.

    Та же форма, что ``_tool_spec_to_provider_dict`` в
    ``llm/deepseek_brain.py`` (и аналоги в других ``*_brain.py``).
    Сериализаторы у brain'ов различаются; до появления единого
    сериализатора (контракт K-13, вне Slice 1) вызывающая сторона может
    передать сериализатор конкретного brain'а.
    """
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


def tool_schemas_chars(
    tools: Sequence[ToolSpec] | None,
    serialize: Callable[[ToolSpec], dict[str, JSONValue]] | None = None,
) -> int:
    """Суммарная длина JSON-сериализации схем инструментов.

    Измеряется ровно то, что уйдёт провайдеру: ``json.dumps`` с
    ``ensure_ascii=False`` от provider-dict каждой схемы. ``tools=None``
    (вызов без инструментов) даёт 0.
    """
    if not tools:
        return 0
    to_provider_dict = serialize or _default_tool_spec_to_provider_dict
    return sum(len(json.dumps(to_provider_dict(tool), ensure_ascii=False)) for tool in tools)


def probe_request_chars(
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
    *,
    system_prompt_chars: int = 0,
    serialize_tool: Callable[[ToolSpec], dict[str, JSONValue]] | None = None,
) -> PromptBudgetComponents:
    """Измерить входные компоненты одного вызова модели (measure-only).

    Собирает system / memory_slots / history из готового списка сообщений
    и добавляет схемы инструментов. ``system_prompt_chars`` — длина
    system prompt модели (``ModelConfig.system_prompt`` плюс
    ``THINKING_PROMPT``, если включён): Brain инжектит его сам, в списке
    сообщений его нет, поэтому вызывающая сторона передаёт длину явно.
    ``output_reserve_chars`` остаётся 0: резерв нельзя вывести из
    ``ModelConfig.max_tokens`` (это токены output, а не chars;
    проверенного пересчёта токены→chars нет).

    Raises:
        ValueError: отрицательный ``system_prompt_chars``.
    """
    if isinstance(system_prompt_chars, bool) or not isinstance(system_prompt_chars, int):
        raise ValueError("system_prompt_chars должен быть int")
    if system_prompt_chars < 0:
        raise ValueError("system_prompt_chars не должен быть отрицательным")
    components = split_history_chars(messages)
    return replace(
        components,
        system_chars=components.system_chars + system_prompt_chars,
        tool_schemas_chars=tool_schemas_chars(tools, serialize_tool),
    )


def measure_request_budget(
    messages: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
    *,
    budget_chars: int,
    output_reserve_chars: int,
    system_prompt_chars: int = 0,
    serialize_tool: Callable[[ToolSpec], dict[str, JSONValue]] | None = None,
) -> PromptBudgetReport:
    """Удобная обёртка для точки измерения в ``core/tool_loop.py``.

    Собирает все пять компонентов из реальных ``history``/``tools`` одного
    вызова и считает отчёт. ``output_reserve_chars`` — явный аргумент:
    его НЕЛЬЗЯ вывести из ``ModelConfig.max_tokens`` (это токены output,
    а не chars; проверенного пересчёта токены→chars нет).
    ``system_prompt_chars`` — длина system prompt модели, которого нет
    в списке сообщений (см. ``probe_request_chars``).
    """
    components = replace(
        probe_request_chars(
            messages,
            tools,
            system_prompt_chars=system_prompt_chars,
            serialize_tool=serialize_tool,
        ),
        output_reserve_chars=output_reserve_chars,
    )
    return measure_prompt_budget(components, budget_chars)


# --------------------------------------------------------------------------
# Замер фактического тела запроса провайдеру (tool loop, каждая итерация)
# --------------------------------------------------------------------------
#
# Единица — символы ASCII-экранированного JSON. ``requests`` кодирует
# ``json=payload`` через ``json.dumps(payload, allow_nan=False)`` с
# ``ensure_ascii=True``, поэтому длина такой строки равна длине тела
# запроса в байтах. Это и есть объект, который уходит провайдеру.

#: Ключи, под которыми провайдерский путь кладёт список сообщений:
#: chat-completions использует ``messages``, Responses API — ``input``.
_REQUEST_MESSAGE_KEYS: tuple[str, ...] = ("messages", "input")


def _serialized_chars(value: JSONValue) -> int:
    return len(json.dumps(value, ensure_ascii=True, allow_nan=False))


@dataclass(frozen=True)
class ProviderPayloadBudgetReport:
    """Замер фактического тела запроса провайдеру. Только данные.

    ``payload_chars`` — полная длина тела запроса. Разбивка
    (``messages_chars`` / ``tool_schemas_chars`` / ``provider_fields_chars``)
    измеряется по отдельным частям того же объекта; их сумма может быть
    меньше ``payload_chars`` на JSON-обвязку (ключи, скобки, запятые).
    Полная длина тела — авторитетное значение.

    ``output_reserve_tokens`` — значение провайдерского поля резерва ответа
    (``max_tokens`` / ``max_output_tokens`` / ``max_completion_tokens``),
    в ТОКЕНАХ, как его отправляет провайдер. Оно не пересчитывается в
    символы (проверенного пересчёта нет) и не входит отдельным слагаемым
    в ``payload_chars``: оно уже внутри тела запроса. Отсутствие поля
    или конфликтующие значения под разными ключами — явный unknown
    (``None``), а не ноль и не выбор по приоритету.
    """

    payload_chars: int
    messages_chars: int
    tool_schemas_chars: int
    provider_fields_chars: int
    provider_fields: tuple[str, ...]
    output_reserve_tokens: int | None
    budget_chars: int | None
    over_budget: bool | None
    over_by_chars: int | None
    unit: BudgetUnit = "chars"

    @property
    def budget_verdict(self) -> Literal["unknown", "within", "over"]:
        """Tri-state вердикт: unknown budget не читается как within."""
        if self.over_budget is None:
            return "unknown"
        return "over" if self.over_budget else "within"

    @property
    def output_reserve_state(self) -> Literal["unknown", "known"]:
        return "known" if self.output_reserve_tokens is not None else "unknown"

    def breakdown(self) -> dict[str, int | None | str]:
        return {
            "payload_chars": self.payload_chars,
            "messages_chars": self.messages_chars,
            "tool_schemas_chars": self.tool_schemas_chars,
            "provider_fields_chars": self.provider_fields_chars,
            "output_reserve_tokens": self.output_reserve_tokens,
            "output_reserve_state": self.output_reserve_state,
            "budget_chars": self.budget_chars,
            "budget_verdict": self.budget_verdict,
            "over_budget": self.over_budget,
            "over_by_chars": self.over_by_chars,
        }


@dataclass(frozen=True)
class PromptBudgetSample:
    """Один замер итерации tool loop (результат hook ``on_before_generate``).

    ``report is None`` означает, что тело запроса не измерено; причина —
    в ``unavailable_reason``. Приблизительная пересборка вместо
    недоступного объекта не делается.
    """

    iteration: int
    stream: bool = False
    report: ProviderPayloadBudgetReport | None = None
    unavailable_reason: str | None = None


def measure_provider_payload(
    payload: dict[str, JSONValue],
    *,
    budget_chars: int | None = None,
) -> ProviderPayloadBudgetReport:
    """Измерить фактическое тело запроса провайдеру (measure-only).

    Args:
        payload: ровно тот dict, который уходит в ``requests``/провайдерский
            HTTP-путь.
        budget_chars: необязательный бюджет в символах. ``None`` — вердикт
            не выносится (``over_budget=None``): достоверного источника
            лимита контекста модели в репозитории нет (K-13).

    Raises:
        ValueError: пустой payload или неположительный/нечисловой
            ``budget_chars``. Это ошибка вызывающего кода.
    """
    if not isinstance(payload, dict) or not payload:
        raise ValueError("payload должен быть непустым dict")
    if budget_chars is not None:
        if isinstance(budget_chars, bool) or not isinstance(budget_chars, int):
            raise ValueError("budget_chars должен быть int или None")
        if budget_chars <= 0:
            raise ValueError("budget_chars должен быть положительным")

    message_key = next((key for key in _REQUEST_MESSAGE_KEYS if key in payload), None)
    messages_chars = _serialized_chars(payload[message_key]) if message_key is not None else 0
    tools_raw = payload.get("tools")
    tool_chars = _serialized_chars(tools_raw) if tools_raw else 0
    provider_field_names = tuple(
        sorted(key for key in payload if key != message_key and key != "tools")
    )
    provider_fields_chars = (
        _serialized_chars({key: payload[key] for key in provider_field_names})
        if provider_field_names
        else 0
    )

    # Конфликтующие валидные значения резерва под разными ключами —
    # явный unknown, а не молчаливый выбор по приоритету ключа: какой
    # резерв провайдер применит, замер не знает.
    reserve_keys = ("max_tokens", "max_output_tokens", "max_completion_tokens")
    reserve_values = {
        reserve_value
        for reserve_key in reserve_keys
        if isinstance((reserve_value := payload.get(reserve_key)), int)
        and not isinstance(reserve_value, bool)
        and reserve_value > 0
    }
    # Присутствующий невалидный alias рядом с валидным — тоже unknown:
    # какой резерв применит провайдер, замер не знает (Slice 37).
    invalid_reserve_alias = any(
        reserve_key in payload
        and not (
            isinstance(payload.get(reserve_key), int)
            and not isinstance(payload.get(reserve_key), bool)
            and payload.get(reserve_key) > 0  # type: ignore[operator]
        )
        for reserve_key in reserve_keys
    )
    # Strict native Ollama uses the nested num_predict field. Only this
    # explicit no-context-shift request shape is recognized; do not infer
    # a reserve from arbitrary provider options or conflicting aliases.
    options = payload.get("options")
    if (
        payload.get("truncate") is False
        and payload.get("shift") is False
        and payload.get("think") is False
        and payload.get("stream") is False
        and isinstance(options, dict)
        and "num_predict" in options
    ):
        value = options["num_predict"]
        if type(value) is int and value > 0:
            reserve_values.add(value)
        else:
            invalid_reserve_alias = True
    output_reserve_tokens = (
        reserve_values.pop() if len(reserve_values) == 1 and not invalid_reserve_alias else None
    )
    payload_chars = _serialized_chars(payload)
    over_budget = None if budget_chars is None else payload_chars > budget_chars
    over_by_chars = None if budget_chars is None else max(0, payload_chars - budget_chars)
    return ProviderPayloadBudgetReport(
        payload_chars=payload_chars,
        messages_chars=messages_chars,
        tool_schemas_chars=tool_chars,
        provider_fields_chars=provider_fields_chars,
        provider_fields=provider_field_names,
        output_reserve_tokens=output_reserve_tokens,
        budget_chars=budget_chars,
        over_budget=over_budget,
        over_by_chars=over_by_chars,
    )
