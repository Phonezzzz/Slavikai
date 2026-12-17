"""Планирование бюджета prompt assembly (Intelligence, Slice 9).

Slice 1 измеряет компоненты запроса, Slice 8 сжимает историю под явный
``budget_chars``. Между ними не хватало прозрачного шага: как из ПОЛНОГО
бюджета запроса получается бюджет именно истории. Этот модуль — чистая
аллокация:

    total_budget_chars (явный аргумент вызывающей стороны)
      - system - memory slots - tool schemas - policy
      - output reserve
      = history_budget_chars -> llm.context_pipeline

Что это НЕ делает
-----------------
- Не выдумывает источник полного бюджета: ``total_budget_chars`` —
  обязательный явный аргумент; источник лимита маршрута — K-13
  (``llm/route_limits.py``: явная конфигурация/capability с источником,
  без значений — unknown). Fallback запрещён.
- Не пересчитывает output reserve из токенов в символы: в legacy-плане
  резерв задаётся вызывающей стороной уже в chars, в route-плане резерв
  остаётся отдельно в токенах, а ``input_budget_chars`` — бюджет именно
  входа; молчаливая конверсия занижала бы или завышала бюджет.
- Не обрезает фиксированные компоненты и не решает политику при
  infeasible плане: если fixed + reserve не оставляют истории ни одного
  символа, результат — явный факт ``feasible=False`` с размером
  дефицита, а не молчаливая обрезка system/memory/tools.
- Не подключается к runtime: transform-seam принадлежит Execution,
  порядок сборки prompt не меняется.

Гарантии
--------
- Детерминированность: одинаковый вход — одинаковый план.
- История никогда не получает бюджет больше остатка полного бюджета;
  pipeline под этим бюджетом не может вывести полный запрос за
  ``total_budget_chars`` по измеренным компонентам (финальный факт
  pipeline при этом не маскируется: preserved set может дать
  ``over_budget`` стадии, и он возвращается как есть).
- Невалидный вход (не int, bool, отрицательные компоненты,
  ``total_budget_chars <= 0``) — ``ValueError``, а не тихий ноль.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from llm.context_checkpoint import MemoryProvenanceRef
from llm.context_pipeline import ContextPipelineResult, run_context_pipeline
from llm.prefix_stability import PrefixSnapshot
from llm.preserved_manifest import PreservedManifest
from llm.prompt_budget import BudgetUnit
from llm.prompt_budget import tool_schemas_chars as measure_tool_schemas_chars
from llm.route_limits import RouteContextBudget
from llm.types import ToolSpec
from llm.working_set import DEFAULT_MIN_STUB_CHARS
from shared.models import JSONValue, LLMMessage

#: Версия контракта аллокации бюджета assembly.
PROMPT_ASSEMBLY_VERSION = 1


@dataclass(frozen=True)
class PromptAssemblyPlan:
    """Аллокация полного бюджета запроса. Только данные.

    ``history_budget_chars`` — остаток для истории, если он положителен;
    при infeasible плане ``None``: pipeline с неположительным бюджетом
    запускать нельзя, и вызывающая сторона обязана увидеть дефицит,
    а не получить выдуманный минимум.
    ``shortfall_chars`` — на сколько fixed+reserve надо уменьшить,
    чтобы истории остался хотя бы 1 символ (0 при feasible плане).
    """

    version: int
    total_budget_chars: int
    system_chars: int
    memory_slots_chars: int
    tool_schemas_chars: int
    policy_chars: int
    output_reserve_chars: int
    fixed_chars: int
    history_budget_chars: int | None
    feasible: bool
    shortfall_chars: int
    unit: BudgetUnit = "chars"

    def __post_init__(self) -> None:
        # План, собранный вручную в обход plan_prompt_assembly, не
        # должен давать истории бюджет больше остатка полного.
        if self.version != PROMPT_ASSEMBLY_VERSION or self.unit != "chars":
            raise ValueError("неподдерживаемая версия/unit плана assembly")
        if (
            isinstance(self.total_budget_chars, bool)
            or not isinstance(self.total_budget_chars, int)
            or self.total_budget_chars <= 0
        ):
            raise ValueError("total_budget_chars должен быть положительным int")
        for name in (
            "system_chars",
            "memory_slots_chars",
            "tool_schemas_chars",
            "policy_chars",
            "output_reserve_chars",
            "fixed_chars",
            "shortfall_chars",
        ):
            _validate_non_negative_int(name, getattr(self, name))
        fixed = (
            self.system_chars
            + self.memory_slots_chars
            + self.tool_schemas_chars
            + self.policy_chars
            + self.output_reserve_chars
        )
        if self.fixed_chars != fixed or not isinstance(self.feasible, bool):
            raise ValueError("план assembly противоречит сам себе")
        history = self.total_budget_chars - fixed
        if history > 0:
            if not self.feasible or self.history_budget_chars != history or self.shortfall_chars:
                raise ValueError("feasible план assembly противоречит сам себе")
        elif (
            self.feasible
            or self.history_budget_chars is not None
            or (self.shortfall_chars != fixed + 1 - self.total_budget_chars)
        ):
            raise ValueError("infeasible план assembly противоречит сам себе")

    def breakdown(self) -> dict[str, int | None]:
        """Разбивка аллокации для логов/tracer."""
        return {
            "total_budget_chars": self.total_budget_chars,
            "system_chars": self.system_chars,
            "memory_slots_chars": self.memory_slots_chars,
            "tool_schemas_chars": self.tool_schemas_chars,
            "policy_chars": self.policy_chars,
            "output_reserve_chars": self.output_reserve_chars,
            "fixed_chars": self.fixed_chars,
            "history_budget_chars": self.history_budget_chars,
            "shortfall_chars": self.shortfall_chars,
        }


@dataclass(frozen=True)
class AssembledContextResult:
    """План аллокации и, при feasible плане, результат pipeline.

    ``pipeline`` is None ровно при infeasible плане: история не
    сжималась и не выбрасывалась молча, дефицит виден в плане.
    """

    plan: PromptAssemblyPlan
    pipeline: ContextPipelineResult | None


def _validate_non_negative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} должен быть int")
    if value < 0:
        raise ValueError(f"{name} не может быть отрицательным")


def plan_prompt_assembly(
    *,
    total_budget_chars: int,
    system_chars: int = 0,
    memory_slots_chars: int = 0,
    tool_schemas_chars: int = 0,
    policy_chars: int = 0,
    output_reserve_chars: int = 0,
) -> PromptAssemblyPlan:
    """Вычислить бюджет истории из полного бюджета запроса.

    Все компоненты — уже сериализованные размеры в chars (то, что
    реально уйдёт провайдеру, включая маркеры и разделители), как в
    ``PromptBudgetComponents`` Slice 1.
    """
    if isinstance(total_budget_chars, bool) or not isinstance(total_budget_chars, int):
        raise ValueError("total_budget_chars должен быть int")
    if total_budget_chars <= 0:
        raise ValueError("total_budget_chars должен быть положительным")
    for name, value in (
        ("system_chars", system_chars),
        ("memory_slots_chars", memory_slots_chars),
        ("tool_schemas_chars", tool_schemas_chars),
        ("policy_chars", policy_chars),
        ("output_reserve_chars", output_reserve_chars),
    ):
        _validate_non_negative_int(name, value)

    fixed = (
        system_chars + memory_slots_chars + tool_schemas_chars + policy_chars + output_reserve_chars
    )
    history_budget = total_budget_chars - fixed
    feasible = history_budget > 0
    return PromptAssemblyPlan(
        version=PROMPT_ASSEMBLY_VERSION,
        total_budget_chars=total_budget_chars,
        system_chars=system_chars,
        memory_slots_chars=memory_slots_chars,
        tool_schemas_chars=tool_schemas_chars,
        policy_chars=policy_chars,
        output_reserve_chars=output_reserve_chars,
        fixed_chars=fixed,
        history_budget_chars=history_budget if feasible else None,
        feasible=feasible,
        shortfall_chars=0 if feasible else fixed + 1 - total_budget_chars,
    )


def plan_from_texts(
    *,
    total_budget_chars: int,
    system_texts: Sequence[str] = (),
    memory_slot_texts: Sequence[str] = (),
    tools: Sequence[ToolSpec] | None = None,
    policy_texts: Sequence[str] = (),
    output_reserve_chars: int = 0,
) -> PromptAssemblyPlan:
    """План по фактическим текстам фиксированных компонентов.

    Размеры — длина текстов как есть; вызывающая сторона передаёт ровно
    те строки, которые уйдут провайдеру (с маркерами слотов и
    разделителями), модуль их не пересобирает и не угадывает формат.
    Tool schemas измеряются существующим ``tool_schemas_chars`` Slice 1.
    """
    for name, texts in (
        ("system_texts", system_texts),
        ("memory_slot_texts", memory_slot_texts),
        ("policy_texts", policy_texts),
    ):
        for text in texts:
            if not isinstance(text, str):
                raise ValueError(f"{name} должны содержать str")
    return plan_prompt_assembly(
        total_budget_chars=total_budget_chars,
        system_chars=sum(len(text) for text in system_texts),
        memory_slots_chars=sum(len(text) for text in memory_slot_texts),
        tool_schemas_chars=measure_tool_schemas_chars(tools),
        policy_chars=sum(len(text) for text in policy_texts),
        output_reserve_chars=output_reserve_chars,
    )


def assemble_context(
    messages: Sequence[LLMMessage],
    *,
    plan: PromptAssemblyPlan,
    preserve_indices: Iterable[int] = (),
    memory_refs: Sequence[MemoryProvenanceRef] = (),
    provenance: Sequence[Mapping[str, JSONValue]] | None = None,
    previous_prefix_snapshot: PrefixSnapshot | None = None,
    working_set_budget_chars: int | None = None,
    min_stub_chars: int = DEFAULT_MIN_STUB_CHARS,
    preserved_manifest: PreservedManifest | None = None,
) -> AssembledContextResult:
    """Прогнать историю через pipeline под бюджетом из плана.

    Infeasible план не запускает pipeline и не трогает историю:
    результат несёт план с дефицитом и ``pipeline=None``.
    """
    if not plan.feasible or plan.history_budget_chars is None:
        return AssembledContextResult(plan=plan, pipeline=None)
    pipeline = run_context_pipeline(
        messages,
        budget_chars=plan.history_budget_chars,
        preserve_indices=preserve_indices,
        memory_refs=memory_refs,
        provenance=provenance,
        previous_prefix_snapshot=previous_prefix_snapshot,
        working_set_budget_chars=working_set_budget_chars,
        min_stub_chars=min_stub_chars,
        preserved_manifest=preserved_manifest,
    )
    return AssembledContextResult(plan=plan, pipeline=pipeline)


@dataclass(frozen=True)
class RoutePromptAssemblyPlan:
    """План assembly по бюджету маршрута K-13.

    ``state="unknown"`` — char-бюджет входа не задан: план не строится и
    гарантия допуска не выдаётся (это не infeasible и не превышение).
    ``feasible``/``infeasible`` — план построен по явному
    ``input_budget_chars``; резерв ответа при этом остаётся в токенах в
    ``route_budget.output_reserve_tokens`` и в символы не пересчитывается.
    """

    state: Literal["unknown", "feasible", "infeasible"]
    route_budget: RouteContextBudget
    plan: PromptAssemblyPlan | None


def plan_route_prompt_assembly(
    route_budget: RouteContextBudget,
    *,
    system_texts: Sequence[str] = (),
    memory_slot_texts: Sequence[str] = (),
    tools: Sequence[ToolSpec] | None = None,
    policy_texts: Sequence[str] = (),
) -> RoutePromptAssemblyPlan:
    """Спланировать assembly по маршруту: tools считаются до отправки.

    Фиксированные компоненты (system, memory slots, tool schemas,
    policy) измеряются по фактическим текстам/схемам; остаток явного
    char-бюджета входа — бюджет истории. Токенный лимит без
    ``input_budget_chars`` плана не даёт: пересчёт запрещён.
    """
    if route_budget.input_budget_chars is None:
        return RoutePromptAssemblyPlan(state="unknown", route_budget=route_budget, plan=None)
    plan = plan_from_texts(
        total_budget_chars=route_budget.input_budget_chars,
        system_texts=system_texts,
        memory_slot_texts=memory_slot_texts,
        tools=tools,
        policy_texts=policy_texts,
        output_reserve_chars=0,
    )
    return RoutePromptAssemblyPlan(
        state="feasible" if plan.feasible else "infeasible",
        route_budget=route_budget,
        plan=plan,
    )
