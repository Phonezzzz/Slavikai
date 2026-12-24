"""Configured vs effective capability маршрута (Intelligence, Slice 12).

Roadmap требует, чтобы различия configured/effective были видны, а не
прятались за настройкой. Slice 3 зафиксировал факты сериализации:
cache control не отправляет ни один brain, pinning отсутствует,
поддержка провайдерами live не проверена. Этот модуль сопоставляет
запрошенную конфигурацию маршрута с этими фактами и явно перечисляет
расхождения.

Что это НЕ делает
-----------------
- Не включает cache control и не делает pinning: включение требует
  live probe на разрешённом маршруте и capability-gate (Owner/TD).
- Не утверждает поддержку провайдером: ``provider_support`` остаётся
  ``not_verified_live`` для всех известных маршрутов, а для
  неизвестного провайдера capability — ``None`` (unknown), а не
  выдуманная таблица.
- Не меняет конфигурацию и не выбирает маршрут: результат — данные
  для интерфейса состояния и решений владельцев контрактов, не политика
  маршрутизации.
- Бюджет контекста (K-13) показывается как есть из
  ``llm/route_limits.py``: unknown/partial — явные коды расхождения
  знания, а не выдуманный лимит; гарантию допуска они не дают.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from llm.capabilities import ProviderCacheCapability, cache_capability_for
from llm.route_contract import EffectiveRouteOptions, SessionRouteOptions, effective_route_options
from llm.route_limits import RouteContextBudget, route_context_budget
from llm.types import ModelConfig

#: Версия контракта отчёта configured/effective.
ROUTE_CAPABILITY_VERSION = 3

Discrepancy = Literal[
    "unknown_provider",
    "cache_control_requested_but_not_sent",
    "pinning_requested_but_unavailable",
    "provider_support_not_verified_live",
    "context_budget_unknown",
    "context_budget_partial",
    "output_reserve_configured_but_not_sent",
]


@dataclass(frozen=True)
class RouteCapabilityReport:
    """Configured запрос против effective фактов одного маршрута."""

    version: int
    provider: str
    model: str
    capability: ProviderCacheCapability | None
    configured_cache_control: bool
    effective_cache_control_sent: bool
    configured_pinning: bool
    effective_pinning: bool
    discrepancies: tuple[Discrepancy, ...]
    context_budget: RouteContextBudget | None = None
    # Опции маршрута (effort/thinking/summary) requested vs effective;
    # заполняется только из полной конфигурации, не из provider/model.
    options: EffectiveRouteOptions | None = None

    @property
    def matches_configuration(self) -> bool:
        """True, если effective не расходится с configured запросом.

        Непроверенная live поддержка провайдера расхождением не
        считается: это граница знания, а не несоответствие настройке;
        она видна в ``discrepancies`` отдельным кодом.
        """
        blocking = {
            "unknown_provider",
            "cache_control_requested_but_not_sent",
            "pinning_requested_but_unavailable",
            "output_reserve_configured_but_not_sent",
        }
        if blocking.intersection(self.discrepancies):
            return False
        # Неподдерживаемая опция маршрута — тоже несоответствие запросу:
        # effective не равен requested, маскировать это True нельзя.
        return not (self.options is not None and self.options.discrepancies)


def route_capability_report(
    *,
    provider: str,
    model: str,
    configured_cache_control: bool = False,
    configured_pinning: bool = False,
    context_budget: RouteContextBudget | None = None,
) -> RouteCapabilityReport:
    """Сопоставить configured запрос с effective фактами Slice 3."""
    if not provider.strip():
        raise ValueError("provider должен быть непустым")
    if not model.strip():
        raise ValueError("model должен быть непустым")
    for name, value in (
        ("configured_cache_control", configured_cache_control),
        ("configured_pinning", configured_pinning),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{name} должен быть bool")

    if context_budget is not None and (
        context_budget.provider != provider or context_budget.model != model
    ):
        raise ValueError("context_budget does not match provider/model")

    capability = cache_capability_for(provider)
    discrepancies: list[Discrepancy] = []
    if capability is None:
        discrepancies.append("unknown_provider")
    else:
        # Факт Slice 3: cache_control не отправляется ни одним brain,
        # pinning отсутствует на всех маршрутах.
        if configured_cache_control:
            discrepancies.append("cache_control_requested_but_not_sent")
        if configured_pinning:
            discrepancies.append("pinning_requested_but_unavailable")
        if capability.provider_support == "not_verified_live":
            discrepancies.append("provider_support_not_verified_live")

    if context_budget is not None:
        if (
            context_budget.output_reserve_tokens is not None
            and context_budget.output_reserve_sent is False
        ):
            discrepancies.append("output_reserve_configured_but_not_sent")
        if context_budget.state == "unknown":
            discrepancies.append("context_budget_unknown")
        elif context_budget.state == "partial":
            discrepancies.append("context_budget_partial")

    return RouteCapabilityReport(
        version=ROUTE_CAPABILITY_VERSION,
        provider=provider,
        model=model,
        capability=capability,
        configured_cache_control=configured_cache_control,
        effective_cache_control_sent=False,
        configured_pinning=configured_pinning,
        effective_pinning=False,
        discrepancies=tuple(discrepancies),
        context_budget=context_budget,
    )


def route_capability_report_for_config(
    config: ModelConfig,
    *,
    configured_cache_control: bool = False,
    configured_pinning: bool = False,
    session_options: SessionRouteOptions | None = None,
) -> RouteCapabilityReport:
    """Отчёт по конфигурации маршрута, включая бюджет контекста K-13
    и опции маршрута requested vs effective (effort — опция сессии)."""
    report = route_capability_report(
        provider=config.provider,
        model=config.model,
        configured_cache_control=configured_cache_control,
        configured_pinning=configured_pinning,
        context_budget=route_context_budget(config),
    )
    return replace(report, options=effective_route_options(config, session_options))
