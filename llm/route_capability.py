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
  для интерфейса состояния и решений TD, не политика маршрутизации.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from llm.capabilities import ProviderCacheCapability, cache_capability_for

#: Версия контракта отчёта configured/effective.
ROUTE_CAPABILITY_VERSION = 1

Discrepancy = Literal[
    "unknown_provider",
    "cache_control_requested_but_not_sent",
    "pinning_requested_but_unavailable",
    "provider_support_not_verified_live",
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
        }
        return not blocking.intersection(self.discrepancies)


def route_capability_report(
    *,
    provider: str,
    model: str,
    configured_cache_control: bool = False,
    configured_pinning: bool = False,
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
    )
