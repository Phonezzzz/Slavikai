"""Агрегация reported usage по маршрутам модели (Intelligence, Slice 11).

Slice 3 дал парсинг cache usage и семантику fresh-токенов для одного
вызова. Для решений о cache/pinning нужна честная сводка по маршрутам
(provider+model): сколько свежих токенов реально платится, где cache
работает, а где данные неизвестны. Этот модуль — чистая агрегация
уже reported usage; сам он провайдеров не вызывает.

Правила честности
-----------------
- ``usage=None`` (провайдер не сообщил) — отдельный счётчик
  ``unknown_usage_calls``, а не ноль токенов; итоги cache/fresh
  маршрута при этом ``None`` (частичная сумма занижала бы расход),
  а prompt/completion/total — суммы только reported вызовов.
- Fresh-токены маршрута известны, только если известны у КАЖДОГО
  вызова с reported usage (семантика subset_of_prompt и cache_read
  сообщен). Иначе ``fresh_prompt_tokens=None``: частичная сумма
  занижала бы расход и делала маршрут ложно дешёвым.
- Cache read/write суммируются по тому же правилу «все или None» и
  только при единой семантике учёта внутри маршрута; смешанная
  семантика даёт ``cache_accounting=None``.
- Cache hit ratio считается только при известной семантике
  subset_of_prompt и ненулевом prompt; в остальных случаях ``None``,
  а не выдуманный процент.
- Маршруты сортируются детерминированно (provider, model); одинаковый
  вход даёт одинаковый отчёт независимо от порядка вызовов.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from llm.types import CacheAccounting, LLMUsage
from llm.usage import fresh_prompt_tokens as _fresh_for_call

#: Версия контракта отчёта usage.
USAGE_REPORT_VERSION = 1


@dataclass(frozen=True)
class UsageSample:
    """Один вызов модели: маршрут и reported usage (None — не сообщен)."""

    provider: str
    model: str
    usage: LLMUsage | None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("UsageSample.provider должен быть непустым")
        if not self.model.strip():
            raise ValueError("UsageSample.model должен быть непустым")


@dataclass(frozen=True)
class RouteUsage:
    """Сводка одного маршрута provider+model. Только данные."""

    provider: str
    model: str
    calls: int
    unknown_usage_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    cache_accounting: CacheAccounting | None
    fresh_prompt_tokens: int | None
    cache_hit_ratio: float | None


@dataclass(frozen=True)
class UsageReport:
    """Сводка по всем маршрутам, сортировка (provider, model)."""

    version: int
    routes: tuple[RouteUsage, ...]
    total_calls: int
    unknown_usage_calls: int


def _sum_all_or_none(values: Iterable[int | None]) -> int | None:
    total = 0
    seen = False
    for value in values:
        seen = True
        if value is None:
            return None
        total += value
    return total if seen else None


def aggregate_usage(samples: Iterable[UsageSample]) -> UsageReport:
    """Сагрегировать reported usage по маршрутам без фабрикации нулей."""
    grouped: dict[tuple[str, str], list[UsageSample]] = {}
    for sample in samples:
        grouped.setdefault((sample.provider, sample.model), []).append(sample)

    routes: list[RouteUsage] = []
    for provider, model in sorted(grouped):
        route_samples = grouped[(provider, model)]
        reported = [sample.usage for sample in route_samples if sample.usage is not None]
        unknown_calls = len(route_samples) - len(reported)

        semantics = {usage.cache_accounting for usage in reported}
        mixed_semantics = len(semantics) > 1
        accounting: CacheAccounting | None = semantics.pop() if len(semantics) == 1 else None
        if not reported:
            accounting = None

        # Итоги маршрута известны, только если reported usage есть у
        # каждого вызова: частичная сумма при unknown-вызовах занижала
        # бы расход маршрута.
        if unknown_calls or mixed_semantics:
            # Смешанная семантика учёта: cache-счётчики разных shape'ов
            # складывать нельзя (как sum_reported_usage Slice 3).
            cache_read = None
            cache_write = None
            fresh = None
        else:
            cache_read = _sum_all_or_none(usage.cache_read_tokens for usage in reported)
            cache_write = _sum_all_or_none(usage.cache_write_tokens for usage in reported)
            fresh = _sum_all_or_none(_fresh_for_call(usage) for usage in reported)
        prompt_total = sum(usage.prompt_tokens for usage in reported)

        ratio: float | None = None
        if (
            accounting == "subset_of_prompt"
            and cache_read is not None
            and 0 < prompt_total
            and cache_read <= prompt_total
            and unknown_calls == 0
        ):
            ratio = cache_read / prompt_total

        routes.append(
            RouteUsage(
                provider=provider,
                model=model,
                calls=len(route_samples),
                unknown_usage_calls=unknown_calls,
                prompt_tokens=prompt_total,
                completion_tokens=sum(usage.completion_tokens for usage in reported),
                total_tokens=sum(usage.total_tokens for usage in reported),
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                cache_accounting=accounting,
                fresh_prompt_tokens=fresh,
                cache_hit_ratio=ratio,
            )
        )

    return UsageReport(
        version=USAGE_REPORT_VERSION,
        routes=tuple(routes),
        total_calls=sum(route.calls for route in routes),
        unknown_usage_calls=sum(route.unknown_usage_calls for route in routes),
    )
