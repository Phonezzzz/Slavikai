"""Проверенный лимит маршрута и бюджет контекста (Intelligence, K-13).

Slice 1/8/9/17 измеряют запрос в символах и выносят вердикт только при
явно заданном ``budget_chars``; источника этого значения в конфигурации
маршрута не было, поэтому в production вердикт всегда был ``None``.
Этот модуль — недостающий источник внутри Intelligence:

- ``ModelConfig.context_limit_tokens`` — полный лимит контекста маршрута
  в токенах из проверенной capability или явной конфигурации маршрута;
- ``ModelConfig.input_budget_chars`` — отдельный явный бюджет
  сериализованного входа в символах для существующего char-pipeline;
- ``ModelConfig.max_tokens`` — резерв ответа, отдельно в токенах.

Что это НЕ делает
-----------------
- Не пересчитывает символы в токены и обратно: отношение chars/token
  зависит от модели и текста, молчаливая конверсия давала бы ложную
  гарантию допуска. Токенный лимит без char-бюджета — ``partial``, а не
  выдуманный ``budget_chars``.
- Не подставляет значения по умолчанию и не копирует лимиты из
  документации провайдера: без явного значения и источника состояние —
  ``unknown``, допустимы только наблюдение и явный unknown (K-9/K-13).
- Не включает compaction/transform и не меняет отправку: observe-only
  до transform-seam Execution и проверенных значений по маршрутам.
- Не содержит секретов: только provider/model и числовые лимиты.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from llm.types import (
    ContextLimitSource,
    ModelConfig,
    is_chatgpt_plan_provider,
    is_custom_provider_id,
)

#: Версия контракта бюджета маршрута.
ROUTE_LIMITS_VERSION = 1

BudgetState = Literal["unknown", "partial", "known"]


@dataclass(frozen=True)
class RouteContextBudget:
    """Бюджет одного маршрута; только данные, без гарантии сверх фактов.

    ``state``:
    - ``known`` — известны и char-бюджет входа, и токенный бюджет входа
      (полный лимит минус резерв ответа);
    - ``partial`` — известна только часть: например токенный лимит без
      char-бюджета (char-pipeline вердикт не выносит) или char-бюджет
      без резерва ответа;
    - ``unknown`` — лимит маршрута не задан; гарантия допуска запрещена.
    """

    version: int
    provider: str
    model: str
    context_limit_tokens: int | None
    input_budget_chars: int | None
    limit_source: ContextLimitSource | None
    output_reserve_tokens: int | None
    #: Отправляется ли сконфигурированный резерв в payload маршрута.
    #: ``None`` — резерв не сконфигурирован или маршрут неизвестен.
    #: Responses-маршруты (chatgpt-plan, xAI web_search) поле резерва
    #: сейчас не отправляют: configured резерв там не effective, и
    #: токенный бюджет не может быть ``known`` (Slice 36).
    output_reserve_sent: bool | None = None

    def __post_init__(self) -> None:
        if not self.provider.strip():
            raise ValueError("provider должен быть непустым")
        if not self.model.strip():
            raise ValueError("model должен быть непустым")
        for name in ("context_limit_tokens", "input_budget_chars", "output_reserve_tokens"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int when configured")
        has_limit = self.context_limit_tokens is not None or self.input_budget_chars is not None
        if has_limit and self.limit_source not in (
            "verified_capability",
            "route_configuration",
        ):
            raise ValueError("limit_source is required when a route limit is configured")
        if not has_limit and self.limit_source is not None:
            raise ValueError("limit_source requires a configured route limit")
        if (
            self.context_limit_tokens is not None
            and self.output_reserve_tokens is not None
            and self.output_reserve_tokens >= self.context_limit_tokens
        ):
            raise ValueError("output reserve must leave room within context limit")

    @property
    def char_budget_state(self) -> Literal["unknown", "known"]:
        return "known" if self.input_budget_chars is not None else "unknown"

    @property
    def effective_output_reserve_tokens(self) -> int | None:
        """Резерв, реально ограничивающий ответ; не сконфигурированный."""
        if self.output_reserve_sent is True:
            return self.output_reserve_tokens
        return None

    @property
    def token_budget_state(self) -> BudgetState:
        if (
            self.context_limit_tokens is not None
            and self.effective_output_reserve_tokens is not None
        ):
            return "known"
        if self.context_limit_tokens is not None or self.output_reserve_tokens is not None:
            return "partial"
        return "unknown"

    @property
    def state(self) -> BudgetState:
        if self.char_budget_state == "known" and self.token_budget_state == "known":
            return "known"
        if self.char_budget_state == "unknown" and self.token_budget_state == "unknown":
            return "unknown"
        return "partial"

    @property
    def input_token_budget_tokens(self) -> int | None:
        """Лимит входа в токенах: полный лимит минус резерв ответа.

        ``None``, пока не известны обе величины: резерв не выдумывается.
        """
        effective = self.effective_output_reserve_tokens
        if self.context_limit_tokens is None or effective is None:
            return None
        return self.context_limit_tokens - effective

    @property
    def budget_chars(self) -> int | None:
        """Char-бюджет для pipeline/observer; не выводится из токенов."""
        return self.input_budget_chars

    def over_budget_chars(self, total_chars: int) -> bool | None:
        """Вердикт по символам; ``None`` при неизвестном char-бюджете."""
        if isinstance(total_chars, bool) or not isinstance(total_chars, int):
            raise ValueError("total_chars должен быть int")
        if total_chars < 0:
            raise ValueError("total_chars не может быть отрицательным")
        if self.input_budget_chars is None:
            return None
        return total_chars > self.input_budget_chars

    def as_dict(self) -> dict[str, object]:
        """Безопасная проекция для логов/состояния; секретов здесь нет."""
        return {
            "version": self.version,
            "provider": self.provider,
            "model": self.model,
            "state": self.state,
            "char_budget_state": self.char_budget_state,
            "token_budget_state": self.token_budget_state,
            "context_limit_tokens": self.context_limit_tokens,
            "input_budget_chars": self.input_budget_chars,
            "input_token_budget_tokens": self.input_token_budget_tokens,
            "output_reserve_tokens": self.output_reserve_tokens,
            "output_reserve_sent": self.output_reserve_sent,
            "effective_output_reserve_tokens": self.effective_output_reserve_tokens,
            "limit_source": self.limit_source,
        }


_CHAT_RESERVE_PROVIDERS = frozenset({"openrouter", "deepseek", "inception", "local"})


def _output_reserve_sent(config: ModelConfig) -> bool | None:
    """Факт сериализации резерва по коду brain'ов, не по документации.

    Chat-маршруты отправляют ``max_tokens``; Responses-маршруты
    (chatgpt-plan-*, xAI с web_search) поле резерва не отправляют.
    Отправка ``max_output_tokens`` — гипотеза без live acceptance,
    поэтому здесь честное ``False``, а не молчаливое включение.
    Неизвестный провайдер — ``None`` (unknown).
    """
    if config.max_tokens is None:
        return None
    provider = config.provider
    if provider in _CHAT_RESERVE_PROVIDERS or is_custom_provider_id(provider):
        return True
    if provider == "xai":
        return not config.web_search_enabled
    if is_chatgpt_plan_provider(provider):
        return False
    return None


def route_context_budget(config: ModelConfig) -> RouteContextBudget:
    """Вывести бюджет маршрута из его конфигурации; без значений — unknown."""
    return RouteContextBudget(
        version=ROUTE_LIMITS_VERSION,
        provider=config.provider,
        model=config.model,
        context_limit_tokens=config.context_limit_tokens,
        input_budget_chars=config.input_budget_chars,
        limit_source=config.context_limit_source,
        output_reserve_tokens=config.max_tokens,
        output_reserve_sent=_output_reserve_sent(config),
    )
