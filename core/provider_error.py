"""Сведение ошибки провайдера к контракту #678 и переключение маршрута.

Execution-слой потребляет ``llm/route_contract.py`` без изменения его
семантики: классифицирует исключение провайдера в ``TypedProviderError``
и переключает маршрут только через ``decide_fallback`` по явному списку
``fallback_routes``. При ``unknown_sent``/``outcome_unknown`` ни повтор,
ни fallback не выполняются: запрос мог быть обработан.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import requests

from llm.brain_base import Brain
from llm.chatgpt_plan import ChatGPTPlanError
from llm.retry import DispatchState, ProviderRequestError, visible_provider_error
from llm.route_contract import (
    FallbackPolicy,
    TypedErrorCode,
    TypedProviderError,
    classify_provider_error,
    decide_fallback,
)
from llm.types import ModelConfig

_LOG = logging.getLogger("SlavikAI.ProviderError")

OUTCOME_UNKNOWN_MESSAGE = (
    "Результат запроса к провайдеру неизвестен: запрос мог быть обработан. "
    "Автоматический повтор не выполнен — проверь результат вручную."
)


def classify_exception(exc: Exception, *, provider: str = "unknown") -> TypedProviderError:
    """Типизированная ошибка провайдера по контракту #678."""
    return classify_provider_error(exc, provider=provider)


def is_provider_exception(exc: Exception) -> bool:
    """Исключение доказывает отказ провайдера, а не внутреннюю ошибку runtime."""
    return isinstance(exc, (ProviderRequestError, ChatGPTPlanError, requests.RequestException))


def typed_error_from_ui_dict(value: object) -> TypedProviderError | None:
    """Восстановить внутренний TypedProviderError из bounded dict контракта UI."""
    if not isinstance(value, dict):
        return None
    code = value.get("code")
    if not isinstance(code, str) or not code:
        return None
    provider = value.get("provider")
    retryable = value.get("retryable")
    dispatch = value.get("dispatch_state")
    outcome = value.get("outcome_unknown")
    status = value.get("status_code")
    retry_after = value.get("retry_after_seconds")
    provider_code = value.get("provider_error_code")
    dispatch_state: DispatchState = (
        dispatch if dispatch in ("not_sent", "responded", "unknown_sent") else "responded"
    )
    return TypedProviderError(
        code=cast(TypedErrorCode, code),
        provider=provider if isinstance(provider, str) else "unknown",
        retryable=retryable if isinstance(retryable, bool) else False,
        dispatch_state=dispatch_state,
        outcome_unknown=outcome if isinstance(outcome, bool) else code == "outcome_unknown",
        status_code=status if type(status) is int else None,
        retry_after_seconds=(
            float(cast(float | int, retry_after)) if type(retry_after) in (int, float) else None
        ),
        provider_error_code=provider_code if isinstance(provider_code, str) else None,
    )


def failure_code_and_message(exc: Exception, typed: TypedProviderError) -> tuple[str, str]:
    """Совместимый код ответа и честный текст для UI.

    Внешний код сохраняется для существующих потребителей, а полный
    класс ошибки и поля едут отдельно в ``TypedProviderError.to_ui_dict()``.
    Для неизвестного исхода текст всегда требует ручной проверки.
    """
    legacy_code, message, _kind = visible_provider_error(exc)
    if typed.code == "outcome_unknown" or typed.outcome_unknown:
        if is_provider_exception(exc):
            return legacy_code, OUTCOME_UNKNOWN_MESSAGE
        return legacy_code, f"{OUTCOME_UNKNOWN_MESSAGE} Детали: {exc}"
    return legacy_code, message


@dataclass(frozen=True)
class RouteChange:
    """Факт переключения маршрута для UI; только имена провайдера/модели."""

    from_provider: str
    from_model: str
    to_provider: str
    to_model: str
    error_code: str

    def to_ui_dict(self) -> dict[str, object]:
        return {
            "from": {"provider": self.from_provider, "model": self.from_model},
            "to": {"provider": self.to_provider, "model": self.to_model},
            "error_code": self.error_code,
        }


class RouteFallback:
    """Один switcher на loop/run: переключает маршрут только через политику.

    Попытка переключения возвращает ``None`` при пустом списке, при
    неклассифицированном отказе и при ``unknown_sent``/``outcome_unknown``.
    Уже опробованные маршруты не повторяются; циклов нет.
    """

    def __init__(
        self,
        *,
        brain: Brain,
        config: ModelConfig,
        policy: FallbackPolicy,
        brain_factory: Callable[[ModelConfig], Brain | None] | None,
    ) -> None:
        self.brain = brain
        self.config = config
        self.policy = policy
        self.brain_factory = brain_factory
        self.attempted: set[tuple[str, str]] = set()
        self.last_change: RouteChange | None = None

    def switch(
        self, exc: Exception, *, provider: str | None = None
    ) -> tuple[Brain, ModelConfig] | None:
        typed = classify_exception(exc, provider=provider or self.config.provider)
        for _ in range(max(1, len(self.policy.routes))):
            next_config = decide_fallback(
                self.policy,
                current=self.config,
                error=typed,
                attempted=self.attempted,
            )
            if next_config is None:
                return None
            previous = self.config
            self.attempted.add((previous.provider, previous.model))
            if self.brain_factory is None:
                _LOG.warning(
                    "provider_fallback_unavailable",
                    extra={
                        "provider": previous.provider,
                        "fallback_provider": next_config.provider,
                    },
                )
                return None
            try:
                next_brain = self.brain_factory(next_config)
            except Exception as build_exc:  # noqa: BLE001 - keep original error honest
                _LOG.warning(
                    "provider_fallback_build_failed: %s",
                    type(build_exc).__name__,
                    extra={
                        "provider": previous.provider,
                        "fallback_provider": next_config.provider,
                    },
                )
                self.config = next_config
                continue
            if next_brain is None:
                self.config = next_config
                continue
            self.brain = next_brain
            self.config = next_config
            self.last_change = RouteChange(
                from_provider=previous.provider,
                from_model=previous.model,
                to_provider=next_config.provider,
                to_model=next_config.model,
                error_code=typed.code,
            )
            return self.brain, self.config
        return None
