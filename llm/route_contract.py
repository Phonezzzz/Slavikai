"""Контракт опций маршрута, типизированных ошибок и fallback (Intelligence).

Один модуль — контракт, который потребляют UI (Interaction) и seam
переключения посреди auto-run (Execution). Здесь нет UI-контрола и нет
переключения: только типы, capability-факты по фактической сериализации
brain'ов, классификация ошибок и политика fallback.

Опции маршрута
--------------
``reasoning_effort`` — опция сессии, а не модели: ``instant`` — значение
effort, а не отдельная модель. Опции задаются объектом
``SessionRouteOptions`` на сессию и применяются к ``ModelConfig``
целиком (``apply_session_options``); переопределения на отдельное
сообщение в контракте нет. Что реально уйдёт провайдеру, показывает
``effective_route_options``: requested против effective по таблице
capabilities, построенной по коду ``llm/*_brain.py``, а не по
документации провайдеров. Live-поддержка провайдером не утверждается.

Типизированные ошибки
---------------------
``classify_provider_error`` сводит ``ProviderRequestError``,
``ChatGPTPlanError`` и сырой ``requests.RequestException`` к
``TypedProviderError`` с кодом для UI. ``quota_exhausted`` и
``context_too_long`` заявляются только по доказательству от провайдера
(код ошибки в теле ответа либо, для context, HTTP 413): голый 429 —
``rate_limited``, а не quota; голый 400 — ``provider_error``, а не
context. ``retryable`` означает «повтор не продублирует генерацию»:
при ``unknown_sent`` и любом ``outcome_unknown`` он всегда False.

Usage / quota
-------------
Reported usage показывается как есть; отсутствие — ``unknown``, не
ноль. Quota известна только из доказательства провайдера (ошибка
``quota_exhausted``); локальных оценок остатка не существует, иначе
честный ``unknown``.

Fallback
--------
Только по явному списку маршрутов из конфига: нет списка — нет
fallback. Переход разрешён только когда запрос доказуемо не обработан:
подтверждённый отказ провайдера (``responded`` без outcome_unknown)
либо доказуемый ``not_sent``. При ``unknown_sent`` и при
``outcome_unknown`` (408/5xx, обрыв после отправки) fallback запрещён:
генерация могла выполниться и оплатиться, повтор на другом маршруте
продублировал бы её.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlsplit

import requests

from llm.chatgpt_plan import ChatGPTPlanError
from llm.ollama_native import native_ollama_route
from llm.retry import (
    DispatchState,
    ProviderRequestError,
    _classify_request_error,
    sanitize_provider_error_code,
)
from llm.types import LLMUsage, ModelConfig, is_chatgpt_plan_provider, is_custom_provider_id

ReasoningEffort = Literal["instant", "low", "medium", "high", "max"]
REASONING_EFFORTS: tuple[ReasoningEffort, ...] = ("instant", "low", "medium", "high", "max")

ROUTE_CONTRACT_VERSION = 1

logger = logging.getLogger("SlavikAI.RouteContract")


# --- Опции сессии -----------------------------------------------------------


@dataclass(frozen=True)
class SessionRouteOptions:
    """Опции маршрута на сессию; ``None`` — наследовать из ModelConfig.

    Объект живёт на сессию целиком: контракта переопределения на
    отдельное сообщение нет, смена опций — новая сессия или явная
    замена объекта владельцем сессии, а не параметр генерации.
    """

    reasoning_effort: ReasoningEffort | None = None
    thinking_enabled: bool | None = None
    reasoning_summary: bool | None = None

    def __post_init__(self) -> None:
        if self.reasoning_effort not in (None, *REASONING_EFFORTS):
            raise ValueError("reasoning_effort is invalid")
        for name in ("thinking_enabled", "reasoning_summary"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean or None")


def apply_session_options(config: ModelConfig, options: SessionRouteOptions | None) -> ModelConfig:
    """Применить опции сессии к конфигурации маршрута.

    ``None``-поля наследуют значения конфига; заданные поля заменяют
    их целиком. Исходный ``config`` не мутирует (frozen dataclass).
    """
    if options is None:
        return config
    if not isinstance(options, SessionRouteOptions):
        raise ValueError("options must be SessionRouteOptions or None")
    updates: dict[str, object] = {}
    if options.reasoning_effort is not None:
        updates["reasoning_effort"] = options.reasoning_effort
    if options.thinking_enabled is not None:
        updates["thinking_enabled"] = options.thinking_enabled
    if options.reasoning_summary is not None:
        updates["reasoning_summary"] = options.reasoning_summary
    if not updates:
        return config
    return replace(config, **updates)  # type: ignore[arg-type]


# --- Capabilities опций: requested vs effective -----------------------------

OptionState = Literal["sent", "prompt_injected", "not_sent", "unknown"]


@dataclass(frozen=True)
class RouteOptionCapabilities:
    """Факты сериализации одного brain; не claim о поддержке провайдером."""

    provider: str
    effort: OptionState
    thinking: OptionState
    summary: OptionState
    # Значение effort, которое brain отправит при незаданном requested
    # (Inception: "instant"); None — brain поле не отправляет.
    effort_default: ReasoningEffort | None = None
    summary_default: bool | None = None
    effort_levels: tuple[ReasoningEffort, ...] = ()


# Таблица по фактическому коду llm/*_brain.py на 2026-12-24:
# - inception: reasoning_effort/reasoning_summary/reasoning_summary_wait
#   в payload всегда (effort default "instant", summary default True);
#   thinking_enabled — только system-prompt инъекция.
# - deepseek: thinking {type: enabled|disabled} в payload всегда;
#   documented Flash/Pro effort is conditional on thinking; summary is not sent.
# - local/custom-*, openrouter, xai: thinking_enabled — system-prompt
#   инъекция; effort/summary не отправляются по умолчанию. Исключение:
#   явный instant/off на проверенном локальном Qwen3-маршруте ниже.
# - chatgpt-plan-*: payload Responses без полей effort/thinking/summary
#   (include reasoning.encrypted_content — не опция summary).
_OPTION_CAPABILITIES: dict[str, RouteOptionCapabilities] = {
    "inception": RouteOptionCapabilities(
        provider="inception",
        effort="sent",
        thinking="prompt_injected",
        summary="sent",
        effort_default="instant",
        summary_default=True,
        effort_levels=("instant", "low", "medium", "high"),
    ),
    "deepseek": RouteOptionCapabilities(
        provider="deepseek", effort="not_sent", thinking="sent", summary="not_sent"
    ),
    "local": RouteOptionCapabilities(
        provider="local", effort="not_sent", thinking="prompt_injected", summary="not_sent"
    ),
    "openrouter": RouteOptionCapabilities(
        provider="openrouter",
        effort="not_sent",
        thinking="prompt_injected",
        summary="not_sent",
    ),
    "xai": RouteOptionCapabilities(
        provider="xai", effort="not_sent", thinking="prompt_injected", summary="not_sent"
    ),
    "chatgpt-plan": RouteOptionCapabilities(
        provider="chatgpt-plan", effort="not_sent", thinking="not_sent", summary="not_sent"
    ),
}


# Official Chat Completions and pricing docs (checked 2026-12-27):
# https://api-docs.deepseek.com/api/create-chat-completion/
# https://api-docs.deepseek.com/quick_start/pricing/
_DEEPSEEK_EFFORT_MODELS = frozenset(
    {
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-v4-flash-vision-exp",
    }
)


def deepseek_wire_effort(config: ModelConfig) -> Literal["low", "high", "max"] | None:
    """Single source of truth for provider payload + UI projection."""
    if config.model not in _DEEPSEEK_EFFORT_MODELS or not config.thinking_enabled:
        return None
    if config.reasoning_effort in (None, "high", "medium"):
        return "high"
    if config.reasoning_effort in ("low", "max"):
        return config.reasoning_effort
    # Inception's instant is not a DeepSeek effort value.
    return None


def local_wire_instant(
    config: ModelConfig, *, endpoint: str | None = None
) -> Literal["none"] | None:
    """Explicit, narrow local Qwen3 opt-in; no claim about other models.

    The currently observed Ollama Qwen3:8b route uses reasoning_effort=none
    to suppress implicit thinking. A verified context setting is necessary
    but not itself proof of tool support or provider identity. The caller
    still qualifies the exact model/service and enforces Run budgets.
    """
    if (
        config.provider != "local"
        or config.model != "qwen3:8b"
        or config.reasoning_effort != "instant"
        or config.thinking_enabled
        or config.context_limit_source != "verified_capability"
        or config.context_limit_tokens is None
        or config.max_tokens is None
        or config.input_budget_chars is None
        or not 0 < config.max_tokens < config.context_limit_tokens
        or not config.base_url
        or (endpoint is not None and endpoint != config.base_url)
    ):
        return None
    try:
        target = urlsplit(config.base_url)
        if (
            target.scheme != "http"
            or target.hostname not in {"127.0.0.1", "::1"}
            or target.port is None
            or target.username is not None
            or target.password is not None
            or target.path != "/v1/chat/completions"
            or target.query
            or target.fragment
        ):
            return None
    except ValueError:
        return None
    return "none"


def route_option_capabilities(provider: str, model: str | None = None) -> RouteOptionCapabilities:
    """Capabilities опций по id провайдера; неизвестный — честный unknown."""
    if provider == "deepseek" and model in _DEEPSEEK_EFFORT_MODELS:
        return replace(
            _OPTION_CAPABILITIES["deepseek"],
            effort="sent",
            effort_default="high",
            effort_levels=("low", "medium", "high", "max"),
        )
    if provider in _OPTION_CAPABILITIES and provider != "chatgpt-plan":
        return _OPTION_CAPABILITIES[provider]
    if is_custom_provider_id(provider):
        return _OPTION_CAPABILITIES["local"]
    if is_chatgpt_plan_provider(provider):
        return _OPTION_CAPABILITIES["chatgpt-plan"]
    return RouteOptionCapabilities(
        provider=provider, effort="unknown", thinking="unknown", summary="unknown"
    )


OptionDiscrepancy = Literal[
    "effort_requested_but_not_sent",
    "thinking_requested_but_not_sent",
    "summary_requested_but_not_sent",
    "option_capability_unknown",
]


@dataclass(frozen=True)
class EffectiveRouteOptions:
    """Requested против effective для одного маршрута и сессии."""

    version: int
    provider: str
    model: str
    capabilities: RouteOptionCapabilities
    requested_effort: ReasoningEffort | None
    effective_effort: ReasoningEffort | None
    requested_thinking: bool
    # Состояние сериализации запрошенного thinking, не capability:
    # prompt_injected только когда инъекция реально произойдёт
    # (requested True); при requested False инъекции нет — not_sent.
    # DeepSeek сериализует и disabled, поэтому там sent при False.
    effective_thinking: OptionState
    # Включён ли thinking фактически по нашему запросу; None —
    # контракт не утверждает (опция не доходит до провайдера либо
    # capability неизвестна, провайдерский default не выдумывается).
    effective_thinking_enabled: bool | None
    requested_summary: bool | None
    effective_summary: bool | None
    discrepancies: tuple[OptionDiscrepancy, ...]

    @property
    def matches_request(self) -> bool:
        """True, если всё запрошенное реально уйдёт провайдеру."""
        return not self.discrepancies


def effective_route_options(
    config: ModelConfig, options: SessionRouteOptions | None = None
) -> EffectiveRouteOptions:
    """Сопоставить опции сессии+конфига с фактической сериализацией brain."""
    effective_config = apply_session_options(config, options)
    capabilities = route_option_capabilities(config.provider, config.model)
    if local_wire_instant(effective_config) is not None or native_ollama_route(
        effective_config, effective_config.base_url or ""
    ):
        # The user-facing option is instant; the provider wire value is none.
        capabilities = replace(
            capabilities,
            effort="sent",
            thinking="sent",
            effort_levels=("instant",),
        )
    discrepancies: list[OptionDiscrepancy] = []

    requested_effort = effective_config.reasoning_effort
    effective_effort: ReasoningEffort | None
    if config.provider == "deepseek" and capabilities.effort == "sent":
        effective_effort = deepseek_wire_effort(effective_config)
        if requested_effort is not None and effective_effort is None:
            discrepancies.append("effort_requested_but_not_sent")
    elif capabilities.effort == "sent":
        effective_effort = requested_effort or capabilities.effort_default
        if requested_effort is not None and requested_effort not in capabilities.effort_levels:
            effective_effort = capabilities.effort_default
            discrepancies.append("effort_requested_but_not_sent")
    elif capabilities.effort == "unknown":
        effective_effort = None
        if requested_effort is not None:
            discrepancies.append("option_capability_unknown")
    else:
        effective_effort = None
        if requested_effort is not None:
            discrepancies.append("effort_requested_but_not_sent")

    requested_thinking = effective_config.thinking_enabled
    if capabilities.thinking == "prompt_injected":
        # Инъекция THINKING_PROMPT происходит только при enabled
        # (llm/*_brain.py _inject_system); при False её нет.
        effective_thinking: OptionState = "prompt_injected" if requested_thinking else "not_sent"
        effective_thinking_enabled: bool | None = requested_thinking
    elif capabilities.thinking == "sent":
        # Brain сериализует и enabled, и disabled (DeepSeek).
        effective_thinking = "sent"
        effective_thinking_enabled = requested_thinking
    else:
        # not_sent/unknown: опция провайдеру не доходит либо
        # capability неизвестна — фактический thinking провайдера
        # контрактом не утверждается.
        effective_thinking = capabilities.thinking
        effective_thinking_enabled = None
    if requested_thinking and capabilities.thinking == "not_sent":
        discrepancies.append("thinking_requested_but_not_sent")
    elif requested_thinking and capabilities.thinking == "unknown":
        discrepancies.append("option_capability_unknown")

    requested_summary = effective_config.reasoning_summary
    if capabilities.summary == "sent":
        effective_summary: bool | None = (
            capabilities.summary_default if requested_summary is None else requested_summary
        )
    elif capabilities.summary == "unknown":
        effective_summary = None
        if requested_summary is not None:
            discrepancies.append("option_capability_unknown")
    else:
        effective_summary = None
        if requested_summary is not None:
            discrepancies.append("summary_requested_but_not_sent")

    # Детерминированный порядок без дублей (unknown может дать три опции).
    unique = tuple(dict.fromkeys(discrepancies))
    return EffectiveRouteOptions(
        version=ROUTE_CONTRACT_VERSION,
        provider=config.provider,
        model=config.model,
        capabilities=capabilities,
        requested_effort=requested_effort,
        effective_effort=effective_effort,
        requested_thinking=requested_thinking,
        effective_thinking=effective_thinking,
        effective_thinking_enabled=effective_thinking_enabled,
        requested_summary=requested_summary,
        effective_summary=effective_summary,
        discrepancies=unique,
    )


# --- Типизированные ошибки для UI -------------------------------------------

TypedErrorCode = Literal[
    "quota_exhausted",
    "rate_limited",
    "auth_failed",
    "context_too_long",
    "provider_unavailable",
    "outcome_unknown",
    # Явно неклассифицированный отказ провайдера: контракт не
    # выдумывает причину, UI показывает общий отказ с HTTP-статусом.
    "provider_error",
]

# Коды ошибок провайдера, доказывающие исчерпание квоты (не rate limit).
_QUOTA_PROVIDER_CODES = frozenset(
    {
        "insufficient_quota",
        "quota_exceeded",
        "quota_exhausted",
        "billing_hard_limit_reached",
        "subscription_sharing_usage_limit_exceeded",
    }
)
# Коды, доказывающие превышение контекста.
_CONTEXT_PROVIDER_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_too_long",
        "max_context_length_exceeded",
        "input_too_long",
    }
)


@dataclass(frozen=True)
class TypedProviderError:
    """Ошибка провайдера в контракте UI; без сырого текста провайдера."""

    code: TypedErrorCode
    provider: str
    retryable: bool
    dispatch_state: DispatchState
    outcome_unknown: bool
    status_code: int | None = None
    retry_after_seconds: float | None = None
    # Санитизированное доказательство классификации: только короткий
    # машинный идентификатор (sanitize_provider_error_code), не сырой
    # текст провайдера и не секрет. Сериализуется в to_ui_dict:
    # plan quota-lock (server/http/common/plan_quota) требует именно
    # этот код в typed payload как proof исчерпания, UI его не
    # отображает.
    provider_error_code: str | None = None

    def __post_init__(self) -> None:
        if self.code not in (
            "quota_exhausted",
            "rate_limited",
            "auth_failed",
            "context_too_long",
            "provider_unavailable",
            "outcome_unknown",
            "provider_error",
        ):
            raise ValueError("typed error code is invalid")
        if not isinstance(self.provider, str) or not self.provider:
            raise ValueError("typed error provider is invalid")
        if not isinstance(self.retryable, bool) or not isinstance(self.outcome_unknown, bool):
            raise ValueError("typed error flags must be boolean")
        if self.dispatch_state not in ("not_sent", "responded", "unknown_sent"):
            raise ValueError("typed error dispatch_state is invalid")
        if self.status_code is not None and (
            not isinstance(self.status_code, int)
            or isinstance(self.status_code, bool)
            or not 100 <= self.status_code <= 599
        ):
            raise ValueError("typed error status_code is invalid")
        if self.retry_after_seconds is not None and (
            not isinstance(self.retry_after_seconds, (int, float))
            or isinstance(self.retry_after_seconds, bool)
            or not math.isfinite(self.retry_after_seconds)
            or self.retry_after_seconds < 0
        ):
            raise ValueError("typed error retry_after_seconds is invalid")
        if self.provider_error_code is not None and (
            sanitize_provider_error_code(self.provider_error_code) != self.provider_error_code
        ):
            raise ValueError("typed error provider_error_code is invalid")
        # Несогласованные флаги не должны открывать повтор/fallback:
        # неизвестный исход — всегда outcome_unknown и не retryable.
        if self.outcome_unknown and (self.code != "outcome_unknown" or self.retryable):
            raise ValueError("outcome_unknown error must be coded outcome_unknown, not retryable")
        if self.code == "outcome_unknown" and not self.outcome_unknown:
            raise ValueError("outcome_unknown code requires outcome_unknown flag")
        if self.dispatch_state == "unknown_sent" and not self.outcome_unknown:
            raise ValueError("unknown_sent requires outcome_unknown")

    def to_ui_dict(self) -> dict[str, object]:
        """Сериализация для UI: unknown-поля отсутствуют, не ноль.

        ``provider_error_code`` входит, когда известен: это
        санитизированный машинный код-доказательство, на который
        опирается plan quota-lock; сырого текста провайдера здесь нет.
        """
        data: dict[str, object] = {
            "code": self.code,
            "provider": self.provider,
            "retryable": self.retryable,
            "dispatch_state": self.dispatch_state,
            "outcome_unknown": self.outcome_unknown,
        }
        if self.status_code is not None:
            data["status_code"] = self.status_code
        if self.retry_after_seconds is not None:
            data["retry_after_seconds"] = self.retry_after_seconds
        if self.provider_error_code is not None:
            data["provider_error_code"] = self.provider_error_code
        return data


def _typed_from_status(
    *,
    provider: str,
    status_code: int | None,
    dispatch_state: DispatchState,
    outcome_unknown: bool,
    retry_after_seconds: float | None,
    provider_error_code: str | None,
) -> TypedProviderError:
    # Retry-After от провайдера: inf/nan/отрицательное — не число
    # для UI/JSON, а честный unknown.
    if retry_after_seconds is not None and (
        not isinstance(retry_after_seconds, (int, float))
        or isinstance(retry_after_seconds, bool)
        or not math.isfinite(retry_after_seconds)
        or retry_after_seconds < 0
    ):
        retry_after_seconds = None
    code: TypedErrorCode
    if outcome_unknown:
        # Неизвестный исход важнее причины: повтор и fallback запрещены,
        # даже если статус похож на 5xx-недоступность.
        code = "outcome_unknown"
        retryable = False
    elif provider_error_code in _QUOTA_PROVIDER_CODES and status_code in (403, 429):
        # Код квоты доказывает quota только при согласованном
        # статусе; при 401 это auth-отказ, а не исчерпанная квота.
        code = "quota_exhausted"
        retryable = False
    elif (
        provider_error_code in _CONTEXT_PROVIDER_CODES and status_code in (400, 413, 422)
    ) or status_code == 413:
        code = "context_too_long"
        retryable = False
    elif status_code in (401, 403):
        code = "auth_failed"
        retryable = False
    elif status_code in (425, 429):
        code = "rate_limited"
        retryable = True
    elif dispatch_state == "not_sent" or (status_code is not None and 500 <= status_code <= 599):
        code = "provider_unavailable"
        retryable = dispatch_state == "not_sent"
    else:
        code = "provider_error"
        retryable = False
    return TypedProviderError(
        code=code,
        provider=provider,
        retryable=retryable,
        dispatch_state=dispatch_state,
        outcome_unknown=outcome_unknown,
        status_code=status_code,
        retry_after_seconds=retry_after_seconds,
        provider_error_code=provider_error_code,
    )


# Таблица реальных кодов генерации ChatGPT plan (llm/chatgpt_plan_brain.py
# _ERRORS/_ADMISSION_ERRORS/_provider_error и llm/chatgpt_plan.py
# _upstream_error): code -> (typed code, retryable, dispatch_state,
# outcome_unknown). Admission-отказы и документированные коды провайдера
# доказывают, что генерация не выполнена (responded, исход известен);
# interrupted/protocol/incomplete случаются после dispatch — исход
# неизвестен, повтор и fallback запрещены.
_CHATGPT_PLAN_CODES: dict[str, tuple[TypedErrorCode, bool, DispatchState, bool]] = {
    "chatgpt_plan_quota": ("quota_exhausted", False, "responded", False),
    "subscription_sharing_usage_limit_exceeded": (
        "quota_exhausted",
        False,
        "responded",
        False,
    ),
    "chatgpt_plan_rate_limit": ("rate_limited", True, "responded", False),
    "chatgpt_plan_authorization": ("auth_failed", False, "responded", False),
    "chatgpt_plan_blocked": ("auth_failed", False, "responded", False),
    "chatgpt_plan_revoked": ("auth_failed", False, "responded", False),
    "chatgpt_plan_disconnected": ("auth_failed", False, "responded", False),
    "chatgpt_plan_identity": ("auth_failed", False, "responded", False),
    "subscription_sharing_invalid_user": ("auth_failed", False, "responded", False),
    "subscription_sharing_user_not_eligible": ("auth_failed", False, "responded", False),
    "subscription_sharing_route_not_supported": ("auth_failed", False, "responded", False),
    "chatpass_v2_scope_not_authorized": ("auth_failed", False, "responded", False),
    "chatpass_v2_invalid_authorization_context": (
        "auth_failed",
        False,
        "responded",
        False,
    ),
    "chatgpt_plan_upstream_unavailable": (
        "provider_unavailable",
        False,
        "responded",
        False,
    ),
    "subscription_sharing_usage_unavailable": (
        "provider_unavailable",
        False,
        "responded",
        False,
    ),
    "subscription_sharing_user_unavailable": (
        "provider_unavailable",
        False,
        "responded",
        False,
    ),
    "chatgpt_plan_storage": ("provider_unavailable", False, "not_sent", False),
    # Transport поднимается только когда поток не стартовал и фаза
    # доказуемо до dispatch (chatgpt_plan_brain): not_sent.
    "chatgpt_plan_transport": ("provider_unavailable", True, "not_sent", False),
    "subscription_sharing_unsupported_capability": (
        "provider_error",
        False,
        "responded",
        False,
    ),
    "chatgpt_plan_history": ("provider_error", False, "not_sent", False),
    "chatgpt_plan_route": ("provider_error", False, "not_sent", False),
    "chatgpt_plan_interrupted": ("outcome_unknown", False, "unknown_sent", True),
    "chatgpt_plan_protocol": ("outcome_unknown", False, "unknown_sent", True),
    "chatgpt_plan_incomplete": ("outcome_unknown", False, "unknown_sent", True),
}

# Admission-отказ без документированного кода: статус доказывает, что
# запрос не принят к обработке. 503 сюда не входит: по K-13 admission
# доказывает непринятие только при 425/429, при 5xx генерация могла
# выполниться — bare admission 503 уходит в fail-closed
# outcome_unknown ниже. Документированные 503
# subscription_sharing_*_unavailable классифицируются по коду в
# _CHATGPT_PLAN_CODES и остаются provider_unavailable/responded.
_CHATGPT_PLAN_ADMISSION: dict[int, tuple[TypedErrorCode, bool]] = {
    401: ("auth_failed", False),
    403: ("auth_failed", False),
    425: ("rate_limited", True),
    429: ("rate_limited", True),
}

# Документированные 503, где код провайдера сам доказывает, что
# генерация не выполнена; остальные известные коды при 408/5xx
# такого доказательства не дают (статус мог прийти уже после
# обработки), поэтому уходят в fail-closed outcome_unknown.
_PLAN_DOCUMENTED_UNAVAILABLE_CODES = frozenset(
    {
        "chatgpt_plan_upstream_unavailable",
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        # Локальные отказы до dispatch: статус 503 синтетический,
        # dispatch_state в таблице — not_sent.
        "chatgpt_plan_storage",
        "chatgpt_plan_transport",
    }
)


def _classify_chatgpt_plan_error(exc: ChatGPTPlanError) -> TypedProviderError:
    status = exc.status if exc.status else None
    known = _CHATGPT_PLAN_CODES.get(exc.code)
    if known is not None:
        code, retryable, dispatch_state, outcome_unknown = known
        if (
            not outcome_unknown
            and status is not None
            and (status == 408 or 500 <= status <= 599)
            and exc.code not in _PLAN_DOCUMENTED_UNAVAILABLE_CODES
        ):
            # Известный код не валидирует сам себя при 5xx: brain
            # сохраняет фактический статус провайдера, и при 5xx
            # генерация могла выполниться (K-13). Fail-closed.
            return TypedProviderError(
                code="outcome_unknown",
                provider="chatgpt-plan",
                retryable=False,
                dispatch_state="unknown_sent",
                outcome_unknown=True,
                status_code=status,
                provider_error_code=sanitize_provider_error_code(exc.code),
            )
        return TypedProviderError(
            code=code,
            provider="chatgpt-plan",
            retryable=retryable,
            dispatch_state=dispatch_state,
            outcome_unknown=outcome_unknown,
            status_code=status,
            provider_error_code=sanitize_provider_error_code(exc.code),
        )
    if exc.code == "chatgpt_plan_admission" and status in _CHATGPT_PLAN_ADMISSION:
        code, retryable = _CHATGPT_PLAN_ADMISSION[status]
        return TypedProviderError(
            code=code,
            provider="chatgpt-plan",
            retryable=retryable,
            dispatch_state="responded",
            outcome_unknown=False,
            status_code=status,
        )
    if status is not None and status in _CHATGPT_PLAN_ADMISSION:
        # Недокументированный код, но статус — явный admission-отказ.
        code, retryable = _CHATGPT_PLAN_ADMISSION[status]
        return TypedProviderError(
            code=code,
            provider="chatgpt-plan",
            retryable=retryable,
            dispatch_state="responded",
            outcome_unknown=False,
            status_code=status,
        )
    # Всё остальное, включая upstream 408/5xx и неизвестные коды:
    # fail-closed outcome_unknown. Генерация могла выполниться,
    # маскировать это provider_error/responded нельзя.
    return TypedProviderError(
        code="outcome_unknown",
        provider="chatgpt-plan",
        retryable=False,
        dispatch_state="unknown_sent",
        outcome_unknown=True,
        status_code=status,
    )


def classify_provider_error(exc: Exception, *, provider: str = "unknown") -> TypedProviderError:
    """Свести исключение провайдера к типизированной ошибке UI.

    ``provider`` нужен только для сырого ``RequestException`` без
    собственной атрибуции; у типизированных исключений провайдер
    берётся из них самих.
    """
    if isinstance(exc, ProviderRequestError):
        return _typed_from_status(
            provider=exc.provider,
            status_code=exc.status_code,
            dispatch_state=exc.dispatch_state,
            outcome_unknown=exc.outcome_unknown,
            retry_after_seconds=exc.retry_after_seconds,
            provider_error_code=sanitize_provider_error_code(exc.provider_error_code),
        )
    if isinstance(exc, ChatGPTPlanError):
        return _classify_chatgpt_plan_error(exc)
    if isinstance(exc, requests.RequestException):
        failure = _classify_request_error(exc)
        outcome_unknown = failure.dispatch_state == "unknown_sent" or (
            failure.status_code == 408
            or (failure.status_code is not None and 500 <= failure.status_code <= 599)
        )
        return _typed_from_status(
            provider=provider,
            status_code=failure.status_code,
            dispatch_state=failure.dispatch_state,
            outcome_unknown=outcome_unknown,
            retry_after_seconds=None,
            provider_error_code=sanitize_provider_error_code(
                getattr(exc, "provider_error_code", None)
            ),
        )
    # Неклассифицируемое исключение: фаза не доказана, fail-closed.
    return TypedProviderError(
        code="outcome_unknown",
        provider=provider,
        retryable=False,
        dispatch_state="unknown_sent",
        outcome_unknown=True,
    )


# --- Usage / quota видимость -------------------------------------------------

QuotaState = Literal["unknown", "exhausted"]


@dataclass(frozen=True)
class RouteUsageVisibility:
    """Что UI вправе показать о расходе маршрута.

    ``usage=None`` — провайдер не сообщил (unknown, не ноль).
    ``quota="unknown"`` — остаток квоты провайдер не доказывал;
    локальной оценки не существует. ``quota="exhausted"`` — только
    по ошибке ``quota_exhausted`` от провайдера.
    """

    provider: str
    model: str
    usage: LLMUsage | None
    quota: QuotaState = "unknown"

    @property
    def usage_known(self) -> bool:
        return self.usage is not None

    def to_ui_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "provider": self.provider,
            "model": self.model,
            "usage": (
                {
                    "prompt_tokens": self.usage.prompt_tokens,
                    "completion_tokens": self.usage.completion_tokens,
                    "total_tokens": self.usage.total_tokens,
                    "cache_read_tokens": self.usage.cache_read_tokens,
                    "cache_write_tokens": self.usage.cache_write_tokens,
                }
                if self.usage is not None
                else None
            ),
            "quota": self.quota,
        }
        return data


def usage_visibility(
    config: ModelConfig,
    usage: LLMUsage | None,
    *,
    error: TypedProviderError | None = None,
) -> RouteUsageVisibility:
    """Видимость usage/quota без фабрикации чисел."""
    quota: QuotaState = "unknown"
    if error is not None and error.code == "quota_exhausted":
        quota = "exhausted"
    return RouteUsageVisibility(
        provider=config.provider, model=config.model, usage=usage, quota=quota
    )


# --- Политика fallback --------------------------------------------------------

# Коды отказа, при которых переход на следующий явный маршрут осмыслен.
# provider_error исключён: неклассифицированный отказ может быть багом
# запроса, fallback замаскировал бы его другим маршрутом.
_FALLBACK_ELIGIBLE_CODES = frozenset(
    {
        "quota_exhausted",
        "rate_limited",
        "auth_failed",
        "context_too_long",
        "provider_unavailable",
    }
)


@dataclass(frozen=True)
class FallbackPolicy:
    """Явный список маршрутов fallback из конфига, в порядке перехода.

    Пустой список — fallback нет. Список задаёт оператор в конфиге;
    политика не выдумывает маршруты и не меняет порядок.
    """

    routes: tuple[ModelConfig, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.routes, (str, bytes)) or not isinstance(self.routes, Iterable):
            raise ValueError("fallback routes must be an iterable of ModelConfig")
        # Нормализация в tuple: список из конфига/вызывающего не
        # должен мутировать политику после валидации.
        object.__setattr__(self, "routes", tuple(self.routes))
        seen: set[tuple[str, str]] = set()
        for route in self.routes:
            if not isinstance(route, ModelConfig):
                raise ValueError("fallback routes must be ModelConfig")
            if is_chatgpt_plan_provider(route.provider):
                # ChatGPT plan доступен только owner session; fallback
                # на него в обход конфига запрещён на уровне политики,
                # а не только загрузчика конфига.
                raise ValueError("ChatGPT subscription is available only for an owner session.")
            key = (route.provider, route.model)
            if key in seen:
                raise ValueError("fallback routes must not repeat provider/model")
            seen.add(key)

    @property
    def enabled(self) -> bool:
        return bool(self.routes)


def decide_fallback(
    policy: FallbackPolicy,
    *,
    current: ModelConfig,
    error: TypedProviderError,
    attempted: Iterable[tuple[str, str]] = (),
) -> ModelConfig | None:
    """Следующий маршрут fallback или None.

    Разрешено только при доказуемо необработанном запросе:
    подтверждённый отказ (``responded``) или ``not_sent``, и никогда
    при ``unknown_sent``/``outcome_unknown``. Текущий и уже
    опробованные маршруты пропускаются — циклов нет.

    ``attempted`` — состояние одного run: вызывающий накапливает
    все опробованные в этом run маршруты (provider, model) и не
    сбрасывает его внутри run; новый run начинает с пустого.
    Граница run этим и задаётся: stateless решение не отличает
    сброс внутри run от нового run, поэтому накопление — контракт
    вызывающего, а здесь валидируются форма, дубли и исчерпание
    (попыток больше, чем маршрутов политики + текущий, — None).

    Малформленные входы — ValueError, а не молчаливое решение:
    fallback по несогласованным данным маскировал бы баг вызывающего.
    """
    if not isinstance(policy, FallbackPolicy):
        raise ValueError("policy must be FallbackPolicy")
    if not isinstance(current, ModelConfig):
        raise ValueError("current must be ModelConfig")
    if not isinstance(error, TypedProviderError):
        raise ValueError("error must be TypedProviderError")
    if isinstance(attempted, (str, bytes)) or not isinstance(attempted, Iterable):
        raise ValueError("attempted must be an iterable of (provider, model) pairs")
    attempted_pairs: list[tuple[str, str]] = []
    for entry in attempted:
        if (
            not isinstance(entry, tuple)
            or len(entry) != 2
            or not all(isinstance(part, str) and part for part in entry)
        ):
            raise ValueError("attempted entries must be (provider, model) string pairs")
        attempted_pairs.append(entry)
    if len(set(attempted_pairs)) != len(attempted_pairs):
        raise ValueError("attempted must not repeat routes within a run")
    # Ошибка другого провайдера не решает fallback текущего маршрута.
    # chatgpt-plan в TypedProviderError нормализован без суффикса
    # аккаунта, current несёт полный provider id.
    error_provider = error.provider
    if error_provider != "unknown" and error_provider != current.provider:
        plan_match = error_provider == "chatgpt-plan" and is_chatgpt_plan_provider(current.provider)
        if not plan_match:
            raise ValueError("error provider does not match current route")
    # Перевалидация политики: frozen dataclass можно обойти через
    # object.__setattr__, plan-ban и дубли не должны зависеть от
    # способа конструирования.
    FallbackPolicy(routes=policy.routes)
    if not policy.enabled:
        return None
    if error.outcome_unknown or error.dispatch_state == "unknown_sent":
        return None
    if error.code not in _FALLBACK_ELIGIBLE_CODES:
        return None
    if error.status_code is not None and (
        error.status_code == 408 or 500 <= error.status_code <= 599
    ):
        # Флаги не перебивают статус: при 408/5xx генерация могла
        # выполниться. Исключение — документированные plan 503,
        # где код провайдера доказывает непринятие запроса.
        if error.provider_error_code not in _PLAN_DOCUMENTED_UNAVAILABLE_CODES:
            return None
    if len(attempted_pairs) > len(policy.routes):
        # Run исчерпал границу: попыток больше, чем маршрутов
        # политики (текущий вне списка даёт +1 слот в attempted).
        return None
    tried = {(current.provider, current.model), *attempted_pairs}
    for route in policy.routes:
        if is_chatgpt_plan_provider(route.provider):
            continue
        if (route.provider, route.model) not in tried:
            if error.code == "auth_failed":
                # Auth-fallback не должен молча маскировать сломанные
                # credentials текущего маршрута: переход наблюдаем.
                logger.warning(
                    "fallback_after_auth_failed from=%s/%s to=%s/%s status=%s provider_code=%s",
                    current.provider,
                    current.model,
                    route.provider,
                    route.model,
                    error.status_code,
                    error.provider_error_code,
                )
            return route
    return None
