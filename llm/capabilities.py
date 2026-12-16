from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hmac import compare_digest
from typing import Literal

from llm.types import is_chatgpt_plan_provider, is_custom_provider_id

CapabilityState = Literal["unknown", "supported", "unsupported"]
CapabilitySource = Literal["adapter_declaration", "not_observed", "inert_protocol_v1"]


@dataclass(frozen=True)
class CapabilityEvidence:
    state: CapabilityState
    source: CapabilitySource


@dataclass(frozen=True)
class NativeToolCapability:
    """Снимок admission; декларация адаптера не является проверкой модели."""

    adapter: CapabilityEvidence
    model: CapabilityEvidence
    eligibility: Literal["legacy_adapter", "unqualified", "unsupported", "qualified"]

    @property
    def allowed(self) -> bool:
        return self.eligibility in {"legacy_adapter", "qualified"}

    @property
    def reason(self) -> str:
        if self.eligibility == "qualified":
            return "Native tools проверены явным inert protocol check текущей модели."
        if self.eligibility == "unqualified":
            return "Поддержка native tool calls выбранным endpoint и моделью не проверена."
        if self.eligibility == "unsupported" and self.model.state == "unsupported":
            return "Выбранная модель не прошла inert tool protocol check."
        if self.eligibility == "unsupported":
            return "Адаптер выбранной модели не поддерживает native tool calls."
        return "Native tools разрешены по декларации адаптера; модель отдельно не проверена."


@dataclass(frozen=True)
class NativeToolQualification:
    """Transient server-owned evidence; не является grant для host tools."""

    binding: str = field(repr=False)
    is_current: Callable[[], bool] = field(repr=False, compare=False)
    state: Literal["supported", "unsupported"] = "supported"

    def valid_for(self, binding: str) -> bool:
        return compare_digest(self.binding, binding) and self.is_current()


# --- Lane B capability probe: cache control / pinning / usage -----------------
#
# Таблица построена по фактической сериализации llm/*_brain.py на 2026-12-11,
# а не по документации провайдеров. Live-проверки не проводились (расходы и
# ключи — Owner), поэтому поддержка cache control провайдером нигде не
# утверждается: cache_control сейчас не отправляется ни одним brain, а
# content везде сериализуется плоской строкой (LLMMessage.to_provider_dict),
# поэтому breakpoint в content-parts физически требует per-provider
# transform в payload-билдере каждого brain. Включение в runtime — только
# после live probe на разрешённом маршруте и capability-gate по этой таблице.

CacheControlState = Literal["not_sent"]
ProviderSupportState = Literal["not_verified_live"]
PinningState = Literal[
    "single_endpoint_no_affinity",
    "router_uncontrolled_no_routing_fields",
]


@dataclass(frozen=True)
class ProviderCacheCapability:
    """Факты из кода одного brain; не claim о поддержке провайдером."""

    provider: str
    brain_module: str
    serialization: str
    breakpoint_insertion: str
    cache_control: CacheControlState
    provider_support: ProviderSupportState
    usage_cache_shapes: tuple[str, ...]
    cache_accounting: Literal["subset_of_prompt", "unknown"]
    pinning: PinningState
    notes: str


_CHAT_SERIALIZATION = (
    "chat completions: messages=[LLMMessage.to_provider_dict()], content — плоская строка"
)
_CHAT_BREAKPOINT = (
    "нет: content-parts не строятся; нужен opt-in transform content -> "
    "[{type:text,text,cache_control}] в payload-билдере brain"
)
_RESPONSES_SERIALIZATION = (
    "Responses API: input items {role, content: str}, system -> instructions/developer"
)
_RESPONSES_BREAKPOINT = (
    "нет: prompt_cache_key и breakpoints не отправляются; нужен явный "
    "opt-in в построении input/instructions"
)

PROVIDER_CACHE_CAPABILITIES: dict[str, ProviderCacheCapability] = {
    "openrouter": ProviderCacheCapability(
        provider="openrouter",
        brain_module="llm.openrouter_brain",
        serialization=_CHAT_SERIALIZATION + "; native tools запрещены (debug-only)",
        breakpoint_insertion=_CHAT_BREAKPOINT,
        cache_control="not_sent",
        provider_support="not_verified_live",
        usage_cache_shapes=(
            "prompt_tokens_details.cached_tokens",
            "cache_read_input_tokens/cache_creation_input_tokens",
        ),
        cache_accounting="unknown",
        pinning="router_uncontrolled_no_routing_fields",
        notes=(
            "Фиксированный endpoint openrouter.ai; поля маршрутизации "
            "(provider.order/only/allow_fallbacks) не отправляются — upstream "
            "выбирает роутер, pinning на сессию отсутствует. Семантика cache "
            "зависит от upstream-модели, поэтому accounting=unknown до live probe."
        ),
    ),
    "deepseek": ProviderCacheCapability(
        provider="deepseek",
        brain_module="llm.deepseek_brain",
        serialization=_CHAT_SERIALIZATION + "; tools {type:function,function:{...}}",
        breakpoint_insertion=_CHAT_BREAKPOINT,
        cache_control="not_sent",
        provider_support="not_verified_live",
        usage_cache_shapes=("prompt_cache_hit_tokens/prompt_cache_miss_tokens",),
        cache_accounting="subset_of_prompt",
        pinning="single_endpoint_no_affinity",
        notes="Фиксированный api.deepseek.com; session affinity не отправляется.",
    ),
    "xai": ProviderCacheCapability(
        provider="xai",
        brain_module="llm.xai_brain",
        serialization=(
            _CHAT_SERIALIZATION
            + "; web_search -> "
            + _RESPONSES_SERIALIZATION
            + ", tools=[{type:web_search}]"
        ),
        breakpoint_insertion=_CHAT_BREAKPOINT + "; Responses-контур: " + _RESPONSES_BREAKPOINT,
        cache_control="not_sent",
        provider_support="not_verified_live",
        usage_cache_shapes=(
            "prompt_tokens_details.cached_tokens",
            "input_tokens_details.cached_tokens",
        ),
        cache_accounting="subset_of_prompt",
        pinning="single_endpoint_no_affinity",
        notes="base_url конфигурируем, один endpoint на инстанс; affinity нет.",
    ),
    "inception": ProviderCacheCapability(
        provider="inception",
        brain_module="llm.inception_brain",
        serialization=_CHAT_SERIALIZATION + "; native tools запрещены",
        breakpoint_insertion=_CHAT_BREAKPOINT,
        cache_control="not_sent",
        provider_support="not_verified_live",
        usage_cache_shapes=(),
        cache_accounting="unknown",
        pinning="single_endpoint_no_affinity",
        notes="base_url конфигурируем; известных cache usage shape'ов нет.",
    ),
    "local": ProviderCacheCapability(
        provider="local",
        brain_module="llm.local_http_brain",
        serialization=_CHAT_SERIALIZATION + "; tools {type:function,function:{...}}",
        breakpoint_insertion=_CHAT_BREAKPOINT,
        cache_control="not_sent",
        provider_support="not_verified_live",
        usage_cache_shapes=("prompt_tokens_details.cached_tokens",),
        cache_accounting="unknown",
        pinning="single_endpoint_no_affinity",
        notes=(
            "Произвольный OpenAI-compatible endpoint (Ollama/LM Studio/custom-*); "
            "поддержка cache зависит от конкретного сервера и не проверена. "
            "request_binding hash уже фиксирует маршрут для qualification."
        ),
    ),
    "chatgpt-plan": ProviderCacheCapability(
        provider="chatgpt-plan",
        brain_module="llm.chatgpt_plan_brain",
        serialization=_RESPONSES_SERIALIZATION + "; tools namespace slavikai",
        breakpoint_insertion=_RESPONSES_BREAKPOINT,
        cache_control="not_sent",
        provider_support="not_verified_live",
        usage_cache_shapes=("input_tokens_details.cached_tokens",),
        cache_accounting="subset_of_prompt",
        pinning="single_endpoint_no_affinity",
        notes=(
            "Фиксированный api.openai.com/v1/responses, store=False; "
            "prompt_cache_key не отправляется."
        ),
    ),
}


def cache_capability_for(provider: str) -> ProviderCacheCapability | None:
    """Capability по id провайдера; custom-*/chatgpt-plan-* нормализуются.

    Неизвестный провайдер — None (unknown), а не выдуманная capability.
    """
    # Bare "chatgpt-plan" — ключ шаблона таблицы, не маршрут: factory
    # принимает только квалифицированный chatgpt-plan-<32hex>.
    if provider in PROVIDER_CACHE_CAPABILITIES and provider != "chatgpt-plan":
        return PROVIDER_CACHE_CAPABILITIES[provider]
    # Только квалифицированные dynamic id, которые принимает factory:
    # custom-evil / chatgpt-plan-evil — unknown, а не известная capability.
    if is_custom_provider_id(provider):
        return PROVIDER_CACHE_CAPABILITIES["local"]
    if is_chatgpt_plan_provider(provider):
        return PROVIDER_CACHE_CAPABILITIES["chatgpt-plan"]
    return None
