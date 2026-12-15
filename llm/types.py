from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final, Literal

from shared.models import JSONValue, LLMMessage

CUSTOM_PROVIDER_PREFIX: Final[str] = "custom-"
CUSTOM_PROVIDER_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"custom-[0-9a-f]{32}")


def is_custom_provider_id(provider: str) -> bool:
    """True only for explicitly qualified dynamic provider identities.

    Registered custom providers are minted as ``custom-<32 hex>``; anything
    else must never enter the dynamic OpenAI-compatible factory path.
    """
    return CUSTOM_PROVIDER_ID_PATTERN.fullmatch(provider) is not None


def is_chatgpt_plan_provider(provider: str) -> bool:
    return re.fullmatch(r"chatgpt-plan-[0-9a-f]{32}", provider) is not None


ContextLimitSource = Literal["verified_capability", "route_configuration"]


@dataclass(frozen=True)
class ModelConfig:
    """Конфигурация одного маршрута модели.

    K-13: лимит маршрута задаётся явно и с источником. ``context_limit_tokens``
    — полный проверенный/сконфигурированный лимит контекста в токенах,
    ``input_budget_chars`` — отдельный явный бюджет сериализованного входа
    в символах для char-pipeline. Одно из другого не выводится: пересчёт
    chars <-> tokens по предполагаемому отношению запрещён. ``max_tokens``
    — резерв ответа в токенах, а не лимит входа. Отсутствие лимитов —
    честный unknown, а не значение по умолчанию.
    """

    provider: str
    model: str
    temperature: float = 0.7
    top_p: float | None = None
    max_tokens: int | None = None
    base_url: str | None = None
    api_key: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    system_prompt: str | None = None
    mode: Literal["default", "planner"] = "default"
    thinking_enabled: bool = False
    reasoning_effort: Literal["instant", "low", "medium", "high"] | None = None
    reasoning_summary: bool | None = None
    reasoning_summary_wait: bool | None = None
    diffusing: bool | None = None
    web_search_enabled: bool = False
    context_limit_tokens: int | None = None
    input_budget_chars: int | None = None
    context_limit_source: ContextLimitSource | None = None

    def __post_init__(self) -> None:
        for name in ("max_tokens", "context_limit_tokens", "input_budget_chars"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int when configured")
        has_limit = self.context_limit_tokens is not None or self.input_budget_chars is not None
        if has_limit and self.context_limit_source not in (
            "verified_capability",
            "route_configuration",
        ):
            raise ValueError("context_limit_source is required when a route limit is configured")
        if not has_limit and self.context_limit_source is not None:
            raise ValueError("context_limit_source requires a configured route limit")
        if (
            self.context_limit_tokens is not None
            and self.max_tokens is not None
            and self.max_tokens >= self.context_limit_tokens
        ):
            raise ValueError("max_tokens output reserve must leave room within context limit")


CacheAccounting = Literal["subset_of_prompt"]


@dataclass(frozen=True)
class LLMUsage:
    """Полные reported counters; unknown metadata представлена LLMResult.usage=None.

    Cache-поля опциональны: None означает unknown (провайдер не сообщил или
    shape не распознан), а не ноль. cache_accounting фиксирует семантику
    cache_read_tokens относительно prompt_tokens; без неё fresh-токены не
    вычисляются (llm.usage.fresh_prompt_tokens).
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    cache_accounting: CacheAccounting | None = None


@dataclass(frozen=True)
class WebSearchEvidence:
    requested: bool
    executed: bool
    provider: Literal["xai_native", "local", "none"]
    tool_call_seen: bool = False
    citations_count: int = 0
    local_result_seen: bool = False
    error: str | None = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, JSONValue] = field(default_factory=dict)
    raw_arguments: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, JSONValue] = field(default_factory=dict)


@dataclass
class LLMResult:
    text: str
    reasoning: str | None = None
    usage: LLMUsage | None = None
    raw: dict[str, JSONValue] | None = None
    citations: list[JSONValue] | None = None
    web_search_evidence: WebSearchEvidence | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    responses_items: tuple[dict[str, JSONValue], ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class BrainRequest:
    messages: list[LLMMessage]
    config: ModelConfig
    tools: list[ToolSpec] | None = None
