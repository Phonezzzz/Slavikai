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


@dataclass(frozen=True)
class ModelConfig:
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


CacheAccounting = Literal["subset_of_prompt", "separate_from_prompt"]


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
