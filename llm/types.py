from __future__ import annotations

import math
import re
from collections.abc import Mapping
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


class FrozenHeaders(dict[str, str]):
    """Immutable headers that survive deepcopy/asdict."""

    def _blocked(self, *args: object, **kwargs: object) -> None:
        raise TypeError("extra_headers are immutable")

    __setitem__ = _blocked
    __delitem__ = _blocked
    clear = _blocked
    pop = _blocked  # type: ignore[assignment]
    popitem = _blocked  # type: ignore[assignment]
    setdefault = _blocked  # type: ignore[assignment]
    update = _blocked
    __ior__ = _blocked  # type: ignore[assignment]

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenHeaders:
        return self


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
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    system_prompt: str | None = None
    mode: Literal["default", "planner"] = "default"
    thinking_enabled: bool = False
    reasoning_effort: Literal["instant", "low", "medium", "high", "max"] | None = None
    reasoning_summary: bool | None = None
    reasoning_summary_wait: bool | None = None
    diffusing: bool | None = None
    web_search_enabled: bool = False
    context_limit_tokens: int | None = None
    input_budget_chars: int | None = None
    context_limit_source: ContextLimitSource | None = None

    def __post_init__(self) -> None:
        for name in ("provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"{name} must be a non-empty string without padding")
        for name in ("temperature", "top_p"):
            value = getattr(self, name)
            if value is None and name == "top_p":
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or abs(value) > 2**53 - 1
                or not math.isfinite(value)
                or value < 0
                or (name == "top_p" and value > 1)
            ):
                raise ValueError(f"{name} must be a finite number in range")
        for name in ("thinking_enabled", "web_search_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in ("reasoning_summary", "reasoning_summary_wait", "diffusing"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean or None")
        for name in ("base_url", "api_key", "system_prompt"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a string or None")
        if not isinstance(self.extra_headers, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.extra_headers.items()
        ):
            raise ValueError("extra_headers must be dict[str, str]")
        seen_headers: set[str] = set()
        for header_key, header_value in self.extra_headers.items():
            normalized = header_key.strip().lower()
            if (
                not normalized
                or normalized in seen_headers
                or any(c in header_key for c in "\r\n:")
                or any(c in header_value for c in "\r\n")
            ):
                raise ValueError("extra_headers names/values are invalid")
            seen_headers.add(normalized)
            if normalized in ("authorization", "content-type"):
                raise ValueError("extra_headers must not override Authorization/Content-Type")
            try:
                header_key.encode("utf-8")
                header_value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("extra_headers must be utf-8 encodable") from exc
        object.__setattr__(self, "extra_headers", FrozenHeaders(self.extra_headers))
        if self.mode not in ("default", "planner"):
            raise ValueError("mode must be default or planner")
        if self.reasoning_effort not in (None, "instant", "low", "medium", "high", "max"):
            raise ValueError("reasoning_effort is invalid")
        for name in ("provider", "model", "base_url", "api_key", "system_prompt"):
            value = getattr(self, name)
            if isinstance(value, str):
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise ValueError(f"{name} must be utf-8 encodable") from exc
        for name in ("max_tokens", "context_limit_tokens", "input_budget_chars"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 2**53 - 1:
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

    def __post_init__(self) -> None:
        for value in (self.prompt_tokens, self.completion_tokens, self.total_tokens):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("usage counters must be non-negative int")
        for cache_value in (self.cache_read_tokens, self.cache_write_tokens):
            if cache_value is not None and (
                isinstance(cache_value, bool) or not isinstance(cache_value, int) or cache_value < 0
            ):
                raise ValueError("usage counters must be non-negative int")
        if self.total_tokens < self.prompt_tokens + self.completion_tokens:
            raise ValueError("total_tokens must cover prompt+completion")
        if self.cache_accounting not in (None, "subset_of_prompt"):
            raise ValueError("unknown cache_accounting")
        if (
            self.cache_accounting == "subset_of_prompt"
            and self.cache_read_tokens is not None
            and self.cache_read_tokens > self.prompt_tokens
        ):
            raise ValueError("cache_read exceeds prompt")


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
