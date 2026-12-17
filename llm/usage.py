from __future__ import annotations

from llm.types import CacheAccounting, LLMUsage
from shared.models import JSONValue


def _valid_count(value: JSONValue) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _details_cached_tokens(raw: dict[str, JSONValue], key: str) -> int | None:
    """cached_tokens из *_tokens_details; None — поля нет или оно невалидно."""
    details = raw.get(key)
    if not isinstance(details, dict) or "cached_tokens" not in details:
        return None
    return _valid_count(details.get("cached_tokens"))


def _cache_fields(
    raw: dict[str, JSONValue],
) -> tuple[int | None, int | None, CacheAccounting | None]:
    """Cache read/write из известных shape'ов ответа провайдера.

    Shape'ы не подтверждены live для маршрутов SlavikAI (см. таблицу
    llm.capabilities.PROVIDER_CACHE_CAPABILITIES); парсинг defensive:
    невалидное или конфликтующее значение даёт unknown (None), а не ноль
    и не угаданную семантику.
    """
    candidates: list[tuple[int | None, int | None, CacheAccounting | None]] = []
    # Присутствующий, но невалидный shape — конфликтующее свидетельство,
    # а не отсутствие данных: рядом с валидным shape он даёт unknown,
    # а не молча игнорируется (Slice 37).
    invalid_shape = False

    for key in ("prompt_tokens_details", "input_tokens_details"):
        if key in raw:
            details = raw.get(key)
            if not isinstance(details, dict):
                invalid_shape = True
            elif "cached_tokens" in details and _valid_count(details.get("cached_tokens")) is None:
                invalid_shape = True
            candidates.append((_details_cached_tokens(raw, key), None, "subset_of_prompt"))
    if "prompt_cache_hit_tokens" in raw or "prompt_cache_miss_tokens" in raw:
        # prompt_cache_miss_tokens намеренно не маппится в cache_write: miss != write.
        # Но присутствующий невалидный miss — невалидная часть shape.
        if (
            "prompt_cache_miss_tokens" in raw
            and _valid_count(raw.get("prompt_cache_miss_tokens")) is None
        ):
            invalid_shape = True
        if _valid_count(raw.get("prompt_cache_hit_tokens")) is None:
            invalid_shape = True
        candidates.append(
            (_valid_count(raw.get("prompt_cache_hit_tokens")), None, "subset_of_prompt")
        )
    if "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw:
        # Anthropic-style shape: в этом репозитории нет native Anthropic
        # brain, форма может прийти только через роутер (OpenRouter/custom),
        # чья нормализация prompt_tokens live не проверена. Read/write
        # записываем, но семантику не угадываем: accounting unknown,
        # fresh не вычисляется до live probe конкретного маршрута.
        read = (
            _valid_count(raw.get("cache_read_input_tokens"))
            if "cache_read_input_tokens" in raw
            else None
        )
        write = (
            _valid_count(raw.get("cache_creation_input_tokens"))
            if "cache_creation_input_tokens" in raw
            else None
        )
        if ("cache_read_input_tokens" in raw and read is None) or (
            "cache_creation_input_tokens" in raw and write is None
        ):
            invalid_shape = True
        candidates.append((read, write, None))

    if invalid_shape:
        return None, None, None
    known = [item for item in candidates if item[0] is not None or item[1] is not None]
    if len(known) != 1:
        # Нет данных либо несколько shape'ов сразу: семантика неоднозначна.
        return None, None, None
    return known[0]


def parse_reported_usage(raw: JSONValue, *, provider: str | None = None) -> LLMUsage | None:
    """Полные сообщённые counters либо unknown; это не проверка billing или quota.

    Ядро (prompt/completion/total) — all-or-nothing, как раньше. Cache-поля
    опциональны: отсутствие/невалидность даёт unknown (None), а не ноль,
    и не отменяет валидное ядро.
    """
    if not isinstance(raw, dict):
        return None
    counts: list[int] = []
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = _valid_count(raw.get(key))
        if value is None:
            return None
        counts.append(value)
    if counts[2] < counts[0] + counts[1]:
        return None
    cache_read, cache_write, accounting = _cache_fields(raw)
    hit = _valid_count(raw.get("prompt_cache_hit_tokens"))
    miss = _valid_count(raw.get("prompt_cache_miss_tokens"))
    if (
        accounting == "subset_of_prompt"
        and cache_read is not None
        and (
            cache_read > counts[0]
            or (hit is not None and miss is not None and hit + miss != counts[0])
        )
    ):
        cache_read, cache_write, accounting = None, None, None
    if provider is not None:
        from llm.capabilities import cache_capability_for

        capability = cache_capability_for(provider)
        if capability is None or capability.cache_accounting != "subset_of_prompt":
            accounting = None
    return LLMUsage(
        prompt_tokens=counts[0],
        completion_tokens=counts[1],
        total_tokens=counts[2],
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cache_accounting=accounting,
    )


def fresh_prompt_tokens(usage: LLMUsage) -> int | None:
    """Свежие (не из cache) prompt-токены; None, если семантика неизвестна.

    subset_of_prompt: cache_read входит в prompt_tokens,
    fresh = max(0, prompt - cache_read); нужен известный cache_read.
    Неизвестная семантика (accounting=None) — fresh unknown, не угадываем.
    """
    if usage.cache_accounting == "subset_of_prompt" and usage.cache_read_tokens is not None:
        return max(0, usage.prompt_tokens - usage.cache_read_tokens)
    return None


def sum_reported_usage(first: LLMUsage, second: LLMUsage) -> LLMUsage:
    """Сумма reported usage двух вызовов без фабрикации нулей.

    Cache суммируется только если известен у обоих и семантика совпадает
    (включая оба unknown — сумма сохраняет unknown); иначе результат —
    unknown (None). Потребители агрегации (tool loop,
    auto preset) должны использовать этот helper вместо явного конструктора
    из трёх полей, иначе cache-поля молча теряются.
    """
    cache_read: int | None = None
    cache_write: int | None = None
    accounting: CacheAccounting | None = None
    # Одинаковая семантика, включая оба unknown: read/write суммируются,
    # unknown сохраняется. Известная + неизвестная — результат unknown.
    if first.cache_accounting == second.cache_accounting:
        accounting = first.cache_accounting
        if first.cache_read_tokens is not None and second.cache_read_tokens is not None:
            cache_read = first.cache_read_tokens + second.cache_read_tokens
        if first.cache_write_tokens is not None and second.cache_write_tokens is not None:
            cache_write = first.cache_write_tokens + second.cache_write_tokens
    return LLMUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cache_accounting=accounting,
    )
