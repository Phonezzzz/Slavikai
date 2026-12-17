"""Lane B: capability-таблица по коду brains + cache usage accounting.

Фикстуры shape'ов — известные форматы ответов провайдеров; live для
маршрутов SlavikAI не проверены (см. llm.capabilities), поэтому тесты
фиксируют defensive-парсинг и честную семантику, а не claim поддержки.
"""

import pytest

from llm.capabilities import PROVIDER_CACHE_CAPABILITIES, cache_capability_for
from llm.types import LLMUsage
from llm.usage import fresh_prompt_tokens, parse_reported_usage, sum_reported_usage

CORE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


def test_capability_table_covers_all_factory_providers():
    assert set(PROVIDER_CACHE_CAPABILITIES) == {
        "openrouter",
        "deepseek",
        "xai",
        "inception",
        "local",
        "chatgpt-plan",
    }
    for capability in PROVIDER_CACHE_CAPABILITIES.values():
        # Факт из кода: ни один brain не отправляет cache control,
        # поддержка провайдером live не проверялась.
        assert capability.cache_control == "not_sent"
        assert capability.provider_support == "not_verified_live"
        assert capability.breakpoint_insertion.startswith("нет")


def test_capability_lookup_normalizes_dynamic_ids_and_rejects_unknown():
    assert cache_capability_for("deepseek").provider == "deepseek"
    assert cache_capability_for("custom-" + "0" * 32).provider == "local"
    assert cache_capability_for("chatgpt-plan-" + "a" * 32).provider == "chatgpt-plan"
    assert cache_capability_for("unknown-provider") is None


def test_openrouter_pinning_is_router_uncontrolled():
    capability = PROVIDER_CACHE_CAPABILITIES["openrouter"]
    assert capability.pinning == "router_uncontrolled_no_routing_fields"
    assert capability.cache_accounting == "unknown"


def test_usage_without_cache_fields_is_unknown_not_zero():
    usage = parse_reported_usage(dict(CORE))
    assert usage == LLMUsage(100, 10, 110)
    assert usage.cache_read_tokens is None
    assert usage.cache_write_tokens is None
    assert usage.cache_accounting is None
    assert fresh_prompt_tokens(usage) is None


@pytest.mark.parametrize("details_key", ["prompt_tokens_details", "input_tokens_details"])
def test_details_cached_tokens_is_subset_of_prompt(details_key):
    usage = parse_reported_usage({**CORE, details_key: {"cached_tokens": 80}})
    assert usage.cache_read_tokens == 80
    assert usage.cache_write_tokens is None
    assert usage.cache_accounting == "subset_of_prompt"
    assert fresh_prompt_tokens(usage) == 20


def test_deepseek_hit_tokens_subset_and_miss_is_not_write():
    usage = parse_reported_usage(
        {**CORE, "prompt_cache_hit_tokens": 64, "prompt_cache_miss_tokens": 36}
    )
    assert usage.cache_read_tokens == 64
    assert usage.cache_write_tokens is None
    assert usage.cache_accounting == "subset_of_prompt"
    assert fresh_prompt_tokens(usage) == 36


def test_anthropic_style_accounting_unknown_until_live_probe():
    # Нет native Anthropic brain: форма приходит через роутер, чья
    # нормализация prompt_tokens не проверена live. Read/write записаны,
    # семантика не угадывается, fresh не вычисляется.
    usage = parse_reported_usage(
        {**CORE, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5}
    )
    assert usage.cache_read_tokens == 80
    assert usage.cache_write_tokens == 5
    assert usage.cache_accounting is None
    assert fresh_prompt_tokens(usage) is None


@pytest.mark.parametrize(
    "raw",
    [
        {**CORE, "prompt_tokens_details": {"cached_tokens": -1}},
        {**CORE, "prompt_tokens_details": {"cached_tokens": True}},
        {**CORE, "prompt_tokens_details": {"cached_tokens": "80"}},
        {**CORE, "prompt_tokens_details": "nope"},
        {**CORE, "prompt_cache_hit_tokens": 2.5},
        {**CORE, "cache_read_input_tokens": None},
    ],
)
def test_invalid_cache_fields_become_unknown_core_kept(raw):
    usage = parse_reported_usage(raw)
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (100, 10, 110)
    assert usage.cache_read_tokens is None
    assert usage.cache_accounting is None
    assert fresh_prompt_tokens(usage) is None


def test_conflicting_shapes_become_unknown():
    usage = parse_reported_usage(
        {
            **CORE,
            "prompt_tokens_details": {"cached_tokens": 80},
            "cache_read_input_tokens": 80,
        }
    )
    assert usage.cache_read_tokens is None
    assert usage.cache_accounting is None


def test_explicit_zero_cache_is_reported_not_unknown():
    usage = parse_reported_usage({**CORE, "prompt_tokens_details": {"cached_tokens": 0}})
    assert usage.cache_read_tokens == 0
    assert fresh_prompt_tokens(usage) == 100


def test_cache_unknown_when_cache_read_exceeds_prompt():
    usage = parse_reported_usage({**CORE, "prompt_cache_hit_tokens": 150})
    assert usage is not None
    assert usage.cache_read_tokens is None
    assert fresh_prompt_tokens(usage) is None


def test_core_still_all_or_nothing_with_cache_present():
    assert parse_reported_usage({"prompt_tokens": 1, "prompt_cache_hit_tokens": 1}) is None


def test_sum_usage_sums_cache_only_when_known_and_same_semantics():
    first = parse_reported_usage({**CORE, "prompt_cache_hit_tokens": 40})
    second = parse_reported_usage({**CORE, "prompt_cache_hit_tokens": 60})
    total = sum_reported_usage(first, second)
    assert total == LLMUsage(200, 20, 220, 100, None, "subset_of_prompt")
    assert fresh_prompt_tokens(total) == 100


def test_sum_usage_with_unknown_cache_does_not_fabricate_zero():
    known = parse_reported_usage({**CORE, "prompt_cache_hit_tokens": 40})
    unknown = parse_reported_usage(dict(CORE))
    total = sum_reported_usage(known, unknown)
    assert total.cache_read_tokens is None
    assert total.cache_accounting is None
    assert fresh_prompt_tokens(total) is None


def test_sum_usage_with_unknown_semantics_becomes_unknown():
    subset = parse_reported_usage({**CORE, "prompt_cache_hit_tokens": 40})
    unknown = parse_reported_usage({**CORE, "cache_read_input_tokens": 40})
    total = sum_reported_usage(subset, unknown)
    assert total.cache_read_tokens is None
    assert total.cache_accounting is None


def test_sum_usage_read_and_write_independent():
    # Write суммируется независимо от read внутри известной семантики.
    first = LLMUsage(100, 10, 110, None, 5, "subset_of_prompt")
    second = LLMUsage(100, 10, 110, None, 7, "subset_of_prompt")
    total = sum_reported_usage(first, second)
    assert total.cache_read_tokens is None
    assert total.cache_write_tokens == 12
    assert total.cache_accounting == "subset_of_prompt"


def test_sum_usage_both_unknown_semantics_preserves_sums():
    first = parse_reported_usage(
        {**CORE, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 5}
    )
    second = parse_reported_usage(
        {**CORE, "cache_read_input_tokens": 20, "cache_creation_input_tokens": 7}
    )
    total = sum_reported_usage(first, second)
    assert total.cache_read_tokens == 100
    assert total.cache_write_tokens == 12
    assert total.cache_accounting is None
    assert fresh_prompt_tokens(total) is None


def test_invalid_cache_shape_beside_valid_is_unknown() -> None:
    usage = parse_reported_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 40},
            "prompt_cache_hit_tokens": "40",
        }
    )
    assert usage is not None
    assert usage.cache_read_tokens is None
    assert usage.cache_accounting is None


def test_invalid_details_beside_valid_shape_is_unknown() -> None:
    usage = parse_reported_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "total_tokens": 110,
            "input_tokens_details": {"cached_tokens": -1},
            "cache_read_input_tokens": 40,
        }
    )
    assert usage is not None
    assert usage.cache_read_tokens is None


def test_unknown_accounting_provider_does_not_compute_fresh() -> None:
    raw = {**CORE, "prompt_tokens_details": {"cached_tokens": 80}}
    for provider in ("openrouter", "local", "inception", "custom-foo"):
        usage = parse_reported_usage(raw, provider=provider)
        assert usage is not None
        assert usage.cache_read_tokens == 80
        assert usage.cache_accounting is None
        assert fresh_prompt_tokens(usage) is None
    qualified = parse_reported_usage(raw, provider="chatgpt-plan-" + "a" * 32)
    assert qualified is not None and fresh_prompt_tokens(qualified) == 20
    known = parse_reported_usage(raw, provider="xai")
    assert known is not None and fresh_prompt_tokens(known) == 20
