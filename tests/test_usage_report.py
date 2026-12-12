"""Slice 11: агрегация reported usage по маршрутам."""

from __future__ import annotations

import pytest

from llm.types import LLMUsage
from llm.usage_report import UsageSample, aggregate_usage


def _usage(prompt: int, completion: int, cache_read: int | None = None) -> LLMUsage:
    return LLMUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        cache_read_tokens=cache_read,
        cache_accounting="subset_of_prompt" if cache_read is not None else None,
    )


def test_aggregates_routes_with_fresh_and_ratio() -> None:
    report = aggregate_usage(
        [
            UsageSample("deepseek", "chat", _usage(1000, 100, cache_read=800)),
            UsageSample("deepseek", "chat", _usage(1000, 50, cache_read=600)),
            UsageSample("local", "qwen", _usage(500, 20)),
        ]
    )
    assert report.total_calls == 3
    assert [route.provider for route in report.routes] == ["deepseek", "local"]
    deepseek = report.routes[0]
    assert deepseek.calls == 2
    assert deepseek.prompt_tokens == 2000
    assert deepseek.cache_read_tokens == 1400
    assert deepseek.fresh_prompt_tokens == 600
    assert deepseek.cache_hit_ratio == pytest.approx(0.7)
    local = report.routes[1]
    assert local.fresh_prompt_tokens is None
    assert local.cache_hit_ratio is None


def test_unknown_usage_call_makes_route_totals_unknown() -> None:
    report = aggregate_usage(
        [
            UsageSample("deepseek", "chat", _usage(1000, 100, cache_read=800)),
            UsageSample("deepseek", "chat", None),
        ]
    )
    route = report.routes[0]
    assert route.unknown_usage_calls == 1
    assert report.unknown_usage_calls == 1
    assert route.prompt_tokens == 1000  # сумма только reported
    assert route.cache_read_tokens is None
    assert route.fresh_prompt_tokens is None
    assert route.cache_hit_ratio is None


def test_mixed_cache_semantics_is_unknown() -> None:
    mixed = LLMUsage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        cache_read_tokens=50,
        cache_accounting=None,
    )
    report = aggregate_usage(
        [
            UsageSample("openrouter", "m", _usage(100, 10, cache_read=50)),
            UsageSample("openrouter", "m", mixed),
        ]
    )
    route = report.routes[0]
    assert route.cache_accounting is None
    assert route.fresh_prompt_tokens is None
    assert route.cache_hit_ratio is None


def test_empty_and_deterministic_order() -> None:
    assert aggregate_usage([]).routes == ()
    samples = [
        UsageSample("b", "m2", _usage(10, 1)),
        UsageSample("a", "m1", _usage(10, 1)),
        UsageSample("b", "m1", _usage(10, 1)),
    ]
    first = aggregate_usage(samples)
    second = aggregate_usage(reversed(samples))
    assert first == second
    assert [(r.provider, r.model) for r in first.routes] == [
        ("a", "m1"),
        ("b", "m1"),
        ("b", "m2"),
    ]


def test_sample_requires_route_identity() -> None:
    with pytest.raises(ValueError):
        UsageSample("", "m", None)
    with pytest.raises(ValueError):
        UsageSample("p", " ", None)


def test_mixed_semantics_cache_counters_are_not_summed() -> None:
    """Регрессия Codex P2 PR #341: cache разных shape'ов не складывается."""
    other = LLMUsage(
        prompt_tokens=100,
        completion_tokens=10,
        total_tokens=110,
        cache_read_tokens=50,
        cache_write_tokens=5,
        cache_accounting=None,
    )
    report = aggregate_usage(
        [
            UsageSample("openrouter", "m", _usage(100, 10, cache_read=50)),
            UsageSample("openrouter", "m", other),
        ]
    )
    route = report.routes[0]
    assert route.cache_read_tokens is None
    assert route.cache_write_tokens is None


def test_cache_read_above_prompt_gives_no_ratio() -> None:
    """Регрессия Codex P2 PR #341: ratio не публикуется вне [0, 1]."""
    report = aggregate_usage([UsageSample("deepseek", "chat", _usage(100, 10, cache_read=150))])
    route = report.routes[0]
    assert route.cache_hit_ratio is None
    assert route.fresh_prompt_tokens == 0
