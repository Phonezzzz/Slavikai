"""Slice 12: configured vs effective capability маршрута."""

from __future__ import annotations

import pytest

from llm.route_capability import route_capability_report


def test_default_configuration_matches_effective_facts() -> None:
    report = route_capability_report(provider="deepseek", model="deepseek-chat")
    assert report.matches_configuration
    assert not report.effective_cache_control_sent
    assert not report.effective_pinning
    assert report.capability is not None
    assert report.discrepancies == ("provider_support_not_verified_live",)


def test_requested_cache_and_pinning_are_explicit_discrepancies() -> None:
    report = route_capability_report(
        provider="openrouter",
        model="some/model",
        configured_cache_control=True,
        configured_pinning=True,
    )
    assert not report.matches_configuration
    assert "cache_control_requested_but_not_sent" in report.discrepancies
    assert "pinning_requested_but_unavailable" in report.discrepancies


def test_custom_provider_normalizes_to_local_capability() -> None:
    report = route_capability_report(provider="custom-ollama", model="qwen")
    assert report.capability is not None
    assert report.capability.provider == "local"


def test_unknown_provider_is_unknown_not_invented() -> None:
    report = route_capability_report(provider="mystery", model="x")
    assert report.capability is None
    assert not report.matches_configuration
    assert report.discrepancies == ("unknown_provider",)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        route_capability_report(provider="", model="x")
    with pytest.raises(ValueError):
        route_capability_report(provider="deepseek", model=" ")
    with pytest.raises(ValueError):
        route_capability_report(
            provider="deepseek",
            model="x",
            configured_cache_control=1,  # type: ignore[arg-type]
        )
