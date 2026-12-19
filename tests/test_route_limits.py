"""Slice 19: K-13 route limits — явный лимит, резерв в токенах, unknown."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from config.model_store import (
    load_model_configs,
    model_config_from_dict,
    model_config_to_dict,
    save_model_configs,
)
from llm.generation_observer import GenerationObserver
from llm.prompt_assembly import plan_route_prompt_assembly
from llm.route_capability import route_capability_report_for_config
from llm.route_limits import route_context_budget
from llm.types import ModelConfig, ToolSpec
from shared.models import LLMMessage


@dataclass(frozen=True)
class FakeView:
    iteration: int
    stream: bool
    messages: tuple[LLMMessage, ...]
    tools: tuple[ToolSpec, ...] | None = None


def _view(*contents: str) -> FakeView:
    return FakeView(
        iteration=0,
        stream=False,
        messages=tuple(
            LLMMessage(role="system" if i == 0 else "user", content=c)
            for i, c in enumerate(contents)
        ),
    )


def test_no_limit_is_explicit_unknown_not_default() -> None:
    budget = route_context_budget(ModelConfig(provider="deepseek", model="m"))
    assert budget.state == "unknown"
    assert budget.char_budget_state == "unknown"
    assert budget.token_budget_state == "unknown"
    assert budget.budget_chars is None
    assert budget.input_token_budget_tokens is None
    assert budget.over_budget_chars(10**9) is None
    assert budget.as_dict()["state"] == "unknown"


def test_output_reserve_alone_is_partial_and_not_input_limit() -> None:
    budget = route_context_budget(ModelConfig(provider="deepseek", model="m", max_tokens=4096))
    assert budget.state == "partial"
    assert budget.output_reserve_tokens == 4096
    assert budget.budget_chars is None
    assert budget.input_token_budget_tokens is None
    assert budget.over_budget_chars(10**9) is None


def test_token_limit_without_char_budget_is_partial_no_conversion() -> None:
    budget = route_context_budget(
        ModelConfig(
            provider="deepseek",
            model="m",
            max_tokens=4096,
            context_limit_tokens=128000,
            context_limit_source="verified_capability",
        )
    )
    assert budget.state == "partial"
    assert budget.token_budget_state == "known"
    assert budget.input_token_budget_tokens == 128000 - 4096
    # Токены в символы не пересчитываются: char-вердикта нет.
    assert budget.budget_chars is None
    assert budget.over_budget_chars(10**9) is None


def test_full_route_budget_is_known() -> None:
    budget = route_context_budget(
        ModelConfig(
            provider="local",
            model="qwen",
            max_tokens=2048,
            context_limit_tokens=32768,
            input_budget_chars=60000,
            context_limit_source="route_configuration",
        )
    )
    assert budget.state == "known"
    assert budget.budget_chars == 60000
    assert budget.input_token_budget_tokens == 32768 - 2048
    assert budget.over_budget_chars(60000) is False
    assert budget.over_budget_chars(60001) is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_limit_tokens": 1000},  # нет источника
        {"input_budget_chars": 1000},  # нет источника
        {"context_limit_source": "route_configuration"},  # источник без лимита
        {
            "context_limit_tokens": 1000,
            "context_limit_source": "documentation",  # type: ignore[dict-item]
        },
        {"context_limit_tokens": 0, "context_limit_source": "route_configuration"},
        {"context_limit_tokens": -5, "context_limit_source": "route_configuration"},
        {"context_limit_tokens": True, "context_limit_source": "route_configuration"},
        {"input_budget_chars": 1.5, "context_limit_source": "route_configuration"},
        {"max_tokens": 0},
        {"max_tokens": -1},
        {"max_tokens": True},
        {
            "max_tokens": 1000,
            "context_limit_tokens": 1000,
            "context_limit_source": "verified_capability",
        },
        {
            "max_tokens": 2000,
            "context_limit_tokens": 1000,
            "context_limit_source": "verified_capability",
        },
    ],
)
def test_invalid_route_limit_config_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ModelConfig(provider="deepseek", model="m", **kwargs)  # type: ignore[arg-type]


def test_route_limits_survive_model_store_roundtrip(tmp_path: Path) -> None:
    cfg = ModelConfig(
        provider="local",
        model="qwen",
        max_tokens=2048,
        context_limit_tokens=32768,
        input_budget_chars=60000,
        context_limit_source="route_configuration",
    )
    path = tmp_path / "model.json"
    save_model_configs(cfg, path)
    loaded = load_model_configs(path)
    assert loaded == cfg
    assert model_config_from_dict(model_config_to_dict(cfg)) == cfg


def test_legacy_config_without_limits_loads_as_unknown() -> None:
    loaded = model_config_from_dict({"provider": "deepseek", "model": "m"})
    assert loaded.context_limit_tokens is None
    assert loaded.input_budget_chars is None
    assert route_context_budget(loaded).state == "unknown"


def test_invalid_saved_limit_is_rejected_on_load() -> None:
    with pytest.raises(ValueError):
        model_config_from_dict({"provider": "deepseek", "model": "m", "context_limit_tokens": 1000})


def test_observer_unknown_budget_has_no_verdict() -> None:
    budget = route_context_budget(ModelConfig(provider="deepseek", model="m"))
    observer = GenerationObserver(route_budget=budget)
    observation = observer(_view("system", "hello"))
    assert observation.over_budget is None
    assert observation.budget_state == "unknown"
    assert observation.budget_chars is None
    assert observer.summary().unknown_budget_iterations == 1
    assert observer.summary().over_budget_iterations == 0


def test_observer_token_only_budget_is_partial_without_char_verdict() -> None:
    budget = route_context_budget(
        ModelConfig(
            provider="deepseek",
            model="m",
            max_tokens=100,
            context_limit_tokens=1000,
            context_limit_source="verified_capability",
        )
    )
    observation = GenerationObserver(route_budget=budget)(_view("system", "x" * 5000))
    assert observation.over_budget is None
    assert observation.budget_state == "partial"
    assert observation.context_limit_tokens == 1000
    assert observation.output_reserve_tokens == 100
    assert observation.limit_source == "verified_capability"


def test_observer_known_budget_verdict_and_conflict() -> None:
    budget = route_context_budget(
        ModelConfig(
            provider="local",
            model="qwen",
            max_tokens=100,
            context_limit_tokens=1000,
            input_budget_chars=10,
            context_limit_source="route_configuration",
        )
    )
    observation = GenerationObserver(route_budget=budget)(_view("system", "hello"))
    assert observation.over_budget is True
    assert observation.budget_state == "known"
    assert observation.budget_chars == 10
    with pytest.raises(ValueError, match="conflicts"):
        GenerationObserver(budget_chars=11, route_budget=budget)
    # Совпадающий явный бюджет допустим.
    GenerationObserver(budget_chars=10, route_budget=budget)


def test_route_assembly_unknown_budget_builds_no_plan() -> None:
    budget = route_context_budget(ModelConfig(provider="deepseek", model="m", max_tokens=4096))
    result = plan_route_prompt_assembly(budget, system_texts=["sys"])
    assert result.state == "unknown"
    assert result.plan is None
    assert result.route_budget.output_reserve_tokens == 4096


def test_route_assembly_counts_tools_and_keeps_reserve_in_tokens() -> None:
    budget = route_context_budget(
        ModelConfig(
            provider="local",
            model="qwen",
            max_tokens=2048,
            context_limit_tokens=32768,
            input_budget_chars=10000,
            context_limit_source="route_configuration",
        )
    )
    result = plan_route_prompt_assembly(
        budget,
        system_texts=["s" * 100],
        tools=[ToolSpec(name="read_file", description="Read a file")],
    )
    assert result.state == "feasible"
    assert result.plan is not None
    assert result.plan.tool_schemas_chars > 0
    # Резерв ответа не пересчитан в символы и не съел char-бюджет входа.
    assert result.plan.output_reserve_chars == 0
    assert result.plan.history_budget_chars == 10000 - result.plan.fixed_chars
    assert result.route_budget.output_reserve_tokens == 2048


def test_route_assembly_infeasible_is_explicit() -> None:
    budget = route_context_budget(
        ModelConfig(
            provider="local",
            model="qwen",
            input_budget_chars=50,
            context_limit_source="route_configuration",
        )
    )
    result = plan_route_prompt_assembly(budget, system_texts=["s" * 100])
    assert result.state == "infeasible"
    assert result.plan is not None
    assert result.plan.shortfall_chars == 51


def test_capability_report_shows_budget_state() -> None:
    unknown = route_capability_report_for_config(ModelConfig(provider="deepseek", model="m"))
    assert unknown.context_budget is not None
    assert unknown.context_budget.state == "unknown"
    assert "context_budget_unknown" in unknown.discrepancies

    known = route_capability_report_for_config(
        ModelConfig(
            provider="deepseek",
            model="m",
            max_tokens=100,
            context_limit_tokens=1000,
            input_budget_chars=5000,
            context_limit_source="verified_capability",
        )
    )
    assert known.context_budget is not None
    assert known.context_budget.state == "known"
    assert "context_budget_unknown" not in known.discrepancies
    assert "context_budget_partial" not in known.discrepancies


def _full_config(provider: str, **kwargs: object) -> ModelConfig:
    return ModelConfig(
        provider=provider,
        model="m",
        max_tokens=1000,
        context_limit_tokens=10000,
        input_budget_chars=5000,
        context_limit_source="route_configuration",
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "provider", ["deepseek", "openrouter", "inception", "local", "custom-" + "b" * 32]
)
def test_chat_route_reserve_is_effective(provider: str) -> None:
    budget = route_context_budget(_full_config(provider))
    assert budget.output_reserve_sent is True
    assert budget.effective_output_reserve_tokens == 1000
    assert budget.state == "known"
    assert budget.input_token_budget_tokens == 9000


def test_xai_chat_reserve_sent_but_web_search_reserve_not_sent() -> None:
    chat = route_context_budget(_full_config("xai"))
    assert chat.output_reserve_sent is True
    assert chat.state == "known"

    responses = route_context_budget(_full_config("xai", web_search_enabled=True))
    assert responses.output_reserve_sent is False
    assert responses.effective_output_reserve_tokens is None
    assert responses.state == "partial"
    assert responses.input_token_budget_tokens is None


def test_chatgpt_plan_reserve_configured_but_not_sent() -> None:
    budget = route_context_budget(_full_config("chatgpt-plan-" + "c" * 32))
    assert budget.output_reserve_tokens == 1000
    assert budget.output_reserve_sent is False
    assert budget.state == "partial"


def test_unknown_provider_reserve_sent_is_unknown() -> None:
    budget = route_context_budget(_full_config("mystery"))
    assert budget.output_reserve_sent is None
    assert budget.effective_output_reserve_tokens is None
    assert budget.state == "partial"
