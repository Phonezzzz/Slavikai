"""Типизированная ошибка провайдера (#678): маршрутизация → loop → auto → UI.

Позитивные и негативные сценарии: ошибка доходит с полями, fallback без
явного списка не срабатывает, при unknown_sent/outcome_unknown нет ни
повтора, ни fallback, а уже выполненные эффекты auto-run не повторяются.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.agent import Agent
from core.agent_response import ResponseFailure
from core.agent_tools import AgentToolsMixin
from core.auto_preset import AutoPresetRunner
from core.provider_error import RouteFallback
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop, ToolLoopExecutionError
from llm.brain_base import Brain
from llm.retry import ProviderRequestError
from llm.route_contract import FallbackPolicy, TypedProviderError
from llm.types import LLMResult, ModelConfig, ToolCall
from shared.auto_models import AutoRunStatus
from shared.models import LLMMessage, ToolResult
from tests.test_auto_preset import _PresetAgent
from tools.tool_registry import ToolRegistry


def _provider_error(**kw: object) -> ProviderRequestError:
    defaults: dict[str, object] = {
        "provider": "deepseek",
        "kind": "model",
        "status_code": 429,
        "retryable": True,
        "attempts": 1,
        "dispatch_state": "responded",
    }
    defaults.update(kw)
    return ProviderRequestError(**defaults)  # type: ignore[arg-type]


class _FakeBrain(Brain):
    def __init__(self, *, text: str = "ok", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls = 0

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del messages, config, tools
        self.calls += 1
        if self.error is not None:
            raise self.error
        return LLMResult(text=self.text)


class _ToolThenUnknownBrain(Brain):
    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages, config=None, tools=None):  # noqa: ANN001
        del config, tools
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                text="",
                tool_calls=[
                    ToolCall(id="echo-1", name="echo", arguments={"value": messages[-1].content})
                ],
            )
        raise _provider_error(
            kind="network",
            status_code=None,
            retryable=False,
            dispatch_state="unknown_sent",
        )


def _registry_with_echo(executions: list[str]) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        "echo",
        lambda request: executions.append(request.name) or ToolResult.success({"output": "ok"}),
        capability="read",
    )
    return registry


def test_typed_error_reaches_agent_response_with_all_fields(tmp_path: Path) -> None:
    error = _provider_error(
        status_code=401,
        retryable=False,
        provider_error_code="invalid_api_key",
    )
    agent = Agent(
        brain=_FakeBrain(error=error),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    response = agent.respond([LLMMessage(role="user", content="hello")])
    assert response.failure is not None
    assert response.failure.typed_error == {
        "code": "auth_failed",
        "provider": "deepseek",
        "retryable": False,
        "dispatch_state": "responded",
        "outcome_unknown": False,
        "status_code": 401,
        "provider_error_code": "invalid_api_key",
    }


def test_unknown_outcome_message_requires_manual_check(tmp_path: Path) -> None:
    error = _provider_error(
        kind="network",
        status_code=None,
        retryable=False,
        dispatch_state="unknown_sent",
    )
    agent = Agent(
        brain=_FakeBrain(error=error),
        memory_companion_db_path=str(tmp_path / "mc.db"),
        memory_inbox_db_path=str(tmp_path / "inbox.db"),
    )
    response = agent.respond([LLMMessage(role="user", content="hello")])
    assert response.failure is not None
    typed = response.failure.typed_error
    assert typed is not None
    assert typed["code"] == "outcome_unknown"
    assert typed["outcome_unknown"] is True
    assert typed["retryable"] is False
    assert typed["dispatch_state"] == "unknown_sent"
    assert "вручную" in response.text
    assert "Детали:" not in response.text


def test_fallback_switches_route_only_with_explicit_list() -> None:
    primary = _FakeBrain(error=_provider_error(provider_error_code="insufficient_quota"))
    fallback = _FakeBrain(text="from-fallback")
    built: list[tuple[str, str]] = []

    def factory(config: ModelConfig) -> Brain:
        built.append((config.provider, config.model))
        return fallback

    policy = FallbackPolicy(routes=(ModelConfig(provider="openrouter", model="m2"),))
    route_fallback = RouteFallback(
        brain=primary,
        config=ModelConfig(provider="deepseek", model="m1"),
        policy=policy,
        brain_factory=factory,
    )
    result = AgentToolLoop().run(
        brain=primary,
        gateway=ToolGateway(ToolRegistry()),
        messages=[LLMMessage(role="user", content="hi")],
        tools=[],
        config=ModelConfig(provider="deepseek", model="m1"),
        route_fallback=route_fallback,
    )
    assert result.text == "from-fallback"
    assert primary.calls == 1
    assert fallback.calls == 1
    assert built == [("openrouter", "m2")]
    assert result.route_change is not None
    assert result.route_change.to_ui_dict() == {
        "from": {"provider": "deepseek", "model": "m1"},
        "to": {"provider": "openrouter", "model": "m2"},
        "error_code": "quota_exhausted",
    }


def test_fallback_without_explicit_list_does_not_run() -> None:
    primary_error = _provider_error(status_code=401, retryable=False)
    primary = _FakeBrain(error=primary_error)
    fallback = _FakeBrain(text="must-not-run")
    built: list[ModelConfig] = []
    route_fallback = RouteFallback(
        brain=primary,
        config=ModelConfig(provider="deepseek", model="m1"),
        policy=FallbackPolicy(),
        brain_factory=lambda config: built.append(config) or fallback,
    )
    with pytest.raises(ToolLoopExecutionError) as caught:
        AgentToolLoop().run(
            brain=primary,
            gateway=ToolGateway(ToolRegistry()),
            messages=[LLMMessage(role="user", content="hi")],
            tools=[],
            config=ModelConfig(provider="deepseek", model="m1"),
            route_fallback=route_fallback,
        )
    assert primary.calls == 1
    assert fallback.calls == 0
    assert built == []
    assert caught.value.result.typed_error is not None
    assert caught.value.result.typed_error["code"] == "auth_failed"
    assert route_fallback.last_change is None


def test_unknown_sent_never_retries_or_falls_back() -> None:
    primary = _FakeBrain(
        error=_provider_error(
            kind="network",
            status_code=None,
            retryable=False,
            dispatch_state="unknown_sent",
        )
    )
    fallback = _FakeBrain(text="must-not-run")
    built: list[ModelConfig] = []
    policy = FallbackPolicy(routes=(ModelConfig(provider="openrouter", model="m2"),))
    route_fallback = RouteFallback(
        brain=primary,
        config=ModelConfig(provider="deepseek", model="m1"),
        policy=policy,
        brain_factory=lambda config: built.append(config) or fallback,
    )
    with pytest.raises(ToolLoopExecutionError) as caught:
        AgentToolLoop().run(
            brain=primary,
            gateway=ToolGateway(ToolRegistry()),
            messages=[LLMMessage(role="user", content="hi")],
            tools=[],
            config=ModelConfig(provider="deepseek", model="m1"),
            route_fallback=route_fallback,
        )
    assert primary.calls == 1
    assert fallback.calls == 0
    assert built == []
    result = caught.value.result
    assert result.route_change is None
    assert result.typed_error is not None
    assert result.typed_error["code"] == "outcome_unknown"
    assert result.typed_error["retryable"] is False
    assert result.typed_error["dispatch_state"] == "unknown_sent"
    assert result.typed_error["outcome_unknown"] is True


def test_unknown_mid_auto_does_not_repeat_executed_effect() -> None:
    primary = _ToolThenUnknownBrain()
    fallback = _FakeBrain(text="must-not-run")
    built: list[ModelConfig] = []
    executions: list[str] = []
    registry = _registry_with_echo(executions)
    policy = FallbackPolicy(routes=(ModelConfig(provider="openrouter", model="m2"),))
    route_fallback = RouteFallback(
        brain=primary,
        config=ModelConfig(provider="deepseek", model="m1"),
        policy=policy,
        brain_factory=lambda config: built.append(config) or fallback,
    )
    with pytest.raises(ToolLoopExecutionError) as caught:
        AgentToolLoop(max_iterations=4).run(
            brain=primary,
            gateway=ToolGateway(registry),
            messages=[LLMMessage(role="user", content="do work")],
            tools=registry.list_tool_specs(),
            config=ModelConfig(provider="deepseek", model="m1"),
            route_fallback=route_fallback,
        )
    result = caught.value.result
    assert primary.calls == 2
    assert fallback.calls == 0
    assert built == []
    assert executions == ["echo"]
    assert len(result.tool_calls) == 1
    assert result.typed_error is not None
    assert result.typed_error["code"] == "outcome_unknown"
    assert result.route_change is None


def test_auto_run_reports_unknown_without_suggesting_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FacadeAgent(_PresetAgent, AgentToolsMixin):
        pass

    brain = _FakeBrain(
        error=_provider_error(
            kind="network",
            status_code=None,
            retryable=False,
            dispatch_state="unknown_sent",
        )
    )
    brain.supports_native_tools = True
    agent = FacadeAgent()
    agent._brain = brain
    monkeypatch.chdir(tmp_path)
    outcome = AutoPresetRunner(agent, workspace_root=tmp_path).run("goal")
    assert outcome.status == AutoRunStatus.FAILED_WORKER
    assert outcome.typed_error is not None
    assert outcome.typed_error.code == "outcome_unknown"
    assert outcome.typed_error.outcome_unknown is True
    assert brain.calls == 1
    assert any("вручную" in step for step in outcome.next_steps)
    assert all("Повтори запуск auto" not in step for step in outcome.next_steps)
    assert agent.last_auto_state is not None
    assert agent.last_auto_state["error_code"] == "outcome_unknown"


def test_response_failure_keeps_typed_error_fields() -> None:
    typed = TypedProviderError(
        code="rate_limited",
        provider="deepseek",
        retryable=True,
        dispatch_state="responded",
        outcome_unknown=False,
        status_code=429,
        retry_after_seconds=12.0,
        provider_error_code="rate_limit_exceeded",
    ).to_ui_dict()
    failure = ResponseFailure("provider_model_error", "slow down", typed_error=typed)
    assert failure.typed_error == {
        "code": "rate_limited",
        "provider": "deepseek",
        "retryable": True,
        "dispatch_state": "responded",
        "outcome_unknown": False,
        "status_code": 429,
        "retry_after_seconds": 12.0,
        "provider_error_code": "rate_limit_exceeded",
    }
