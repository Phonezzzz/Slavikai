"""Контракт маршрута: опции сессии, типизированные ошибки, usage/quota,
fallback только по явному списку и только при доказанном необработанном
запросе. Негативные тесты — часть тяжёлого гейта батча."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from config.model_store import (
    load_fallback_route_configs,
    load_model_configs,
    save_model_configs,
)
from llm.chatgpt_plan import ChatGPTPlanError
from llm.retry import ProviderRequestError, request_with_retry
from llm.route_capability import route_capability_report_for_config
from llm.route_contract import (
    FallbackPolicy,
    SessionRouteOptions,
    apply_session_options,
    classify_provider_error,
    decide_fallback,
    effective_route_options,
    route_option_capabilities,
    usage_visibility,
)
from llm.types import LLMUsage, ModelConfig


def _config(provider: str = "deepseek", model: str = "m1", **kw: object) -> ModelConfig:
    return ModelConfig(provider=provider, model=model, **kw)  # type: ignore[arg-type]


# --- Опции сессии и capabilities --------------------------------------------


def test_instant_is_effort_value_not_model() -> None:
    options = SessionRouteOptions(reasoning_effort="instant")
    effective = effective_route_options(_config("inception"), options)
    assert effective.requested_effort == "instant"
    assert effective.effective_effort == "instant"
    assert effective.model == "m1"
    assert effective.matches_request


def test_inception_defaults_are_effective_not_requested() -> None:
    effective = effective_route_options(_config("inception"))
    assert effective.requested_effort is None
    assert effective.effective_effort == "instant"
    assert effective.requested_summary is None
    assert effective.effective_summary is True


def test_effort_requested_but_not_sent_is_discrepancy() -> None:
    effective = effective_route_options(
        _config("deepseek"), SessionRouteOptions(reasoning_effort="high")
    )
    assert effective.effective_effort is None
    assert effective.discrepancies == ("effort_requested_but_not_sent",)
    assert not effective.matches_request


def test_thinking_states_per_brain_serialization() -> None:
    assert route_option_capabilities("deepseek").thinking == "sent"
    assert route_option_capabilities("openrouter").thinking == "prompt_injected"
    assert route_option_capabilities("custom-" + "a" * 32).thinking == "prompt_injected"
    plan = route_option_capabilities("chatgpt-plan-" + "b" * 32)
    assert plan.thinking == "not_sent"
    effective = effective_route_options(
        _config("chatgpt-plan-" + "b" * 32),
        SessionRouteOptions(thinking_enabled=True, reasoning_summary=True),
    )
    assert "thinking_requested_but_not_sent" in effective.discrepancies
    assert "summary_requested_but_not_sent" in effective.discrepancies


def test_unknown_provider_capability_is_unknown_not_invented() -> None:
    caps = route_option_capabilities("mystery")
    assert (caps.effort, caps.thinking, caps.summary) == ("unknown",) * 3
    effective = effective_route_options(
        _config("mystery"), SessionRouteOptions(reasoning_effort="low")
    )
    assert effective.effective_effort is None
    assert effective.discrepancies == ("option_capability_unknown",)
    # Незапрошенные опции неизвестного провайдера расхождением не являются.
    assert effective_route_options(_config("mystery")).matches_request


def test_session_options_apply_without_mutating_config() -> None:
    config = _config("inception", reasoning_effort="low", thinking_enabled=False)
    applied = apply_session_options(config, SessionRouteOptions(reasoning_effort="high"))
    assert applied.reasoning_effort == "high"
    assert applied.thinking_enabled is False  # None наследует
    assert config.reasoning_effort == "low"
    assert apply_session_options(config, None) is config
    assert apply_session_options(config, SessionRouteOptions()) is config


def test_session_options_reject_invalid_values() -> None:
    with pytest.raises(ValueError):
        SessionRouteOptions(reasoning_effort="turbo")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SessionRouteOptions(thinking_enabled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        apply_session_options(_config(), {"reasoning_effort": "low"})  # type: ignore[arg-type]


def test_route_capability_report_carries_options() -> None:
    report = route_capability_report_for_config(
        _config("inception"),
        session_options=SessionRouteOptions(reasoning_effort="medium"),
    )
    assert report.options is not None
    assert report.options.effective_effort == "medium"
    assert report.version == 3


# --- Типизированные ошибки ----------------------------------------------------


def _provider_error(**kw: object) -> ProviderRequestError:
    defaults: dict[str, object] = {
        "provider": "deepseek",
        "kind": "model",
        "status_code": 429,
        "retryable": True,
        "attempts": 3,
        "dispatch_state": "responded",
    }
    defaults.update(kw)
    return ProviderRequestError(**defaults)  # type: ignore[arg-type]


def test_bare_429_is_rate_limited_not_quota() -> None:
    typed = classify_provider_error(_provider_error(retry_after_seconds=30.0))
    assert typed.code == "rate_limited"
    assert typed.retryable is True
    assert typed.retry_after_seconds == 30.0
    assert typed.dispatch_state == "responded"


def test_quota_requires_provider_code_evidence() -> None:
    typed = classify_provider_error(_provider_error(provider_error_code="insufficient_quota"))
    assert typed.code == "quota_exhausted"
    assert typed.retryable is False
    assert typed.provider_error_code == "insufficient_quota"


def test_auth_and_context_classification() -> None:
    assert classify_provider_error(_provider_error(status_code=401)).code == "auth_failed"
    assert classify_provider_error(_provider_error(status_code=403)).code == "auth_failed"
    assert classify_provider_error(_provider_error(status_code=413)).code == "context_too_long"
    typed = classify_provider_error(
        _provider_error(status_code=400, provider_error_code="context_length_exceeded")
    )
    assert typed.code == "context_too_long"
    # Голый 400 причину не выдумывает.
    assert classify_provider_error(_provider_error(status_code=400)).code == "provider_error"


def test_unknown_outcome_dominates_and_is_not_retryable() -> None:
    typed = classify_provider_error(
        _provider_error(
            kind="network",
            status_code=None,
            retryable=False,
            dispatch_state="unknown_sent",
        )
    )
    assert typed.code == "outcome_unknown"
    assert typed.outcome_unknown is True
    assert typed.retryable is False
    # 5xx responded: генерация могла выполниться — outcome_unknown, не unavailable.
    typed_5xx = classify_provider_error(_provider_error(status_code=503))
    assert typed_5xx.code == "outcome_unknown"
    assert typed_5xx.retryable is False


def test_not_sent_is_provider_unavailable_retryable() -> None:
    typed = classify_provider_error(
        _provider_error(
            kind="network",
            status_code=None,
            retryable=True,
            dispatch_state="not_sent",
        )
    )
    assert typed.code == "provider_unavailable"
    assert typed.retryable is True
    assert typed.outcome_unknown is False


def test_chatgpt_plan_codes_map_to_typed() -> None:
    quota = classify_provider_error(ChatGPTPlanError("chatgpt_plan_quota", "x", status=429))
    assert quota.code == "quota_exhausted"
    assert quota.dispatch_state == "responded"
    auth = classify_provider_error(ChatGPTPlanError("chatgpt_plan_revoked", "x", status=409))
    assert auth.code == "auth_failed"
    other = classify_provider_error(ChatGPTPlanError("chatgpt_plan_protocol", "x"))
    assert other.code == "outcome_unknown"
    assert other.outcome_unknown is True


def test_provider_error_code_sanitized() -> None:
    typed = classify_provider_error(
        _provider_error(provider_error_code="insufficient quota!! <script>")
    )
    assert typed.provider_error_code is None
    assert typed.code == "rate_limited"  # мусор не доказывает quota
    long_code = classify_provider_error(_provider_error(provider_error_code="a" * 500))
    assert long_code.provider_error_code is None


def test_typed_error_ui_dict_omits_unknowns() -> None:
    data = classify_provider_error(_provider_error(status_code=401)).to_ui_dict()
    assert data["code"] == "auth_failed"
    assert "retry_after_seconds" not in data
    assert "provider_error_code" not in data


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes, headers: dict | None = None):
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.closed = False
        self.bytes_read = 0

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError("error", response=self)  # type: ignore[arg-type]

    def iter_content(self, chunk_size: int = 4096):
        for i in range(0, len(self._body), chunk_size):
            chunk = self._body[i : i + chunk_size]
            self.bytes_read += len(chunk)
            yield chunk

    def close(self) -> None:
        self.closed = True


def test_error_body_code_extracted_bounded() -> None:
    body = json.dumps(
        {"error": {"code": "insufficient_quota", "message": "secret prompt echo"}}
    ).encode()
    response = _FakeResponse(429, body, {"Retry-After": "12"})
    with pytest.raises(ProviderRequestError) as caught:
        request_with_retry(lambda: response, provider="deepseek")  # type: ignore[arg-type,return-value]
    exc = caught.value
    assert exc.provider_error_code == "insufficient_quota"
    assert exc.retry_after_seconds == 12.0
    assert classify_provider_error(exc).code == "quota_exhausted"
    assert "secret prompt echo" not in str(exc)


def test_huge_error_body_not_fully_read_and_code_dropped() -> None:
    body = b'{"error":{"code":"insufficient_quota","pad":"' + b"x" * 200_000 + b'"}}'
    response = _FakeResponse(429, body)
    with pytest.raises(ProviderRequestError) as caught:
        request_with_retry(lambda: response, provider="deepseek")  # type: ignore[arg-type,return-value]
    assert caught.value.provider_error_code is None
    # Bounded чтение только на финальном отказе, не всё тело и не
    # на каждой ретраящейся попытке (Slice 127).
    assert response.bytes_read <= 16 * 1024 + 4096
    assert classify_provider_error(caught.value).code == "rate_limited"


def test_malformed_error_body_classifies_by_status() -> None:
    response = _FakeResponse(401, b"<html>not json</html>")
    with pytest.raises(ProviderRequestError) as caught:
        request_with_retry(lambda: response, provider="deepseek")  # type: ignore[arg-type,return-value]
    assert caught.value.provider_error_code is None
    assert classify_provider_error(caught.value).code == "auth_failed"


# --- Usage / quota --------------------------------------------------------------


def test_usage_unknown_is_not_zero_and_quota_unknown() -> None:
    visibility = usage_visibility(_config(), None)
    assert visibility.usage is None
    assert visibility.usage_known is False
    assert visibility.quota == "unknown"
    assert visibility.to_ui_dict()["usage"] is None


def test_reported_usage_shown_as_is() -> None:
    usage = LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    visibility = usage_visibility(_config(), usage)
    assert visibility.usage_known is True
    assert visibility.to_ui_dict()["usage"]["total_tokens"] == 15  # type: ignore[index]
    # Reported usage сам по себе квоту не доказывает.
    assert visibility.quota == "unknown"


def test_quota_exhausted_only_from_provider_error() -> None:
    error = classify_provider_error(_provider_error(provider_error_code="insufficient_quota"))
    assert usage_visibility(_config(), None, error=error).quota == "exhausted"
    rate = classify_provider_error(_provider_error())
    assert usage_visibility(_config(), None, error=rate).quota == "unknown"


# --- Fallback policy --------------------------------------------------------------


def _policy() -> FallbackPolicy:
    return FallbackPolicy(routes=(_config("openrouter", "m2"), _config("xai", "m3")))


def test_no_list_no_fallback() -> None:
    error = classify_provider_error(_provider_error())
    assert decide_fallback(FallbackPolicy(), current=_config(), error=error) is None


def test_fallback_on_confirmed_refusal_in_list_order() -> None:
    error = classify_provider_error(_provider_error(provider_error_code="insufficient_quota"))
    chosen = decide_fallback(_policy(), current=_config(), error=error)
    assert chosen is not None and (chosen.provider, chosen.model) == ("openrouter", "m2")
    # Уже опробованные пропускаются, циклов нет.
    chosen2 = decide_fallback(
        _policy(),
        current=_config("openrouter", "m2"),
        error=error,
        attempted={("deepseek", "m1")},
    )
    assert chosen2 is not None and chosen2.provider == "xai"
    assert (
        decide_fallback(
            _policy(),
            current=_config("xai", "m3"),
            error=error,
            attempted={("deepseek", "m1"), ("openrouter", "m2")},
        )
        is None
    )


def test_fallback_never_on_unknown_sent_or_outcome_unknown() -> None:
    unknown = classify_provider_error(
        _provider_error(
            kind="network",
            status_code=None,
            retryable=False,
            dispatch_state="unknown_sent",
        )
    )
    assert decide_fallback(_policy(), current=_config(), error=unknown) is None
    five_xx = classify_provider_error(_provider_error(status_code=500))
    assert five_xx.outcome_unknown is True
    assert decide_fallback(_policy(), current=_config(), error=five_xx) is None


def test_fallback_not_on_unclassified_refusal() -> None:
    error = classify_provider_error(_provider_error(status_code=400))
    assert error.code == "provider_error"
    assert decide_fallback(_policy(), current=_config(), error=error) is None


def test_fallback_on_not_sent_and_auth() -> None:
    not_sent = classify_provider_error(
        _provider_error(
            kind="network",
            status_code=None,
            retryable=True,
            dispatch_state="not_sent",
        )
    )
    assert decide_fallback(_policy(), current=_config(), error=not_sent) is not None
    auth = classify_provider_error(_provider_error(status_code=401))
    assert decide_fallback(_policy(), current=_config(), error=auth) is not None


def test_fallback_policy_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        FallbackPolicy(routes=(_config(), _config()))


# --- Конфиг fallback_routes -------------------------------------------------------


def _write_config(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_fallback_routes_from_config_explicit_list(tmp_path: Path) -> None:
    path = tmp_path / "model_config.json"
    _write_config(
        path,
        {
            "main": {"provider": "deepseek", "model": "m1"},
            "fallback_routes": [
                {"provider": "openrouter", "model": "m2"},
                {"provider": "xai", "model": "m3", "reasoning_effort": "instant"},
            ],
        },
    )
    routes = load_fallback_route_configs(path)
    assert [(r.provider, r.model) for r in routes] == [
        ("openrouter", "m2"),
        ("xai", "m3"),
    ]
    assert load_model_configs(path) is not None


def test_fallback_routes_absent_or_empty_means_disabled(tmp_path: Path) -> None:
    path = tmp_path / "model_config.json"
    assert load_fallback_route_configs(path) == ()
    _write_config(path, {"main": {"provider": "deepseek", "model": "m1"}})
    assert load_fallback_route_configs(path) == ()
    _write_config(path, {"main": {"provider": "deepseek", "model": "m1"}, "fallback_routes": []})
    assert load_fallback_route_configs(path) == ()


def test_fallback_routes_invalid_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model_config.json"
    for payload in (
        {"fallback_routes": {"provider": "xai", "model": "m"}},
        {"fallback_routes": [{"provider": "xai"}]},
        {"fallback_routes": [{"provider": "xai", "model": "m", "bogus": 1}]},
        {
            "fallback_routes": [
                {"provider": "xai", "model": "m"},
                {"provider": "xai", "model": "m"},
            ]
        },
        {"fallback_routes": [{"provider": "chatgpt-plan-" + "c" * 32, "model": "m"}]},
        {"unknown_key": {}},
    ):
        _write_config(path, payload)
        with pytest.raises(ValueError):
            load_fallback_route_configs(path)


def test_save_main_preserves_fallback_routes(tmp_path: Path) -> None:
    path = tmp_path / "model_config.json"
    _write_config(
        path,
        {
            "main": {"provider": "deepseek", "model": "old"},
            "fallback_routes": [{"provider": "openrouter", "model": "m2"}],
        },
    )
    save_model_configs(_config("deepseek", "new"), path)
    assert load_model_configs(path).model == "new"  # type: ignore[union-attr]
    routes = load_fallback_route_configs(path)
    assert [(r.provider, r.model) for r in routes] == [("openrouter", "m2")]


# --- P1 review Muse 1 -------------------------------------------------------


def test_matches_configuration_false_on_unsupported_option() -> None:
    # P1-1: DeepSeek + effort high — discrepancy обязана ломать matches.
    report = route_capability_report_for_config(
        _config("deepseek"),
        session_options=SessionRouteOptions(reasoning_effort="high"),
    )
    assert report.options is not None
    assert report.options.discrepancies == ("effort_requested_but_not_sent",)
    assert report.matches_configuration is False
    ok = route_capability_report_for_config(
        _config("inception"),
        session_options=SessionRouteOptions(reasoning_effort="high"),
    )
    assert ok.matches_configuration is True


@pytest.mark.parametrize(
    "code",
    ["chatgpt_plan_interrupted", "chatgpt_plan_protocol", "chatgpt_plan_incomplete"],
)
def test_chatgpt_plan_post_dispatch_is_outcome_unknown(code: str) -> None:
    # P1-2: после dispatch исход неизвестен, не provider_error/responded.
    typed = classify_provider_error(ChatGPTPlanError(code, "x"))
    assert typed.code == "outcome_unknown"
    assert typed.outcome_unknown is True
    assert typed.dispatch_state == "unknown_sent"
    assert typed.retryable is False
    # И fallback по такой ошибке запрещён.
    assert decide_fallback(_policy(), current=_config(), error=typed) is None


def test_chatgpt_plan_upstream_5xx_and_unknown_code_outcome_unknown() -> None:
    for exc in (
        ChatGPTPlanError("chatgpt_plan_upstream", "x", status=502),
        ChatGPTPlanError("chatgpt_plan_upstream", "x", status=408),
        ChatGPTPlanError("some_future_code", "x", status=500),
        ChatGPTPlanError("some_future_code", "x"),
    ):
        typed = classify_provider_error(exc)
        assert typed.code == "outcome_unknown", exc.code
        assert typed.outcome_unknown is True
        assert typed.retryable is False


def test_generic_exception_is_outcome_unknown_code() -> None:
    typed = classify_provider_error(RuntimeError("boom"), provider="deepseek")
    assert typed.code == "outcome_unknown"
    assert typed.outcome_unknown is True
    assert typed.dispatch_state == "unknown_sent"


def test_chatgpt_plan_real_generation_signals_map() -> None:
    # P1-3: документированные коды провайдера из _ERRORS brain'а.
    quota = classify_provider_error(
        ChatGPTPlanError("subscription_sharing_usage_limit_exceeded", "x", status=429)
    )
    assert quota.code == "quota_exhausted"
    assert quota.retryable is False
    assert quota.dispatch_state == "responded"
    assert usage_visibility(_config(), None, error=quota).quota == "exhausted"
    for code, status in (
        ("subscription_sharing_invalid_user", 401),
        ("subscription_sharing_user_not_eligible", 403),
        ("subscription_sharing_route_not_supported", 403),
        ("chatpass_v2_scope_not_authorized", 403),
    ):
        typed = classify_provider_error(ChatGPTPlanError(code, "x", status=status))
        assert typed.code == "auth_failed", code
        assert typed.outcome_unknown is False
    unavailable = classify_provider_error(
        ChatGPTPlanError("subscription_sharing_usage_unavailable", "x", status=503)
    )
    assert unavailable.code == "provider_unavailable"
    assert unavailable.outcome_unknown is False


@pytest.mark.parametrize(
    ("status", "expected", "retryable"),
    [
        (401, "auth_failed", False),
        (403, "auth_failed", False),
        (429, "rate_limited", True),
    ],
)
def test_chatgpt_plan_admission_maps_by_status(status: int, expected: str, retryable: bool) -> None:
    typed = classify_provider_error(ChatGPTPlanError("chatgpt_plan_admission", "x", status=status))
    assert typed.code == expected
    assert typed.retryable is retryable
    assert typed.dispatch_state == "responded"
    assert typed.outcome_unknown is False


def test_bare_admission_503_is_outcome_unknown_no_fallback() -> None:
    # Delta-review P1: синтезированный из статуса chatgpt_plan_admission
    # без документированного кода при 503 не доказывает непринятие
    # запроса (K-13: admission доказывает только 425/429; при 5xx
    # генерация могла выполниться). Fail-closed outcome_unknown,
    # fallback на следующий маршрут запрещён.
    typed = classify_provider_error(ChatGPTPlanError("chatgpt_plan_admission", "x", status=503))
    assert typed.code == "outcome_unknown"
    assert typed.outcome_unknown is True
    assert typed.dispatch_state == "unknown_sent"
    assert typed.retryable is False
    assert typed.status_code == 503
    assert decide_fallback(_policy(), current=_config(), error=typed) is None
    # Позитивный контроль: документированные 503
    # subscription_sharing_*_unavailable остаются provider_unavailable/
    # responded — провайдер явно не принял запрос, fallback допустим.
    for code in (
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
    ):
        documented = classify_provider_error(ChatGPTPlanError(code, "x", status=503))
        assert documented.code == "provider_unavailable", code
        assert documented.outcome_unknown is False, code
        assert documented.dispatch_state == "responded", code
        assert decide_fallback(_policy(), current=_config(), error=documented) is not None


def test_chatgpt_plan_transport_is_not_sent() -> None:
    typed = classify_provider_error(ChatGPTPlanError("chatgpt_plan_transport", "x"))
    assert typed.code == "provider_unavailable"
    assert typed.dispatch_state == "not_sent"
    assert typed.outcome_unknown is False


def test_fallback_policy_rejects_chatgpt_plan_route() -> None:
    # P1-4: plan-ban на уровне политики, не только загрузчика конфига.
    with pytest.raises(ValueError):
        FallbackPolicy(routes=(_config("chatgpt-plan-" + "d" * 32, "gpt"),))
    with pytest.raises(ValueError):
        FallbackPolicy(
            routes=(_config("openrouter", "m2"), _config("chatgpt-plan-" + "e" * 32, "gpt"))
        )
