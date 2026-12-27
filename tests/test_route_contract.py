"""Контракт маршрута: опции сессии, типизированные ошибки, usage/quota,
fallback только по явному списку и только при доказанном необработанном
запросе. Негативные тесты — часть тяжёлого гейта батча."""

from __future__ import annotations

import asyncio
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


@pytest.mark.parametrize(
    ("model", "requested", "enabled", "expected"),
    [
        ("deepseek-flash", None, True, "high"),
        ("deepseek-flash", "low", True, "low"),
        ("deepseek-flash", "medium", True, "high"),
        ("deepseek-v4-pro", "max", True, "max"),
        ("deepseek-v4-flash", "high", True, "high"),
        ("deepseek-v4-flash-vision-exp", "low", True, "low"),
        ("deepseek-flash", "max", False, None),
        ("deepseek-flash", "instant", True, None),
        ("unknown", "max", True, None),
    ],
)
def test_deepseek_effort_projection_matches_wire(model, requested, enabled, expected) -> None:
    from llm.deepseek_brain import DeepSeekBrain
    from llm.types import LLMMessage

    cfg = _config(model=model)
    options = SessionRouteOptions(reasoning_effort=requested, thinking_enabled=enabled)
    applied = apply_session_options(cfg, options)
    effective = effective_route_options(cfg, options)
    brain = DeepSeekBrain()
    for stream in (False, True):
        payload = brain.prepare_provider_payload(
            [LLMMessage(role="user", content="synthetic")], applied, stream=stream
        )
        assert payload is not None
        assert payload.get("reasoning_effort") == expected == effective.effective_effort
        assert payload["thinking"] == {"type": "enabled" if enabled else "disabled"}
        assert "reasoning_summary" not in payload
        assert effective.effective_thinking_enabled == enabled
        assert effective.effective_summary is None
        assert effective.matches_request == (requested is None or expected is not None)


def test_inception_does_not_send_deepseek_max_after_switch() -> None:
    from llm.inception_brain import InceptionBrain

    cfg = _config("inception", reasoning_effort="max")
    effective = effective_route_options(cfg)
    assert effective.effective_effort == "instant"
    assert not effective.matches_request
    assert (
        InceptionBrain("synthetic-key", cfg)._build_reasoning_payload(cfg)["reasoning_effort"]
        == "instant"
    )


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
    # Уже опробованные пропускаются, циклов нет. Ошибка на каждом
    # шаге принадлежит текущему маршруту run.
    error2 = classify_provider_error(
        _provider_error(provider="openrouter", provider_error_code="insufficient_quota")
    )
    chosen2 = decide_fallback(
        _policy(),
        current=_config("openrouter", "m2"),
        error=error2,
        attempted={("deepseek", "m1")},
    )
    assert chosen2 is not None and chosen2.provider == "xai"
    error3 = classify_provider_error(
        _provider_error(provider="xai", provider_error_code="insufficient_quota")
    )
    assert (
        decide_fallback(
            _policy(),
            current=_config("xai", "m3"),
            error=error3,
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
    plan_current = _config("chatgpt-plan-" + "a" * 32, "gpt")
    assert decide_fallback(_policy(), current=plan_current, error=typed) is None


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
    plan_current = _config("chatgpt-plan-" + "a" * 32, "gpt")
    assert decide_fallback(_policy(), current=plan_current, error=typed) is None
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
        assert decide_fallback(_policy(), current=plan_current, error=documented) is not None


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


# --- P2 fix-forward review Muse 1 (#678) ------------------------------------


def test_effective_thinking_reflects_request_not_only_capability() -> None:
    # P2: effective_thinking был копией capability: при выключенном
    # thinking UI показывал prompt_injected, хотя инъекции нет.
    off = effective_route_options(_config("openrouter", thinking_enabled=False))
    assert off.requested_thinking is False
    assert off.effective_thinking == "not_sent"
    assert off.effective_thinking_enabled is False
    on = effective_route_options(_config("openrouter", thinking_enabled=True))
    assert on.effective_thinking == "prompt_injected"
    assert on.effective_thinking_enabled is True
    # DeepSeek сериализует disabled явно: sent, но thinking выключен.
    deepseek_off = effective_route_options(_config("deepseek", thinking_enabled=False))
    assert deepseek_off.effective_thinking == "sent"
    assert deepseek_off.effective_thinking_enabled is False
    # Plan опцию не получает: включённость провайдерского thinking
    # контрактом не утверждается (unknown, не False).
    plan_on = effective_route_options(_config("chatgpt-plan-" + "f" * 32, thinking_enabled=True))
    assert plan_on.effective_thinking == "not_sent"
    assert plan_on.effective_thinking_enabled is None
    unknown_on = effective_route_options(_config("mystery", thinking_enabled=True))
    assert unknown_on.effective_thinking_enabled is None


def test_provider_error_code_serialized_as_sanitized_proof() -> None:
    # Санитизированный машинный код — producer-typed доказательство
    # (plan quota-lock читает его из to_ui_dict, см. тест ниже), а не
    # сырой текст провайдера: sanitize режет всё, кроме короткого
    # идентификатора, UI его не отображает.
    typed = classify_provider_error(_provider_error(provider_error_code="insufficient_quota"))
    assert typed.provider_error_code == "insufficient_quota"
    assert typed.to_ui_dict()["provider_error_code"] == "insufficient_quota"


def test_plan_quota_proof_survives_to_ui_dict_and_sets_lock() -> None:
    # Регрессия P1 review #680: plan quota-lock на main требует
    # provider_error_code именно в typed payload
    # (server/http/common/plan_quota.is_plan_quota_proof); удаление
    # поля из to_ui_dict убивало lock при живом quota proof.
    from server.http.common.plan_quota import (
        is_plan_quota_proof,
        record_plan_quota_outcome,
    )

    provider = "chatgpt-plan-" + "a" * 32
    for code in ("subscription_sharing_usage_limit_exceeded", "chatgpt_plan_quota"):
        typed = classify_provider_error(ChatGPTPlanError(code, "x", status=429))
        payload = typed.to_ui_dict()
        assert payload["provider_error_code"] == code
        assert is_plan_quota_proof(payload, provider) is True

        locked: list[tuple[str, str]] = []

        class _Hub:
            def __init__(self, sink: list[tuple[str, str]]) -> None:
                self.sink = sink

            async def get_plan_quota_lock(self, principal_id: str, prov: str) -> None:
                return None

            async def set_plan_quota_lock(self, principal_id: str, prov: str) -> None:
                self.sink.append((principal_id, prov))

            async def clear_plan_quota_lock(self, principal_id: str, prov: str) -> None:
                raise AssertionError("quota proof must not clear the lock")

        outcome = asyncio.run(
            record_plan_quota_outcome(_Hub(locked), "principal-1", provider, typed_error=payload)
        )
        assert outcome == "locked"
        assert locked == [("principal-1", provider)]


def test_retry_after_non_finite_is_unknown() -> None:
    # P2: Retry-After: inf/nan не должен доезжать до UI/JSON.
    for raw in ("inf", "-inf", "nan", "1e999"):
        response = _FakeResponse(429, b"{}", {"Retry-After": raw})
        with pytest.raises(ProviderRequestError) as caught:
            request_with_retry(lambda r=response: r, provider="deepseek")  # type: ignore[arg-type,return-value]
        assert caught.value.retry_after_seconds is None, raw
        typed = classify_provider_error(caught.value)
        assert typed.retry_after_seconds is None, raw
        assert "retry_after_seconds" not in typed.to_ui_dict(), raw
    # И ручная конструкция с inf санитизируется классификацией.
    typed = classify_provider_error(_provider_error(retry_after_seconds=float("inf")))
    assert typed.retry_after_seconds is None


def test_chatgpt_plan_admission_425_is_rate_limited() -> None:
    # Наблюдение: комментарий обещал admission 425/429, таблица 425
    # не содержала — bare 425 уходил в outcome_unknown.
    typed = classify_provider_error(ChatGPTPlanError("chatgpt_plan_admission", "x", status=425))
    assert typed.code == "rate_limited"
    assert typed.retryable is True
    assert typed.dispatch_state == "responded"
    assert typed.outcome_unknown is False


def test_known_plan_code_with_5xx_status_is_outcome_unknown() -> None:
    # Наблюдение: ветка известных кодов не валидировала статус —
    # документированный код при 5xx доказывал responded/fallback,
    # хотя генерация могла выполниться.
    for code in (
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_invalid_user",
        "chatgpt_plan_quota",
    ):
        typed = classify_provider_error(ChatGPTPlanError(code, "x", status=502))
        assert typed.code == "outcome_unknown", code
        assert typed.outcome_unknown is True, code
        plan_current = _config("chatgpt-plan-" + "a" * 32, "gpt")
        assert decide_fallback(_policy(), current=plan_current, error=typed) is None, code
    # Документированные 503 unavailable остаются responded.
    documented = classify_provider_error(
        ChatGPTPlanError("subscription_sharing_usage_unavailable", "x", status=503)
    )
    assert documented.code == "provider_unavailable"
    assert documented.outcome_unknown is False


def test_provider_code_status_mismatch_does_not_prove_quota() -> None:
    # Код квоты при auth-статусе квоту не доказывает.
    typed = classify_provider_error(
        _provider_error(status_code=401, provider_error_code="insufficient_quota")
    )
    assert typed.code == "auth_failed"
    typed_ctx = classify_provider_error(
        _provider_error(status_code=401, provider_error_code="context_length_exceeded")
    )
    assert typed_ctx.code == "auth_failed"


def test_decide_fallback_validates_inputs() -> None:
    error = classify_provider_error(_provider_error())
    with pytest.raises(ValueError):
        decide_fallback("nope", current=_config(), error=error)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decide_fallback(_policy(), current="nope", error=error)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decide_fallback(_policy(), current=_config(), error="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decide_fallback(
            _policy(),
            current=_config(),
            error=error,
            attempted="deepseek",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        decide_fallback(
            _policy(),
            current=_config(),
            error=error,
            attempted={("deepseek",), ("deepseek", "m1", "extra")},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        decide_fallback(
            _policy(),
            current=_config(),
            error=error,
            attempted=[("deepseek", "m1"), ("deepseek", "m1")],
        )


def test_decide_fallback_rejects_error_from_other_provider() -> None:
    error = classify_provider_error(_provider_error(provider="xai"))
    with pytest.raises(ValueError):
        decide_fallback(_policy(), current=_config("deepseek", "m1"), error=error)


def test_decide_fallback_5xx_flags_cannot_force_fallback() -> None:
    # Несогласованная ручная ошибка: eligible код + responded при 503
    # без документированного кода — fail-closed, не fallback.
    from llm.route_contract import TypedProviderError

    lying = TypedProviderError(
        code="provider_unavailable",
        provider="deepseek",
        retryable=True,
        dispatch_state="responded",
        outcome_unknown=False,
        status_code=503,
    )
    assert decide_fallback(_policy(), current=_config(), error=lying) is None


def test_typed_provider_error_rejects_inconsistent_construction() -> None:
    from llm.route_contract import TypedProviderError

    with pytest.raises(ValueError):
        TypedProviderError(
            code="quota_exhausted",
            provider="deepseek",
            retryable=True,
            dispatch_state="unknown_sent",
            outcome_unknown=False,
        )
    with pytest.raises(ValueError):
        TypedProviderError(
            code="outcome_unknown",
            provider="deepseek",
            retryable=False,
            dispatch_state="responded",
            outcome_unknown=False,
        )
    with pytest.raises(ValueError):
        TypedProviderError(
            code="rate_limited",
            provider="deepseek",
            retryable=True,
            dispatch_state="responded",
            outcome_unknown=False,
            retry_after_seconds=float("inf"),
        )


def test_auth_failed_fallback_is_observable(caplog: pytest.LogCaptureFixture) -> None:
    # P2: auth_failed eligible, но переход не должен молча маскировать
    # сломанные credentials — решение логируется.
    import logging

    auth = classify_provider_error(_provider_error(status_code=401))
    with caplog.at_level(logging.WARNING, logger="SlavikAI.RouteContract"):
        chosen = decide_fallback(_policy(), current=_config(), error=auth)
    assert chosen is not None
    assert any("auth_failed" in record.getMessage() for record in caplog.records)


def test_fallback_run_boundary_exhaustion_no_cycles() -> None:
    # P2: attempted — состояние одного run; исчерпание списка и
    # границы run даёт None, а не цикл по маршрутам.
    error = classify_provider_error(_provider_error(provider="xai"))
    assert (
        decide_fallback(
            _policy(),
            current=_config("xai", "m3"),
            error=error,
            attempted={("deepseek", "m1"), ("openrouter", "m2")},
        )
        is None
    )
    error = classify_provider_error(_provider_error())
    # Попыток больше, чем маршрутов в политике + текущий: run исчерпан.
    assert (
        decide_fallback(
            _policy(),
            current=_config(),
            error=error,
            attempted={("a", "1"), ("b", "2"), ("c", "3")},
        )
        is None
    )
