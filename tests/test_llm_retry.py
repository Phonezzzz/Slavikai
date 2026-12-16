from __future__ import annotations

import logging

import pytest
import requests

from llm.cancellation import GenerationCancelled
from llm.retry import ProviderRequestError, RetryPolicy, visible_provider_error


def _http_error(status_code: int, *, retry_after: str | None = None) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return requests.HTTPError(response=response)


def test_retry_transient_error_with_backoff(caplog: pytest.LogCaptureFixture) -> None:
    attempts = 0
    sleeps: list[float] = []

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise requests.ConnectTimeout("temporary connect failure")
        return "ok"

    policy = RetryPolicy(
        max_attempts=3,
        base_delay_seconds=0.1,
        max_delay_seconds=1,
        jitter_ratio=0,
    )
    with caplog.at_level(logging.INFO, logger="SlavikAI.LLMRetry"):
        result = policy.run(operation, provider="test", sleep=sleeps.append)

    assert result == "ok"
    assert attempts == 3
    assert sleeps == pytest.approx([0.1, 0.2])
    assert sum(record.message == "provider_request_attempt" for record in caplog.records) == 3


def test_retry_respects_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _http_error(429, retry_after="2.5")
        return "ok"

    policy = RetryPolicy(max_attempts=2, max_delay_seconds=10, jitter_ratio=0)
    assert policy.run(operation, provider="test", sleep=sleeps.append) == "ok"
    assert sleeps == [2.5]


def test_retry_skips_non_transient_error() -> None:
    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    for status_code in (400, 401, 403):
        attempts = 0

        def operation(status: int = status_code) -> str:
            nonlocal attempts
            attempts += 1
            raise _http_error(status)

        with pytest.raises(ProviderRequestError) as raised:
            policy.run(operation, provider="test")
        assert attempts == 1
        assert raised.value.status_code == status_code
        assert raised.value.retryable is False
        assert raised.value.kind == "model"


def test_generic_timeout_is_unknown_and_never_retried() -> None:
    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        raise requests.Timeout("slow provider")

    with pytest.raises(ProviderRequestError) as raised:
        policy.run(operation, provider="test")

    assert attempts == 1
    assert raised.value.kind == "timeout"
    assert raised.value.code == "provider_timeout"
    assert raised.value.dispatch_state == "unknown_sent"
    assert raised.value.outcome_unknown is True
    assert raised.value.retryable is False
    assert "неизвестен" in raised.value.user_message


def test_cancellation_before_first_attempt_dispatches_nothing() -> None:
    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        return "ok"

    with pytest.raises(GenerationCancelled):
        RetryPolicy().run(operation, provider="test", stop_requested=lambda: True)

    assert attempts == 0


@pytest.mark.parametrize(
    ("error", "expected_code", "expected_kind"),
    [
        (requests.ConnectionError("offline"), "provider_network_error", "network"),
        (requests.Timeout("slow"), "provider_timeout", "timeout"),
        (_http_error(503), "provider_model_error", "model"),
    ],
)
def test_visible_provider_error_classifies_streaming_transport_errors(
    error: requests.RequestException,
    expected_code: str,
    expected_kind: str,
) -> None:
    code, message, kind = visible_provider_error(error)

    assert code == expected_code
    assert kind == expected_kind
    assert message


@pytest.mark.parametrize(
    ("error", "dispatch_state", "retryable", "outcome_unknown"),
    [
        (requests.ConnectTimeout("connect"), "not_sent", True, False),
        (requests.ReadTimeout("read"), "unknown_sent", False, True),
        (requests.ConnectionError("reset"), "unknown_sent", False, True),
        (requests.exceptions.ChunkedEncodingError("chunk"), "unknown_sent", False, True),
        (requests.exceptions.SSLError("cert"), "not_sent", False, False),
        (_http_error(425), "responded", True, False),
        (_http_error(429), "responded", True, False),
        (_http_error(408), "responded", False, True),
        (_http_error(500), "responded", False, True),
        (_http_error(503), "responded", False, True),
        (_http_error(400), "responded", False, False),
    ],
)
def test_dispatch_classification_table(error, dispatch_state, retryable, outcome_unknown) -> None:
    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        raise error

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    with pytest.raises(ProviderRequestError) as raised:
        policy.run(operation, provider="test", sleep=lambda _delay: None)

    assert raised.value.dispatch_state == dispatch_state
    assert raised.value.retryable is retryable
    assert raised.value.outcome_unknown is outcome_unknown
    assert attempts == (3 if retryable else 1)


def test_connection_error_with_connect_cause_is_not_sent() -> None:
    from urllib3.exceptions import NewConnectionError

    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            error = requests.ConnectionError("connect failed")
            error.__cause__ = NewConnectionError(None, "refused")
            raise error
        return "ok"

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    assert policy.run(operation, provider="test", sleep=lambda _delay: None) == "ok"
    assert attempts == 2


def test_marked_dispatch_state_from_provider_http_is_respected() -> None:
    for marked, expected_attempts in (("not_sent", 3), ("unknown_sent", 1)):
        attempts = 0

        def operation(marked: str = marked) -> str:
            nonlocal attempts
            attempts += 1
            error = requests.ConnectionError("transport")
            error.dispatch_state = marked  # type: ignore[attr-defined]
            raise error

        policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
        with pytest.raises(ProviderRequestError) as raised:
            policy.run(operation, provider="test", sleep=lambda _delay: None)
        assert attempts == expected_attempts
        assert raised.value.dispatch_state == marked


def test_cancellation_in_backoff_prevents_next_attempt() -> None:
    attempts = 0
    stopped = False

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        raise requests.ConnectTimeout("connect")

    def sleep(_delay: float) -> None:
        nonlocal stopped
        stopped = True

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    with pytest.raises(GenerationCancelled):
        policy.run(
            operation,
            provider="test",
            sleep=sleep,
            stop_requested=lambda: stopped,
        )
    assert attempts == 1


def test_cancellation_does_not_mask_unknown_outcome() -> None:
    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        raise requests.ReadTimeout("read")

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    with pytest.raises(ProviderRequestError) as raised:
        policy.run(
            operation,
            provider="test",
            stop_requested=lambda: attempts > 0,
        )
    assert attempts == 1
    assert raised.value.outcome_unknown is True


def test_connection_error_with_ssl_cause_is_not_sent_and_not_retried() -> None:
    import ssl

    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        error = requests.ConnectionError("ssl failed")
        error.__cause__ = ssl.SSLError("certificate verify failed")
        raise error

    policy = RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0)
    with pytest.raises(ProviderRequestError) as raised:
        policy.run(operation, provider="test", sleep=lambda _delay: None)
    assert attempts == 1
    assert raised.value.dispatch_state == "not_sent"
    assert raised.value.retryable is False
    assert raised.value.outcome_unknown is False
