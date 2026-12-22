"""Slice 22: unknown не маскируется обёртками, redirect не следует никто.

Регрессии по независимому review Slice 20: отмена маскировала
случившийся outcome_unknown в provider_http/xAI обёртках, а requests-
brains следовали redirect, из-за чего connect-ошибка на hop выглядела
как not_sent при уже дошедшем до origin POST.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from llm.cancellation import GenerationCancelled, iter_cancellable
from llm.chatgpt_plan import ChatGPTPlanError
from llm.chatgpt_plan_brain import ChatGPTPlanBrain
from llm.deepseek_brain import DeepSeekBrain
from llm.inception_brain import InceptionBrain
from llm.openrouter_brain import OpenRouterBrain
from llm.provider_http import post_plain_completion
from llm.retry import ProviderRequestError, RetryPolicy, request_with_retry
from llm.stream_model import Done
from llm.types import ModelConfig
from llm.xai_brain import XAiBrain
from shared.models import LLMMessage

_MESSAGES = [LLMMessage(role="user", content="inert")]


def _response(status_code: int) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = b"{}"
    response.raw = io.BytesIO(b"{}")
    response.headers["Content-Type"] = "application/json"
    if 300 <= status_code < 400:
        response.headers["Location"] = "http://127.0.0.1:9/dead"
    return response


def _brains():
    return [
        DeepSeekBrain(
            api_key="test",
            default_config=ModelConfig(provider="deepseek", model="fixture"),
        ),
        OpenRouterBrain(
            api_key="test",
            default_config=ModelConfig(provider="openrouter", model="fixture"),
        ),
        InceptionBrain(
            api_key="test",
            default_config=ModelConfig(provider="inception", model="fixture"),
        ),
        XAiBrain(
            api_key="test",
            default_config=ModelConfig(provider="xai", model="fixture"),
        ),
    ]


@pytest.mark.parametrize("brain", _brains(), ids=lambda brain: type(brain).__name__)
def test_brain_generate_never_follows_redirect(monkeypatch, brain) -> None:
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _response(307)

    monkeypatch.setattr("requests.post", post)
    with pytest.raises(ProviderRequestError) as raised:
        brain.generate(_MESSAGES)
    # Один dispatch: 3xx — отказ responded, не повод для повтора.
    assert len(calls) == 1
    assert calls[0]["allow_redirects"] is False
    assert raised.value.status_code == 307
    assert raised.value.retryable is False
    assert raised.value.outcome_unknown is False
    assert raised.value.dispatch_state == "responded"


@pytest.mark.parametrize("brain", _brains(), ids=lambda brain: type(brain).__name__)
def test_brain_stream_never_follows_redirect(monkeypatch, brain) -> None:
    calls: list[dict] = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _response(307)

    monkeypatch.setattr("requests.post", post)
    with pytest.raises(requests.HTTPError):
        list(brain.generate_stream_events(_MESSAGES))
    assert len(calls) == 1
    assert calls[0]["allow_redirects"] is False


def test_request_with_retry_rejects_redirect_without_retry() -> None:
    attempts = 0

    def operation() -> requests.Response:
        nonlocal attempts
        attempts += 1
        return _response(308)

    with pytest.raises(ProviderRequestError) as raised:
        request_with_retry(operation, provider="test")
    assert attempts == 1
    assert raised.value.status_code == 308
    assert raised.value.retryable is False


def test_ssl_error_with_unknown_cause_is_unknown_not_not_sent() -> None:
    class ProtocolError(Exception):
        pass

    attempts = 0

    def operation() -> str:
        nonlocal attempts
        attempts += 1
        error = requests.exceptions.SSLError("tls broke after send")
        error.__cause__ = ProtocolError("connection aborted")
        raise error

    with pytest.raises(ProviderRequestError) as raised:
        RetryPolicy(max_attempts=3, base_delay_seconds=0, jitter_ratio=0).run(
            operation, provider="test"
        )
    assert attempts == 1
    assert raised.value.dispatch_state == "unknown_sent"
    assert raised.value.outcome_unknown is True


def test_xai_cancellation_does_not_mask_unknown_outcome(monkeypatch) -> None:
    token = asyncio.Event()
    calls = 0

    def post(url, **kwargs):
        nonlocal calls
        calls += 1
        # Отмена запрошена во время запроса, провайдер успел ответить 500:
        # исход неизвестен и не должен превращаться в "cancelled".
        token.set()
        return _response(500)

    monkeypatch.setattr("requests.post", post)
    brain = XAiBrain(
        api_key="test",
        default_config=ModelConfig(provider="xai", model="fixture", web_search_enabled=True),
    )
    with pytest.raises(ProviderRequestError) as raised:
        brain.generate_cancellable(_MESSAGES, cancellation_token=token)
    assert calls == 1
    assert raised.value.outcome_unknown is True
    assert raised.value.status_code == 500


def test_provider_http_cancellation_does_not_mask_unknown_outcome() -> None:
    token = asyncio.Event()
    hits = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal hits
            hits += 1
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            token.set()
            body = json.dumps({"error": "boom"}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(ProviderRequestError) as raised:
            post_plain_completion(
                url=f"http://127.0.0.1:{server.server_address[1]}/v1/chat",
                headers_provider=dict,
                payload={"model": "fixture"},
                provider="test",
                timeout=5,
                cancellation_token=token,
            )
    finally:
        server.shutdown()
        thread.join(2)
    assert hits == 1
    assert raised.value.outcome_unknown is True
    assert raised.value.status_code == 500


def test_iter_cancellable_does_not_mask_unknown_outcome() -> None:
    token = asyncio.Event()

    # Токен ставится внутри генератора перед ошибкой: отмена запрошена
    # во время потока, но случившийся unknown обязан остаться видимым.
    def stream_setting_token():
        yield "partial"
        token.set()
        raise ProviderRequestError(
            provider="test",
            kind="model",
            status_code=500,
            retryable=False,
            attempts=1,
            dispatch_state="responded",
        )

    events = iter_cancellable(stream_setting_token(), cancellation_token=token)
    assert next(events) == "partial"
    with pytest.raises(ProviderRequestError) as raised:
        next(events)
    assert raised.value.outcome_unknown is True


def test_iter_cancellable_does_not_mask_http_5xx() -> None:
    token = asyncio.Event()

    def stream():
        yield "partial"
        token.set()
        raise requests.HTTPError(response=_response(503))

    events = iter_cancellable(stream(), cancellation_token=token)
    assert next(events) == "partial"
    with pytest.raises(requests.HTTPError):
        next(events)


def test_iter_cancellable_still_normalizes_close_error_to_cancelled() -> None:
    token = asyncio.Event()

    def stream():
        yield "partial"
        token.set()
        raise OSError("response closed")

    events = list(iter_cancellable(stream(), cancellation_token=token))
    assert events[0] == "partial"
    assert isinstance(events[-1], Done)
    assert events[-1].finish_reason == "cancelled"


class _FakePlan:
    def access(self, principal, provider):
        return "fake-token"

    def validate_grant(self, principal, provider):
        return None


def _chatgpt_brain() -> ChatGPTPlanBrain:
    provider = "chatgpt-plan-" + "a" * 32
    return ChatGPTPlanBrain(
        _FakePlan(),  # type: ignore[arg-type]
        "owner@example.test",
        ModelConfig(provider=provider, model="fixture"),
    )


def test_chatgpt_plan_cancellation_does_not_mask_http_5xx(monkeypatch) -> None:
    token = asyncio.Event()

    def post_stream_lines(**kwargs):
        token.set()
        raise requests.HTTPError(response=_response(500))
        yield  # pragma: no cover

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", post_stream_lines)
    with pytest.raises(ChatGPTPlanError) as raised:
        _chatgpt_brain().generate_cancellable(_MESSAGES, None, token)
    assert raised.value.code != "chatgpt_plan_interrupted"
    assert getattr(raised.value, "upstream_status", None) == 500


def test_chatgpt_plan_cancellation_does_not_mask_started_stream(
    monkeypatch,
) -> None:
    token = asyncio.Event()

    def post_stream_lines(**kwargs):
        yield 'data: {"type": "response.output_text.delta", "delta": "x"}\n'
        yield "\n"
        token.set()

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", post_stream_lines)
    with pytest.raises(ChatGPTPlanError) as raised:
        _chatgpt_brain().generate_cancellable(_MESSAGES, None, token)
    assert raised.value.code == "chatgpt_plan_interrupted"


def test_chatgpt_plan_cancellation_still_wins_before_dispatch(
    monkeypatch,
) -> None:
    token = asyncio.Event()

    def post_stream_lines(**kwargs):
        token.set()
        raise requests.ConnectTimeout("connect failed")
        yield  # pragma: no cover

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", post_stream_lines)
    with pytest.raises(GenerationCancelled):
        _chatgpt_brain().generate_cancellable(_MESSAGES, None, token)


@pytest.mark.parametrize(
    "error",
    [
        requests.ReadTimeout("read timed out"),
        requests.exceptions.ChunkedEncodingError("chunked broke"),
        requests.ConnectionError("reset by peer"),
    ],
    ids=["read-timeout", "chunked", "connection-reset"],
)
def test_iter_cancellable_does_not_mask_transport_unknown(error) -> None:
    token = asyncio.Event()

    def stream():
        yield "partial"
        token.set()
        raise error

    events = iter_cancellable(stream(), cancellation_token=token)
    assert next(events) == "partial"
    with pytest.raises(type(error)):
        next(events)


def test_iter_cancellable_delivers_terminal_item_despite_cancel() -> None:
    token = asyncio.Event()

    def stream():
        yield "partial"
        token.set()
        yield Done(finish_reason="stop")

    events = list(iter_cancellable(stream(), cancellation_token=token))
    assert events[0] == "partial"
    assert isinstance(events[-1], Done)
    assert events[-1].finish_reason == "stop"


def test_xai_cancellation_does_not_mask_body_read_unknown(monkeypatch) -> None:
    token = asyncio.Event()

    class BrokenBodyResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self):
            token.set()
            raise requests.exceptions.ChunkedEncodingError("body broke")

        def close(self) -> None:
            return None

    monkeypatch.setattr("requests.post", lambda url, **kwargs: BrokenBodyResponse())
    brain = XAiBrain(
        api_key="test",
        default_config=ModelConfig(provider="xai", model="fixture", web_search_enabled=True),
    )
    # Slice 129: body-read transport failure is typed unknown, and
    # cancellation still does not mask it.
    with pytest.raises(ProviderRequestError) as raised:
        brain.generate_cancellable(_MESSAGES, cancellation_token=token)
    assert raised.value.outcome_unknown is True
    assert raised.value.dispatch_state == "unknown_sent"


def test_chatgpt_plan_delta_cancel_is_interrupted_not_cancelled(
    monkeypatch,
) -> None:
    token = asyncio.Event()

    def post_stream_lines(**kwargs):
        yield 'data: {"type": "response.output_text.delta", "delta": "x"}\n'
        yield "\n"
        token.set()
        yield 'data: {"type": "response.output_text.delta", "delta": "y"}\n'
        yield "\n"

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", post_stream_lines)
    with pytest.raises(ChatGPTPlanError) as raised:
        _chatgpt_brain().generate_cancellable(_MESSAGES, None, token)
    assert raised.value.code == "chatgpt_plan_interrupted"


def test_chatgpt_plan_eof_without_events_is_interrupted(monkeypatch) -> None:
    token = asyncio.Event()

    def post_stream_lines(**kwargs):
        token.set()
        return
        yield  # pragma: no cover

    monkeypatch.setattr("llm.chatgpt_plan_brain.post_stream_lines", post_stream_lines)
    with pytest.raises(ChatGPTPlanError) as raised:
        _chatgpt_brain().generate_cancellable(_MESSAGES, None, token)
    assert raised.value.code == "chatgpt_plan_interrupted"
