"""Slice 26: stream/transport outcome truthfulness (P3 остаток Slice 22)."""

from __future__ import annotations

import json

import aiohttp
import requests

from llm.chatgpt_plan_brain import _transport_outcome_unknown
from llm.retry import _classify_request_error
from llm.stream_model import Done, Error, TextDelta, iter_openai_sse_events


def _chunk(content: str, finish_reason: str | None = None) -> str:
    payload = {"choices": [{"delta": {"content": content}, "finish_reason": finish_reason}]}
    return "data: " + json.dumps(payload)


def test_eof_without_done_or_finish_reason_is_incomplete() -> None:
    events = list(iter_openai_sse_events([_chunk("partial")]))
    assert isinstance(events[0], TextDelta)
    errors = [event for event in events if isinstance(event, Error)]
    assert [error.code for error in errors] == ["stream_incomplete"]
    assert events[-1] == Done(finish_reason="error")


def test_eof_after_finish_reason_without_done_is_completed() -> None:
    events = list(iter_openai_sse_events([_chunk("done", finish_reason="stop")]))
    assert not [event for event in events if isinstance(event, Error)]
    assert events[-1] == Done(finish_reason="stop")


def test_done_marker_without_finish_reason_stays_completed() -> None:
    events = list(iter_openai_sse_events([_chunk("x"), "data: [DONE]"]))
    assert not [event for event in events if isinstance(event, Error)]
    assert events[-1] == Done(finish_reason=None)


def test_empty_stream_eof_is_incomplete() -> None:
    events = list(iter_openai_sse_events([]))
    assert [event.code for event in events if isinstance(event, Error)] == ["stream_incomplete"]
    assert events[-1] == Done(finish_reason="error")


class ProtocolError(Exception):
    pass


def test_chatgpt_transport_unknown_uses_cause_chain() -> None:
    # SSLError с unknown-причиной в цепочке — unknown, не not_sent.
    ssl_error = requests.exceptions.SSLError("tls")
    ssl_error.__cause__ = ProtocolError("reset after dispatch")
    assert _transport_outcome_unknown(ssl_error) is True

    assert _transport_outcome_unknown(requests.exceptions.SSLError("tls")) is False
    assert _transport_outcome_unknown(requests.ConnectTimeout("c")) is False
    assert _transport_outcome_unknown(requests.ReadTimeout("r")) is True
    assert _transport_outcome_unknown(requests.exceptions.InvalidURL("u")) is False
    marked = requests.ConnectionError("x")
    marked.dispatch_state = "not_sent"  # type: ignore[attr-defined]
    assert _transport_outcome_unknown(marked) is False


def test_aiohttp_ssl_error_class_exists_and_maps_to_no_retry() -> None:
    # provider_http ловит ClientSSLError до ClientConnectorError и
    # переводит в requests SSLError: retry — not_sent без повтора.
    assert issubclass(aiohttp.ClientSSLError, aiohttp.ClientConnectorError)
    failure = _classify_request_error(requests.exceptions.SSLError("Provider TLS handshake failed"))
    assert failure.dispatch_state == "not_sent"
    assert failure.retryable is False


def test_stream_delta_list_content_keeps_str_parts() -> None:
    content = [{"type": "text", "text": "a"}, "b", {"type": "image_url"}]
    payload = {"choices": [{"delta": {"content": content}, "finish_reason": "stop"}]}
    events = list(iter_openai_sse_events(["data: " + json.dumps(payload), "data: [DONE]"]))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ab"]


def test_mid_stream_tls_error_is_unknown_outcome_not_retryable() -> None:
    # Slice 131: after the provider accepted the stream (200) and a
    # delta was already delivered, a TLS record error alone would
    # classify as not_sent ("retry") and duplicate the generation.
    from llm.cancellation import outcome_unknown
    from llm.retry import (
        ProviderRequestError,
        stream_events_or_unknown,
        visible_provider_error,
    )

    def events():
        yield TextDelta(text="partial")
        raise requests.exceptions.SSLError("TLS record error")

    seen = []
    try:
        for event in stream_events_or_unknown(events(), provider="deepseek", status_code=200):
            seen.append(event)
    except ProviderRequestError as exc:
        assert [event.text for event in seen] == ["partial"]
        assert exc.dispatch_state == "unknown_sent"
        assert exc.outcome_unknown is True
        assert exc.retryable is False
        assert exc.status_code == 200
        assert outcome_unknown(exc) is True
        _code, message, _kind = visible_provider_error(exc)
        assert "неизвестен" in message
        assert "Повторите" not in message
        return
    raise AssertionError("expected ProviderRequestError")


def test_mid_stream_read_timeout_keeps_timeout_kind() -> None:
    from llm.retry import ProviderRequestError, stream_events_or_unknown

    def events():
        yield TextDelta(text="x")
        raise requests.ReadTimeout("read timed out")

    try:
        list(stream_events_or_unknown(events(), provider="xai", status_code=200))
    except ProviderRequestError as exc:
        assert exc.kind == "timeout"
        assert exc.outcome_unknown is True
        return
    raise AssertionError("expected ProviderRequestError")


def test_stream_value_error_passes_through_unchanged() -> None:
    from llm.retry import stream_events_or_unknown

    def events():
        yield TextDelta(text="x")
        raise ValueError("parse")

    try:
        list(stream_events_or_unknown(events(), provider="deepseek", status_code=200))
    except ValueError as exc:
        assert str(exc) == "parse"
        return
    raise AssertionError("expected ValueError")


def test_deepseek_stream_tls_drop_after_delta_is_unknown(monkeypatch) -> None:
    # End-to-end wiring: the wrapper sits after raise_for_status, so
    # the phase is proven processed even for an SSLError.
    from llm.deepseek_brain import DeepSeekBrain
    from llm.retry import ProviderRequestError
    from llm.types import LLMMessage, ModelConfig

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def close(self) -> None:
            return None

        @staticmethod
        def iter_content(chunk_size=65536):  # noqa: ARG004
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            raise requests.exceptions.SSLError("TLS record error")

    monkeypatch.setattr("llm.deepseek_brain.requests.post", lambda *a, **k: FakeResponse())
    brain = DeepSeekBrain(
        api_key="test",
        default_config=ModelConfig(provider="deepseek", model="deepseek-v4-flash"),
    )
    seen = []
    try:
        for event in brain.generate_stream_events([LLMMessage(role="user", content="hi")]):
            seen.append(event)
    except ProviderRequestError as exc:
        assert [e.text for e in seen if isinstance(e, TextDelta)] == ["partial"]
        assert exc.provider == "deepseek"
        assert exc.outcome_unknown is True
        return
    raise AssertionError("expected ProviderRequestError")
