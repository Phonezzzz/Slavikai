from __future__ import annotations

import pytest
import requests

import llm.strict_json as strict_json
from llm.deepseek_brain import DeepSeekBrain
from llm.retry import RetryPolicy, request_with_retry
from llm.strict_json import (
    ResponseBodyTooLarge,
    read_bounded_response_body,
    response_json_strict,
)
from llm.types import ModelConfig
from shared.models import LLMMessage


class StreamingResponse(requests.Response):
    """Sync response whose body is not yet downloaded (stream=True)."""

    def __init__(self, chunks: list[bytes], status_code: int = 200) -> None:
        super().__init__()
        self.status_code = status_code
        self._content = False
        self.raw = object()  # a real stream=True response has a raw stream
        self._chunks = chunks
        self.consumed = 0
        self.closed = False

    def iter_content(self, chunk_size: int = 65536):  # noqa: ANN201, ARG002
        for chunk in self._chunks:
            self.consumed += len(chunk)
            yield chunk

    def close(self) -> None:
        self.closed = True


def test_streamed_body_over_limit_rejected_early_and_closed() -> None:
    response = StreamingResponse([b"x" * 100] * 100)
    with pytest.raises(ResponseBodyTooLarge):
        read_bounded_response_body(response, limit=250)
    assert response.closed
    # Accumulation stops at the bound, not after the whole body.
    assert response.consumed <= 300


def test_streamed_body_within_limit_materializes_and_parses() -> None:
    response = StreamingResponse([b'{"content": ', b'"hi"}'])
    assert response_json_strict(response) == {"content": "hi"}
    assert response._content == b'{"content": "hi"}'


def test_materialized_body_over_limit_rejected() -> None:
    response = requests.Response()
    response._content = b'{"content": "' + b"x" * 1000 + b'"}'
    with pytest.raises(ResponseBodyTooLarge):
        read_bounded_response_body(response, limit=100)


def test_oversize_error_carries_no_body_content() -> None:
    response = StreamingResponse([b'{"secret_field": "' + b"x" * 1000 + b'"}'])
    with pytest.raises(ResponseBodyTooLarge) as exc_info:
        read_bounded_response_body(response, limit=100)
    assert "secret_field" not in str(exc_info.value)


def test_deepseek_sync_posts_streaming_and_rejects_oversize(monkeypatch) -> None:
    monkeypatch.setattr(strict_json, "MAX_PROVIDER_RESPONSE_BYTES", 1024)
    seen: dict[str, object] = {}

    def fake_post(url, **kwargs):  # noqa: ANN001, ANN003, ANN202
        del url
        seen.update(kwargs)
        return StreamingResponse(
            [b'{"choices": [{"message": {"content": "'] + [b"x" * 512] * 10 + [b'"}}]}']
        )

    monkeypatch.setattr("llm.deepseek_brain.requests.post", fake_post)
    brain = DeepSeekBrain(
        api_key="test-key",
        default_config=ModelConfig(provider="deepseek", model="test-model"),
    )
    with pytest.raises(ResponseBodyTooLarge):
        brain.generate([LLMMessage(role="user", content="ping")])
    assert seen["stream"] is True


def test_retry_admission_refusal_does_not_download_error_body() -> None:
    refused = StreamingResponse([b"x" * 100000], status_code=429)
    ok = requests.Response()
    ok.status_code = 200
    ok._content = b'{"content": "hi"}'
    responses = iter([refused, ok])

    result = request_with_retry(
        lambda: next(responses),
        provider="deepseek",
        policy=RetryPolicy(base_delay_seconds=0.0),
    )

    assert result is ok
    assert refused.consumed == 0
    assert refused.closed


def test_synthetic_redirect_response_reaches_json_fallback_not_attribute_error() -> None:
    # provider_http metadata response: _content is False, raw is None.
    response = requests.Response()
    response.status_code = 302
    assert read_bounded_response_body(response) == b""
    with pytest.raises(ValueError):
        response_json_strict(response)


def test_chatgpt_plan_redirect_error_stays_typed() -> None:
    from llm.chatgpt_plan_brain import _http_error

    response = requests.Response()
    response.status_code = 302
    failure = _http_error(response)
    assert failure.upstream_status == 302
    assert failure.body_shape == "unknown"


def test_whitespace_body_is_malformed_not_json_fallback() -> None:
    response = requests.Response()
    response.status_code = 200
    response._content = b"   "
    with pytest.raises(ValueError):
        response_json_strict(response)


def test_stream_read_failure_closes_response() -> None:
    class BrokenResponse(StreamingResponse):
        def iter_content(self, chunk_size: int = 65536):  # noqa: ANN201, ARG002
            yield b'{"partial"'
            raise ConnectionError("connection dropped mid-body")

    response = BrokenResponse([])
    with pytest.raises(ConnectionError):
        read_bounded_response_body(response)
    assert response.closed


class BrokenBodyResponse(StreamingResponse):
    """Error response whose body drops mid-read (transport failure)."""

    def iter_content(self, chunk_size: int = 65536):  # noqa: ANN201, ARG002
        yield b'{"error":'
        raise requests.ConnectionError("connection dropped mid-body")


def test_chatgpt_plan_error_status_survives_body_transport_failure(monkeypatch) -> None:
    import llm.chatgpt_plan as chatgpt_plan

    monkeypatch.setattr(
        requests.Session,
        "request",
        lambda self, *a, **kw: BrokenBodyResponse([], status_code=401),  # noqa: ARG005
    )
    with pytest.raises(chatgpt_plan.ChatGPTPlanError) as exc_info:
        chatgpt_plan._request("GET", "https://example.invalid/x")
    failure = exc_info.value
    assert failure.code == "chatgpt_plan_authorization"
    assert failure.upstream_status == 401
    assert failure.body_shape == "unknown"


def test_embeddings_error_status_survives_body_transport_failure(monkeypatch, tmp_path) -> None:
    from memory.vector_index import VectorIndex

    monkeypatch.setattr(
        "memory.vector_index.requests.post",
        lambda url, **kwargs: BrokenBodyResponse([], status_code=429),  # noqa: ARG005
    )
    index = VectorIndex(str(tmp_path / "vectors.db"), provider="openai", openai_api_key="test-key")
    try:
        with pytest.raises(RuntimeError, match=r"\(429\): HTTP 429"):
            index._encode_openai(["hello"])
    finally:
        index.close()


def test_synthetic_metadata_response_close_and_iterate_do_not_crash() -> None:
    from llm.provider_http import _response_metadata

    class Upstream:
        status = 302
        headers: dict[str, str] = {}

    response = _response_metadata(Upstream(), "https://example.invalid/")
    response.close()  # before any body access
    assert list(response.iter_content(10)) == []
    assert response.content == b""


class TlsBrokenBodyResponse(StreamingResponse):
    """200 response whose body dies with a TLS record error."""

    def iter_content(self, chunk_size: int = 65536):  # noqa: ANN201, ARG002
        yield b'{"choices":'
        raise requests.exceptions.SSLError("TLS record failure mid-body")


def test_mid_body_tls_failure_is_unknown_outcome_not_retryable_network() -> None:
    from llm.cancellation import outcome_unknown
    from llm.retry import (
        ProviderRequestError,
        response_json_or_unknown,
        visible_provider_error,
    )

    with pytest.raises(ProviderRequestError) as exc_info:
        response_json_or_unknown(TlsBrokenBodyResponse([]), provider="deepseek")
    failure = exc_info.value
    assert failure.provider == "deepseek"
    assert failure.kind == "network"
    assert failure.status_code == 200
    assert failure.retryable is False
    assert failure.dispatch_state == "unknown_sent"
    assert failure.outcome_unknown is True
    assert outcome_unknown(failure) is True
    code, message, _ = visible_provider_error(failure)
    assert code == "provider_network_error"
    assert "неизвестен" in message


def test_mid_body_read_timeout_is_unknown_timeout() -> None:
    from llm.retry import ProviderRequestError, response_json_or_unknown

    class TimeoutBody(StreamingResponse):
        def iter_content(self, chunk_size: int = 65536):  # noqa: ANN201, ARG002
            yield b'{"choices":'
            raise requests.ReadTimeout("read timed out mid-body")

    with pytest.raises(ProviderRequestError) as exc_info:
        response_json_or_unknown(TimeoutBody([]), provider="xai")
    assert exc_info.value.kind == "timeout"
    assert exc_info.value.outcome_unknown is True


def test_body_parse_error_passes_through_unchanged() -> None:
    from llm.retry import response_json_or_unknown

    response = StreamingResponse([b"not json"])
    with pytest.raises(ValueError):
        response_json_or_unknown(response, provider="deepseek")


def test_deepseek_mid_body_tls_failure_raises_provider_unknown(monkeypatch) -> None:
    from llm.retry import ProviderRequestError

    monkeypatch.setattr(
        "llm.deepseek_brain.requests.post",
        lambda url, **kwargs: TlsBrokenBodyResponse([]),  # noqa: ARG005
    )
    brain = DeepSeekBrain(
        api_key="test-key",
        default_config=ModelConfig(provider="deepseek", model="test-model"),
    )
    with pytest.raises(ProviderRequestError) as exc_info:
        brain.generate([LLMMessage(role="user", content="ping")])
    assert exc_info.value.outcome_unknown is True


def test_empty_body_is_parse_error_not_unknown_outcome() -> None:
    from llm.retry import ProviderRequestError, response_json_or_unknown

    response = requests.Response()
    response.status_code = 200
    response._content = b""
    with pytest.raises(ValueError) as exc_info:
        response_json_or_unknown(response, provider="deepseek")
    assert not isinstance(exc_info.value, ProviderRequestError)


def test_unknown_outcome_reports_real_dispatch_attempts() -> None:
    from unittest.mock import Mock

    from llm.retry import ProviderRequestError, response_json_or_unknown

    calls = 0

    def operation() -> requests.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            refused = requests.Response()
            refused.status_code = 429
            refused._content = b"{}"
            refused.raw = Mock()
            return refused
        return TlsBrokenBodyResponse([])

    response = request_with_retry(
        operation,
        provider="deepseek",
        policy=RetryPolicy(base_delay_seconds=0, jitter_ratio=0),
    )
    assert calls == 3
    with pytest.raises(ProviderRequestError) as exc_info:
        response_json_or_unknown(response, provider="deepseek")
    assert exc_info.value.attempts == 3
    assert exc_info.value.outcome_unknown is True


@pytest.mark.parametrize("status_code", [301, 302, 307, 308])
def test_embeddings_redirect_is_error_not_vectors(monkeypatch, tmp_path, status_code) -> None:
    from memory.vector_index import VectorIndex

    seen: dict[str, object] = {}
    response = StreamingResponse(
        [b'{"data": [{"index": 0, "embedding": [0.1, 0.2]}]}'],
        status_code=status_code,
    )

    def fake_post(url, **kwargs):  # noqa: ANN001, ANN003, ANN202
        del url
        seen.update(kwargs)
        return response

    monkeypatch.setattr("memory.vector_index.requests.post", fake_post)
    index = VectorIndex(str(tmp_path / "vectors.db"), provider="openai", openai_api_key="test-key")
    try:
        with pytest.raises(RuntimeError, match=rf"\({status_code}\)"):
            index._encode_openai(["hello"])
    finally:
        index.close()
    # No provider caller follows redirects: a 307/308 would resend the
    # texts to the redirect target, and a 3xx body is not embeddings.
    assert seen["allow_redirects"] is False
    assert response.closed


def test_embeddings_mid_body_transport_drop_is_unknown_not_parse(monkeypatch, tmp_path) -> None:
    from memory.vector_index import VectorIndex

    response = TlsBrokenBodyResponse([])
    monkeypatch.setattr(
        "memory.vector_index.requests.post",
        lambda url, **kwargs: response,  # noqa: ARG005
    )
    index = VectorIndex(str(tmp_path / "vectors.db"), provider="openai", openai_api_key="test-key")
    try:
        with pytest.raises(RuntimeError, match="outcome unknown"):
            index._encode_openai(["hello"])
    finally:
        index.close()
    assert response.closed


def test_embeddings_malformed_body_stays_parse_error(monkeypatch, tmp_path) -> None:
    from memory.vector_index import VectorIndex

    monkeypatch.setattr(
        "memory.vector_index.requests.post",
        lambda url, **kwargs: StreamingResponse([b"not json"]),  # noqa: ARG005
    )
    index = VectorIndex(str(tmp_path / "vectors.db"), provider="openai", openai_api_key="test-key")
    try:
        with pytest.raises(RuntimeError, match="JSON parse failed"):
            index._encode_openai(["hello"])
    finally:
        index.close()
