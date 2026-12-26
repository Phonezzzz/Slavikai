"""Typed STT/TTS upstream diagnostics (HTML DOCTYPE instead of JSON).

Probe on the base: an HTML login page with HTTP 200 gave STT a bare
``json_decode_error: Expecting value...`` and TTS saved the HTML as a
fabricated ``.mp3`` success. These tests pin the typed contract.
"""

from __future__ import annotations

import pytest

from config.stt_config import SttConfig
from config.tts_config import TtsConfig
from llm.speech_upstream import (
    SpeechUpstreamCode,
    SpeechUpstreamError,
    classify_speech_response,
    validate_speech_endpoint,
)

HTML = b"<!DOCTYPE html><html><head><title>Sign in</title></head><body>Access login</body></html>"
STT_ENDPOINT = "https://api.openai.com/v1/audio/transcriptions"
TTS_ENDPOINT = "https://api.openai.com/v1/audio/speech"


def test_stt_html_response_is_typed_not_json_decode_error() -> None:
    error = classify_speech_response(
        kind="stt",
        endpoint=STT_ENDPOINT,
        status=200,
        content_type="text/html; charset=utf-8",
        body=HTML,
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.HTML_RESPONSE
    text = str(error)
    assert "json_decode_error" not in text
    assert STT_ENDPOINT in text
    assert "status=200" in text
    assert "content-type=text/html" in text
    assert "DOCTYPE" in text


def test_tts_html_response_fails_closed_never_audio() -> None:
    error = classify_speech_response(
        kind="tts",
        endpoint=TTS_ENDPOINT,
        status=200,
        content_type="text/html",
        body=HTML,
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.HTML_RESPONSE


def test_html_detected_by_body_even_with_json_content_type() -> None:
    error = classify_speech_response(
        kind="stt",
        endpoint=STT_ENDPOINT,
        status=200,
        content_type="application/json",
        body=HTML,
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.HTML_RESPONSE


def test_stt_non_json_body_is_typed_with_excerpt() -> None:
    error = classify_speech_response(
        kind="stt",
        endpoint=STT_ENDPOINT,
        status=502,
        content_type="text/plain",
        body=b"bad gateway from proxy",
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.NON_JSON_RESPONSE
    assert "bad gateway" in str(error)


def test_stt_valid_json_object_passes() -> None:
    assert (
        classify_speech_response(
            kind="stt",
            endpoint=STT_ENDPOINT,
            status=200,
            content_type="application/json",
            body=b'{"text": "hello"}',
        )
        is None
    )


def test_tts_json_error_payload_on_200_is_not_audio() -> None:
    error = classify_speech_response(
        kind="tts",
        endpoint=TTS_ENDPOINT,
        status=200,
        content_type="application/json",
        body=b'{"error": {"message": "model not found"}}',
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.ERROR_PAYLOAD
    assert "model not found" in str(error)


def test_tts_audio_and_octet_stream_pass() -> None:
    for content_type in ("audio/mpeg", "application/octet-stream", None):
        assert (
            classify_speech_response(
                kind="tts",
                endpoint=TTS_ENDPOINT,
                status=200,
                content_type=content_type,
                body=b"\xff\xfb\x90\x00audio",
            )
            is None
        )


def test_empty_body_is_typed() -> None:
    error = classify_speech_response(
        kind="tts", endpoint=TTS_ENDPOINT, status=200, content_type="audio/mpeg", body=b""
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.EMPTY_RESPONSE


def test_excerpt_is_bounded_and_masks_tokens_and_urls() -> None:
    body = (
        b"<!DOCTYPE html><html><body>token sk-proj-abcdefghijklmnopqrstuvwxyz0123456789 "
        b"see https://example.com/cb?key=supersecretvalue " + b"x" * 500 + b"</body></html>"
    )
    error = classify_speech_response(
        kind="stt", endpoint=STT_ENDPOINT, status=200, content_type="text/html", body=body
    )
    assert error is not None
    assert error.excerpt is not None and len(error.excerpt) <= 160
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789" not in str(error)
    assert "supersecretvalue" not in str(error)


def test_base_url_saved_as_endpoint_is_typed_invalid() -> None:
    with pytest.raises(SpeechUpstreamError) as caught:
        validate_speech_endpoint("https://api.openai.com/v1", kind="stt")
    assert caught.value.code is SpeechUpstreamCode.ENDPOINT_INVALID
    assert "/audio/transcriptions" in str(caught.value)


def test_cloudflare_access_login_endpoint_is_typed() -> None:
    with pytest.raises(SpeechUpstreamError) as caught:
        validate_speech_endpoint("https://team.cloudflareaccess.com/v1/audio/speech", kind="tts")
    assert caught.value.code is SpeechUpstreamCode.ENDPOINT_ACCESS_LOGIN


def test_endpoint_with_credentials_or_query_never_echoes_secret() -> None:
    with pytest.raises(SpeechUpstreamError) as caught:
        validate_speech_endpoint(
            "https://user:supersecretvalue@api.openai.com/v1/audio/speech?key=supersecretvalue",
            kind="tts",
        )
    assert caught.value.code is SpeechUpstreamCode.ENDPOINT_INVALID
    assert "supersecretvalue" not in str(caught.value)


def test_plain_http_nonlocal_endpoint_rejected_local_allowed() -> None:
    with pytest.raises(SpeechUpstreamError):
        validate_speech_endpoint("http://api.example.com/v1/audio/speech", kind="tts")
    assert (
        validate_speech_endpoint("http://127.0.0.1:8080/v1/audio/speech", kind="tts")
        == "http://127.0.0.1:8080/v1/audio/speech"
    )


def test_default_speech_configs_resolve_valid_endpoints() -> None:
    assert SttConfig().resolve_endpoint() == STT_ENDPOINT
    assert TtsConfig().resolve_endpoint() == TTS_ENDPOINT


def test_config_with_wrong_base_url_fails_closed_typed() -> None:
    with pytest.raises(SpeechUpstreamError) as caught:
        SttConfig(endpoint="https://slavikai.example.com").resolve_endpoint()
    assert caught.value.code is SpeechUpstreamCode.ENDPOINT_INVALID


def test_stt_http_error_status_with_json_error_payload_is_typed() -> None:
    error = classify_speech_response(
        kind="stt",
        endpoint=STT_ENDPOINT,
        status=401,
        content_type="application/json",
        body=b'{"error": {"message": "invalid api key"}}',
    )
    assert error is not None
    assert error.code.value == "speech_upstream_http_error"
    assert error.status == 401
    assert "invalid api key" in str(error)


def test_stt_error_payload_on_200_is_not_usable_transcript() -> None:
    error = classify_speech_response(
        kind="stt",
        endpoint=STT_ENDPOINT,
        status=200,
        content_type="application/json",
        body=b'{"error": {"message": "model overloaded"}}',
    )
    assert error is not None
    assert error.code is SpeechUpstreamCode.ERROR_PAYLOAD


def test_tts_http_error_status_with_audio_content_type_is_typed() -> None:
    error = classify_speech_response(
        kind="tts",
        endpoint=TTS_ENDPOINT,
        status=500,
        content_type="audio/mpeg",
        body=b"not really audio",
    )
    assert error is not None
    assert error.code.value == "speech_upstream_http_error"
    assert error.status == 500
