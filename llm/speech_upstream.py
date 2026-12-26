"""Typed diagnostics for STT/TTS upstream (provider) responses.

Symptom this module exists for: after saving an API key, speech calls
fail with a bare ``json_decode_error: Expecting value: line 1 column 1``
while the upstream body is actually an HTML page (``<!DOCTYPE html>``,
typically a Cloudflare Access / proxy login page reached through a
redirect, or a wrong endpoint/base_url). The bare parse error names
neither the endpoint actually used, nor the status, nor the
content-type, so the operator cannot tell a login page from a broken
provider. Worse, the TTS path expects audio bytes: an HTML page with
HTTP 200 must fail closed, never be saved as a fabricated ``.mp3``.

This is the Intelligence-owned contract: endpoint validation plus
response classification with a bounded, secret-free excerpt. The live
callers (``tools/stt_tool.py``, ``tools/tts_tool.py`` and the settings
STT handler) resolve the endpoint through it before any request and
classify the raw body/status/content-type before parsing or saving
audio; they map :class:`SpeechUpstreamError` onto their own
result/error shapes. The ``code`` is stable for UI/tests, the message
is operator-facing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal
from urllib.parse import urlsplit

from shared.sanitize import redact_url_secrets, redact_urls_in_text

SpeechKind = Literal["stt", "tts"]

_EXPECTED_PATH: dict[SpeechKind, str] = {
    "stt": "/audio/transcriptions",
    "tts": "/audio/speech",
}
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_EXCERPT_LIMIT = 160
_TOKEN_RUN = re.compile(r"[A-Za-z0-9_\-]{24,}")
_WHITESPACE = re.compile(r"\s+")


class SpeechUpstreamCode(StrEnum):
    ENDPOINT_INVALID = "speech_endpoint_invalid"
    ENDPOINT_ACCESS_LOGIN = "speech_endpoint_access_login"
    HTML_RESPONSE = "speech_upstream_html_response"
    NON_JSON_RESPONSE = "speech_upstream_non_json_response"
    ERROR_PAYLOAD = "speech_upstream_error_payload"
    UNEXPECTED_CONTENT_TYPE = "speech_upstream_unexpected_content_type"
    EMPTY_RESPONSE = "speech_upstream_empty_response"
    HTTP_ERROR = "speech_upstream_http_error"


@dataclass(frozen=True)
class SpeechUpstreamError(Exception):
    """One typed speech-upstream failure; never carries secrets.

    ``endpoint`` is the redacted endpoint actually used (userinfo,
    query and fragment stripped), ``excerpt`` a bounded body excerpt
    with URLs and token-like runs masked.
    """

    code: SpeechUpstreamCode
    kind: SpeechKind
    endpoint: str
    detail: str
    status: int | None = None
    content_type: str | None = None
    excerpt: str | None = None

    def __str__(self) -> str:
        parts = [f"{self.code.value}: {self.detail}"]
        parts.append(f"endpoint={self.endpoint}")
        if self.status is not None:
            parts.append(f"status={self.status}")
        if self.content_type:
            parts.append(f"content-type={self.content_type}")
        if self.excerpt:
            parts.append(f"body[:{_EXCERPT_LIMIT}]={self.excerpt!r}")
        return "; ".join(parts)


def _excerpt(body: bytes | str) -> str:
    text = body.decode("utf-8", errors="ignore") if isinstance(body, bytes) else body
    text = _WHITESPACE.sub(" ", text).strip()
    text = redact_urls_in_text(text)
    text = _TOKEN_RUN.sub("[redacted]", text)
    return text[:_EXCERPT_LIMIT]


def _looks_like_html(content_type: str | None, body: bytes | str) -> bool:
    if content_type and content_type.split(";", 1)[0].strip().lower() == "text/html":
        return True
    head = body[:512]
    text = head.decode("utf-8", errors="ignore") if isinstance(head, bytes) else head
    lowered = text.lstrip("\ufeff \t\r\n").lower()
    return lowered.startswith("<!doctype html") or lowered.startswith("<html")


def content_type_from_headers(headers: Mapping[str, str] | None) -> str | None:
    """Case-insensitive Content-Type lookup for caller header dicts."""
    if not headers:
        return None
    for name, value in headers.items():
        if name.lower() == "content-type" and isinstance(value, str) and value.strip():
            return value.strip()
    return None


def validate_speech_endpoint(endpoint: str, *, kind: SpeechKind) -> str:
    """Return the endpoint unchanged or raise a typed refusal.

    Fail-closed before any request (and before the API key leaves the
    process): a base_url saved where a full speech endpoint belongs,
    a Cloudflare Access login host, credentials/query in the URL and
    plain http to a non-local host are configuration errors, not
    upstream JSON errors.
    """
    expected = _EXPECTED_PATH[kind]
    raw = endpoint.strip() if isinstance(endpoint, str) else ""
    redacted = redact_url_secrets(raw) if raw else "<empty>"
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        parts, host, port = None, "", None
    if parts is None or not host or parts.scheme not in {"https", "http"}:
        raise SpeechUpstreamError(
            code=SpeechUpstreamCode.ENDPOINT_INVALID,
            kind=kind,
            endpoint=redacted,
            detail=f"endpoint не является корректным URL; нужен полный https endpoint вида https://<host>/v1{expected}",
        )
    if host == "cloudflareaccess.com" or host.endswith(".cloudflareaccess.com"):
        raise SpeechUpstreamError(
            code=SpeechUpstreamCode.ENDPOINT_ACCESS_LOGIN,
            kind=kind,
            endpoint=redacted,
            detail="endpoint ведёт на Cloudflare Access login, а не на API провайдера; "
            "speech-запрос туда вернёт HTML страницы входа вместо JSON/аудио",
        )
    if parts.username or parts.password or parts.query or parts.fragment:
        raise SpeechUpstreamError(
            code=SpeechUpstreamCode.ENDPOINT_INVALID,
            kind=kind,
            endpoint=redacted,
            detail="endpoint содержит credentials/query/fragment; "
            "ключ передаётся заголовком Authorization, не URL",
        )
    if parts.scheme == "http" and host not in _LOCAL_HOSTS:
        raise SpeechUpstreamError(
            code=SpeechUpstreamCode.ENDPOINT_INVALID,
            kind=kind,
            endpoint=redacted,
            detail="endpoint использует http для нелокального хоста; "
            "API-ключ нельзя отправлять открытым текстом",
        )
    if not parts.path.rstrip("/").endswith(expected):
        raise SpeechUpstreamError(
            code=SpeechUpstreamCode.ENDPOINT_INVALID,
            kind=kind,
            endpoint=redacted,
            detail="endpoint похож на base_url, а не на speech endpoint; "
            f"путь должен заканчиваться на {expected}",
        )
    del port
    return raw


def classify_speech_response(
    *,
    kind: SpeechKind,
    endpoint: str,
    status: int | None,
    content_type: str | None,
    body: bytes | str,
) -> SpeechUpstreamError | None:
    """Classify an upstream speech body; ``None`` means usable.

    HTML is diagnosed as HTML (login page / wrong endpoint), never as
    a JSON parse failure and never as audio. The excerpt is bounded
    and masked; the endpoint is redacted.
    """
    redacted = redact_url_secrets(endpoint)
    media = content_type.split(";", 1)[0].strip().lower() if content_type else None
    empty = not (body.strip() if isinstance(body, (bytes, str)) else body)
    # Status is part of the diagnosis: an otherwise well-shaped body
    # (JSON error object, audio content-type) on a non-2xx status is
    # an upstream failure, never a usable transcript/audio. Shape
    # errors below keep their more specific codes; this helper only
    # decides the cases shape alone would have waved through.
    http_failed = status is not None and not 200 <= status < 300

    def _http_error() -> SpeechUpstreamError:
        return SpeechUpstreamError(
            code=SpeechUpstreamCode.HTTP_ERROR,
            kind=kind,
            endpoint=redacted,
            detail="провайдер вернул HTTP-ошибку на "
            + ("STT" if kind == "stt" else "TTS")
            + "-запрос; тело не используется как "
            + ("транскрипт" if kind == "stt" else "аудио"),
            status=status,
            content_type=media,
            excerpt=_excerpt(body) or None,
        )

    if _looks_like_html(content_type, body):
        return SpeechUpstreamError(
            code=SpeechUpstreamCode.HTML_RESPONSE,
            kind=kind,
            endpoint=redacted,
            detail="провайдер вернул HTML вместо "
            + ("JSON" if kind == "stt" else "аудио")
            + " — похоже на страницу входа (Cloudflare Access/прокси) "
            "или неверный endpoint/base_url; "
            "проверьте endpoint и что ключ сохранён для этого провайдера",
            status=status,
            content_type=media,
            excerpt=_excerpt(body),
        )
    if empty:
        if http_failed:
            return _http_error()
        return SpeechUpstreamError(
            code=SpeechUpstreamCode.EMPTY_RESPONSE,
            kind=kind,
            endpoint=redacted,
            detail="провайдер вернул пустое тело",
            status=status,
            content_type=media,
        )
    if kind == "stt":
        from llm.strict_json import loads_strict

        text = body.decode("utf-8", errors="ignore") if isinstance(body, bytes) else body
        try:
            parsed = loads_strict(text)
        except ValueError:
            return SpeechUpstreamError(
                code=SpeechUpstreamCode.NON_JSON_RESPONSE,
                kind=kind,
                endpoint=redacted,
                detail="провайдер вернул не-JSON тело на STT-запрос; проверьте endpoint/base_url",
                status=status,
                content_type=media,
                excerpt=_excerpt(body),
            )
        if not isinstance(parsed, dict):
            return SpeechUpstreamError(
                code=SpeechUpstreamCode.NON_JSON_RESPONSE,
                kind=kind,
                endpoint=redacted,
                detail="провайдер вернул JSON не-объект на STT-запрос",
                status=status,
                content_type=media,
                excerpt=_excerpt(body),
            )
        if "error" in parsed and parsed.get("error"):
            if http_failed:
                return _http_error()
            return SpeechUpstreamError(
                code=SpeechUpstreamCode.ERROR_PAYLOAD,
                kind=kind,
                endpoint=redacted,
                detail="провайдер вернул JSON-ошибку вместо транскрипта на STT-запрос",
                status=status,
                content_type=media,
                excerpt=_excerpt(body),
            )
        if http_failed:
            return _http_error()
        return None
    # TTS: audio bytes expected. A JSON body on HTTP 200 is a provider
    # error payload, not audio; other non-audio types fail closed too.
    if media is not None and (media == "application/json" or media.endswith("+json")):
        if http_failed:
            return _http_error()
        return SpeechUpstreamError(
            code=SpeechUpstreamCode.ERROR_PAYLOAD,
            kind=kind,
            endpoint=redacted,
            detail="провайдер вернул JSON вместо аудио на TTS-запрос "
            "(ошибка провайдера, не озвучка)",
            status=status,
            content_type=media,
            excerpt=_excerpt(body),
        )
    if media is not None and not (
        media.startswith("audio/") or media == "application/octet-stream"
    ):
        return SpeechUpstreamError(
            code=SpeechUpstreamCode.UNEXPECTED_CONTENT_TYPE,
            kind=kind,
            endpoint=redacted,
            detail="провайдер вернул не-аудио content-type на TTS-запрос; "
            "тело не сохраняется как аудио",
            status=status,
            content_type=media,
            excerpt=_excerpt(body),
        )
    if http_failed:
        return _http_error()
    return None
