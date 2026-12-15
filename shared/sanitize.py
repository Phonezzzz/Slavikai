from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from shared.models import JSONValue

SECRET_KEYS = {
    "api_key",
    "authorization",
    "password",
    "passwd",
    "x-api-key",
    "token",
    "secret",
    "voice_id",
}
PAYLOAD_KEYS = {"content", "patch", "base64", "audio", "bytes"}
SENSITIVE_PAYLOAD_KEYS = {"text", "value", "body"}
MAX_FIELD_PREVIEW = 256
MAX_RECORD_BYTES = 4096
SENSITIVE_COMMAND_FLAGS = {
    "--api-key",
    "--api_key",
    "--authorization",
    "--passwd",
    "--password",
    "--secret",
    "--token",
}
_COMMAND_SECRET_RE = re.compile(
    r"(?i)(--(?:api[-_]?key|authorization|passwd|password|secret|token)(?:=|\s+))([^\s]+)"
)
_COMMAND_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([a-z0-9_]*(?:api[-_]?key|authorization|passwd|password|secret|token))=([^\s]+)"
)
_URL_CREDENTIAL_RE = re.compile(r"(?i)(https?://[^\s:/@]+:)([^\s@]+)(@)")
_URL_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api[-_]?key|authorization|passwd|password|secret|token)=)([^&\s#]+)"
)
# Free-text URL boundary is ambiguous: brackets, quotes and pipes are
# legal inside a query/fragment, so stopping at them would leave the
# tail of a secret in the text (DOT P2 2026-12-15 on #381). Consume
# everything up to whitespace/angle brackets and peel only trailing
# punctuation that cannot belong to the URL (see redact_urls_in_text).
_URL_IN_TEXT_RE = re.compile(r"(?i)\b(?:https?|wss?|ftp)://[^\s<>]+")


def _mask_value(value: Any) -> str:
    return "[secret]"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _to_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace")
    try:
        return json.dumps(value, ensure_ascii=False).encode("utf-8", errors="replace")
    except (TypeError, ValueError):
        return str(value).encode("utf-8", errors="replace")


def _truncate_payload(value: Any) -> dict[str, JSONValue]:
    raw_bytes = _to_bytes(value)
    preview_bytes = raw_bytes[:MAX_FIELD_PREVIEW]
    preview = preview_bytes.decode("utf-8", errors="replace")
    if len(raw_bytes) > MAX_FIELD_PREVIEW:
        preview += "…[truncated]"
    return {
        "preview": preview,
        "bytes_count": len(raw_bytes),
        "sha256": _sha256_bytes(raw_bytes),
    }


def _redacted_payload() -> dict[str, JSONValue]:
    # E02 secret boundary: sensitive/payload values (entered form values,
    # file content, patches, base64/audio/bytes) can carry credentials.
    # The log record keeps only the marker: no preview (plaintext), no
    # length and no unsalted hash (a short password/OTP is brute-forceable
    # offline from its sha256).
    return {"redacted": True}


def _sanitize_value(key: str | None, value: Any) -> JSONValue:
    key_lower = key.lower() if isinstance(key, str) else ""
    if key_lower in SECRET_KEYS:
        return _mask_value(value)
    if key_lower in SENSITIVE_PAYLOAD_KEYS or key_lower in PAYLOAD_KEYS:
        # Before dict/list recursion: a nested structure under a
        # sensitive key must not leak its inner plaintext either.
        return _redacted_payload()

    if isinstance(value, (bool, int, float)) or value is None:
        return value

    if isinstance(value, dict):
        return {k: _sanitize_value(k, v) for k, v in value.items()}
    if key_lower == "argv" and isinstance(value, list):
        return _redact_argv(value)
    if isinstance(value, list):
        return [_sanitize_value(key, v) for v in value]

    if isinstance(value, (str, bytes)):
        text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
        if key_lower == "url":
            return redact_url_secrets(text)
        if key_lower == "command":
            return _redact_command_text(text)
        # Any other string can embed a URL (tool output, error text):
        # scrub URL query/fragment/userinfo wherever it appears.
        text = redact_urls_in_text(text)
        raw_bytes = _to_bytes(text)
        if len(raw_bytes) > MAX_FIELD_PREVIEW:
            return _truncate_payload(text)
        return text

    return str(value)


def _redact_argv(value: list[Any]) -> list[JSONValue]:
    redacted: list[JSONValue] = []
    mask_next = False
    for item in value:
        if not isinstance(item, str):
            redacted.append(_sanitize_value(None, item))
            mask_next = False
            continue
        if mask_next:
            redacted.append("[secret]")
            mask_next = False
            continue
        lowered = item.lower()
        if lowered in SENSITIVE_COMMAND_FLAGS:
            redacted.append(item)
            mask_next = True
            continue
        flag, separator, _secret = item.partition("=")
        if separator and flag.lower() in SENSITIVE_COMMAND_FLAGS:
            redacted.append(f"{flag}=[secret]")
            continue
        if "authorization:" in lowered:
            redacted.append("Authorization: [secret]")
            continue
        redacted.append(_redact_command_text(item))
    return redacted


def redact_url_secrets(value: str) -> str:
    """Safe model-visible representation of a URL.

    A page URL can carry secrets after a redirect even though credential
    URLs are refused on navigation, and the parameter name is not a
    reliable signal (``?xyzzy=<magic-link>``, ``#access_token=...``).
    So the representation keeps only scheme, host, port and path by
    default: userinfo is dropped, every query value is dropped with the
    whole query, and the fragment is dropped. Presence markers
    (``?[redacted]`` / ``#[redacted]``) keep the fact that a query or
    fragment existed without any of its content. A field may only pass
    through under an explicit contract, never by name guessing.
    Opaque schemes (``data:``, ``javascript:``, ``mailto:`` ...) carry
    their payload in the path itself and collapse to ``scheme:[redacted]``;
    ``about:blank`` is the one literal that passes. Unparseable input
    fails closed. Internal URL checks and the owner-only login handoff
    do not use this representation.
    """
    if value == "about:blank":
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return "[redacted-url]"
    scheme = parts.scheme.lower()
    if scheme and not parts.netloc and scheme not in {"http", "https", "ws", "wss", "ftp"}:
        return f"{scheme}:[redacted]"
    try:
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "[redacted-url]"
    if parts.netloc and not host:
        return "[redacted-url]"
    netloc = ""
    if host:
        netloc = f"[{host}]" if ":" in host else host
        if port:
            netloc += f":{port}"
    path = parts.path or ("/" if netloc else "")
    if netloc:
        out = f"{scheme}://{netloc}{path}" if scheme else f"//{netloc}{path}"
    elif scheme:
        out = f"{scheme}:{path}"
    else:
        out = path
    if parts.query:
        out += "?[redacted]"
    if parts.fragment:
        out += "#[redacted]"
    return out or "[redacted-url]"


def redact_urls_in_text(value: str) -> str:
    """Replace every absolute URL in free text with its safe representation.

    Linear in the text length: the match regex has no nested
    quantifiers, and the trailing-punctuation peel counts bracket
    balance once and scans by index. Page text is untrusted and
    scrubbing runs before truncation, so a pathological bracket tail
    or many URLs must not turn into quadratic work (Codex P2 #381).
    """

    def _sub(match: re.Match[str]) -> str:
        url = match.group(0)
        counts = {char: url.count(char) for char in "()[]{}"}
        end = len(url)
        while end > 0:
            last = url[end - 1]
            if last in ".,;:!?'\"`":
                end -= 1
                continue
            # A closing bracket belongs to the surrounding text only
            # when it is unbalanced inside the matched URL; a balanced
            # one can be part of the query/fragment and must be
            # consumed with it, not left behind as a secret tail
            # (DOT P2 2026-12-15: fail closed on ambiguous boundary).
            opener = {")": "(", "]": "[", "}": "{"}.get(last)
            if opener is not None and counts[last] > counts[opener]:
                counts[last] -= 1
                end -= 1
                continue
            break
        return redact_url_secrets(url[:end]) + url[end:]

    return _URL_IN_TEXT_RE.sub(_sub, value)


def _redact_command_text(value: str) -> str:
    redacted = redact_urls_in_text(value)
    redacted = _COMMAND_SECRET_RE.sub(r"\1[secret]", redacted)
    redacted = _COMMAND_ASSIGNMENT_RE.sub(r"\1=[secret]", redacted)
    redacted = _URL_CREDENTIAL_RE.sub(r"\1[secret]\3", redacted)
    return _URL_QUERY_SECRET_RE.sub(r"\1[secret]", redacted)


def sanitize_record(
    record: Mapping[str, JSONValue],
    *,
    max_bytes: int = MAX_RECORD_BYTES,
) -> dict[str, JSONValue]:
    sanitized = {k: _sanitize_value(k, v) for k, v in record.items()}
    encoded = json.dumps(sanitized, ensure_ascii=False).encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return sanitized

    # Drop heavy fields and replace with summary
    for heavy_key in ("args", "meta"):
        if heavy_key in sanitized:
            sanitized[heavy_key] = _truncate_payload(sanitized[heavy_key])
    encoded = json.dumps(sanitized, ensure_ascii=False).encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return sanitized

    return _truncate_payload(sanitized)


def safe_json_loads(raw: str) -> object | None:
    try:
        parsed: object = json.loads(raw)
        return parsed
    except json.JSONDecodeError:
        return None
