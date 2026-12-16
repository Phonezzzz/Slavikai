from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote_to_bytes, urlsplit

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
# Principal/instance attribution stamps (core.tracer / tools.tool_logger).
# The stamp lives in record meta as server-side attribution and must
# never be returned to readers -- including inside a sanitizer
# truncation preview of an already-written (legacy) record, where the
# stamp was part of meta before sanitize_record ran.
PRINCIPAL_STAMP_KEYS = frozenset({"principal_id", "agent_instance_id"})
_STAMP_PAIR = (
    r'"(?:principal_id|agent_instance_id)"\s*:\s*'
    r'(?:"(?:[^"\\]|\\.)*"|[^,}\]\s]+)'
)
_STAMP_PAIR_TRAILING_SEP_RE = re.compile(_STAMP_PAIR + r",\s*")
_STAMP_PAIR_LEADING_SEP_RE = re.compile(r",\s*" + _STAMP_PAIR)
_STAMP_PAIR_RE = re.compile(_STAMP_PAIR)
# A stamp pair cut by the preview boundary: unterminated value (or no
# value yet) at the very end, optionally followed by the truncation
# marker _truncate_payload appends.
_STAMP_TRUNCATED_TAIL_RE = re.compile(
    r',?\s*"(?:principal_id|agent_instance_id)"'
    r'(?:\s*:\s*"(?:[^"\\]|\\.)*)?'
    r"(…\[truncated\])?$",
    re.DOTALL,
)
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


# --- Path-segment secret heuristic (E02 residual) ---------------------
# The safe URL representation used to keep the path verbatim, so a
# magic-link/reset token carried in a path segment
# (``/reset/<token>``, ``/auth/magic/<token>``) reached the model,
# snapshots, logs and http_client. Path masking is a heuristic with
# two independent signals, applied per segment in linear time:
#
# 1. Context: a segment that is a sensitive-key phrase (``reset``,
#    ``password-reset``, ``magic-link``, ``verify-email`` ...) arms
#    masking for the rest of the path: every following segment is
#    masked except known route/action words (``confirm``,
#    ``success``, ``callback`` ...), which stay visible and keep the
#    context armed -- ``/reset/<uid>/<token>`` masks both values,
#    ``/reset/confirm/<token>`` keeps ``confirm`` and masks the
#    token, ``/reset/confirm`` alone is unchanged. Masking only the
#    first value would leak the second half of uid+token links.
# 2. Shape: a token-like segment is masked wherever it appears --
#    long hex (>= 32 chars, i.e. a 128-bit value; a 24-hex ObjectId
#    or a short git SHA stays), high-entropy base64url (>= 20 chars
#    with upper+lower+digit and frequent class transitions, so a
#    CamelCase title slug stays), JWT-shaped (three base64url parts),
#    long letter+digit / base32-style / pure-digit runs.
#
# Ordinary paths stay: hyphenated slugs (chunks are pure words or
# short numbers), dates, short ids, file names, and canonical UUIDs.
# A UUID is kept on purpose: it is the standard resource identifier
# in model-visible URLs, and masking every one would destroy the
# identity the snapshot/navigation result exists to convey; a UUID
# after a sensitive key (``/share/<uuid>``, ``/reset/<uuid>``) is
# still masked by the context rule. The honest remainder: a secret
# indistinguishable from an ordinary slug or resource UUID, with no
# sensitive context, is not caught by any heuristic.
#
# Classification runs on a percent-decoded (bounded, up to three
# rounds), NFKC-normalized copy, so ``%72eset/<token>``,
# ``/reset%2F<token>`` and a fully percent-encoded token do not
# bypass the check; a segment that passes is emitted in its original
# encoding, byte for byte. Semicolon matrix params
# (``;jsessionid=...``) and ``key=value`` / ``key:value`` segments
# get the same treatment as query params. Every scan is a single
# pass over the segment with constant extra passes for decoding, so
# untrusted page text scrubbed before truncation stays linear.
_PATH_SECRET_KEYS = frozenset(
    {
        "2fa",
        "access",
        "activate",
        "activation",
        "auth",
        "authenticate",
        "authentication",
        "authorization",
        "authorize",
        "bearer",
        "callback",
        "code",
        "confirm",
        "confirmation",
        "credential",
        "csrf",
        "enroll",
        "enrollment",
        "forgot",
        "invite",
        "invitation",
        "jwt",
        "key",
        "login",
        "magic",
        "mfa",
        "nonce",
        "oauth",
        "oidc",
        "otp",
        "passcode",
        "passkey",
        "passwd",
        "password",
        "passwordless",
        "private",
        "pwd",
        "recover",
        "recovery",
        "redeem",
        "register",
        "reset",
        "secret",
        "session",
        "share",
        "shared",
        "sig",
        "sso",
        "signature",
        "signin",
        "signup",
        "token",
        "totp",
        "unlock",
        "verification",
        "verify",
        "webauthn",
        "webhook",
        "xsrf",
    }
)
# Route/action words that may sit between a sensitive key and its
# value (or after it) without being the value themselves. A segment
# made only of these (plus keys/fillers) is never masked by context
# and never disarms it.
_PATH_ACTION_WORDS = frozenset(
    {
        "accept",
        "acs",
        "account",
        "api",
        "approve",
        "approval",
        "change",
        "check",
        "complete",
        "completed",
        "continue",
        "create",
        "decline",
        "delete",
        "done",
        "edit",
        "email",
        "error",
        "expired",
        "factor",
        "final",
        "finish",
        "form",
        "help",
        "invalid",
        "link",
        "mail",
        "new",
        "next",
        "page",
        "phone",
        "profile",
        "redirect",
        "refresh",
        "reject",
        "remove",
        "request",
        "return",
        "revoke",
        "security",
        "sent",
        "set",
        "settings",
        "sms",
        "step",
        "success",
        "successful",
        "support",
        "two",
        "update",
        "user",
        "users",
        "valid",
        "validate",
        "validation",
        "x",
        "your",
    }
)
# Concatenated compounds with no separator/camel boundary to split on.
_PATH_SECRET_COMPOUNDS = frozenset(
    {
        "accesstoken",
        "apikey",
        "changepassword",
        "clientsecret",
        "emailverification",
        "forgotpassword",
        "jsessionid",
        "magiclink",
        "passphrase",
        "passwordreset",
        "phpsessid",
        "refreshtoken",
        "resetpassword",
        "resettoken",
        "sessionid",
        "twofactor",
        "verifyemail",
    }
)
# Semicolon matrix-param names whose value is a session/secret id
# even when the name is one opaque component (``;jsessionid=``).
_PATH_SECRET_PARAM_NAMES = frozenset({"jsessionid", "phpsessid", "sessionid", "sid"})
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _decode_for_classification(segment: str) -> str:
    current = segment
    for _ in range(3):
        if "%" not in current:
            break
        try:
            decoded = unquote_to_bytes(current).decode("utf-8", errors="replace")
        except UnicodeEncodeError:
            # Lone surrogates in untrusted text: unquote_to_bytes
            # encodes the string first and raises. Replace them and
            # keep classifying; the segment itself is masked by the
            # caller when it carries a surrogate.
            cleaned = "".join("\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in current)
            decoded = unquote_to_bytes(cleaned).decode("utf-8", errors="replace")
        if decoded == current:
            break
        current = decoded
    # NFKC folds fullwidth key words (\uff52\uff45\uff53\uff45\uff54) to ASCII, but
    # its combining-mark reordering is quadratic on a long segment
    # of alternating combining classes. A key phrase is short and
    # token shape does not need normalization, so only bounded
    # segments are normalized; longer ones keep linear scans.
    normalized = unicodedata.normalize("NFKC", current) if len(current) <= 512 else current
    # Zero-width/format characters must not split a key word.
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")


def _path_components(text: str) -> list[str]:
    """Lowercase word components: split on non-alphanumerics and on
    camelCase boundaries (``resetPassword`` -> reset, password;
    ``password-reset`` -> password, reset)."""
    components: list[str] = []
    start: int | None = None
    for index, char in enumerate(text):
        if not char.isalnum():
            if start is not None:
                components.append(text[start:index].lower())
                start = None
            continue
        if start is None:
            start = index
            continue
        previous = text[index - 1]
        boundary = (previous.islower() or previous.isdigit()) and char.isupper()
        if (
            not boundary
            and previous.isupper()
            and char.isupper()
            and index + 1 < len(text)
            and text[index + 1].islower()
        ):
            boundary = True
        if boundary:
            components.append(text[start:index].lower())
            start = index
    if start is not None:
        components.append(text[start:].lower())
    return components


def _normalized_component(component: str) -> str:
    if component in _PATH_SECRET_KEYS or component in _PATH_ACTION_WORDS:
        return component
    stripped = component.rstrip("0123456789")
    if stripped != component and stripped in (_PATH_SECRET_KEYS | _PATH_ACTION_WORDS):
        return stripped
    if component.endswith("ies") and component[:-3] + "y" in _PATH_SECRET_KEYS:
        return component[:-3] + "y"
    if component.endswith("s") and component[:-1] in (_PATH_SECRET_KEYS | _PATH_ACTION_WORDS):
        return component[:-1]
    return component


def _is_key_phrase(components: list[str]) -> bool:
    """A segment that names a secret flow and nothing else:
    every component is a key/action word and at least one is a key.
    ``how-to-reset-password`` is an article slug, not a key phrase,
    and does not arm masking for what follows."""
    if not components:
        return False
    if len(components) == 1 and components[0] in _PATH_SECRET_COMPOUNDS:
        return True
    normalized = [_normalized_component(c) for c in components]
    return any(c in _PATH_SECRET_KEYS for c in normalized) and all(
        c in _PATH_SECRET_KEYS or c in _PATH_ACTION_WORDS for c in normalized
    )


def _is_action_phrase(components: list[str]) -> bool:
    if not components:
        return False
    if len(components) == 1 and components[0] in _PATH_SECRET_COMPOUNDS:
        return True
    normalized = [_normalized_component(c) for c in components]
    return all(c in _PATH_SECRET_KEYS or c in _PATH_ACTION_WORDS for c in normalized)


def _class_transitions(text: str) -> int:
    transitions = 0
    previous = ""
    for char in text:
        if char.isupper():
            current = "U"
        elif char.islower():
            current = "l"
        elif char.isdigit():
            current = "d"
        else:
            continue
        if previous and current != previous:
            transitions += 1
        previous = current
    return transitions


def _chunk_token_like(chunk: str) -> bool:
    length = len(chunk)
    if length < 16:
        return False
    upper = sum(1 for ch in chunk if ch.isupper())
    lower = sum(1 for ch in chunk if ch.islower())
    digit = sum(1 for ch in chunk if ch.isdigit())
    if upper + lower + digit != length:
        return False
    if digit == length:
        # A >= 16-digit run is an account/card-style number, not a
        # date, timestamp or short id.
        return True
    if length >= 32 and all(ch in _HEX_CHARS for ch in chunk):
        return True
    transitions = _class_transitions(chunk)
    if upper and lower and digit:
        # Random base64url mixes classes constantly; a CamelCase
        # slug with a year transitions only at word boundaries.
        return length >= 20 and transitions * 20 >= length * 9
    if digit and (upper or lower):
        if length >= 32:
            return digit >= 4 and transitions >= 6
        # Base32-style (upper+digit) secrets run 26+ chars; an
        # upper-case file name with a date is shorter or chunked.
        return bool(upper) and not lower and length >= 26 and digit >= 2
    if upper and lower:
        return length >= 32 and transitions * 20 >= length * 9
    return False


def _is_uuid_shape(chunks: list[str]) -> bool:
    return [len(c) for c in chunks] == [8, 4, 4, 4, 12] and all(
        all(ch in _HEX_CHARS for ch in chunk) for chunk in chunks
    )


def _segment_token_like(decoded: str) -> bool:
    """Shape-only token detection for one decoded segment base."""
    core = decoded.rstrip("=")
    if not core:
        return False
    dot_parts = core.split(".")
    if len(dot_parts) == 3 and all(
        part and all(ch.isalnum() or ch in "-_" for ch in part) for part in dot_parts
    ):
        # JWT shape: three base64url parts, header/payload/signature
        # sized. A dotted file name (archive.tar.gz) has short parts.
        lengths = [len(part) for part in dot_parts]
        if lengths[0] >= 10 and lengths[1] >= 10 and lengths[2] >= 16:
            joined = "".join(dot_parts)
            if dot_parts[0].startswith("eyJ") or (
                any(ch.isupper() for ch in joined)
                and any(ch.islower() for ch in joined)
                and any(ch.isdigit() for ch in joined)
            ):
                return True
    # A file extension is not part of the value: classify the stem.
    stem = core
    if len(dot_parts) >= 2:
        extension = dot_parts[-1]
        if 2 <= len(extension) <= 5 and extension.isalpha():
            stem = core[: -(len(extension) + 1)]
    chunks: list[str] = []
    chunk_start: int | None = None
    for index, char in enumerate(stem):
        if char.isalnum():
            if chunk_start is None:
                chunk_start = index
        elif chunk_start is not None:
            chunks.append(stem[chunk_start:index])
            chunk_start = None
    if chunk_start is not None:
        chunks.append(stem[chunk_start:])
    if not chunks:
        return False
    if _is_uuid_shape(chunks):
        # Canonical UUID: a resource identifier, kept unless a
        # sensitive context armed masking (see module comment).
        return False
    if any(_chunk_token_like(chunk) for chunk in chunks):
        return True
    # Separator-joined token (``Ab3dEf7G-Hi9JkLmN-...``): judge the
    # joined value, but only when chunks are not plain slug words /
    # numbers -- a hyphenated slug with a date stays visible.
    joined = "".join(chunks)
    if len(joined) < 24:
        return False
    mixed_length = sum(
        len(chunk)
        for chunk in chunks
        if any(ch.isalpha() for ch in chunk) and any(ch.isdigit() for ch in chunk)
    )
    if mixed_length < 16:
        return False
    upper = sum(1 for ch in joined if ch.isupper())
    lower = sum(1 for ch in joined if ch.islower())
    digit = sum(1 for ch in joined if ch.isdigit())
    transitions = _class_transitions(joined)
    if upper >= 2 and lower >= 2 and digit >= 2:
        return transitions * 20 >= len(joined) * 9
    if digit >= 4 and upper + lower >= 12 and len(joined) >= 32:
        return transitions >= 6
    return False


def _mask_segment_base(original: str, decoded: str) -> str:
    """Mask a segment base, keeping a plain file extension visible."""
    if "." in original:
        stem, _, extension = original.rpartition(".")
        decoded_stem, dot, decoded_extension = decoded.rpartition(".")
        if (
            stem
            and dot
            and decoded_extension == extension
            and 2 <= len(extension) <= 5
            and extension.isalpha()
            and _segment_token_like(decoded_stem)
        ):
            return f"[redacted].{extension}"
    return "[redacted]"


def _safe_pair_name(original_name: str, decoded_name: str) -> str | None:
    """Name worth keeping next to a masked value, or None.

    The original name is kept only when it is exactly the decoded
    name: with an encoded separator (``jsessionid%3DABC123``) the
    original "name" is the whole pair including the secret, and
    appending the marker to it would keep the secret visible. A
    plain decoded name is safe to show; anything else masks the
    whole pair.
    """
    if original_name == decoded_name:
        return original_name
    if decoded_name and all(ch.isalnum() or ch in "-_" for ch in decoded_name):
        return decoded_name
    return None


def _redact_path_params(original_params: list[str], decoded_params: list[str]) -> str:
    rendered: list[str] = []
    for original, decoded in zip(original_params, decoded_params, strict=True):
        if "=" in decoded:
            name, _, value = decoded.partition("=")
            name_components = _path_components(name)
            sensitive_name = name.lower() in _PATH_SECRET_PARAM_NAMES or any(
                _normalized_component(c) in _PATH_SECRET_KEYS for c in name_components
            )
            if sensitive_name or _segment_token_like(value):
                safe_name = _safe_pair_name(original.partition("=")[0], name)
                if "=" not in original or safe_name is None:
                    rendered.append(";[redacted]")
                else:
                    rendered.append(f";{safe_name}=[redacted]")
                continue
        elif _segment_token_like(decoded):
            rendered.append(";[redacted]")
            continue
        rendered.append(f";{original}")
    return "".join(rendered)


def _redact_segment(original: str, decoded: str, armed: bool) -> tuple[str, bool]:
    """One path segment; returns (rendered, armed_for_next)."""
    if "?" in decoded or "#" in decoded:
        # An encoded query/fragment delimiter inside a segment is a
        # smuggled parameter string, not an ordinary slug. A key
        # phrase before the delimiter still arms the next segment.
        head = decoded.replace("#", "?").partition("?")[0]
        return "[redacted]", armed or _is_key_phrase(_path_components(head))
    decoded_base, _, decoded_param_text = decoded.partition(";")
    decoded_params = decoded_param_text.split(";") if decoded_param_text else []
    if ";" in original:
        original_base, _, original_param_text = original.partition(";")
        original_params = original_param_text.split(";") if original_param_text else []
        if len(original_params) != len(decoded_params):
            # Encoded separators mixed with literal ones: the param
            # boundaries cannot be mapped back safely.
            return "[redacted]", armed or _is_key_phrase(_path_components(decoded_base))
        params_rendered = _redact_path_params(original_params, decoded_params)
    else:
        original_base = original
        params_rendered = ""
        if decoded_params:
            # Percent-encoded matrix params: mask the whole segment
            # if any param would be masked. Innocuous params do not
            # end the check -- the base still has to be classified
            # (``reset%3Blang%3Den`` arms masking, a value under an
            # armed context still goes), so fall through with the
            # original segment as its own rendering.
            probe = _redact_path_params(decoded_params, decoded_params)
            if "[redacted]" in probe:
                return "[redacted]", armed or _is_key_phrase(_path_components(decoded_base))
    components = _path_components(decoded_base)
    if armed:
        if _is_action_phrase(components):
            return original_base + params_rendered, True
        return "[redacted]" + params_rendered, True
    # A token-like segment that merely ends in base64 padding
    # (``Ab3...==``) is not a key=value pair: mask it whole unless
    # the name before '=' is itself a sensitive key worth keeping.
    if _segment_token_like(decoded_base):
        name = decoded_base.partition("=")[0]
        if "=" not in decoded_base or not _is_key_phrase(_path_components(name)):
            return (
                _mask_segment_base(original_base, decoded_base) + params_rendered,
                armed,
            )
    # key=value / key:value carried inside one segment.
    for separator in ("=", ":"):
        if separator in decoded_base:
            if separator not in original_base:
                # Encoded separator: only the whole-segment mask is
                # safe when the pair itself is sensitive.
                name, _, value = decoded_base.partition(separator)
                if _is_key_phrase(_path_components(name)) or _segment_token_like(value):
                    return "[redacted]" + params_rendered, armed
                return original_base + params_rendered, armed
            pairs_original = original_base.split("&")
            pairs_decoded = decoded_base.split("&")
            if len(pairs_original) != len(pairs_decoded):
                return "[redacted]" + params_rendered, armed
            rendered_pairs: list[str] = []
            for pair_original, pair_decoded in zip(pairs_original, pairs_decoded, strict=True):
                if separator in pair_decoded:
                    name, _, value = pair_decoded.partition(separator)
                    if _is_key_phrase(_path_components(name)) or _segment_token_like(value):
                        safe_name = _safe_pair_name(pair_original.partition(separator)[0], name)
                        if separator not in pair_original or safe_name is None:
                            rendered_pairs.append("[redacted]")
                        else:
                            rendered_pairs.append(f"{safe_name}{separator}[redacted]")
                        continue
                elif _segment_token_like(pair_decoded):
                    rendered_pairs.append("[redacted]")
                    continue
                rendered_pairs.append(pair_original)
            return "&".join(rendered_pairs) + params_rendered, armed
    if "&" in decoded_base:
        # Bare ``a&<token>`` without '=': a token-like part still goes.
        parts_original = original_base.split("&")
        parts_decoded = decoded_base.split("&")
        if len(parts_original) == len(parts_decoded) and any(
            _segment_token_like(part) for part in parts_decoded
        ):
            rendered_parts = [
                "[redacted]" if _segment_token_like(part) else part_original
                for part_original, part in zip(parts_original, parts_decoded, strict=True)
            ]
            return "&".join(rendered_parts) + params_rendered, armed
    if _is_key_phrase(components):
        return original_base + params_rendered, True
    if _segment_token_like(decoded_base):
        return _mask_segment_base(original_base, decoded_base) + params_rendered, armed
    # ``reset-<value>`` / ``magic-link-<value>`` in a single segment:
    # a key/action prefix followed by a value-like remainder. A
    # word remainder (``password-reset-guide``) stays visible.
    # Bounded prefix scan: a key phrase prefix is a few words
    # (``password-reset-confirm-<value>``); scanning every split of a
    # many-component segment would be quadratic on untrusted text.
    for prefix_length in range(1, min(len(components), 5)):
        prefix = components[:prefix_length]
        remainder = components[prefix_length:]
        if not _is_key_phrase(prefix) or _is_action_phrase(remainder):
            continue
        remainder_joined = "".join(remainder)
        value_like = (
            _segment_token_like("-".join(remainder))
            or (
                len(remainder) == 1
                and len(remainder_joined) >= 6
                and any(ch.isdigit() for ch in remainder_joined)
                and any(ch.isalpha() for ch in remainder_joined)
            )
            or (remainder_joined.isdigit() and len(remainder_joined) >= 4)
        )
        if value_like:
            return "-".join(prefix) + "-[redacted]" + params_rendered, True
    return original_base + params_rendered, armed


def _redact_url_path(path: str) -> str:
    if not path:
        return path
    rendered: list[str] = []
    armed = False
    for segment in path.split("/"):
        if not segment:
            rendered.append(segment)
            continue
        if any(0xD800 <= ord(ch) <= 0xDFFF for ch in segment):
            # Invalid in a URL and unencodable downstream: mask the
            # segment whole instead of raising in classification.
            armed = armed or _is_key_phrase(_path_components(segment))
            rendered.append("[redacted]")
            continue
        decoded = _decode_for_classification(segment)
        if "/" in decoded or "\\" in decoded:
            # Encoded separator: classify the virtual segments with
            # the same state machine; if any part is masked the
            # whole original segment goes (reconstructing the
            # decoded form could reintroduce delimiters).
            virtual_armed = armed
            masked = False
            for virtual in re.split(r"[/\\]", decoded):
                if not virtual:
                    continue
                virtual_rendered, virtual_armed = _redact_segment(virtual, virtual, virtual_armed)
                if virtual_rendered != virtual:
                    masked = True
            armed = virtual_armed
            rendered.append("[redacted]" if masked else segment)
            continue
        segment_rendered, armed = _redact_segment(segment, decoded, armed)
        rendered.append(segment_rendered)
    return "/".join(rendered)


def redact_url_secrets(value: str) -> str:
    """Safe model-visible representation of a URL.

    A page URL can carry secrets after a redirect even though credential
    URLs are refused on navigation, and the parameter name is not a
    reliable signal (``?xyzzy=<magic-link>``, ``#access_token=...``).
    So the representation keeps only scheme, host, port and a
    secret-scrubbed path by default: userinfo is dropped, every query
    value is dropped with the whole query, and the fragment is
    dropped. Path segments are masked when they follow a
    sensitive-key segment (``/reset/<token>``) or are token-like in
    shape (long hex, high-entropy base64url, JWT-shaped); ordinary
    slugs, dates, short ids, file names and resource UUIDs stay. A
    secret indistinguishable from an ordinary slug, with no
    sensitive context, is the honest remainder of the heuristic.
    Presence markers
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
    path = _redact_url_path(parts.path) or ("/" if netloc else "")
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


def _scrub_stamp_from_preview(preview: str, stamp_values: set[str]) -> str:
    """Remove stamp pairs from a truncation preview of a JSON payload.

    Legacy records can carry ``"principal_id": "..."`` inside
    ``meta.preview`` (the stamp entered meta before sanitization).
    The preview is truncated JSON text, so pairs are removed textually:
    complete pairs with their separator, a pair cut mid-value at the
    preview boundary, and any remaining bare stamp value.
    """

    def _tail_replacement(match: re.Match[str]) -> str:
        return match.group(1) or ""

    scrubbed = _STAMP_TRUNCATED_TAIL_RE.sub(_tail_replacement, preview)
    scrubbed = _STAMP_PAIR_TRAILING_SEP_RE.sub("", scrubbed)
    scrubbed = _STAMP_PAIR_LEADING_SEP_RE.sub("", scrubbed)
    scrubbed = _STAMP_PAIR_RE.sub("", scrubbed)
    for value in stamp_values:
        if value:
            scrubbed = scrubbed.replace(value, "[redacted]")
    return scrubbed


def strip_principal_stamp(value: JSONValue) -> JSONValue:
    """Reader-facing copy of a trace/tool-call payload without the stamp.

    Drops ``principal_id``/``agent_instance_id`` keys at any depth and
    scrubs stamp pairs out of sanitizer truncation previews, so a
    legacy record whose ``meta.preview`` embeds the stamp never returns
    it. Also used on the write path to keep caller-supplied stamp keys
    out of the sanitizer input entirely. The input is not mutated.
    """
    stamp_values: set[str] = set()

    def collect(item: JSONValue) -> None:
        if isinstance(item, dict):
            for key, nested in item.items():
                if key in PRINCIPAL_STAMP_KEYS and isinstance(nested, str):
                    stamp_values.add(nested)
                collect(nested)
        elif isinstance(item, list):
            for nested in item:
                collect(nested)

    collect(value)

    def clean(item: JSONValue) -> JSONValue:
        if isinstance(item, dict):
            cleaned: dict[str, JSONValue] = {}
            for key, nested in item.items():
                if key in PRINCIPAL_STAMP_KEYS:
                    continue
                if key == "preview" and isinstance(nested, str):
                    cleaned[key] = _scrub_stamp_from_preview(nested, stamp_values)
                else:
                    cleaned[key] = clean(nested)
            return cleaned
        if isinstance(item, list):
            return [clean(nested) for nested in item]
        return item

    return clean(value)


def safe_json_loads(raw: str) -> object | None:
    try:
        parsed: object = json.loads(raw)
        return parsed
    except json.JSONDecodeError:
        return None
