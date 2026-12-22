from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

# Same bound the Interaction HTTP body parser applies: legitimate
# provider/tool/memory payloads nest far shallower, and unbounded
# nesting escapes typed error paths as RecursionError.
MAX_JSON_DEPTH = 100

# Bound on a whole sync (non-stream) provider response body, aligned
# with the streaming total cap (llm.stream_model.MAX_STREAM_TOTAL_CHARS):
# a legitimate sync answer carries at most the bounded text/tool
# payload plus usage, while an endless or huge body from a provider
# or custom endpoint must not grow agent memory before any parse
# boundary can fire. Oversize is a terminal typed error, never a
# silent truncation that would fabricate a result.
MAX_PROVIDER_RESPONSE_BYTES = 64 * 1024 * 1024


class ResponseBodyTooLarge(ValueError):
    """Sync provider response body exceeded the accumulation bound."""


# Bound on an operator/config JSON file read before strict parsing,
# aligned with the ChatGPT plan record cap (llm.chatgpt_plan
# MAX_RECORD): legitimate configs are hundreds of bytes and the
# skills manifest is tens of KiB, while an oversize or substituted
# file (a symlink to a huge/blob source) must not materialize in
# memory whole before any parse boundary can fire. Oversize is a
# typed ValueError, never a silent truncation that would fabricate
# a config.
MAX_JSON_FILE_BYTES = 4 * 1024 * 1024


class FileTooLarge(ValueError):
    """A bounded file read exceeded the accumulation bound."""


def read_bounded_text_file(
    path: Path,
    *,
    encoding: str = "utf-8",
    limit: int = MAX_JSON_FILE_BYTES,
) -> str:
    """Read a text file under an accumulation bound.

    Reads at most ``limit + 1`` bytes: oversize raises
    :class:`FileTooLarge` (a ``ValueError``, so existing typed
    config error paths keep working) without naming file content.
    ``OSError`` and ``UnicodeDecodeError`` propagate exactly as
    ``Path.read_text`` raised them.
    """
    with open(path, "rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise FileTooLarge(f"file too large: {path} exceeds {limit} bytes")
    return raw.decode(encoding)


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _printable_key(key: str) -> str:
    # The operator error naming a duplicate key must itself be
    # printable and UTF-8 encodable: a lone-surrogate key would crash
    # logging the error, a newline-bearing key would inject log lines.
    return "".join(char if char.isprintable() else f"\\u{ord(char):04x}" for char in key)


class _NonFiniteNumberError(ValueError):
    pass


class _LoneSurrogateError(ValueError):
    pass


class _TooDeepError(ValueError):
    pass


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise _NonFiniteNumberError
    return value


def _reject_constant(raw: str) -> Any:
    raise _NonFiniteNumberError


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _validate_strings_and_depth(value: Any) -> None:
    # Iterative: the parsed value may nest deeper than the Python
    # recursion limit even though the C scanner produced it.
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if isinstance(current, str):
            if _LONE_SURROGATE.search(current):
                raise _LoneSurrogateError
        elif isinstance(current, dict):
            if depth >= MAX_JSON_DEPTH:
                raise _TooDeepError
            for key, child in current.items():
                stack.append((key, depth + 1))
                stack.append((child, depth + 1))
        elif isinstance(current, (list, tuple)):
            if depth >= MAX_JSON_DEPTH:
                raise _TooDeepError
            stack.extend((child, depth + 1) for child in current)


def loads_strict(
    raw: str | bytes | bytearray,
    *,
    duplicate_key_prefix: str | None = None,
    allow_non_finite: bool = False,
) -> Any:
    """Parse JSON rejecting ambiguous or unrepresentable values.

    Duplicate keys are ambiguous: plain ``json.loads`` silently keeps the
    last value, so a duplicated ``content``/``usage``/tool-argument field
    would be accepted as whichever copy came last. Non-finite numbers are
    rejected too: ``NaN``/``Infinity`` are not JSON, and an overflowing
    literal such as ``1e999`` would silently become ``inf``; either would
    poison tool arguments, usage accounting or persisted memory values
    and re-serialize as invalid JSON. Lone surrogates are not Unicode
    scalar values: accepted, they would crash UTF-8 re-serialization of
    tool arguments or persisted memory far from the parse boundary.
    Nesting deeper than ``MAX_JSON_DEPTH`` is rejected instead of
    escaping as ``RecursionError``. The error is a ``JSONDecodeError``
    (existing typed error paths keep working) and carries neither the
    key name nor the document. Operator-owned config files may pass
    ``duplicate_key_prefix`` to name the duplicated key in the error
    (their existing errors do, and the operator needs it to fix the
    file); values are never named. ``allow_non_finite`` is only for
    tolerant untrusted-output parsing whose downstream finite checks
    already map NaN/Infinity to a default instead of persisting them.
    """
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_object_without_duplicates,
            parse_float=None if allow_non_finite else _finite_float,
            parse_constant=None if allow_non_finite else _reject_constant,
        )
        _validate_strings_and_depth(parsed)
        return parsed
    except _DuplicateKeyError as exc:
        message = (
            f"{duplicate_key_prefix}: {_printable_key(exc.key)}"
            if duplicate_key_prefix
            else "duplicate JSON key"
        )
        raise json.JSONDecodeError(message, "", 0) from None
    except _NonFiniteNumberError:
        raise json.JSONDecodeError("non-finite JSON number", "", 0) from None
    except _LoneSurrogateError:
        raise json.JSONDecodeError("lone surrogate in JSON string", "", 0) from None
    except (_TooDeepError, RecursionError):
        raise json.JSONDecodeError("JSON nesting too deep", "", 0) from None
    except json.JSONDecodeError:
        raise
    except ValueError:
        # Bare ValueError from the scanner: an integer past the
        # conversion digit limit, or undecodable bytes. Typed error
        # paths catch JSONDecodeError, not bare ValueError.
        raise json.JSONDecodeError("invalid JSON value", "", 0) from None


def read_bounded_response_body(response: Any, *, limit: int | None = None) -> bytes:
    """Materialize a sync response body under an accumulation bound.

    A not-yet-downloaded body (``stream=True``, ``_content is False``)
    is read in chunks and rejected as soon as it exceeds ``limit``,
    closing the response instead of downloading it whole; an
    already-materialized body is size-checked before parsing. The
    error carries no body content. Response-like objects without a
    raw body return ``b""`` so callers keep their ``json()`` fallback.
    """
    if limit is None:
        limit = MAX_PROVIDER_RESPONSE_BYTES
    raw = getattr(response, "_content", None)
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > limit:
            raise ResponseBodyTooLarge("provider response body too large")
        return bytes(raw)
    if isinstance(raw, str):
        body = raw.encode("utf-8", errors="replace")
        if len(body) > limit:
            raise ResponseBodyTooLarge("provider response body too large")
        return body
    iter_content = getattr(response, "iter_content", None)
    # A synthetic response (provider_http metadata, raw is None) claims
    # an undownloaded body but has no stream behind it; reading it
    # would crash inside requests instead of reaching the json()
    # fallback. Only a real raw stream is read chunk by chunk.
    has_raw_stream = not (hasattr(response, "raw") and response.raw is None)
    if raw is False and callable(iter_content) and has_raw_stream:
        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in iter_content(chunk_size=65536):
                if not chunk:
                    continue
                data = (
                    chunk.encode("utf-8", errors="replace")
                    if isinstance(chunk, str)
                    else bytes(chunk)
                )
                total += len(data)
                if total > limit:
                    raise ResponseBodyTooLarge("provider response body too large")
                chunks.append(data)
        except BaseException:
            # Oversize or a transport/decode failure mid-body: release
            # the connection instead of leaving it to GC/timeout.
            close = getattr(response, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
            raise
        body = b"".join(chunks)
        try:
            response._content = body
        except AttributeError:
            pass
        return body
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)):
        if len(content) > limit:
            raise ResponseBodyTooLarge("provider response body too large")
        return bytes(content)
    if isinstance(content, str):
        body = content.encode("utf-8", errors="replace")
        if len(body) > limit:
            raise ResponseBodyTooLarge("provider response body too large")
        return body
    return b""


def response_json_strict(response: Any) -> Any:
    """Strict-parse a provider HTTP response body.

    Production responses carry the raw body; parse that so duplicate
    keys are visible, materializing a streamed body under
    ``MAX_PROVIDER_RESPONSE_BYTES``. Response-like objects without a
    raw body (test doubles returning an already-parsed dict, where
    duplicates cannot be represented) fall back to their ``json()``.
    """
    body = read_bounded_response_body(response)
    if body:
        # A whitespace-only body is a malformed payload, not an absent
        # one: strict-parse it (and fail) instead of fabricating a
        # result from json() on an empty body.
        return loads_strict(body)
    return response.json()


def dumps_strict(value: Any, **kwargs: Any) -> str:
    """Serialize JSON that ``loads_strict`` will read back.

    Plain ``json.dumps`` writes ``NaN``/``Infinity`` (not JSON) and
    lone surrogates, so a persisted config or memory row could be
    written successfully and then rejected by its own strict loader
    -- or crash UTF-8 encoding mid-write, after the target was
    touched. Fail here instead, before any persistence boundary is
    crossed, with a ``ValueError`` naming neither keys nor values.
    ``default`` conversions are validated by re-parsing the output,
    so the returned text is exactly what the strict loader accepts.
    """
    kwargs.pop("allow_nan", None)
    try:
        _validate_strings_and_depth(value)
    except _LoneSurrogateError as exc:
        # Preserve the encode-failure type existing write paths raise.
        raise UnicodeEncodeError("utf-8", "", 0, 1, "surrogates not allowed") from exc
    except _TooDeepError as exc:
        raise ValueError("value is not strict JSON") from exc
    text = json.dumps(value, allow_nan=False, **kwargs)
    loads_strict(text)
    return text
