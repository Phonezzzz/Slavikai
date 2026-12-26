"""Bounded reading of outbound HTTP response bodies.

Interaction surfaces call upstream endpoints whose answers are not
trusted input: a custom provider ``base_url``, a local model endpoint
or a compromised provider can return an unbounded body, and the
``requests`` default buffers all of it in memory before ``.json()``
ever runs (the per-read timeout does not bound total size). Every
outbound JSON read on these surfaces therefore goes through
:func:`read_bounded_json` with an explicit byte ceiling, and callers
pass ``stream=True`` so the body is only pulled through this reader.
The ceiling applies to decoded bytes (``iter_content`` decompresses),
so a compressed flood cannot expand past it either.
"""

from __future__ import annotations

import json


class OutboundResponseTooLarge(ValueError):
    """The upstream body exceeded the caller ceiling; nothing is parsed."""


def close_response_quietly(response: object) -> None:
    close = getattr(response, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - closing must not mask the outcome
            pass


def read_bounded_body(response: object, *, max_bytes: int) -> bytes:
    """Read a raw body under a hard byte ceiling; always closes.

    Callers that must classify the body before parsing it (speech
    upstream HTML vs JSON) read bytes through here so the ceiling
    and close semantics stay identical to the JSON path.
    """
    iter_content = getattr(response, "iter_content", None)
    if not callable(iter_content):
        close_response_quietly(response)
        raise ValueError("outbound response is not streamable")
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in iter_content(65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise OutboundResponseTooLarge(f"outbound response body exceeds {max_bytes} bytes")
            chunks.append(bytes(chunk))
    finally:
        close_response_quietly(response)
    return b"".join(chunks)


def read_bounded_json(response: object, *, max_bytes: int) -> object:
    """Parse a JSON body read under a hard byte ceiling.

    Raises :class:`OutboundResponseTooLarge` (a ``ValueError``, like a
    malformed JSON body) as soon as the ceiling is exceeded, without
    reading or parsing the rest. The response is always closed.
    """
    return json.loads(read_bounded_body(response, max_bytes=max_bytes).decode("utf-8"))
