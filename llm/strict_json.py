from __future__ import annotations

import json
from typing import Any


class _DuplicateKeyError(ValueError):
    pass


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError
        result[key] = value
    return result


def loads_strict(raw: str | bytes | bytearray) -> Any:
    """Parse provider JSON rejecting duplicate keys at every level.

    Duplicate keys are ambiguous: plain ``json.loads`` silently keeps the
    last value, so a duplicated ``content``/``usage``/tool-argument field
    would be accepted as whichever copy came last. The error is a
    ``JSONDecodeError`` (existing typed error paths keep working) and
    carries neither the key name nor the document.
    """
    try:
        return json.loads(raw, object_pairs_hook=_object_without_duplicates)
    except _DuplicateKeyError:
        raise json.JSONDecodeError("duplicate JSON key", "", 0) from None


def response_json_strict(response: Any) -> Any:
    """Strict-parse a provider HTTP response body.

    Production responses carry the raw body in ``content``; parse that so
    duplicate keys are visible. Response-like objects without a raw body
    (test doubles returning an already-parsed dict, where duplicates
    cannot be represented) fall back to their ``json()``.
    """
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)) and content:
        return loads_strict(bytes(content))
    if isinstance(content, str) and content.strip():
        return loads_strict(content)
    return response.json()
