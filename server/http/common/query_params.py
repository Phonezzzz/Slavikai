"""Canonical bounded integer query parameters (E08 HTTP contract).

Python's ``int()`` is not a wire format: it accepts underscores
(``1_0``), a leading ``+``, surrounding whitespace, non-ASCII decimal
digits and arbitrarily large values.  On the HTTP surface that meant
one parameter had many spellings, a duplicated parameter silently
resolved to its first value, and an effects ``cursor`` above the
SQLite int64 range reached the store and raised ``OverflowError``
(a 500) instead of the handler's typed 400.

Every integer query parameter therefore goes through this one
parser: the value must be present at most once and spelled
canonically (ASCII digits, no sign except a leading ``-`` where the
range admits negatives, no leading zeros, no ``-0``), and it must lie
inside the caller's bounds -- or be clamped to them where the
endpoint's existing contract is clamping (workspace ``max_depth``).
An absent parameter yields the caller's default; endpoints that
historically treated an empty value as absent keep that through
``empty_is_default`` and nothing else is normalised.
"""

from __future__ import annotations

import re
from typing import Protocol

_CANONICAL = re.compile(r"-?(?:0|[1-9][0-9]*)\Z", re.ASCII)
# More digits than int64 can hold: never converted, only classified.
_MAX_DIGITS = 19


class _Query(Protocol):
    def getall(self, key: str, default: list[str]) -> list[str]: ...


def parse_int_query_param(
    query: _Query,
    name: str,
    *,
    default: int | None,
    minimum: int,
    maximum: int,
    clamp: bool = False,
    empty_is_default: bool = False,
) -> int | None:
    """Return the canonical value of ``name`` or raise ``ValueError``.

    ``default`` is returned only when the parameter is absent (or
    empty with ``empty_is_default``).  Duplicates, non-canonical
    spellings and out-of-range values (unless ``clamp``) are errors;
    the caller maps them to its existing typed error response.
    """
    values = query.getall(name, [])
    if not values:
        return default
    if len(values) > 1:
        raise ValueError(f"duplicate query parameter: {name}")
    raw = values[0]
    if raw == "" and empty_is_default:
        return default
    if _CANONICAL.fullmatch(raw) is None or raw == "-0":
        raise ValueError(f"non-canonical integer query parameter: {name}")
    negative = raw.startswith("-")
    digits = raw[1:] if negative else raw
    if len(digits) > _MAX_DIGITS:
        if not clamp:
            raise ValueError(f"integer query parameter out of range: {name}")
        return minimum if negative else maximum
    value = int(raw, 10)
    if clamp:
        return min(max(value, minimum), maximum)
    if not minimum <= value <= maximum:
        raise ValueError(f"integer query parameter out of range: {name}")
    return value
