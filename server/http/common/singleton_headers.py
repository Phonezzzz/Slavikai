"""One value for singleton request headers, ambiguity refused.

A header that names one credential, attestation, attempt identity
or replay cursor is not a list: two occurrences are ambiguous even
when they agree (the same rule the query, ``Content-Type``,
``If-Match`` and ``X-Slavik-Session`` contracts already apply), and
aiohttp's ``headers.get`` would silently first-wins them, letting
header order -- which a proxy or a smuggled request can reorder --
decide which value the server believed.  Readers therefore go
through :func:`single_header` and fail closed on
:class:`AmbiguousHeaderError` with their surface's existing typed
refusal.  List headers (``Accept``, ``X-Forwarded-Proto``, ...)
are not singletons and keep their list semantics.
"""

from __future__ import annotations

from aiohttp import web


class AmbiguousHeaderError(ValueError):
    """A singleton header was presented more than once."""


def single_header(request: web.Request, name: str) -> str | None:
    """The one ``name`` value, ``None`` when absent.

    Raises :class:`AmbiguousHeaderError` when the header occurs
    more than once, whatever the values are.
    """
    values = request.headers.getall(name, [])
    if len(values) > 1:
        raise AmbiguousHeaderError(f"duplicate {name} header")
    return values[0] if values else None


def single_cookie_value(request: web.Request, name: str) -> str:
    """The one ``name`` cookie value, ``""`` when absent or ambiguous.

    ``request.cookies`` collapses a repeated cookie name to one
    value, so occurrences are counted on the raw ``Cookie``
    header(s) instead: a duplicated auth cookie is not a credential
    the server may pick from by order.
    """
    occurrences = 0
    for header in request.headers.getall("Cookie", []):
        for segment in header.split(";"):
            cookie_name, separator, _value = segment.partition("=")
            if separator and cookie_name.strip() == name:
                occurrences += 1
    if occurrences != 1:
        return ""
    return request.cookies.get(name, "").strip()
