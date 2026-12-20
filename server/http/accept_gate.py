"""Closed Accept response-negotiation contract (E08).

Slice 29 closed the request body nobody reads.  The mirror residual
was the response type nobody negotiates: ``Accept`` was read nowhere
in ``server/``, so a client that declared only ``text/csv`` (or
``application/json;q=0``) silently received JSON -- and a POST
mutation had already run before the client learned the answer was
in a representation it does not accept.  The SSE routes likewise
handed ``text/event-stream`` to a client that asked only for JSON,
and TTS handed ``audio/*`` to a client that asked only for JSON.

The successful representations are therefore closed by registry:
every machine route (``/ui/api/``, ``/v1/``, ``/slavik/``) plus
``/healthz`` answers ``application/json;charset=utf-8``, except the
six routes named in ``SPECIAL_RESPONSE_TYPES`` -- the two SSE
streams (``text/event-stream``), TTS (``audio/mp3`` / ``audio/wav``,
the spellings the handler emits) and the three downloads whose
type follows the file and is only known once the handler has run.
The guard test keeps that exception list equal to the actual
non-JSON response constructions in ``server/``, so a new handler
answering anything else cannot silently widen the contract.

Negotiation follows RFC 9110: media ranges with ``q`` weights, the
most specific matching range wins (exact with parameters, then
exact, then ``type/*``, then ``*/*``), parameters before ``q`` must
match the representation, parameters after ``q`` are accept
extensions and do not narrow the range.  A fixed representation the
client's ``Accept`` excludes is refused with a typed 406
``not_acceptable`` before the handler runs, hence before any side
effect.  A variable download type is judged on the actual
response: a successful response outside ``Accept`` is replaced by
the same 406 (the download routes are GETs, so no side effect has
run).  Handler errors are never replaced -- the typed error JSON
is the only channel that can explain a refusal, 406 included -- so
a client that accepts only ``audio/*`` still receives the typed
JSON error when TTS itself fails.  A malformed ``Accept`` (bad
media range, bad ``q``, contradictory duplicate range) is a typed
400 ``invalid_accept`` rather than silently ignored; an empty
``Accept`` accepts nothing and is a 406.  Absent ``Accept``,
``*/*``, ``application/*`` and the browser's own fetch,
EventSource and download-navigation values keep working exactly as
before, and every gated response carries ``Vary: Accept`` because
its selection depends on the header.

The mirror residual is the response coding nobody negotiates:
``Accept-Encoding`` was read nowhere in ``server/`` and no machine
route compresses, so a client that excluded the identity coding
(``identity;q=0``, or ``*;q=0`` with no more specific identity
entry) silently received identity anyway -- again after a POST
mutation had already run.  Every successful machine response is
the identity coding (the guard test keeps the no-compression
premise honest), so an excluded identity is the same typed 406
``not_acceptable`` before the handler runs, and a malformed
``Accept-Encoding`` the same typed 400 ``invalid_accept``.  The
browser spellings (``gzip, deflate, br``) keep working: identity
is implicitly acceptable unless specifically excluded, an empty
field value accepts only identity, and a specific identity entry
rescues what the wildcard excludes.  Gated responses carry
``Vary: Accept`` and ``Vary: Accept-Encoding`` because their
selection depends on both headers.

Document and static-asset surfaces are honestly outside the class
(browser navigation negotiates HTML there), and unmatched paths
keep the router's 404/405.  Auth, the effects-disabled gate, the
unknown-query gate and the unexpected-body gate run before this
gate (middleware order in ``create_app``), so an unauthenticated
caller gets the same 401 as before and learns nothing about the
contract, and the 503/400 classifications are preserved exactly.
The refusal never echoes any part of the client-supplied header.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from aiohttp import web

from server.http.common.responses import error_response
from server.metrics import increment_metric

NOT_ACCEPTABLE_CODE = "not_acceptable"
INVALID_ACCEPT_CODE = "invalid_accept"

_MACHINE_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")

# A representation: (type, subtype, sorted media parameters).
Representation = tuple[str, str, tuple[tuple[str, str], ...]]

_JSON: Representation = ("application", "json", (("charset", "utf-8"),))
_EVENT_STREAM: Representation = ("text", "event-stream", ())

# (method, canonical path) -> the successful representations the
# handler can produce, or None when the type follows the file and
# is judged on the actual response.  Every machine route not named
# here answers _JSON.  HEAD mirrors GET (aiohttp registers both
# for add_get) and is resolved to the GET entry in the middleware.
SPECIAL_RESPONSE_TYPES: dict[tuple[str, str], tuple[Representation, ...] | None] = {
    ("GET", "/ui/api/terminal/stream"): (_EVENT_STREAM,),
    ("GET", "/ui/api/chat/events/{session_id}"): (_EVENT_STREAM,),
    ("POST", "/ui/api/tts/speak"): (
        ("audio", "mp3", ()),
        ("audio", "wav", ()),
    ),
    ("GET", "/ui/api/sessions/{session_id}/files/download"): None,
    ("GET", "/ui/api/sessions/{session_id}/artifacts/download-all"): None,
    ("GET", "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download"): None,
}

_TOKEN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_QVALUE = re.compile(r"^(?:0(?:\.\d{0,3})?|1(?:\.0{0,3})?)$")


class _InvalidAccept(ValueError):
    """The Accept header does not parse as RFC 9110 media ranges."""


@dataclass(frozen=True)
class _MediaRange:
    type: str
    subtype: str
    parameters: tuple[tuple[str, str], ...]
    quality: float


def _split_quoted(value: str, separator: str) -> list[str]:
    """Split on ``separator`` outside quoted strings."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\" and in_quotes:
            current.append(char)
            escaped = True
        elif char == '"':
            current.append(char)
            in_quotes = not in_quotes
        elif char == separator and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    if in_quotes:
        raise _InvalidAccept("unterminated quoted string")
    parts.append("".join(current))
    return parts


def _parameter_value(raw: str) -> str:
    """One parameter value: a token or a quoted string, unquoted."""
    if raw.startswith('"'):
        if len(raw) < 2 or not raw.endswith('"'):
            raise _InvalidAccept("bad quoted string")
        inner = raw[1:-1]
        value: list[str] = []
        escaped = False
        for char in inner:
            if escaped:
                # quoted-pair: HTAB / SP / VCHAR / obs-text only.
                if not (char in "\t " or 0x21 <= ord(char) <= 0x7E or ord(char) >= 0x80):
                    raise _InvalidAccept("bad quoted string")
                value.append(char)
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"' or (ord(char) < 0x20 and char != "\t") or ord(char) == 0x7F:
                # qdtext: HTAB / SP / %x21 / %x23-5B / %x5D-7E /
                # obs-text; the quote and backslash cases are the
                # branches above, other controls are refused.
                raise _InvalidAccept("bad quoted string")
            else:
                value.append(char)
        if escaped:
            raise _InvalidAccept("bad quoted string")
        return "".join(value)
    if not _TOKEN.match(raw):
        raise _InvalidAccept("bad parameter value")
    return raw


def _parse_accept(value: str) -> tuple[_MediaRange, ...]:
    """Parse an Accept field value into media ranges.

    Empty list elements are ignored (the HTTP list rule); an
    altogether empty value therefore yields no ranges and accepts
    nothing.  Anything that does not parse -- a bad media range,
    a bad ``q``, a duplicate parameter, the same range declared
    twice with different weights -- is refused rather than
    silently reinterpreted.
    """
    ranges: dict[tuple[str, str, tuple[tuple[str, str], ...]], float] = {}
    for element in _split_quoted(value, ","):
        element = element.strip(" \t")
        if not element:
            continue
        segments = _split_quoted(element, ";")
        media = segments[0].strip(" \t").lower()
        type_, slash, subtype = media.partition("/")
        if not slash or "/" in subtype:
            raise _InvalidAccept("bad media range")
        if type_ == "*":
            if subtype != "*":
                raise _InvalidAccept("bad media range")
        elif not _TOKEN.match(type_):
            raise _InvalidAccept("bad media range")
        if subtype != "*" and not _TOKEN.match(subtype):
            raise _InvalidAccept("bad media range")

        parameters: dict[str, str] = {}
        extensions: set[str] = set()
        quality = 1.0
        seen_q = False
        for segment in segments[1:]:
            segment = segment.strip(" \t")
            name, equals, raw_value = segment.partition("=")
            name = name.strip(" \t").lower()
            raw_value = raw_value.strip(" \t")
            if not equals or not _TOKEN.match(name) or not raw_value:
                raise _InvalidAccept("bad parameter")
            param_value = _parameter_value(raw_value)
            if not seen_q and name == "q":
                if not _QVALUE.match(param_value):
                    raise _InvalidAccept("bad q value")
                quality = float(param_value)
                seen_q = True
            elif seen_q:
                # Accept extensions do not narrow the range, but a
                # second q is a contradictory weight, not an
                # extension.
                if name == "q" or name in extensions or name in parameters:
                    raise _InvalidAccept("duplicate parameter")
                extensions.add(name)
            else:
                if name in parameters:
                    raise _InvalidAccept("duplicate parameter")
                # Charset names are case-insensitive; the only
                # parameter any representation here carries.
                parameters[name] = param_value.lower() if name == "charset" else param_value
        key = (type_, subtype, tuple(sorted(parameters.items())))
        previous = ranges.get(key)
        if previous is not None and previous != quality:
            raise _InvalidAccept("contradictory duplicate range")
        ranges[key] = quality
    return tuple(
        _MediaRange(type_, subtype, parameters, quality)
        for (type_, subtype, parameters), quality in ranges.items()
    )


def _acceptable(ranges: tuple[_MediaRange, ...], representation: Representation) -> bool:
    """Whether ``representation`` is acceptable under ``ranges``.

    The most specific matching range decides: exact type and
    subtype with parameters beats exact, which beats ``type/*``,
    which beats ``*/*``.  Its ``q`` is the representation's
    quality; ``q=0`` (or no matching range at all) excludes it.
    """
    type_, subtype, parameters = representation
    parameter_map = dict(parameters)
    best_specificity: tuple[int, int, int] | None = None
    best_quality = 0.0
    for media_range in ranges:
        if media_range.type not in ("*", type_):
            continue
        if media_range.subtype not in ("*", subtype):
            continue
        if any(parameter_map.get(name) != value for name, value in media_range.parameters):
            continue
        specificity = (
            media_range.type != "*",
            media_range.subtype != "*",
            len(media_range.parameters),
        )
        if best_specificity is None or specificity > best_specificity:
            best_specificity = specificity
            best_quality = media_range.quality
        elif specificity == best_specificity:
            # Equally specific ranges that both match can only
            # disagree through different parameter subsets; the
            # lower weight wins, fail-closed.
            best_quality = min(best_quality, media_range.quality)
    return best_specificity is not None and best_quality > 0


def _parse_accept_encoding(value: str) -> dict[str, float]:
    """Parse an Accept-Encoding field value into coding weights.

    Grammar (RFC 9110): a list of content codings (a token, or
    ``*``), each with at most one ``q`` weight and no other
    parameter.  Empty list elements are ignored (the HTTP list
    rule), so an altogether empty value yields no codings -- which
    accepts only identity.  Anything else that does not parse --
    a bad coding, a bad ``q``, a non-``q`` parameter, the same
    coding declared twice with different weights -- is refused
    rather than silently reinterpreted, the same stance as the
    ``Accept`` parser above.
    """
    codings: dict[str, float] = {}
    for element in value.split(","):
        element = element.strip(" \t")
        if not element:
            continue
        segments = element.split(";")
        coding = segments[0].strip(" \t").lower()
        if coding != "*" and not _TOKEN.match(coding):
            raise _InvalidAccept("bad content coding")
        quality = 1.0
        seen_q = False
        for segment in segments[1:]:
            segment = segment.strip(" \t")
            name, equals, raw_value = segment.partition("=")
            name = name.strip(" \t").lower()
            raw_value = raw_value.strip(" \t")
            if not equals or name != "q" or seen_q or not _QVALUE.match(raw_value):
                raise _InvalidAccept("bad coding weight")
            quality = float(raw_value)
            seen_q = True
        previous = codings.get(coding)
        if previous is not None and previous != quality:
            raise _InvalidAccept("contradictory duplicate coding")
        codings[coding] = quality
    return codings


def _identity_acceptable(codings: dict[str, float]) -> bool:
    """Whether the identity coding is acceptable under ``codings``.

    Identity is implicitly acceptable unless specifically excluded:
    an explicit ``identity`` entry decides by its own weight, else
    a ``*;q=0`` entry excludes it, else it is acceptable -- which
    covers the browser spellings and the empty field value (only
    identity acceptable).
    """
    if "identity" in codings:
        return codings["identity"] > 0
    if "*" in codings:
        return codings["*"] > 0
    return True


def _surface(path: str) -> str:
    if path == "/healthz":
        return "health"
    if path.startswith("/ui/api/"):
        return "ui_api"
    return "automation"


def _matched_machine_route(request: web.Request) -> tuple[str, str] | None:
    """(method, canonical) for a matched machine route, else None.

    Classification uses the matched route's canonical path, never
    the raw request path, the same rule as the query and body
    gates.  Unmatched paths and wrong methods have no resource
    and keep the router's 404/405; document and static routes are
    outside the class.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return None
    canonical = resource.canonical
    if canonical != "/healthz" and not canonical.startswith(_MACHINE_PREFIXES):
        return None
    method = "GET" if request.method == "HEAD" else request.method
    return (method, canonical)


def _refusal(canonical: str, *, status: int, code: str, message: str) -> web.Response:
    increment_metric("accept_denials_total", surface=_surface(canonical), reason=code)
    return error_response(
        status=status,
        message=message,
        error_type="invalid_request_error",
        code=code,
    )


@web.middleware
async def accept_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse a representation the client's Accept excludes.

    A fixed representation is judged before the handler runs,
    hence before any side effect.  A variable download type is
    judged on the actual successful response; handler errors and
    already-prepared streams (judged before the handler) pass
    untouched.
    """
    matched = _matched_machine_route(request)
    if matched is None:
        return await handler(request)
    values = request.headers.getall("Accept", [])
    encoding_values = request.headers.getall("Accept-Encoding", [])
    if not values and not encoding_values:
        return await handler(request)
    method, canonical = matched
    ranges: tuple[_MediaRange, ...] | None = None
    if values:
        try:
            ranges = _parse_accept(",".join(values))
        except _InvalidAccept:
            return _refusal(
                canonical,
                status=400,
                code=INVALID_ACCEPT_CODE,
                message="The Accept header is malformed.",
            )
    if encoding_values:
        try:
            codings = _parse_accept_encoding(",".join(encoding_values))
        except _InvalidAccept:
            return _refusal(
                canonical,
                status=400,
                code=INVALID_ACCEPT_CODE,
                message="The Accept-Encoding header is malformed.",
            )
        if not _identity_acceptable(codings):
            return _refusal(
                canonical,
                status=406,
                code=NOT_ACCEPTABLE_CODE,
                message=(
                    "This endpoint produces a response coding "
                    "the Accept-Encoding header does not allow."
                ),
            )
    possible = SPECIAL_RESPONSE_TYPES.get((method, canonical), (_JSON,))
    if (
        ranges is not None
        and possible is not None
        and not any(_acceptable(ranges, representation) for representation in possible)
    ):
        return _refusal(
            canonical,
            status=406,
            code=NOT_ACCEPTABLE_CODE,
            message=("This endpoint produces a representation the Accept header does not allow."),
        )
    response = await handler(request)
    if (
        ranges is not None
        and 200 <= response.status < 300
        and response.status != 204
        and not response.prepared
        and response.content_type
    ):
        type_, _, subtype = response.content_type.partition("/")
        parameters = (("charset", response.charset.lower()),) if response.charset else ()
        actual: Representation = (type_.lower(), subtype.lower(), parameters)
        if not _acceptable(ranges, actual):
            return _refusal(
                canonical,
                status=406,
                code=NOT_ACCEPTABLE_CODE,
                message=(
                    "This endpoint produces a representation the Accept header does not allow."
                ),
            )
    return response


async def accept_vary_header(request: web.Request, response: web.StreamResponse) -> None:
    """``Vary: Accept`` and ``Vary: Accept-Encoding`` on gated responses.

    Registered via ``on_response_prepare`` so middleware refusals
    and the SSE streams (prepared inside their handlers) carry
    them too.  An existing ``Vary`` from the handler is extended,
    never replaced.
    """
    if _matched_machine_route(request) is None:
        return
    existing = response.headers.getall("Vary", [])
    named = {
        name.strip().lower() for value in existing for name in value.split(",") if name.strip()
    }
    if "*" in named:
        return
    missing = [header for header in ("Accept", "Accept-Encoding") if header.lower() not in named]
    if missing:
        response.headers.add("Vary", ", ".join(missing))
