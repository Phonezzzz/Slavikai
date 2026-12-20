from __future__ import annotations

import json
import math
from typing import Literal, cast, overload

from aiohttp import web
from aiohttp.web_protocol import RequestPayloadError

from server.http.common.responses import error_response
from server.metrics import increment_metric
from shared.models import JSONValue

MAX_JSON_DEPTH = 100


class StrictJsonError(ValueError):
    """A request body is not one strict JSON object.

    ``reason`` is a stable machine code for tests and logs; the raw
    body and parser detail never travel in the message, so an error
    response cannot reflect attacker-controlled text.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _object_no_duplicates(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJsonError("duplicate_key")
        result[key] = value
    return result


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise StrictJsonError("non_finite_number")
    return value


def _reject_constant(raw: str) -> JSONValue:
    raise StrictJsonError("non_finite_number")


def _check_depth(text: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise StrictJsonError("too_deep")
        elif char in "]}":
            depth -= 1


def _check_surrogates(value: JSONValue) -> None:
    stack: list[JSONValue] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            if any(0xD800 <= ord(char) <= 0xDFFF for char in current):
                raise StrictJsonError("lone_surrogate")
        elif isinstance(current, dict):
            for key, child in current.items():
                stack.append(key)
                stack.append(child)
        elif isinstance(current, list):
            stack.extend(current)


UNSUPPORTED_MEDIA_TYPE_CODE = "unsupported_media_type"


def _single_content_type(
    request: web.Request,
) -> tuple[str, list[tuple[str, str]]] | None:
    """The one declared media type and its parameters, or ``None``.

    ``request.content_type`` is not the contract: aiohttp defaults a
    missing header to ``application/octet-stream``, picks the first
    of duplicate headers, and exposes the first ``charset`` of a
    duplicated parameter -- each of those silently reinterprets what
    the client declared.  Exactly one header, a media type, and
    well-formed ``name=value`` parameters are required here; what a
    parameter may say is the caller's contract.
    """
    values = request.headers.getall("Content-Type", [])
    if len(values) != 1:
        return None
    segments = values[0].split(";")
    media_type = segments[0].strip().lower()
    if "/" not in media_type:
        return None
    parameters: list[tuple[str, str]] = []
    for segment in segments[1:]:
        if not segment.strip():
            # An empty segment (a trailing or doubled ";") declares
            # no parameter and reinterprets nothing; clients and
            # proxies produce it, so it is not a contract violation.
            continue
        name, separator, value = segment.partition("=")
        name = name.strip().lower()
        value = value.strip()
        if not separator or not name or not value:
            return None
        if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
            if '"' in value or "\\" in value:
                return None
        parameters.append((name, value))
    return media_type, parameters


def has_json_content_type(request: web.Request) -> bool:
    """Whether the request declares exactly the JSON media type.

    The body parser is UTF-8-only, so the one parameter that may ride
    along is ``charset=utf-8``; any other parameter, a second
    ``charset``, or a ``+json`` vendor type is a different declared
    contract than the one this API reads and refuses closed, the
    same way an unknown query parameter does.
    """
    parsed = _single_content_type(request)
    if parsed is None:
        return False
    media_type, parameters = parsed
    if media_type != "application/json":
        return False
    return (
        all(name == "charset" and value.lower() in {"utf-8", "utf8"} for name, value in parameters)
        and len(parameters) <= 1
    )


def has_multipart_content_type(request: web.Request) -> bool:
    """Whether the request declares the multipart form media type.

    Only the declared type is judged here; a missing or malformed
    ``boundary`` is a malformed multipart body, which the multipart
    parser already refuses as such.
    """
    parsed = _single_content_type(request)
    return parsed is not None and parsed[0] == "multipart/form-data"


def note_unsupported_media_type(request: web.Request) -> None:
    """Count one Content-Type refusal by surface class only."""
    path = request.path
    if path.startswith("/ui/api/"):
        surface = "ui_api"
    elif path.startswith(("/v1/", "/slavik/")):
        surface = "automation"
    else:
        surface = "other"
    increment_metric("unsupported_media_type_denials_total", surface=surface)


async def drain_declared_body(request: web.Request) -> None:
    """Consume and discard the declared body, best effort.

    A gate that refuses on the declaration alone (Content-Encoding)
    still has to drain what the client declared -- bounded by
    client_max_size, decode errors ignored -- or answering over an
    unread body races a connection reset and the client can lose
    the typed refusal entirely.  Nothing is parsed or acted on.
    The read lives here so this module stays the one place in
    server/ that reads a request body.
    """
    try:
        await request.read()
    except Exception:  # noqa: BLE001
        pass


@overload
def parse_strict_json_object(
    raw: bytes,
    *,
    allow_empty: Literal[False] = ...,
    allow_null: Literal[False] = ...,
) -> dict[str, JSONValue]: ...


@overload
def parse_strict_json_object(
    raw: bytes,
    *,
    allow_empty: bool = ...,
    allow_null: bool = ...,
) -> dict[str, JSONValue] | None: ...


def parse_strict_json_object(
    raw: bytes,
    *,
    allow_empty: bool = False,
    allow_null: bool = False,
) -> dict[str, JSONValue] | None:
    """Parse one JSON object body strictly.

    Python's ``json`` (and therefore ``request.json()``) silently
    accepts shapes RFC 8259 does not define: duplicate object keys
    collapse last-wins (``{"confirm": false, "confirm": true}``
    confirms), ``NaN``/``Infinity`` and overflowing exponents such
    as ``1e999`` become non-finite floats, lone surrogates decode
    into strings that later fail UTF-8 persistence, and unbounded
    nesting raises ``RecursionError`` instead of a typed refusal.
    Every one of those is a refusal here, at any depth. The body
    must be UTF-8 without a BOM, and the top level must be an
    object: every migrated handler already required that.

    ``allow_empty``/``allow_null`` are the opt-in legacy shapes a
    few handlers already accepted (absent body, explicit ``null``):
    they return ``None`` instead of refusing, and never widen what
    a present body may contain.
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        raise StrictJsonError("bom")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StrictJsonError("not_utf8") from exc
    if not text.strip():
        if allow_empty:
            return None
        raise StrictJsonError("empty")
    _check_depth(text)
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_object_no_duplicates,
            parse_float=_finite_float,
            parse_constant=_reject_constant,
        )
    except StrictJsonError:
        raise
    except (ValueError, RecursionError) as exc:
        raise StrictJsonError("malformed") from exc
    if parsed is None and allow_null:
        return None
    if not isinstance(parsed, dict):
        raise StrictJsonError("not_object")
    result = cast(dict[str, JSONValue], parsed)
    _check_surrogates(result)
    return result


@overload
async def read_json_object(
    request: web.Request,
    *,
    allow_empty: Literal[False] = ...,
    allow_null: Literal[False] = ...,
) -> dict[str, JSONValue]: ...


@overload
async def read_json_object(
    request: web.Request,
    *,
    allow_empty: bool = ...,
    allow_null: bool = ...,
) -> dict[str, JSONValue] | None: ...


async def read_json_object(
    request: web.Request,
    *,
    allow_empty: bool = False,
    allow_null: bool = False,
) -> dict[str, JSONValue] | None:
    """Read and strictly parse the request body as one JSON object.

    A present body must declare ``application/json`` (see
    ``has_json_content_type``): a JSON object under ``text/plain``,
    a form type or no header at all is refused with
    ``StrictJsonError("unsupported_media_type")`` before parsing, so
    no handler can accept a body whose declared type it never read.
    The one exemption is an absent/empty body on an ``allow_empty``
    handler -- the UI sends bodyless POSTs with no header, and there
    is no body to misdeclare.  The client-max-size 413 propagates
    unchanged instead of being masked as a JSON syntax error; a
    body that declares ``gzip``/``deflate`` but does not decode
    (the transport raises its bare payload error at read time)
    is ``StrictJsonError("content_decoding_failed")``, so the
    refusal stays typed instead of leaking a text/plain
    transport error from inside the handler.
    """
    try:
        raw = await request.read()
    except web.HTTPRequestEntityTooLarge:
        raise
    except (web.HTTPException, RequestPayloadError) as exc:
        raise StrictJsonError("content_decoding_failed") from exc
    if allow_empty and not raw.strip():
        return None
    if not has_json_content_type(request):
        note_unsupported_media_type(request)
        raise StrictJsonError(UNSUPPORTED_MEDIA_TYPE_CODE)
    return parse_strict_json_object(raw, allow_empty=allow_empty, allow_null=allow_null)


async def json_object_or_error(
    request: web.Request,
    *,
    allow_empty: bool = False,
    allow_null: bool = False,
) -> tuple[dict[str, JSONValue] | None, web.Response | None]:
    """``read_json_object`` with the handlers' typed 400 shape.

    An allowed empty/null body reads as ``{}``: the handlers that
    opt in already treated it as no fields.
    """
    try:
        payload = await read_json_object(request, allow_empty=allow_empty, allow_null=allow_null)
    except StrictJsonError as exc:
        if exc.reason == "content_decoding_failed":
            return None, error_response(
                status=400,
                message="Тело запроса не декодируется по объявленному Content-Encoding.",
                error_type="invalid_request_error",
                code="content_decoding_failed",
            )
        if exc.reason == UNSUPPORTED_MEDIA_TYPE_CODE:
            return None, error_response(
                status=415,
                message="Ожидался Content-Type: application/json.",
                error_type="invalid_request_error",
                code=UNSUPPORTED_MEDIA_TYPE_CODE,
            )
        message = (
            "JSON должен быть объектом." if exc.reason == "not_object" else "Некорректный JSON."
        )
        return None, error_response(
            status=400,
            message=message,
            error_type="invalid_request_error",
            code="invalid_json",
        )
    return (payload if payload is not None else {}), None
