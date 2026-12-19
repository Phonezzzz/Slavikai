from __future__ import annotations

import json
import math
from typing import Literal, cast, overload

from aiohttp import web

from server.http.common.responses import error_response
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

    ``web.HTTPException`` from the transport (for example the
    client-max-size 413) propagates unchanged instead of being
    masked as a JSON syntax error.
    """
    raw = await request.read()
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
