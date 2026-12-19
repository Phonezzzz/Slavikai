"""Read the bridge effect journal (E03-T08).

``GET /ui/api/bridge/effects`` — oldest-first page of the
caller's own effect records, each with its attached observations.
Read-only: no mutating endpoints exist in v1.

Scoping (rev. 2 §8.2): the caller sees only records with their
own ``principal_id``; asking for another principal's records is
403. There is no owner override in v1.

Gap markers (owner condition 7): gap detection is computed over
the WHOLE daemon effect sequence in the store, and is exposed
only to the owner, only on unfiltered reads (no ``run_id`` /
``outcome`` / ``principal_id`` filter). A filtered read cannot
see the whole sequence, so its gaps would be meaningless.
"""

from __future__ import annotations

import asyncio
from typing import cast

from aiohttp import web

from core.bridge_effect_store import BridgeEffectStore
from server.http.common.auth import _request_identity, _request_principal_id
from server.http.common.query_params import (
    parse_bool_query_param,
    parse_enum_query_param,
    parse_int_query_param,
    single_query_value,
)
from server.http.common.responses import error_response, json_response
from shared.models import JSONValue

_DEFAULT_LIMIT = 100
_MAX_LIMIT = 500
# Server seq is a SQLite INTEGER: a larger cursor can never match a
# row and must be a typed 400 here, not an OverflowError in the store.
_MAX_CURSOR = 2**63 - 1
_OUTCOMES = ("effect", "no_effect", "unknown")


async def handle_bridge_effects(request: web.Request) -> web.Response:
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    identity = _request_identity(request)
    is_owner = identity is not None and identity.role == "owner"
    query = request.query
    try:
        requested_principal = single_query_value(query, "principal_id")
    except ValueError:
        return error_response(
            status=400,
            message="principal_id must be present at most once.",
            error_type="invalid_request_error",
            code="invalid_principal_id",
        )
    if requested_principal is not None and requested_principal != principal_id:
        return error_response(
            status=403,
            message="Records of another principal are not visible.",
            error_type="invalid_request_error",
            code="forbidden",
        )
    try:
        run_id = single_query_value(query, "run_id")
    except ValueError:
        return error_response(
            status=400,
            message="run_id must be present at most once.",
            error_type="invalid_request_error",
            code="invalid_run_id",
        )
    try:
        outcome = parse_enum_query_param(query, "outcome", allowed=_OUTCOMES, default=None)
    except ValueError:
        return error_response(
            status=400,
            message="outcome must be one of effect, no_effect, unknown.",
            error_type="invalid_request_error",
            code="invalid_outcome",
        )
    try:
        limit = parse_int_query_param(
            query, "limit", default=_DEFAULT_LIMIT, minimum=1, maximum=_MAX_LIMIT
        )
    except ValueError:
        return error_response(
            status=400,
            message="limit must be an integer between 1 and 500.",
            error_type="invalid_request_error",
            code="invalid_limit",
        )
    assert limit is not None
    try:
        cursor = parse_int_query_param(
            query, "cursor", default=None, minimum=0, maximum=_MAX_CURSOR
        )
    except ValueError:
        return error_response(
            status=400,
            message="cursor must be a non-negative integer server seq.",
            error_type="invalid_request_error",
            code="invalid_cursor",
        )
    # Gap detection only in a context with access to the whole
    # corresponding daemon-effects sequence (owner condition 7):
    # the owner, on an unfiltered read. Anything else would
    # mistake a filtered view for a hole in the sequence.
    try:
        include_gaps = parse_bool_query_param(query, "include_gaps")
    except ValueError:
        return error_response(
            status=400,
            message="include_gaps must be 1, true, 0 or false.",
            error_type="invalid_request_error",
            code="invalid_include_gaps",
        )
    gaps_requested = (
        include_gaps
        and is_owner
        and run_id is None
        and outcome is None
        and requested_principal is None
    )
    store = cast(BridgeEffectStore, request.app["bridge_effect_store"])
    page = await asyncio.to_thread(
        store.list_effects,
        principal_id=principal_id,
        run_id=run_id,
        outcome=outcome,
        cursor=cursor,
        limit=limit,
        include_gaps=gaps_requested,
    )
    payload: dict[str, JSONValue] = cast(
        dict[str, JSONValue],
        {
            "records": page["records"],
            "next_cursor": page["next_cursor"],
            **({"gaps": page["gaps"]} if gaps_requested else {}),
        },
    )
    return json_response(payload)
