"""Closed Content-Encoding contract for machine routes (E08).

Slices 28-31 closed the declared media type, the body nobody
reads, the response type nobody negotiates and the precondition
nobody evaluates.  The mirror residual was the declared body
coding nobody judged: Content-Encoding was read nowhere in
server/, and the aiohttp transport decodes exactly one
spelling -- a single header whose value is exactly gzip or
deflate -- transparently before the handler, with
client_max_size applied to the decoded body.  Every other
declaration silently diverged from what the client declared
(measured on the pinned aiohttp): a coding list
(gzip, gzip / identity, gzip), a case variant (GZIP,
which the transport tries to inflate and fails at body-read
time), a trailing space, x-gzip, a parameter
(gzip; foo=bar / identity;q=0), an unknown coding
(foo / compress) and an empty value all reached the
handler as the raw, still-encoded bytes, so a correctly encoded
body failed as misleading invalid_json and a plain body was
silently accepted under a coding that was never applied.  A
duplicate header was decoded once, first-wins in effect.

The contract is therefore closed by exact spelling, the same
rule the Content-Type slice applied to its header: on a matched
machine route (/ui/api/, /v1/, /slavik/, /healthz)
the only declarations that pass are an absent header and exactly
one header whose value is exactly gzip, deflate or
identity (the no-op coding: the transport passes the body
through, which is what identity declares).  Legitimate gzip
and deflate automation clients keep working unchanged; every
other declaration -- duplicate, list, parameter, case or
whitespace variant, unknown or empty coding -- is a typed 415
unsupported_content_encoding before the handler runs, hence
before any side effect, and the declared value is never echoed.

A body that declares gzip/deflate but does not decode is
the same class at read time: the transport raises its bare
payload error inside the handler, so the one JSON body reader
(server/http/common/json_body.py) and the one multipart
reader (STT) translate it into their typed refusals instead of
leaking a bare text/plain transport error.

Honest residual: br and zstd never reach this gate --
the aiohttp parser refuses them at headers-complete, before
auth and routing, with its own bare 400 naming the coding; a
body that does not decode under its declared coding can fail
the same way when it arrives in the same segment as the
headers, before dispatch (the same parser seam as duplicate
Content-Length and malformed request lines; the body stays
aiohttp's plain 400, the headers carry the shared contract).
What reaches the gate or a body reader is always judged
typed.  Document and static-asset surfaces are
outside the class, and unmatched paths keep the router's
404/405.  Auth, the effects-disabled gate, the unknown-query
gate, the unexpected-body gate, the Accept gate, the
conditional gate and the client-intent gate run before this
gate (middleware order in create_app), so an unauthenticated
caller gets the same 401 as before and learns nothing about
the contract, and the 503/400/406 classifications are
preserved exactly.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.json_body import drain_declared_body
from server.http.common.responses import error_response
from server.metrics import increment_metric

UNSUPPORTED_CONTENT_ENCODING_CODE = "unsupported_content_encoding"

_MACHINE_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")

# The exact spellings the transport actually honours: gzip
# and deflate are decoded before the handler, identity
# declares the pass-through the transport performs.  Anything
# else is a declaration nobody applies.
_SUPPORTED_CODINGS = frozenset({"gzip", "deflate", "identity"})


def _surface(path: str) -> str:
    if path == "/healthz":
        return "health"
    if path.startswith("/ui/api/"):
        return "ui_api"
    return "automation"


@web.middleware
async def content_encoding_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse a declared body coding nobody applies.

    Classification uses the matched route's canonical path,
    never the raw request path, the same rule as the query,
    body, Accept and conditional gates.  Unmatched paths and
    wrong methods have no resource and keep the router's
    404/405; document and static routes are outside the class.
    The judgement is on the declaration alone: the body is
    never parsed here, only drained bounded on refusal so the
    typed 415 is deliverable, and the refusal runs before any
    side effect.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    canonical = resource.canonical
    if canonical != "/healthz" and not canonical.startswith(_MACHINE_PREFIXES):
        return await handler(request)
    values = request.headers.getall("Content-Encoding", [])
    if not values:
        return await handler(request)
    if len(values) == 1 and values[0] in _SUPPORTED_CODINGS:
        return await handler(request)
    # Drain the declared body (bounded by client_max_size, decode
    # errors ignored) so the refusal is actually deliverable:
    # answering over an unread body races a connection reset and
    # the client can lose the typed 415 entirely.  The judgement
    # stays on the declaration alone; nothing is parsed or acted
    # on here.
    await drain_declared_body(request)
    reason = "duplicate_content_encoding" if len(values) > 1 else "unsupported_content_encoding"
    increment_metric("content_encoding_denials_total", surface=_surface(canonical), reason=reason)
    return error_response(
        status=415,
        message="This endpoint does not apply the declared Content-Encoding.",
        error_type="invalid_request_error",
        code=UNSUPPORTED_CONTENT_ENCODING_CODE,
    )
