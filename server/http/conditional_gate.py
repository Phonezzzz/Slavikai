"""Closed conditional-request contract for machine routes (E08).

Slice 30 closed the response type nobody negotiates.  The mirror
residual was the precondition nobody evaluates: of the 111 machine
routes (``/ui/api/``, ``/v1/``, ``/slavik/``) plus ``/healthz``,
only the three named in ``IF_MATCH_ROUTES`` read ``If-Match`` -- as
an application-level compare-and-swap, not as cache revalidation
(personal settings against the preferences etag, session security
against the quoted revision its GET emits as ``ETag``, and
delete-last-message against the expected assistant message id).
``If-None-Match``, ``If-Modified-Since``, ``If-Unmodified-Since``
and ``If-Range`` were read nowhere in ``server/``; no route emits
``Last-Modified`` and machine responses are ``no-store``, so there
is no validator a client could revalidate against.  A client that
declared a precondition -- ``If-Match`` on an ordinary mutation,
``If-None-Match: *`` on a create, ``If-Unmodified-Since`` on a
write -- silently got unconditional execution: the mutation had
already run while the client believed the server had checked its
condition.  Duplicate ``If-Match`` on a CAS route silently kept
the first value, and the installation branch of
``POST /ui/api/settings`` ignored ``If-Match`` entirely.

The contract is therefore closed by registry, and closed by
default: a matched machine route not named here evaluates no
precondition, so any declared one is refused.  The three CAS
routes keep their exact existing ``If-Match`` semantics (428 when
required and absent, their own 400/409 codes); what is refused
with a typed 400 ``unsupported_conditional_request`` before the
handler runs, hence before any side effect, is every declaration
nobody evaluates -- the four headers above on any machine route,
``If-Match`` on a non-CAS route, a duplicate ``If-Match`` on a
CAS route, and (in the handler, where the branch is known)
``If-Match`` on the installation branch of settings.  This is a
stricter application contract than RFC 9110's ignore rules for
some combinations, deliberately: a declared condition this API
does not evaluate is an explicit refusal, never a silent
divergence between what the client asked and what ran.

``Range`` alone is honestly outside the refusal: the download
representations evaluate it (206/416/typed 400 as a class, see
``download_response``), and on every other machine route RFC 9110
lets a server ignore it, so a declared range there keeps receiving
the full representation.  ``If-Range`` is still refused because no
validator is emitted for it to condition on: the condition itself
is never evaluated.  Document and static-asset
surfaces are outside the class (the static file response
evaluates conditions itself), and unmatched paths keep the
router's 404/405.  The guard test keeps the registry equal to
the actual conditional reads in ``server/``, so a new read or a
new validator cannot silently widen the contract.

Auth, the effects-disabled gate, the unknown-query gate, the
unexpected-body gate and the Accept gate run before this gate
(middleware order in ``create_app``), so an unauthenticated
caller gets the same 401 as before and learns nothing about the
contract, and the 503/400/406 classifications are preserved
exactly.  The refusal never echoes any part of the
client-supplied header.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.responses import error_response
from server.metrics import increment_metric

UNSUPPORTED_CONDITIONAL_CODE = "unsupported_conditional_request"

_MACHINE_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")

# (method, canonical path) for every machine route whose handler
# evaluates a single If-Match as an application-level
# compare-and-swap.  HEAD mirrors GET (aiohttp registers both for
# add_get) and is resolved to the GET entry in the middleware;
# no CAS route is a GET, so HEAD never reaches one.
IF_MATCH_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/ui/api/settings"),
        ("POST", "/ui/api/session/security"),
        ("DELETE", "/ui/api/sessions/{session_id}/messages/last"),
    }
)

# Preconditions no machine route evaluates.  If-Match is judged
# separately because the registry routes do evaluate it.
_UNEVALUATED_HEADERS = (
    "If-None-Match",
    "If-Modified-Since",
    "If-Unmodified-Since",
    "If-Range",
)


def _surface(path: str) -> str:
    if path == "/healthz":
        return "health"
    if path.startswith("/ui/api/"):
        return "ui_api"
    return "automation"


def conditional_refusal(canonical: str, *, reason: str) -> web.Response:
    """The typed refusal, counted by surface and reason only.

    Shared with the settings handler, whose installation branch
    is the one place the branch -- and therefore whether
    ``If-Match`` is evaluated -- is known only inside the handler.
    """
    increment_metric(
        "conditional_request_denials_total", surface=_surface(canonical), reason=reason
    )
    return error_response(
        status=400,
        message="This endpoint does not evaluate the declared conditional request.",
        error_type="invalid_request_error",
        code=UNSUPPORTED_CONDITIONAL_CODE,
    )


@web.middleware
async def conditional_request_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse a declared precondition nobody evaluates.

    Classification uses the matched route's canonical path, never
    the raw request path, the same rule as the query, body and
    Accept gates.  Unmatched paths and wrong methods have no
    resource and keep the router's 404/405; document and static
    routes are outside the class.  A single ``If-Match`` on a
    registry route passes through untouched: the handler's CAS
    semantics, including its own refusal codes, are the contract
    there.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    canonical = resource.canonical
    if canonical != "/healthz" and not canonical.startswith(_MACHINE_PREFIXES):
        return await handler(request)
    if any(name in request.headers for name in _UNEVALUATED_HEADERS):
        return conditional_refusal(canonical, reason="unsupported_precondition")
    if_match = request.headers.getall("If-Match", [])
    if if_match:
        method = "GET" if request.method == "HEAD" else request.method
        if (method, canonical) not in IF_MATCH_ROUTES:
            return conditional_refusal(canonical, reason="unsupported_precondition")
        if len(if_match) > 1:
            return conditional_refusal(canonical, reason="duplicate_if_match")
    return await handler(request)
