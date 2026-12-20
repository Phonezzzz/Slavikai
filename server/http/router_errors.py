"""Typed router refusals for the machine surfaces (E08).

Every handler refusal on the API surfaces is typed JSON with a stable
``error.code`` -- except the two refusals no handler produces: an
unmatched path and a matched path with the wrong method answered with
aiohttp's bare ``text/plain`` ``404: Not Found`` /
``405: Method Not Allowed``.  A client parsing ``error.code`` (the UI,
the automation lanes) broke on exactly the refusals that say "this
endpoint does not exist / not with that method", and the ``Allow``
header aiohttp sends with a 405 was pinned by no contract.

This middleware is the single point that closes the class: on the
machine surfaces (``/ui/api/``, ``/v1/``, ``/slavik/``, ``/healthz``)
the router's ``HTTPNotFound`` / ``HTTPMethodNotAllowed`` becomes typed
JSON (``not_found`` / ``method_not_allowed``); ``Allow`` is preserved
verbatim and mirrored in ``details.allow`` so a JSON client need not
parse the header.  Classification uses the normalized request path --
repeated slashes and dot segments collapse, the same rule the
private-cache contract applies -- so a respelled API path classifies
as the surface it spells even though routing itself does not match
it.  The client-supplied path is never echoed back.

Document and static-asset surfaces are honestly outside the class:
they are the browser surface and keep the router's plain refusal.
Auth and CSRF precedence is unchanged because this middleware only
rewrites exceptions the router raises after those gates have run: an
unauthenticated API request still refuses 401 before routing (route
existence does not leak), and a cross-site mutation still refuses 403
``invalid_origin`` even when the method is also wrong.  No CORS is
invented: ``OPTIONS`` is a typed 405 naming the allowed methods.
HTTP parser errors are answered by aiohttp before routing, without
middleware; they keep aiohttp's plain body but carry the shared
security-header contract (see _SecurityHeadersRequestHandler).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.responses import error_response
from server.metrics import increment_metric

NOT_FOUND_CODE = "not_found"
METHOD_NOT_ALLOWED_CODE = "method_not_allowed"

_API_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")
_API_PATHS = frozenset({"/ui/api", "/v1", "/slavik", "/healthz"})


def classification_path(path: str) -> str:
    """Collapse repeated slashes and dot segments for classification.

    Routing does not match ``//ui/api/...`` or ``/ui//api/...``
    (they 404 before any handler), but the surface contracts are
    about the API surface, not the spelling: an error response on a
    respelled API path is still an API response.  Normalizing only
    for classification can at worst type a refusal whose normalized
    form lands on a machine surface.
    """
    segments: list[str] = []
    for segment in path.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    return "/" + "/".join(segments)


def _surface(path: str) -> str | None:
    if path == "/healthz":
        return "health"
    if path == "/ui/api" or path.startswith("/ui/api/"):
        return "ui_api"
    if path in _API_PATHS or path.startswith(_API_PREFIXES):
        return "automation"
    return None


@web.middleware
async def router_error_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Type the router's 404/405 on the machine surfaces.

    Only the router's own refusals are rewritten: a handler that
    raises ``HTTPNotFound`` itself on an API path gets the same typed
    shape, which is the contract a JSON client already expects from
    every other refusal on the surface.
    """
    try:
        return await handler(request)
    except web.HTTPMethodNotAllowed as exc:
        surface = _surface(classification_path(request.path))
        if surface is None:
            raise
        allow = [item.strip() for item in exc.headers.get("Allow", "").split(",") if item.strip()]
        increment_metric("router_refusals_total", surface=surface, reason="method_not_allowed")
        response = error_response(
            status=405,
            message="Method not allowed for this endpoint.",
            error_type="invalid_request_error",
            code=METHOD_NOT_ALLOWED_CODE,
            details={"allow": allow},
        )
        if allow:
            response.headers["Allow"] = ", ".join(allow)
        return response
    except web.HTTPNotFound:
        surface = _surface(classification_path(request.path))
        if surface is None:
            raise
        increment_metric("router_refusals_total", surface=surface, reason="not_found")
        return error_response(
            status=404,
            message="Endpoint not found.",
            error_type="invalid_request_error",
            code=NOT_FOUND_CODE,
        )
