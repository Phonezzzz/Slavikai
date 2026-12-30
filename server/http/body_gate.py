"""Closed unexpected-body contract for bodyless routes (E08).

Slice 28 closed the declared type of bodies endpoints read.  The
residual was the body nobody reads: on a route whose handler never
reads a body the content was silently ignored, so
``POST /ui/api/sessions {"title": ...}`` created a session without
the title, a GET carrying a filter body answered unfiltered, and a
DELETE carrying ``{"force": true}`` deleted without force -- the
client believed its parameters were applied.

The contract is therefore closed by registry, not by method: a GET
(``/ui/api/memory/items``) and a DELETE
(``/ui/api/workspace/file``) legitimately read bodies, so the method
alone does not say whether a body has meaning.  ``BODYLESS_ROUTES``
names every API route (``/ui/api/``, ``/v1/``, ``/slavik/``) plus
``/healthz`` whose handler never reads a body, and the middleware
refuses a body declared by its framing -- ``Content-Length`` above
zero, or any ``Transfer-Encoding`` -- with a typed 400
``unexpected_body`` before the handler runs, hence before any
session creation or other side effect.  The body itself is never
read to decide: the framing already declares it, and reading an
unwanted body would only buffer attacker-controlled bytes the
endpoint does not consume.  An empty chunk stream is refused the
same way; it still declares body framing the endpoint does not
take.  Bodyless requests and an explicit ``Content-Length: 0`` pass
unchanged -- the UI sends its bodyless POSTs exactly that way.

Document and static-asset surfaces are honestly outside the class,
and unmatched paths keep the router's 404/405.  A matched API route
missing from the registry is a body-reading route and passes
through: its handler judges the body under the slice-28 contract.
The route-inventory guard test keeps the registry equal to the
routes whose handlers actually never read a body (transitively), so
a new route or a new body read cannot silently widen or narrow the
contract.

Auth, the effects-disabled gate and the unknown-query gate run
before this gate (middleware order in ``create_app``), so an
unauthenticated caller gets the same 401 as before and learns
nothing about the contract, and the 503/unknown-query
classifications are preserved exactly.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.responses import error_response
from server.metrics import increment_metric

UNEXPECTED_BODY_CODE = "unexpected_body"

# (method, canonical path) for every machine-surface route whose
# handler never reads a request body.  HEAD mirrors GET (aiohttp
# registers both for add_get) and is resolved to the GET entry in
# the middleware.
BODYLESS_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/healthz"),
        ("GET", "/ui/api/auth/status"),
        ("POST", "/ui/api/auth/logout"),
        ("GET", "/v1/models"),
        ("GET", "/slavik/trace/{trace_id}"),
        ("GET", "/slavik/tool-calls/{trace_id}"),
        ("GET", "/ui/api/status"),
        ("GET", "/ui/api/diagnostics"),
        ("GET", "/ui/api/target-state"),
        ("GET", "/ui/api/metrics"),
        ("GET", "/ui/api/bridge/effects"),
        ("GET", "/ui/api/trace/{trace_id}"),
        ("GET", "/ui/api/tool-calls/{trace_id}"),
        ("GET", "/ui/api/state"),
        ("GET", "/ui/api/settings"),
        ("GET", "/ui/api/chatgpt-plan"),
        ("GET", "/ui/api/embeddings/status"),
        ("GET", "/ui/api/memory/conflicts"),
        ("GET", "/ui/api/memory/pinned"),
        ("GET", "/ui/api/settings/chats/export"),
        ("GET", "/ui/api/sessions/{session_id}/model/capabilities"),
        ("GET", "/ui/api/sessions/{session_id}/route-options"),
        ("GET", "/ui/api/models"),
        ("POST", "/ui/api/local/ollama/start"),
        ("GET", "/ui/api/folders"),
        ("DELETE", "/ui/api/folders/{folder_id}"),
        ("GET", "/ui/api/connected/projects"),
        ("POST", "/ui/api/connected/projects/{project_id}/sessions"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/reconcile"),
        ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/stop"),
        ("GET", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"),
        ("GET", "/ui/api/sessions"),
        ("POST", "/ui/api/sessions"),
        ("GET", "/ui/api/sessions/{session_id}/runs/recovery"),
        ("GET", "/ui/api/sessions/{session_id}/runs/by-request"),
        ("GET", "/ui/api/sessions/{session_id}/runs/{run_id}/recovery-evidence"),
        ("GET", "/ui/api/sessions/{session_id}/runs/{run_id}/projection"),
        ("GET", "/ui/api/sessions/{session_id}"),
        ("GET", "/ui/api/sessions/{session_id}/history"),
        ("DELETE", "/ui/api/sessions/{session_id}/messages/last"),
        ("GET", "/ui/api/sessions/{session_id}/output"),
        ("GET", "/ui/api/sessions/{session_id}/files"),
        ("GET", "/ui/api/desktop/approvals"),
        ("DELETE", "/ui/api/desktop/approvals/{rule_id}"),
        ("GET", "/ui/api/sessions/{session_id}/files/download"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/download-all"),
        ("GET", "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download"),
        ("DELETE", "/ui/api/sessions/{session_id}"),
        ("GET", "/ui/api/session/paused-model-request"),
        ("GET", "/ui/api/session/security"),
        ("GET", "/ui/api/workspace/root"),
        ("GET", "/ui/api/workspace/git-diff"),
        ("GET", "/ui/api/workspace/browse"),
        ("GET", "/ui/api/workspace/git/status"),
        ("GET", "/ui/api/workspace/tree"),
        ("GET", "/ui/api/workspace/file"),
        ("GET", "/ui/api/terminal"),
        ("GET", "/ui/api/terminal/stream"),
        ("POST", "/ui/api/terminal/close"),
        ("GET", "/ui/api/chat/events/{session_id}"),
    }
)


def _surface(path: str) -> str:
    if path == "/healthz":
        return "health"
    if path.startswith("/ui/api/"):
        return "ui_api"
    return "automation"


def _declares_body(request: web.Request) -> bool:
    """Whether the request framing declares a body.

    ``Content-Length`` above zero or any ``Transfer-Encoding``
    header: the transport parser has already refused malformed or
    conflicting framing before middleware, so what remains is a
    well-formed declaration.  The body is never read here.
    """
    if request.headers.getall("Transfer-Encoding", []):
        return True
    content_length = request.content_length
    return content_length is not None and content_length > 0


@web.middleware
async def unexpected_body_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse a declared body on a bodyless route before the handler.

    Only matched routes named in the registry are gated: document,
    static and body-reading routes, and unmatched paths (the
    router's 404/405), pass through untouched.  Classification uses
    the matched route's canonical path, never the raw request path,
    the same rule as the query gate.  The refusal never echoes any
    part of the client-supplied body back.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    canonical = resource.canonical
    method = "GET" if request.method == "HEAD" else request.method
    if (method, canonical) not in BODYLESS_ROUTES:
        return await handler(request)
    if not _declares_body(request):
        return await handler(request)
    increment_metric("unexpected_body_denials_total", surface=_surface(canonical))
    return error_response(
        status=400,
        message="This endpoint does not accept a request body.",
        error_type="invalid_request_error",
        code=UNEXPECTED_BODY_CODE,
    )
