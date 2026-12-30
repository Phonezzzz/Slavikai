"""Closed API query-parameter contract (E08).

Every query parameter the API reads is canonicalised by
``server/http/common/query_params.py`` (spelling, bounds, duplicates).
The residual was the parameter nobody reads: an unknown name was
silently ignored on every endpoint, so a typo (``?summry=1``,
``?limt=5``) silently changed the request's meaning, and a
``session_id`` on an endpoint with no session binding silently bound
nothing.

The contract is therefore closed, by the same pattern as
``effects_gate``: ``QUERY_PARAMETERS`` names every API route
(``/ui/api/``, ``/v1/``, ``/slavik/``) with exactly the parameter
names its handler reads -- including the transitive ``session_id``
binding resolved through ``_resolve_ui_session_id_for_principal`` --
and the middleware refuses an unknown name with a typed 400
``unknown_query_parameter`` before the handler runs, hence before
any session creation or other side effect.  A matched API route
missing from the registry allows no parameters at all; the
route-inventory guard test keeps the registry equal to the routes
and to the parameters their handlers actually read, so a new route
or a new query read cannot silently widen or narrow the contract.

Document, static-asset and health surfaces are honestly outside the
class: deep links, tracking parameters, a Cloudflare Access return
and health probes must not break, and the UI never reads
``location.search``.  Unmatched paths keep the router's 404/405.

Auth runs before this gate (middleware order in ``create_app``), so
an unauthenticated caller gets the same 401 as before and learns
nothing about the contract; the effects-disabled gate also runs
first, preserving its 503 classification exactly.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web

from server.http.common.responses import error_response
from server.metrics import increment_metric

UNKNOWN_QUERY_PARAMETER_CODE = "unknown_query_parameter"

_API_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")

# (method, canonical path) -> the exact query parameter names the
# handler reads.  HEAD mirrors GET (aiohttp registers both for
# add_get) and is resolved to the GET entry in the middleware.
QUERY_PARAMETERS: dict[tuple[str, str], frozenset[str]] = {
    ("GET", "/ui/api/auth/status"): frozenset({}),
    ("POST", "/ui/api/auth/login"): frozenset({}),
    ("POST", "/ui/api/auth/logout"): frozenset({}),
    ("GET", "/v1/models"): frozenset({}),
    ("POST", "/v1/chat/completions"): frozenset({}),
    ("GET", "/slavik/trace/{trace_id}"): frozenset({}),
    ("GET", "/slavik/tool-calls/{trace_id}"): frozenset({}),
    ("POST", "/slavik/feedback"): frozenset({}),
    ("POST", "/slavik/approve-session"): frozenset({}),
    ("POST", "/slavik/admin/settings/security"): frozenset({}),
    ("GET", "/ui/api/status"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/diagnostics"): frozenset({}),
    ("GET", "/ui/api/target-state"): frozenset({}),
    ("GET", "/ui/api/metrics"): frozenset({}),
    ("GET", "/ui/api/bridge/effects"): frozenset(
        {
            "cursor",
            "include_gaps",
            "limit",
            "outcome",
            "principal_id",
            "run_id",
        }
    ),
    ("GET", "/ui/api/trace/{trace_id}"): frozenset({}),
    ("GET", "/ui/api/tool-calls/{trace_id}"): frozenset({}),
    ("POST", "/ui/api/feedback"): frozenset({}),
    ("GET", "/ui/api/state"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/mode"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/runtime/init"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/plan/draft"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/plan/approve"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/plan/edit"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/plan/execute"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/plan/cancel"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/settings"): frozenset({}),
    ("POST", "/ui/api/settings"): frozenset({}),
    ("GET", "/ui/api/chatgpt-plan"): frozenset({}),
    ("POST", "/ui/api/chatgpt-plan/authorize"): frozenset({}),
    ("POST", "/ui/api/chatgpt-plan/disconnect"): frozenset({}),
    ("POST", "/ui/api/provider-instances/probe"): frozenset({}),
    ("POST", "/ui/api/provider-instances"): frozenset({}),
    ("GET", "/ui/api/embeddings/status"): frozenset({}),
    ("POST", "/ui/api/embeddings/download"): frozenset({}),
    ("GET", "/ui/api/memory/items"): frozenset(
        {
            "cursor",
            "limit",
        }
    ),
    ("POST", "/ui/api/memory/delete/preview"): frozenset(
        {
            "cursor",
            "limit",
        }
    ),
    ("POST", "/ui/api/memory/edit/confirm"): frozenset(
        {
            "cursor",
            "limit",
        }
    ),
    ("POST", "/ui/api/memory/delete/confirm"): frozenset(
        {
            "cursor",
            "limit",
        }
    ),
    ("GET", "/ui/api/memory/conflicts"): frozenset(
        {
            "limit",
        }
    ),
    ("GET", "/ui/api/memory/pinned"): frozenset(
        {
            "limit",
        }
    ),
    ("POST", "/ui/api/memory/pin"): frozenset({}),
    ("POST", "/ui/api/memory/unpin"): frozenset({}),
    ("POST", "/ui/api/memory/conflicts/resolve"): frozenset({}),
    ("POST", "/ui/api/memory/triage/preview"): frozenset({}),
    ("POST", "/ui/api/memory/triage/apply"): frozenset({}),
    ("POST", "/ui/api/memory/triage/undo"): frozenset({}),
    ("POST", "/ui/api/tts/speak"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/stt/transcribe"): frozenset({}),
    ("GET", "/ui/api/settings/chats/export"): frozenset({}),
    ("POST", "/ui/api/settings/chats/import"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/model/capabilities"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/route-options"): frozenset({}),
    ("POST", "/ui/api/sessions/{session_id}/model/qualify"): frozenset({}),
    ("GET", "/ui/api/models"): frozenset(
        {
            "discovery_only",
            "provider",
            "skip_custom_probe",
            "strict",
            "summary",
        }
    ),
    ("POST", "/ui/api/local/ollama/start"): frozenset({}),
    ("GET", "/ui/api/folders"): frozenset({}),
    ("POST", "/ui/api/folders"): frozenset({}),
    ("PATCH", "/ui/api/folders/{folder_id}"): frozenset({}),
    ("DELETE", "/ui/api/folders/{folder_id}"): frozenset({}),
    ("GET", "/ui/api/connected/projects"): frozenset({}),
    ("POST", "/ui/api/connected/projects/{project_id}/sessions"): frozenset({}),
    ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/reconcile"): frozenset({}),
    ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/stop"): frozenset({}),
    ("GET", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"): frozenset({}),
    ("POST", "/ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify"): frozenset({}),
    ("GET", "/ui/api/sessions"): frozenset({}),
    ("POST", "/ui/api/sessions"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/runs/by-request"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/runs/recovery"): frozenset(
        {
            "after",
        }
    ),
    ("GET", "/ui/api/sessions/{session_id}/runs/{run_id}/recovery-evidence"): frozenset(
        {
            "after",
        }
    ),
    ("GET", "/ui/api/sessions/{session_id}/runs/{run_id}/projection"): frozenset(
        {
            "after",
            "limit",
        }
    ),
    ("GET", "/ui/api/sessions/{session_id}"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/history"): frozenset(
        {
            "lane",
        }
    ),
    ("DELETE", "/ui/api/sessions/{session_id}/messages/last"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/output"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/files"): frozenset({}),
    ("POST", "/ui/api/decision/respond"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/desktop/approvals"): frozenset(
        {
            "view",
        }
    ),
    ("POST", "/ui/api/desktop/approvals"): frozenset({}),
    ("POST", "/ui/api/desktop/approvals/reset-invalid"): frozenset({}),
    ("PATCH", "/ui/api/desktop/approvals/{rule_id}"): frozenset({}),
    ("DELETE", "/ui/api/desktop/approvals/{rule_id}"): frozenset({}),
    ("GET", "/ui/api/sessions/{session_id}/files/download"): frozenset(
        {
            "path",
        }
    ),
    ("GET", "/ui/api/sessions/{session_id}/artifacts/download-all"): frozenset(
        {
            "format",
        }
    ),
    ("GET", "/ui/api/sessions/{session_id}/artifacts/{artifact_id}/download"): frozenset({}),
    ("DELETE", "/ui/api/sessions/{session_id}"): frozenset({}),
    ("PATCH", "/ui/api/sessions/{session_id}/title"): frozenset({}),
    ("PUT", "/ui/api/sessions/{session_id}/folder"): frozenset({}),
    ("POST", "/ui/api/session-model"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/plan-quota-lock/clear"): frozenset({}),
    ("GET", "/ui/api/session/paused-model-request"): frozenset({}),
    ("GET", "/ui/api/session/security"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/session/security"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/workspace/root"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/root/select"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/index"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/workspace/git-diff"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/workspace/browse"): frozenset(
        {
            "path",
            "session_id",
        }
    ),
    ("GET", "/ui/api/workspace/git/status"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/git/stage"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/git/unstage"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/git/commit"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/workspace/tree"): frozenset(
        {
            "max_depth",
            "path",
            "recursive",
            "session_id",
        }
    ),
    ("GET", "/ui/api/workspace/file"): frozenset(
        {
            "path",
            "session_id",
        }
    ),
    ("PUT", "/ui/api/workspace/file"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/file/create"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/file/rename"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/file/move"): frozenset(
        {
            "session_id",
        }
    ),
    ("DELETE", "/ui/api/workspace/file"): frozenset(
        {
            "path",
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/patch"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/run"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/workspace/terminal/run"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/terminal"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/terminal"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/terminal/stream"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/terminal/input"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/terminal/resize"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/terminal/close"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/chat/send"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/chat/cancel"): frozenset(
        {
            "session_id",
        }
    ),
    ("POST", "/ui/api/tools/project"): frozenset(
        {
            "session_id",
        }
    ),
    ("GET", "/ui/api/chat/events/{session_id}"): frozenset(
        {
            "session_id",
        }
    ),
}


def _surface(path: str) -> str:
    if path.startswith("/ui/api/"):
        return "ui_api"
    return "automation"


@web.middleware
async def unknown_query_parameter_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse unknown query parameters before the handler runs.

    Only matched API routes are gated: document/static/health
    surfaces and unmatched paths (the router's 404/405) pass
    through untouched.  A matched API route missing from the
    registry allows no parameters rather than silently inheriting
    the old ignore-unknown behaviour.  The refusal never echoes the
    client-supplied name back.
    """
    route = request.match_info.route
    resource = route.resource if route is not None else None
    if resource is None:
        return await handler(request)
    # Classify by the matched route canonical path, never the raw
    # request path: alternate spellings (duplicate slashes, dot
    # segments) either fail to match a route at all (router 404, no
    # handler runs) or match this canonical route, and the registry
    # key must be the same string either way.
    canonical = resource.canonical
    if not canonical.startswith(_API_PREFIXES):
        return await handler(request)
    method = "GET" if request.method == "HEAD" else request.method
    allowed = QUERY_PARAMETERS.get((method, canonical), frozenset())
    if all(name in allowed for name in request.query):
        return await handler(request)
    increment_metric("unknown_query_parameter_denials_total", surface=_surface(canonical))
    return error_response(
        status=400,
        message="Unknown query parameter for this endpoint.",
        error_type="invalid_request_error",
        code=UNKNOWN_QUERY_PARAMETER_CODE,
    )
