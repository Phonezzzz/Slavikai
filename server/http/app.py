from __future__ import annotations

import asyncio
import fcntl
import importlib
import logging
import os
import re
import stat
import subprocess
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, cast

from aiohttp import web
from aiohttp.abc import AbstractAccessLogger
from aiohttp.http_exceptions import BadHttpMessage
from aiohttp.http_parser import RawRequestMessage
from aiohttp.streams import EMPTY_PAYLOAD
from aiohttp.web_log import AccessLogger
from aiohttp.web_protocol import RequestHandler, _ErrInfo
from aiohttp.web_request import BaseRequest
from aiohttp.web_server import Server

from config.computer_backend_config import resolve_computer_backend_config
from config.http_server_config import (
    DEFAULT_MAX_REQUEST_BYTES,
    HttpAuthConfig,
    HttpServerConfig,
    ensure_http_auth_boot_config,
    resolve_effects_disabled,
    resolve_http_auth_config,
    resolve_http_server_config,
)
from config.model_store import load_model_configs
from config.workspace_namespaces import remembered_workspace_states
from core.bridge_effect_recorder import BridgeEffectRecorder
from core.bridge_effect_store import BridgeEffectStore
from core.desktop_policy import DesktopPolicyStore
from core.desktop_runtime import DesktopRunCoordinator
from core.managed_workspace import (
    ManagedWorkspace,
    ManagedWorkspacePool,
    WorkspaceAccess,
    WorkspaceLimits,
)
from core.plan_execute import PlanLoopCheckpoints
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE, RootlessPodmanProfile
from core.rootless_staging import RootlessStagePool, StagingLimits
from core.task_run_storage import TaskRunStore, open_task_run_server
from core.workspace_process_registry import (
    ProcessRegistryError,
    WorkspaceProcessBackend,
    WorkspaceProcessRegistry,
)
from core.workspace_process_service import UnavailableWorkspaceProcessBackend
from core.workspace_python_execution import RootlessPythonExecutor
from host_bridge.daemon import BridgeConfigError, resolve_socket_path
from llm.chatgpt_plan import ChatGPTPlan
from llm.diagnostic_deepseek_auto import qualified
from llm.types import ModelConfig
from server import http_api as api
from server.agent_provider import (
    AgentScope,
    ScopedAgentProvider,
    StaticAgentPrincipalError,
)
from server.bridge_client import BridgeClient
from server.embedding_download import EmbeddingDownloadManager
from server.http.accept_gate import accept_middleware, accept_vary_header
from server.http.body_gate import unexpected_body_middleware
from server.http.client_intent_gate import (
    ClientIntentUrlDispatcher,
    client_intent_middleware,
)
from server.http.common.auth import _legacy_owner_principal_aliases, _owner_principal_id
from server.http.common.browser_state import BrowserStateReader
from server.http.common.chat_cancellation import ChatCancellationRegistry
from server.http.common.desktop_health import DesktopHealthReader
from server.http.common.effective_https import (
    headers_are_effectively_https,
    request_is_effectively_https,
)
from server.http.common.host_diag import HostDiagReader
from server.http.common.host_processes import HostProcessesReader
from server.http.common.idempotency import IdempotencyStore
from server.http.common.key_delegation import (
    KeyAccessContext,
    ProviderKeyDelegation,
    ProviderKeyDelegationRequired,
)
from server.http.common.plan_cancellation import PlanCancellationRegistry
from server.http.common.request_identity import (
    CloudflareAccessJWTVerifier,
    CloudflareAccessVerifier,
)
from server.http.common.responses import error_response
from server.http.common.route_options import apply_route_options, config_for_route_identity
from server.http.common.run_stop import RunStopCaller
from server.http.common.runtime_contract import AgentProtocol, SessionApprovalStore
from server.http.common.runtime_model_state import (
    RuntimeModelResolver,
    build_runtime_model_state_from_persisted,
)
from server.http.conditional_gate import conditional_request_middleware
from server.http.content_encoding_gate import content_encoding_middleware
from server.http.effects_gate import effects_disabled_middleware
from server.http.handler_admission import HandlerAdmission, handler_admission_middleware
from server.http.query_gate import unknown_query_parameter_middleware
from server.http.router_errors import classification_path, router_error_middleware
from server.metrics import increment_metric
from server.observability import install_structured_logging, log_event
from server.preferences_store import PreferencesStore
from server.principal_storage import (
    is_foreign_principal_workspace,
    principal_storage_paths,
    principal_workspace_root,
)
from server.ui_hub import UIHub
from server.ui_session_storage import SQLiteUISessionStorage, UISessionStorage
from shared.sandbox import CHATGPT_PLAN_STORAGE
from shared.workspace_binding import WorkspaceUnavailable
from tools.terminal_tool import TerminalTool

_load_dotenv: Callable[..., bool] | None
try:
    from dotenv import load_dotenv as _load_dotenv
except Exception:  # noqa: BLE001
    _load_dotenv = None

_DOTENV_LOAD_ATTEMPTED = False

logger = logging.getLogger("SlavikAI.HttpAPI")


@web.middleware
async def _static_agent_refusal_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Explicit 403 when a non-owner borrows the static Agent.

    The static Agent is bound to the owner principal and carries the
    legacy roots; member/automation principals are refused rather than
    silently served from the owner's memory/workspace state.
    """
    try:
        return await handler(request)
    except ProviderKeyDelegationRequired as exc:
        # ADR-0007 fail-closed refusal, wherever the resolver raised
        # it. The payload names only provider/purpose: no secret, no
        # principal id, no key-presence signal.
        return error_response(
            status=403,
            message=str(exc),
            error_type="invalid_request_error",
            code=ProviderKeyDelegationRequired.code,
            details={"provider": exc.provider, "purpose": exc.purpose},
        )
    except StaticAgentPrincipalError:
        return error_response(
            status=403,
            message=(
                "Static agent mode serves the owner principal only; "
                "multi-principal serving requires the scoped agent factory."
            ),
            error_type="invalid_request_error",
            code="owner_required",
        )


# Browser capabilities for this origin: microphone (STT dictation),
# clipboard-write and autoplay (TTS playback starts from
# Audio.play() after an async fetch, so an empty allowlist would
# break it) are the only ones the UI uses, plus
# cross-origin-isolated=(self): an empty allowlist there would
# forbid the document being treated as cross-origin isolated at
# all, negating the COEP decision in _response_security_headers;
# the device/sensor/payment
# class and the unused media/credential features (fullscreen,
# picture-in-picture, publickey-credentials) are denied outright
# (empty allowlist).
_PERMISSIONS_POLICY = (
    "microphone=(self), clipboard-write=(self), autoplay=(self), "
    "cross-origin-isolated=(self), "
    "camera=(), geolocation=(), display-capture=(), payment=(), "
    "usb=(), serial=(), bluetooth=(), hid=(), midi=(), "
    "magnetometer=(), gyroscope=(), accelerometer=(), "
    "ambient-light-sensor=(), battery=(), idle-detection=(), "
    "local-fonts=(), screen-wake-lock=(), xr-spatial-tracking=(), "
    "fullscreen=(), picture-in-picture=(), "
    "publickey-credentials-get=(), publickey-credentials-create=(), "
    "clipboard-read=(), encrypted-media=(), web-share=(), gamepad=(), "
    "speaker-selection=(), storage-access=(), "
    "identity-credentials-get=(), otp-credentials=(), "
    "window-management=(), attribution-reporting=(), "
    "browsing-topics=(), private-state-token-issuance=(), "
    "private-state-token-redemption=(), compute-pressure=(), "
    "captured-surface-control=(), ch-ua-high-entropy-values=(), "
    "deferred-fetch=(), deferred-fetch-minimal=(), "
    "language-detector=(), "
    "language-model=(), translator=(), summarizer=(), "
    "on-device-speech-recognition=(), unload=(), "
    "web-app-installation=()"
)


def _apply_security_headers(response: web.StreamResponse, *, effectively_https: bool) -> None:
    """Neutral Server header plus anti-framing / nosniff on every response.

    aiohttp's default Server header fingerprints the runtime stack
    (Python/aiohttp versions) on every application response, including
    unauthenticated ones; a bare product name carries no version.

    The UI is a closed owner/member surface behind ambient browser
    auth and nothing in the product embeds it in a frame, so framing
    is refused outright (clickjacking): ``X-Frame-Options: DENY`` for
    legacy browsers and CSP ``frame-ancestors 'none'`` for modern
    ones. ``X-Content-Type-Options: nosniff`` stops browsers from
    reinterpreting API/download payloads as HTML in this origin.
    ``Referrer-Policy: no-referrer`` keeps the browser from leaking
    even the origin of this closed surface to external targets
    navigated to from the UI (its URLs may carry session/path in
    the query; no server code consumes ``Referer``).
    ``Permissions-Policy`` bounds the browser capabilities script
    in this origin may even request: the product uses only the
    microphone (STT dictation, audio-only ``getUserMedia``),
    clipboard-write and autoplay (TTS playback starts from
    ``Audio.play()`` after an async fetch) and
    cross-origin-isolated (the COEP decision below; an empty
    allowlist would forbid the document being treated as
    cross-origin isolated at all), all ``(self)``;
    capabilities it never uses (camera, geolocation,
    display-capture, payment, usb, serial, bluetooth, hid, midi,
    motion/ambient sensors, battery, idle-detection, local-fonts,
    screen-wake-lock, xr-spatial-tracking, fullscreen,
    picture-in-picture, publickey-credentials-get/-create, and the
    remaining documented capabilities the product never uses:
    clipboard-read (user paste events are not the Clipboard API),
    encrypted-media, web-share, gamepad, speaker-selection,
    storage-access, identity-credentials-get, otp-credentials,
    window-management, attribution-reporting, browsing-topics,
    private-state-token-issuance/-redemption, compute-pressure,
    captured-surface-control, ch-ua-high-entropy-values,
    deferred-fetch/-minimal, language-detector, language-model,
    translator, summarizer,
    on-device-speech-recognition, unload, web-app-installation)
    get an empty allowlist. There is no iframe consumer to delegate
    any of them to. Honestly not restricted: ``aria-notify`` (an
    accessibility announcement channel, not a powerful capability)
    and ``local-network`` / ``loopback-network`` /
    ``local-network-access`` (the product itself may be served from
    loopback, LAN or Tailscale, so restricting local/loopback
    requests could break its own same-origin API).
    ``Cross-Origin-Opener-Policy: same-origin`` keeps the document
    out of a browsing-context group shared with a cross-origin
    opener (the only ``window.open`` in the UI already nulls
    ``tab.opener`` and navigates cross-origin without opener
    communication), ``Cross-Origin-Resource-Policy:
    same-origin`` refuses cross-origin no-cors embedding of these
    responses (the UI is served by this app; no CORS is offered
    and no cross-origin consumer exists), and
    ``Cross-Origin-Embedder-Policy: require-corp`` closes the
    embedder side: the audit below shows the document loads no
    cross-origin subresource at all -- external markdown images,
    the last such class, no longer auto-load (the markdown
    renderer turns them into a click-through placeholder link;
    only data:/blob: sources render inline), so the stricter
    value costs nothing and a future cross-origin embed without
    CORP/CORS fails closed instead of loading credentialless.
    With COOP ``same-origin`` the document is cross-origin
    isolated where the browser supports the value; Safari does
    not implement COEP and ignores it, so there is no isolation
    there and no breakage either. The CSP is forced as a
    whole from an audit of what the UI actually loads:
    ``default-src 'self'``; ``script-src 'self'`` (the vite bundle
    has no inline script and no eval, shiki runs on its JavaScript
    regex engine -- the wasm engine compiled an embedded module and
    was the only reason for the wasm eval allowance, so that
    allowance is gone and no wasm compilation is permitted at all
    -- and Monaco is bundled locally -- ``monaco-setup.ts`` hands
    the
    pinned ``monaco-editor`` dependency to ``@monaco-editor/loader``
    via ``loader.config`` and registers its vite ``?worker``
    workers, so no script, style or font is fetched from a public
    CDN and this policy names no external origin);
    ``style-src 'self' 'unsafe-inline'`` (React style attributes,
    shiki span styles and Monaco's injected styles);
    ``img-src 'self' data: blob:`` (bundled logo and attachment
    previews; external images in message markdown do not
    auto-load -- untrusted markdown must not make the viewer's
    browser contact an arbitrary host, leak IP/UA/timing to a
    tracking pixel, or issue cleartext requests to LAN/loopback
    services -- the renderer shows a placeholder link instead,
    and this directive is the second wall if that regresses);
    ``font-src 'self' data:`` (the product ships no webfont; Monaco's codicon font is part
    of the local bundle); ``connect-src 'self'`` (fetch and the
    chat EventSource only ever call ``/ui/api``);
    ``media-src 'self' blob: data:`` (TTS playback from a blob
    URL); ``worker-src 'self' blob:`` (Monaco's bundled workers;
    the product registers no worker or service worker of its
    own); ``frame-src 'none'`` and
    ``manifest-src 'none'`` (no iframe and no web app manifest
    anywhere in the product). The directives that do not fall
    back to ``default-src`` are forced alongside, plus an explicit
    ``object-src 'none'`` (stronger than any ``default-src
    'self'`` a handler might set): ``frame-ancestors 'none'``,
    ``base-uri 'none'`` (an injected ``<base>`` must not retarget
    the document's relative URLs; the UI has no ``<base>``),
    ``object-src 'none'`` (no ``<object>``/``<embed>`` anywhere in
    the product) and ``form-action 'self'`` (the only forms --
    AuthGate login and the plan panel -- submit same-origin via
    ``onSubmit``/``preventDefault`` with no ``action``; a form must
    never post this surface's data cross-origin).
    ``Strict-Transport-Security: max-age=31536000`` is emitted only
    when the request is effectively HTTPS (the shared
    ``request_is_effectively_https`` judgement: TLS terminated
    here, or the first ``X-Forwarded-Proto`` element says the
    client-facing hop did -- the same predicate that sets the
    ``Secure`` flag on the UI auth cookie), so a browser that
    reached this origin over HTTPS refuses to downgrade it for a
    year.  On plain HTTP the header is absent: local development
    must not pin itself, and user agents ignore the header over
    insecure transport anyway.  Deliberately no
    ``includeSubDomains`` (subdomains of the deployment host are
    outside this product's control; pinning them could break
    unrelated services) and no ``preload`` (preload-list
    inclusion is effectively irreversible and is a deployment
    decision, not an application default).  A handler-set value
    does not survive in either direction: on plain HTTP it is
    removed, on effective HTTPS it is replaced by the one value
    above. A handler-set weaker value does not
    survive; a handler CSP keeps its other directives, only the
    forced directives are rewritten.

    Applied from on_response_prepare so error responses from the
    router/middleware, redirects, static assets and streams are
    covered, and from _SecurityHeadersRequestHandler.handle_error
    for the answers aiohttp builds before routing (HTTP parser
    errors) or outside Application._handle (unhandled-exception
    500, handler-timeout 504), which never reach the hook. This
    function is the single point both paths share; the only
    whole-ingress remainder is errors the reverse proxy in front
    generates itself, which never reach this process.
    """
    response.headers["Server"] = "SlavikAI"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    # Assignment replaces every handler-set value, duplicates included.
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = _PERMISSIONS_POLICY
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    # HSTS only over effective HTTPS (see docstring): a handler
    # value never survives -- removed on plain HTTP, replaced by
    # the single contract value on effective HTTPS.
    response.headers.popall("Strict-Transport-Security", None)
    if effectively_https:
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    # A handler may set several CSP headers (browsers intersect
    # them); get() would keep only the first and assignment would
    # drop the rest, losing directives. Rewrite each in place:
    # handler directives survive, the forced set (the audited
    # resource directives, the directives with no default-src
    # fallback, plus explicit object-src) is rewritten in every
    # header, so a weaker handler value for any of them never
    # survives.
    forced_csp = (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "connect-src 'self'",
        "media-src 'self' blob: data:",
        "worker-src 'self' blob:",
        "frame-src 'none'",
        "manifest-src 'none'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "object-src 'none'",
        "form-action 'self'",
    )
    forced_names = {directive.split(None, 1)[0] for directive in forced_csp}
    existing_csps = response.headers.getall("Content-Security-Policy", [])
    if not existing_csps:
        response.headers["Content-Security-Policy"] = "; ".join(forced_csp)
    else:
        response.headers.popall("Content-Security-Policy", None)
        for csp in existing_csps:
            directives = [
                directive.strip()
                for directive in csp.split(";")
                if directive.strip()
                and directive.strip().split(None, 1)[0].lower() not in forced_names
            ]
            directives.extend(forced_csp)
            response.headers.add("Content-Security-Policy", "; ".join(directives))


async def _response_security_headers(request: web.Request, response: web.StreamResponse) -> None:
    """on_response_prepare adapter for _apply_security_headers."""
    _apply_security_headers(response, effectively_https=request_is_effectively_https(request))


# E08 request resource bounds.  The body size was already bounded
# (client_max_size from config), but the rest of the class was
# whatever the transport defaults happened to be: aiohttp allows
# 32768 headers per request, and nothing bounded how long a
# connection may take to finish sending a request head -- the
# keepalive timer starts only after a response, so partial headers
# (or silence before the first request) held the connection
# indefinitely.  The contract is now explicit and pinned here:
# request line and each header field keep the long-standing 8190
# byte bound (a Cloudflare Access cookie fits with room), the
# header count is capped at 100 (browsers send a few dozen, the
# proxy adds a handful; aiohttp's own ``max_headers`` argument is
# inert -- measured on the pinned aiohttp, 500 headers pass -- so
# the handler enforces the count itself when a head is queued),
# and a request head must complete within
# REQUEST_HEAD_TIMEOUT_SECONDS of the connection opening or of the
# previous response finishing.  The deadline covers the head only:
# once a complete head is parsed it is disarmed, so long handlers,
# SSE streams and slow bodies (bounded separately at the body
# readers) are not cut by it.  An idle keepalive connection is
# therefore closed after the same window instead of the longer
# transport keepalive; clients and the tunnel reconnect, which is
# ordinary HTTP behaviour.
MAX_REQUEST_LINE_BYTES = 8190
MAX_REQUEST_FIELD_BYTES = 8190
MAX_REQUEST_HEADERS = 100
REQUEST_HEAD_TIMEOUT_SECONDS = 30.0

# E08 aggregate resource bounds: slice 43 bounded each request, but
# the aggregate class was still transport defaults -- measured on
# the real application, 200 silent connections were all accepted
# and held, 301 pipelined heads on one connection were all queued
# and answered, and a head of 97 fields just under the per-field
# bound (767 KB total) was served.  The contract now also bounds
# the aggregate: one head is at most MAX_REQUEST_HEAD_BYTES on the
# wire (a Cloudflare Access cookie and a browser header set fit
# with an order of magnitude to spare), at most
# MAX_QUEUED_REQUEST_HEADS complete heads may wait in one
# connection's pipeline queue (browsers do not pipeline and the
# tunnel proxies sequentially; the queue exists for batch tooling,
# not as an unbounded buffer), and one serving instance holds at
# most MAX_CONCURRENT_CONNECTIONS connections (a closed
# owner/member group: a handful of browsers, their SSE streams
# and the tunnel pool fit with room; beyond it the connection is
# refused before any request exists, so no response is invented).
# Each bound is enforced at the same handler points as the
# per-request ones, so every serving path inherits all of them.
MAX_REQUEST_HEAD_BYTES = 65536
MAX_QUEUED_REQUEST_HEADS = 32
MAX_CONCURRENT_CONNECTIONS = 256


def _request_head_bytes(message: RawRequestMessage) -> int:
    """Wire size of a parsed request head, as a bound judgement.

    Request line plus each field with its colon, space and CRLF.
    Header text is measured UTF-8-encoded: the parser hands back
    decoded text, and re-encoding restores the byte count for
    UTF-8 input and overestimates (fail-closed) for latin-1 input.
    The judgement only needs to separate a legitimate head (a few
    KB) from the 767 KB the per-field bound alone allowed, so the
    approximation is stated rather than hidden.
    """
    total = len(message.method) + len(message.path) + 16
    for name, value in message.headers.items():
        total += len(name.encode("utf-8", "surrogatepass"))
        total += len(value.encode("utf-8", "surrogatepass")) + 4
        if total > MAX_REQUEST_HEAD_BYTES:
            break
    return total


class _SecurityHeadersRequestHandler(RequestHandler):
    """RequestHandler whose pre-routing errors carry the contract.

    aiohttp answers HTTP parser errors (malformed request
    line/headers, bad method, oversized header, duplicate
    Content-Length, unsupported content-encoding at
    headers-complete) and unhandled handler failures (500, and
    504 on handler timeout) through handle_error, bypassing
    Application._handle and therefore on_response_prepare: those
    answers used to fingerprint the runtime in Server and skip
    every security header. The override lets aiohttp build the
    response exactly as before -- status, body, force-close and
    logging are upstream semantics, debug tracebacks stay off --
    then applies the one shared header contract plus
    Cache-Control: no-store (a parser error has no classified
    path, and an error answer must never be stored). Setting
    Server here also stops aiohttp prepare from adding its
    versioned default. HSTS follows the shared effective-HTTPS
    judgement on what is known: for parser errors aiohttp
    builds the error request without parsed headers, so behind
    the TLS proxy the forwarded scheme is unknown and no pin
    is invented (direct TLS still pins via request.secure);
    500/504 requests are fully parsed and pin as usual.

    The same handler enforces the request-head deadline (see the
    resource-bound constants above): the timer is armed when the
    connection opens and again when a keepalive response finishes
    with no complete pipelined head already queued, and disarmed
    the moment a complete head is parsed.  Expiry force-closes the
    connection; there is no request to answer yet, so no response
    is invented for a head that never arrived.
    """

    _head_deadline_handle: asyncio.TimerHandle | None = None
    _queue_overflowed: bool = False

    def _arm_head_deadline(self) -> None:
        self._disarm_head_deadline()
        self._head_deadline_handle = self._loop.call_later(
            REQUEST_HEAD_TIMEOUT_SECONDS, self._head_deadline_expired
        )

    def _disarm_head_deadline(self) -> None:
        handle = self._head_deadline_handle
        self._head_deadline_handle = None
        if handle is not None:
            handle.cancel()

    def _head_deadline_expired(self) -> None:
        self._head_deadline_handle = None
        # A head that completed (or a handler that is running) is
        # never cut: data_received disarms on a complete head, and
        # this re-check keeps a timer armed at finish_response from
        # firing into a pipelined request that has since started.
        if self._messages or self._request_in_progress:
            return
        if self.transport is None or self._force_close:
            return
        increment_metric("request_resource_denials_total", reason="head_timeout")
        log_event(
            logger,
            logging.WARNING,
            "server.request_head_timeout",
            "Closed connection whose request head did not complete in time",
            component="server",
            state="head_timeout",
            reason_code="head_timeout",
        )
        self.force_close()

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        super().connection_made(transport)
        # Aggregate bound (see the constants above): the manager's
        # registry already includes this connection, and
        # connection_made runs sequentially on the loop, so the
        # count is exact.  A refused connection has sent no
        # request yet; like a head timeout it is closed without an
        # invented response, counted and logged without the
        # remote address.
        manager = self._manager
        if manager is not None and len(manager.connections) > MAX_CONCURRENT_CONNECTIONS:
            increment_metric("request_resource_denials_total", reason="connection_limit")
            log_event(
                logger,
                logging.WARNING,
                "server.connection_limit",
                "Refused connection beyond the concurrent connection bound",
                component="server",
                state="connection_limit",
                reason_code="connection_limit",
            )
            self.force_close()
            return
        self._arm_head_deadline()

    def connection_lost(self, exc: BaseException | None) -> None:
        self._disarm_head_deadline()
        super().connection_lost(exc)

    def _refuse_over_limit_heads(self, start: int = 0) -> None:
        """Replace newly queued over-limit heads with a parser error.

        The count is judged the moment a head is queued, before
        routing or auth, and answered through the same
        ``handle_error`` path as aiohttp's own parser errors
        (400, force-close, shared security headers): an over-limit
        head is not a request this surface serves, whatever route
        it names.  The header values are never echoed.  Only the
        slice queued since ``start`` is judged: every queueing
        point passes its pre-call queue length, so a deep
        pipelined queue is checked once per head, not rescanned
        on every chunk and every response.
        """
        for index in range(start, len(self._messages)):
            message, _payload = self._messages[index]
            if isinstance(message, _ErrInfo):
                continue
            if len(message.headers) > MAX_REQUEST_HEADERS:
                increment_metric("request_resource_denials_total", reason="head_count")
                self._messages[index] = (
                    _ErrInfo(
                        status=400,
                        exc=BadHttpMessage("Too many request headers"),
                        message="Too many request headers",
                    ),
                    EMPTY_PAYLOAD,
                )
            elif _request_head_bytes(message) > MAX_REQUEST_HEAD_BYTES:
                increment_metric("request_resource_denials_total", reason="head_bytes")
                self._messages[index] = (
                    _ErrInfo(
                        status=400,
                        exc=BadHttpMessage("Request head too large"),
                        message="Request head too large",
                    ),
                    EMPTY_PAYLOAD,
                )

    def _enforce_queue_bound(self) -> None:
        """Bound the pipelined queue waiting on this connection.

        Heads already queued up to the bound are served in order;
        the first head beyond it is answered through the same
        parser-error path as an over-limit head (400, force-close,
        shared security headers) and everything queued behind it
        is dropped unread -- the connection closes after the
        error, so those requests have no answer coming and must
        not be served late.  Once overflowed, further bytes are
        dropped in data_received instead of queueing new heads
        behind an error that already ended the connection.
        """
        if len(self._messages) <= MAX_QUEUED_REQUEST_HEADS:
            return
        if not self._queue_overflowed:
            # One refusal per connection, however many queueing
            # points re-judge the overflowed queue.
            increment_metric("request_resource_denials_total", reason="pipeline_limit")
        self._queue_overflowed = True
        index = MAX_QUEUED_REQUEST_HEADS
        message, _payload = self._messages[index]
        if not isinstance(message, _ErrInfo):
            self._messages[index] = (
                _ErrInfo(
                    status=400,
                    exc=BadHttpMessage("Too many pipelined requests"),
                    message="Too many pipelined requests",
                ),
                EMPTY_PAYLOAD,
            )
        # _messages is a deque: drop from the right, keeping the
        # bound heads plus the error that ends the connection.
        while len(self._messages) > index + 1:
            self._messages.pop()

    def data_received(self, data: bytes) -> None:
        if self._queue_overflowed:
            # The queue bound already ended this connection with a
            # parser error; bytes still arriving are dropped, not
            # parsed into heads queued behind that error.
            return
        queued_before = len(self._messages)
        super().data_received(data)
        self._refuse_over_limit_heads(queued_before)
        self._enforce_queue_bound()
        if self._messages:
            # A complete head (or a parser error standing in for
            # one) is queued: the head deadline is met.  Body bytes
            # and partial pipelined heads do not queue a message,
            # so they never disarm a deadline that is still owed.
            self._disarm_head_deadline()

    async def finish_response(
        self, request: BaseRequest, resp: web.StreamResponse, start_time: float | None
    ) -> tuple[web.StreamResponse, bool]:
        queued_before = len(self._messages)
        result = await super().finish_response(request, resp, start_time)
        # A pipelined head can also be queued from the message
        # tail here; it owes the same count bound.  Heads queued
        # by data_received during the await were judged there;
        # re-judging that slice is bounded by arrivals during
        # this response, not by the whole queue.
        self._refuse_over_limit_heads(queued_before)
        self._enforce_queue_bound()
        # The next head is owed from here -- unless a complete
        # pipelined head is already queued (its handler is about
        # to run and must not be cut) or the connection is closing
        # anyway (parser errors and Connection: close need no
        # deadline to reach the same end).
        if resp.keep_alive and not self._messages and not self._close and not self._force_close:
            self._arm_head_deadline()
        return result

    def handle_error(
        self,
        request: BaseRequest,
        status: int = 500,
        exc: BaseException | None = None,
        message: str | None = None,
    ) -> web.StreamResponse:
        response = super().handle_error(request, status, exc, message)
        _apply_security_headers(
            response,
            effectively_https=headers_are_effectively_https(request.secure, request.headers),
        )
        response.headers["Cache-Control"] = "no-store"
        return response


class _SecurityHeadersServer(Server):
    """Server (protocol factory) creating the contract handler.

    Mirrors aiohttp Server.__call__ including its failsafe: if a
    custom handler argument is rejected, retry with only the
    arguments upstream itself keeps. The seam (Server.__call__
    creating the per-connection RequestHandler, handle_error
    building every pre-routing answer) is pinned by
    tests/test_parser_error_headers_contract.py so an aiohttp
    upgrade that moves it fails a test instead of silently
    leaking the fingerprint again.
    """

    def __call__(self) -> _SecurityHeadersRequestHandler:
        try:
            return _SecurityHeadersRequestHandler(self, loop=self._loop, **self._kwargs)
        except TypeError:
            kwargs = {k: v for k, v in self._kwargs.items() if k in ["debug", "access_log_class"]}
            return _SecurityHeadersRequestHandler(self, loop=self._loop, **kwargs)


class _SlavikApplication(web.Application):
    """Application serving through _SecurityHeadersServer.

    _make_handler is where aiohttp turns the application into
    the Server the runner hands to TCPSite (and whose shutdown
    AppRunner.cleanup awaits); run_app/AppRunner/TCPSite all go
    through it, so this one override wires the contract handler
    into every serving path without monkeypatching. Upstream
    still validates, freezes and assembles the handler
    arguments; only the Server class changes.

    The request resource bounds are forced here, at the one point
    every serving path (run_app, AppRunner/TCPSite, tests) goes
    through, so no serving path can silently widen them back to
    the transport defaults.
    """

    def _make_handler(
        self,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        access_log_class: type[AbstractAccessLogger] = AccessLogger,
        **kwargs: Any,
    ) -> Server:
        kwargs["max_line_size"] = MAX_REQUEST_LINE_BYTES
        kwargs["max_field_size"] = MAX_REQUEST_FIELD_BYTES
        kwargs["max_headers"] = MAX_REQUEST_HEADERS
        server = super()._make_handler(loop=loop, access_log_class=access_log_class, **kwargs)
        return _SecurityHeadersServer(
            server.request_handler,
            request_factory=server.request_factory,
            handler_cancellation=server.handler_cancellation,
            loop=server._loop,
            **server._kwargs,
        )


# API surfaces carrying principal-scoped data: the browser UI API,
# the Bearer automation lane and the /slavik diagnostics lane.
_PRIVATE_API_PREFIXES = ("/ui/api/", "/v1/", "/slavik/")
_PRIVATE_API_PATHS = frozenset({"/ui/api", "/v1", "/slavik"})


async def _private_api_cache_header(request: web.Request, response: web.StreamResponse) -> None:
    """Cache-Control: no-store on every private API response.

    Principal-scoped payloads (sessions, state, settings, trace,
    bridge effects, workspace reads) must not be stored by a
    browser or shared cache -- the deployment sits behind
    Cloudflare Access, and a cached response would outlive the
    identity that authorized it. The directive used to be set
    per-handler on a few surfaces (diagnostics, metrics, settings
    read views, recovery, memory management) while the rest of
    the API went out without any cache directive; this hook is
    the single enforcement point, registered via
    on_response_prepare so router/middleware errors (401/403/404
    on an API path) are covered too, including repeated-slash
    and dot-segment spellings of an API path (they 404 in the
    router but classify as the API surface they spell). A weaker
    explicit handler directive does not survive: ``no-cache``
    permits storage with revalidation, so on a private API path
    the directive is normalized to ``no-store`` (keeping only
    ``no-transform``, which the SSE streams need); conflicting
    storage directives (``public``, ``max-age``, ...) and
    duplicate headers collapse into that single value, and the
    per-view ``Vary`` pairs are untouched. Non-API responses are
    not modified here: the document/static surfaces carry their
    own contract (``_document_static_cache_header``) and
    ``/healthz`` its own explicit directive. Parser errors
    never reach this hook; _SecurityHeadersRequestHandler puts no-store on them
    directly (no classified path exists for them).
    """
    path = classification_path(request.path)
    if path not in _PRIVATE_API_PATHS and not path.startswith(_PRIVATE_API_PREFIXES):
        return
    existing = response.headers.getall("Cache-Control", [])
    directives = {
        directive.strip().split("=", 1)[0].lower()
        for value in existing
        for directive in value.split(",")
        if directive.strip()
    }
    normalized = "no-store, no-transform" if "no-transform" in directives else "no-store"
    if existing == [normalized]:
        return
    response.headers.popall("Cache-Control", None)
    response.headers["Cache-Control"] = normalized


# Document routes serving the built UI shell (classification paths:
# repeated slashes and dot segments collapse, so ``/ui/`` and its
# respellings classify as ``/ui``).
_DOCUMENT_PATHS = frozenset({"/", "/workspace", "/ui", "/ui/workspace"})
_STATIC_ASSETS_PREFIX = "/ui/assets/"
# Vite/rollup default asset naming is ``assets/[name]-[hash].[ext]``
# with an 8-character hash; ui/vite.config.ts overrides no
# file-name pattern (guarded by
# tests/test_document_static_cache_contract.py). Only a name of
# that shape is content-addressed enough to pin.
_HASHED_ASSET_NAME = re.compile(r"-[A-Za-z0-9_-]{8}\.[A-Za-z0-9]+$")


async def _document_static_cache_header(request: web.Request, response: web.StreamResponse) -> None:
    """Cache contract for the document and static-asset surfaces.

    These responses used to go out with no ``Cache-Control`` at
    all, only the ``ETag``/``Last-Modified`` of aiohttp's file
    responses -- heuristic-cacheable in both wrong directions.
    The document names one build's hashed chunks, so a
    heuristically fresh pre-redeploy document references chunk
    files the new ``ui/dist`` no longer has and breaks the UI
    until the heuristic lifetime expires; it is stored only with
    revalidation (``no-cache``, the 304 is cheap). A hashed asset
    is content-addressed by name -- a new build is a new URL --
    so it is pinned ``private, max-age=31536000, immutable``:
    ``private`` because the deployment is identity-bound behind
    Cloudflare Access and a shared cache must not store its
    responses past the identity that fetched them, while the
    browser cache keeps the full benefit. A non-hashed file in
    ``dist/assets`` is not content-addressed and only
    revalidates. Errors and redirects are ``no-store``: 404 is a
    heuristic-cacheable status, so a missing chunk (or a document
    requested before the UI was built) must not be pinned past
    the deploy that fixes it; respelled paths that 404 in the
    router classify as the surface they spell, the same rule the
    private-API contract applies. A 304 carries the directive
    the 200 would, so revalidation refreshes the stored policy.
    The machine surfaces (``_private_api_cache_header``) are not
    modified. A ``/healthz`` success keeps its handler's explicit
    ``no-store`` (it is neither document nor static, so it falls
    through unclassified below), but its errors are errors like
    any other: a respelled ``//healthz`` 404 or a ``POST /healthz``
    405 is a heuristic-cacheable status and must not be stored
    just because the canonical success carries its own directive.
    """
    path = classification_path(request.path)
    if path in _PRIVATE_API_PATHS or path.startswith(_PRIVATE_API_PREFIXES):
        return
    is_static = path.startswith(_STATIC_ASSETS_PREFIX)
    is_document = path in _DOCUMENT_PATHS or (path.startswith("/ui/") and not is_static)
    if response.status >= 400 or (300 <= response.status < 400 and response.status != 304):
        # Errors and redirects never store, on the classified
        # surfaces and on unknown browser-surface paths alike
        # (an unmatched 404 is heuristic-cacheable too).
        value = "no-store"
    elif is_static and _HASHED_ASSET_NAME.search(path.rsplit("/", 1)[-1]):
        value = "private, max-age=31536000, immutable"
    elif is_static or is_document:
        value = "no-cache"
    else:
        # No other success surface exists outside the machine
        # routes and /healthz; the route-inventory guard test
        # fails if one appears unclassified.
        return
    response.headers.popall("Cache-Control", None)
    response.headers["Cache-Control"] = value


def _load_project_dotenv() -> None:
    global _DOTENV_LOAD_ATTEMPTED
    if _DOTENV_LOAD_ATTEMPTED:
        return
    _DOTENV_LOAD_ATTEMPTED = True
    # One-time migration before loading: a tree-only .env must move
    # into persistent state (.run/.env) or the next deploy, which
    # unpacks a fresh code tree, loses it. Migration never overwrites
    # an existing state .env and refuses a symlinked/non-regular
    # legacy file; on failure the tree .env still loads below as a
    # fallback for this boot.
    from config.state_paths import (
        LEGACY_DOTENV_PATH,
        STATE_DOTENV_PATH,
        migrate_legacy_state_file,
    )

    try:
        migrate_legacy_state_file(STATE_DOTENV_PATH, LEGACY_DOTENV_PATH)
    except OSError:
        log_event(
            logger,
            logging.WARNING,
            "server.env_migration_failed",
            "Legacy .env migration into persistent state failed",
        )
    if _load_dotenv is None:
        log_event(
            logger,
            logging.DEBUG,
            "server.env_missing",
            "python-dotenv is unavailable; skipping .env loading",
            component="server",
            state="missing",
            reason_code="dotenv_unavailable",
        )
        return
    # Persistent state .env first; a legacy tree .env that could
    # not be migrated (state .env already present, or migration
    # refused/failed) still loads as a fallback (override=False
    # keeps real environment and state values winning).
    loaded_from: list[str] = []
    for label, env_path in (("state", STATE_DOTENV_PATH), ("tree", LEGACY_DOTENV_PATH)):
        if _load_dotenv(env_path, override=False):
            loaded_from.append(label)
    if loaded_from:
        log_event(
            logger,
            logging.INFO,
            "server.env_loaded",
            "Loaded environment from .env",
        )
    else:
        log_event(logger, logging.DEBUG, "server.env_missing", "No .env file loaded")


async def _close_terminal_manager(app: web.Application) -> None:
    manager: TerminalTool = app["terminal_manager"]
    await manager.shutdown()


async def _close_chat_generations(app: web.Application) -> None:
    registry: ChatCancellationRegistry = app["chat_cancellation_registry"]
    errors = await registry.shutdown()
    for _error in errors:
        # The error strings are provider free text; only the fact and
        # the component enter the log.
        log_event(
            logger,
            logging.WARNING,
            "server.cleanup_failed",
            "Chat cancellation cleanup failed",
            component="chat_cancellation",
            state="failed",
            reason_code="cleanup_failed",
        )


async def _close_plan_executions(app: web.Application) -> None:
    registry: PlanCancellationRegistry = app["plan_cancellation_registry"]
    errors = await registry.shutdown()
    for _error in errors:
        log_event(
            logger,
            logging.WARNING,
            "server.cleanup_failed",
            "Plan cancellation cleanup failed",
            component="plan_cancellation",
            state="failed",
            reason_code="cleanup_failed",
        )


async def _close_embedding_downloads(app: web.Application) -> None:
    manager: EmbeddingDownloadManager = app["embedding_download_manager"]
    await manager.shutdown()


async def _close_agent_provider(app: web.Application) -> None:
    provider = cast(ScopedAgentProvider[AgentProtocol], app["agent_provider"])
    await provider.close()


def _build_bridge_client(app: web.Application) -> BridgeClient | None:
    """Server-side bridge client, or None when no socket is configured.

    The socket path is resolved once, at application startup, by the
    same rule the daemon uses. A missing or invalid value disables the
    bridge callers only, never the server: with no socket there is no
    bridge to call and no claim to make. ``host_bridge.daemon.
    resolve_socket_path`` raises ``BridgeConfigError`` (no
    XDG_RUNTIME_DIR, no persistent fallback).
    """
    try:
        socket_path = resolve_socket_path()
    except BridgeConfigError:
        log_event(
            logger,
            logging.DEBUG,
            "host_bridge.not_configured",
            "Host bridge socket is not configured; bridge callers are disabled",
            component="host_bridge",
            state="not_configured",
            reason_code="socket_not_configured",
        )
        return None
    store = cast(BridgeEffectStore, app["bridge_effect_store"])
    return BridgeClient(socket_path, BridgeEffectRecorder(store))


def _build_run_stop_caller(app: web.Application) -> RunStopCaller | None:
    """Server-side STOP caller for host bridge and workspace processes.

    The durable STOP store and the single workspace process registry are
    taken from the same application seams the rest of the server uses
    (``app["task_run_store"]`` / ``app["workspace_process_registry"]``).
    None only when neither a bridge socket nor a workspace registry is
    configured: no STOP is then possible and the cancel response reports
    ``bridge_not_configured`` instead of claiming a stopped run.
    """
    bridge = _build_bridge_client(app)
    store = cast("TaskRunStore | None", app.get("task_run_store"))
    registry = cast("WorkspaceProcessRegistry | None", app.get("workspace_process_registry"))
    if bridge is None and (store is None or registry is None):
        return None
    return RunStopCaller(
        bridge,
        task_run_store=store,
        process_registry=registry,
    )


def _build_desktop_health_reader(app: web.Application) -> DesktopHealthReader | None:
    """Server-side ``host.desktop.health`` reader (unconfirmed STOPs).

    None when no socket is configured: the operator surface then says
    ``not_configured`` instead of reporting a clean counter.
    """
    bridge = _build_bridge_client(app)
    if bridge is None:
        return None
    return DesktopHealthReader(bridge)


def _build_host_processes_reader(app: web.Application) -> HostProcessesReader | None:
    """Server-side ``host.diag.process_list`` consumer (E03-T11).

    None when no socket is configured: the diagnostics surface then
    says ``not_configured`` instead of reporting an empty summary.
    """
    bridge = _build_bridge_client(app)
    if bridge is None:
        return None
    return HostProcessesReader(bridge)


def _build_host_diag_reader(app: web.Application) -> HostDiagReader | None:
    """Server-side consumer of the remaining ``host.diag.*`` (E03-T11).

    None when no socket is configured: the diagnostics surface then
    says ``not_configured`` instead of reporting empty summaries.
    """
    bridge = _build_bridge_client(app)
    if bridge is None:
        return None
    return HostDiagReader(bridge)


def create_app(
    *,
    agent: AgentProtocol | None = None,
    max_request_bytes: int | None = None,
    ui_storage: UISessionStorage | None = None,
    task_run_store: TaskRunStore | None = None,
    process_registry: WorkspaceProcessRegistry | None = None,
    process_backend: WorkspaceProcessBackend | None = None,
    bridge_effect_store: BridgeEffectStore | None = None,
    auth_config: HttpAuthConfig | None = None,
    cloudflare_access_verifier: CloudflareAccessVerifier | None = None,
    desktop_policy_store: DesktopPolicyStore | None = None,
    provider_key_delegations: tuple[ProviderKeyDelegation, ...] = (),
    effects_disabled: bool | None = None,
) -> web.Application:
    _load_project_dotenv()
    # E08 effects-disabled verification boot: strict env opt-in,
    # resolved before any store/pool construction so an invalid
    # value refuses boot instead of silently enabling effects.
    resolved_effects_disabled = (
        resolve_effects_disabled() if effects_disabled is None else effects_disabled
    )
    config_max_bytes = max_request_bytes or DEFAULT_MAX_REQUEST_BYTES
    resolved_auth_config = auth_config or resolve_http_auth_config()
    app = _SlavikApplication(
        router=ClientIntentUrlDispatcher(),
        client_max_size=config_max_bytes,
        middlewares=[
            router_error_middleware,
            api.auth_gate_middleware,
            effects_disabled_middleware,
            unknown_query_parameter_middleware,
            unexpected_body_middleware,
            accept_middleware,
            conditional_request_middleware,
            client_intent_middleware,
            content_encoding_middleware,
            handler_admission_middleware,
            _static_agent_refusal_middleware,
        ],
    )
    app["effects_disabled"] = resolved_effects_disabled
    # E08 slice 46: long-handler admission budgets (per-principal
    # and instance-wide), one instance per serving application.
    app["handler_admission"] = HandlerAdmission()
    if resolved_effects_disabled:
        log_event(
            logger,
            logging.WARNING,
            "server.effects_disabled",
            "Effects are disabled; serving restored state read-only",
            component="server",
            state="effects_disabled",
            reason_code="effects_disabled",
        )
    app.on_response_prepare.append(_response_security_headers)
    app.on_response_prepare.append(_private_api_cache_header)
    app.on_response_prepare.append(_document_static_cache_header)
    app.on_response_prepare.append(accept_vary_header)
    app["auth_config"] = resolved_auth_config
    # ADR-0007 seam: explicit owner grants injected by the (future)
    # delegation authority. Empty by default, so non-owner provider
    # key use fails closed until that authority exists.
    app["provider_key_delegations"] = tuple(provider_key_delegations)
    chatgpt_plan: ChatGPTPlan | None = None
    if (
        resolved_auth_config.browser_auth_mode == "cloudflare"
        and not resolved_auth_config.allow_unauth_local
    ):
        app["cloudflare_access_verifier"] = (
            cloudflare_access_verifier
            or CloudflareAccessJWTVerifier(
                issuer=resolved_auth_config.cloudflare_access_issuer,
                audience=resolved_auth_config.cloudflare_access_aud,
            )
        )
        if not resolved_effects_disabled and os.environ.get("SLAVIK_CHATGPT_PLAN_LOCAL") == "true":
            chatgpt_plan = ChatGPTPlan(CHATGPT_PLAN_STORAGE)
            app["chatgpt_plan"] = chatgpt_plan
    app["preferences_store"] = PreferencesStore(api.PROJECT_ROOT / ".run" / "preferences.db")
    app["http_api_logger"] = logger
    app["settings_snapshot_builder"] = api._build_settings_payload
    runtime_model_state = build_runtime_model_state_from_persisted(
        load_model_configs_fn=load_model_configs
    )
    app["runtime_model_state"] = runtime_model_state
    owner_principal_id = _owner_principal_id(resolved_auth_config)
    for grant in provider_key_delegations:
        if grant.owner_principal_id != owner_principal_id:
            raise ValueError("provider key delegation was issued by a different owner principal")
    desktop_run_coordinator = DesktopRunCoordinator()
    app["desktop_run_coordinator"] = desktop_run_coordinator
    plan_loop_checkpoints = PlanLoopCheckpoints()
    app["plan_loop_checkpoints"] = plan_loop_checkpoints
    resolved_desktop_policy_store = desktop_policy_store or DesktopPolicyStore(
        api.PROJECT_ROOT / ".run" / "desktop_approvals.json",
        legacy_subject_principal_id=owner_principal_id,
        read_only=resolved_effects_disabled,
    )
    if resolved_effects_disabled:
        resolved_desktop_policy_store.read_only = True
    app["desktop_policy_store"] = resolved_desktop_policy_store
    computer_config = resolve_computer_backend_config()
    workspace_pool: ManagedWorkspacePool | None = None
    workspace_profile: RootlessPodmanProfile | None = None
    workspace_limits: WorkspaceLimits | None = None
    staging_pool: RootlessStagePool | None = None
    workspace_startup: dict[str, object]
    file_state = (api.PROJECT_ROOT / ".run").resolve() / "file-workspace-state"
    configured_state = (
        Path(computer_config.rootless_state_root)
        if computer_config.rootless_state_root is not None
        else None
    )
    if configured_state is not None:
        sandbox = (api.PROJECT_ROOT / "sandbox").resolve()
        if configured_state.is_relative_to(sandbox) or sandbox.is_relative_to(configured_state):
            raise ValueError("Rootless state must not overlap ordinary sandbox resources")
    remembered_states = remembered_workspace_states(
        file_state.parent, configured_state, read_only=resolved_effects_disabled
    )
    retired_states = tuple(root for root in remembered_states if root != configured_state)

    def _namespace_has_data(root: Path) -> bool:
        # Bounded inspection of trusted state only. Unknown or suspicious
        # contents count as data; never guess that a namespace can be ignored.
        if not root.exists() and not root.is_symlink():
            return False
        if root.resolve() != root:
            return True
        try:
            with os.scandir(root) as entries:
                for index, entry in enumerate(entries):
                    if index >= 4096:
                        return True
                    if entry.name.startswith(".lock-workspace-") and entry.is_file(
                        follow_symlinks=False
                    ):
                        continue
                    if not entry.name.startswith("workspace-") or not entry.is_dir(
                        follow_symlinks=False
                    ):
                        return True
                    with os.scandir(entry.path) as children:
                        if next(children, None) is not None:
                            return True
        except OSError:
            return True
        return False

    def _qualify_file_state() -> None:
        file_state.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        file_state.mkdir(mode=0o700, exist_ok=True)
        info = file_state.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
            or file_state.resolve() != file_state
        ):
            raise WorkspaceUnavailable("file workspace state must be private and canonical")

    if resolved_effects_disabled:
        # No profile qualification (subprocess) and no staging pool
        # open in the verification boot: workspace execution readiness
        # is honestly unknown, never probed.
        workspace_startup = {
            "state": "unknown",
            "step": "effects_disabled",
            "reason_code": "effects_disabled",
        }
    elif computer_config.rootless_state_root is not None:
        state_root = Path(computer_config.rootless_state_root)
        sandbox = (api.PROJECT_ROOT / "sandbox").resolve()
        canonical_state = state_root.resolve()
        if canonical_state.is_relative_to(sandbox) or sandbox.is_relative_to(canonical_state):
            raise ValueError("Rootless state must not overlap ordinary sandbox resources")
        file_namespace = file_state / "workspaces"
        existing_file_data = _namespace_has_data(file_namespace)
        configured_namespace = state_root / "workspaces"
        existing_configured_data = _namespace_has_data(configured_namespace)
        same_namespace = file_namespace == configured_namespace
        ambiguous_workspaces = (
            not same_namespace and existing_file_data and existing_configured_data
        )
        if same_namespace:
            workspace_pool = ManagedWorkspacePool(
                configured_namespace, protected_root=state_root, retired_state_roots=retired_states
            )
        elif existing_file_data:
            _qualify_file_state()
            workspace_pool = ManagedWorkspacePool(
                file_namespace,
                protected_root=file_state,
                execution_state_root=state_root,
                readonly_pool_root=configured_namespace,
                retired_state_roots=retired_states,
            )
        else:
            workspace_pool = ManagedWorkspacePool(
                configured_namespace,
                protected_root=state_root,
                readonly_pool_root=file_namespace,
                retired_state_roots=retired_states,
            )
        file_bytes = computer_config.capture_file_bytes
        total_bytes = computer_config.capture_total_bytes
        entries = computer_config.capture_entries
        depth = computer_config.capture_depth
        if file_bytes is None or total_bytes is None or entries is None or depth is None:
            raise ValueError("Explicit workspace capture limits required")
        workspace_limits = WorkspaceLimits(file_bytes, total_bytes, entries, depth)
        slot_bytes = computer_config.staging_slot_bytes
        slot_inodes = computer_config.staging_slot_inodes
        slots = computer_config.staging_slots
        if slot_bytes is None or slot_inodes is None or slots is None:
            raise ValueError("Explicit staging kernel limits required")
        staging_limits = StagingLimits(slot_bytes, slot_inodes, slots)
        # E04-T04: the refusal is a typed fact, not only a log line. The step
        # says what failed, so the user and the operator see why the tool is
        # missing instead of a silently absent capability.
        workspace_startup = {"state": "available"}
        try:
            if ambiguous_workspaces:
                raise WorkspaceUnavailable("workspace state migration requires Owner selection")
            if computer_config.container_image != QUALIFIED_PYTHON_IMAGE:
                raise WorkspaceUnavailable("Container image must use the qualified immutable ID")
            workspace_profile = RootlessPodmanProfile.qualify(state_root)
        except (WorkspaceUnavailable, OSError):
            workspace_profile = None
            # Only stable facts leave the process: /healthz is unauthenticated
            # and the E08 log contract records exc_type only, never raw
            # exception text (DOT P2).
            workspace_startup = {
                "state": "unavailable",
                "step": "workspace_migration" if ambiguous_workspaces else "profile_qualification",
                "reason_code": (
                    "workspace_migration_required"
                    if ambiguous_workspaces
                    else "sandbox_execution_unavailable"
                ),
            }
            # Недоступен именно процессный backend; host fallback отсутствует.
            log_event(
                logger,
                logging.WARNING,
                "workspace.execution_unavailable",
                "Rootless workspace execution unavailable",
                component="workspace_execution",
                state="unavailable",
                reason_code="sandbox_execution_unavailable",
                exc_info=True,
            )
        if workspace_profile is not None:
            try:
                staging_pool = RootlessStagePool.open(workspace_profile, staging_limits)
            except (WorkspaceUnavailable, OSError):
                workspace_profile = None
                staging_pool = None
                workspace_startup = {
                    "state": "unavailable",
                    "step": "staging_pool_open",
                    "reason_code": "sandbox_execution_unavailable",
                }
                log_event(
                    logger,
                    logging.WARNING,
                    "workspace.execution_unavailable",
                    "Rootless staging pool unavailable",
                    component="workspace_execution",
                    state="unavailable",
                    reason_code="sandbox_execution_unavailable",
                    exc_info=True,
                )
    else:
        workspace_startup = {"state": "not_configured"}
        # Files have an independent, principal-owned managed namespace.
        # A file-only pool never supplies a process executor, environment
        # revision, or qualification. Legacy selected roots remain
        # available for UI inspection; we do not import/move their bytes.
        if agent is None:
            try:
                _qualify_file_state()
                workspace_pool = ManagedWorkspacePool(
                    file_state / "workspaces",
                    protected_root=file_state,
                    retired_state_roots=retired_states,
                )
            except (WorkspaceUnavailable, OSError):
                log_event(
                    logger,
                    logging.WARNING,
                    "workspace.files_unavailable",
                    "Managed file workspace unavailable",
                    component="managed_workspace",
                    state="unavailable",
                    reason_code="managed_workspace_unavailable",
                    exc_info=True,
                )
    app["workspace_execution_startup"] = workspace_startup

    # E08 authenticated diagnostics: current workspace readiness probe.
    # /healthz reports only the startup fact; this probe re-qualifies
    # the backend at request time for the owner-only diagnostics
    # surface. Single-flight with a short cache so repeated requests
    # cannot stampede the engine; only stable codes are returned.
    _probe_lock = threading.Lock()
    _probe_cache_at = 0.0
    _probe_cache_result: dict[str, str] | None = None
    _probe_state_root = (
        Path(computer_config.rootless_state_root)
        if computer_config.rootless_state_root is not None
        else None
    )
    _probe_image_ok = computer_config.container_image == QUALIFIED_PYTHON_IMAGE
    _probe_staging_pool = staging_pool

    def _workspace_execution_probe() -> dict[str, str]:
        nonlocal _probe_cache_at, _probe_cache_result
        if resolved_effects_disabled:
            return {
                "state": "unknown",
                "step": "effects_disabled",
                "reason_code": "effects_disabled",
            }
        if _probe_state_root is None:
            return {"state": "not_configured"}
        if workspace_startup.get("reason_code") == "workspace_migration_required":
            return {
                "state": "unavailable",
                "step": "workspace_migration",
                "reason_code": "workspace_migration_required",
            }
        with _probe_lock:
            if _probe_cache_result is not None and time.monotonic() - _probe_cache_at < 10.0:
                return dict(_probe_cache_result)
            result = _run_workspace_execution_probe()
            _probe_cache_at = time.monotonic()
            _probe_cache_result = result
            return dict(result)

    def _probe_timed_out(exc: BaseException) -> bool:
        seen: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen:
            if isinstance(current, subprocess.TimeoutExpired):
                return True
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return False

    def _run_workspace_execution_probe() -> dict[str, str]:
        if _probe_state_root is None:
            return {"state": "not_configured"}
        if not _probe_image_ok:
            return {
                "state": "unavailable",
                "step": "profile_qualification",
                "reason_code": "sandbox_execution_unavailable",
            }
        try:
            RootlessPodmanProfile.qualify(_probe_state_root)
        except (WorkspaceUnavailable, OSError, subprocess.SubprocessError) as exc:
            # A qualification timeout is absence of evidence, not
            # proven unavailability (DOT P2 2026-12-14): qualify()
            # folds subprocess timeouts into WorkspaceUnavailable, so
            # inspect the cause chain.
            if _probe_timed_out(exc):
                return {
                    "state": "unknown",
                    "step": "profile_qualification",
                    "reason_code": "probe_timeout",
                }
            return {
                "state": "unavailable",
                "step": "profile_qualification",
                "reason_code": "sandbox_execution_unavailable",
            }
        if _probe_staging_pool is None:
            return {
                "state": "unavailable",
                "step": "staging_pool_open",
                "reason_code": "sandbox_execution_unavailable",
            }
        try:
            _probe_staging_pool.check_current()
        except (WorkspaceUnavailable, OSError, subprocess.SubprocessError) as exc:
            if _probe_timed_out(exc):
                return {
                    "state": "unknown",
                    "step": "staging_pool_check",
                    "reason_code": "probe_timeout",
                }
            return {
                "state": "unavailable",
                "step": "staging_pool_check",
                "reason_code": "sandbox_execution_unavailable",
            }
        return {"state": "available"}

    app["workspace_execution_probe"] = _workspace_execution_probe

    def _workspace_root_policy(principal_id: str, selected: str | None) -> str | None:
        own_root = principal_workspace_root(
            principal_id=principal_id,
            owner_principal_id=owner_principal_id,
            legacy_workspace_root=api.WORKSPACE_ROOT,
        ).resolve()
        if workspace_pool is not None:
            # A stored foreign legacy path cannot become readable merely
            # because this installation now has a managed pool.
            if selected is not None and is_foreign_principal_workspace(
                Path(selected),
                principal_id=principal_id,
                owner_principal_id=owner_principal_id,
                legacy_workspace_root=api.WORKSPACE_ROOT,
            ):
                selected = None
            try:
                root = workspace_pool.resolve_root(
                    principal_id, Path(selected) if selected else None
                )
                if (
                    principal_id != owner_principal_id
                    and not root.is_relative_to(own_root)
                    and root != workspace_pool.expected_root(principal_id)
                    and root not in workspace_pool.readonly_roots(principal_id)
                ):
                    raise WorkspaceUnavailable("Member workspace must be principal-owned")
                return str(root)
            except (WorkspaceUnavailable, OSError):
                if selected is not None:
                    raise
                # If management itself failed, leave the prior fallback
                # inspection lane available, but Gateway still refuses file
                # mutations without a trusted binding.
                pass
        # No managed pool: principals must not share the legacy
        # sandbox/project root. The owner keeps it; everyone else
        # falls back to sandbox-principals/<hash>/project, outside
        # the owner's sandbox/ tool area. A stored/selected root in
        # another principal's sandbox tree (member -> owner tree,
        # owner or member -> a foreign member tree, e.g. persisted
        # before this separation) is replaced by the principal's own
        # root. Roots outside both sandbox trees keep index/yolo
        # semantics.
        own_root = principal_workspace_root(
            principal_id=principal_id,
            owner_principal_id=owner_principal_id,
            legacy_workspace_root=api.WORKSPACE_ROOT,
        )
        if selected is not None and any(
            Path(selected).resolve().is_relative_to(root)
            or root.is_relative_to(Path(selected).resolve())
            for root in remembered_states
        ):
            raise WorkspaceUnavailable("Workspace overlaps protected managed namespace")
        if (
            selected is not None
            and principal_id != owner_principal_id
            and not Path(selected).resolve().is_relative_to(own_root.resolve())
        ):
            if not is_foreign_principal_workspace(
                Path(selected),
                principal_id=principal_id,
                owner_principal_id=owner_principal_id,
                legacy_workspace_root=api.WORKSPACE_ROOT,
            ):
                raise WorkspaceUnavailable("Member workspace must be principal-owned")
        if selected is not None and not is_foreign_principal_workspace(
            Path(selected),
            principal_id=principal_id,
            owner_principal_id=owner_principal_id,
            legacy_workspace_root=api.WORKSPACE_ROOT,
        ):
            return selected
        if not resolved_effects_disabled:
            try:
                own_root.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        return str(own_root)

    def _workspace_target_root_policy(
        principal_id: str, selected: str | None, mode: str
    ) -> str | None:
        # Desktop is an explicit, owner-only host target and cannot operate
        # on protected managed state. Retain the sandbox selection unchanged
        # in storage so returning to Agent restores it. A user-selected
        # external project remains the selected path subject to Desktop policy.
        if (
            mode != "desktop"
            or principal_id != owner_principal_id
            or workspace_pool is None
            or selected is None
        ):
            return selected
        # Active, inactive and remembered managed namespaces all have the
        # same protection at the host target boundary. Inactive roots may
        # explicitly be selected for file inspection, not host execution.
        protected_paths = tuple(
            path for root in workspace_pool.protected_roots for path in (root, root.resolve())
        )

        def overlaps_protected(path: Path) -> bool:
            return any(
                path.is_relative_to(protected) or protected.is_relative_to(path)
                for protected in protected_paths
            )

        selected_path = Path(selected)
        if not (overlaps_protected(selected_path) or overlaps_protected(selected_path.resolve())):
            return selected
        desktop_root = principal_workspace_root(
            principal_id=principal_id,
            owner_principal_id=owner_principal_id,
            legacy_workspace_root=api.WORKSPACE_ROOT,
        )
        if desktop_root.resolve() != desktop_root.absolute():
            raise WorkspaceUnavailable("desktop default root must be canonical")
        if overlaps_protected(desktop_root):
            raise WorkspaceUnavailable("desktop default root overlaps protected managed namespace")
        desktop_root.mkdir(parents=True, exist_ok=True)
        return str(desktop_root)

    app["managed_workspace_pool"] = workspace_pool
    app["workspace_target_staging_pool"] = staging_pool
    app["remembered_workspace_states"] = remembered_states

    if (
        workspace_pool is not None
        and workspace_profile is not None
        and workspace_limits is not None
        and staging_pool is not None
        and computer_config.capture_output_bytes is not None
    ):
        from functools import partial

        from server.http.common.workspace_git import GitMutationService, observe_workspace_git

        app["workspace_git_observer"] = partial(
            observe_workspace_git,
            pool=workspace_pool,
            profile=workspace_profile,
            limits=workspace_limits,
            staging_pool=staging_pool,
            max_output_bytes=computer_config.capture_output_bytes,
        )
        app["workspace_git_mutations"] = GitMutationService(
            pool=workspace_pool,
            profile=workspace_profile,
            limits=workspace_limits,
            staging_pool=staging_pool,
            max_output_bytes=computer_config.capture_output_bytes,
        )

    if agent is None:

        def _factory(
            scope: AgentScope,
            main_config: ModelConfig | None,
            *,
            diagnostic_root: Path | None = None,
        ) -> AgentProtocol:
            diagnostic = diagnostic_root is not None
            diagnostic_owner: ManagedWorkspace | None = None
            if diagnostic:
                if (
                    resolved_effects_disabled
                    or scope.principal_id != owner_principal_id
                    or not qualified(main_config)
                    or workspace_pool is None
                    or diagnostic_root is None
                    or not diagnostic_root.is_absolute()
                ):
                    raise PermissionError("credentialless scoped Agent unavailable")
                diagnostic_owner = workspace_pool.for_principal(scope.principal_id, create=False)
                if (
                    diagnostic_owner.root != diagnostic_root
                    or diagnostic_root.resolve() != diagnostic_root
                    or not workspace_pool.owns(scope.principal_id, diagnostic_owner)
                ):
                    raise PermissionError("credentialless managed root unavailable")
                # Validate actual live owned workspace; no synthetic binding.
                diagnostic_owner.bind(principal_id=scope.principal_id, session_id=scope.session_id)

            def no_key() -> str | None:
                return None

            module = importlib.import_module("core.agent")
            agent_factory = getattr(module, "Agent", None)
            if not callable(agent_factory):
                raise RuntimeError("Agent class not found in core.agent")
            if main_config is None:
                raise RuntimeError("Не выбрана модель. Укажите model id в настройках.")
            embeddings_settings = api._load_embeddings_settings()
            key_access = KeyAccessContext(
                principal_id=scope.principal_id,
                owner_principal_id=owner_principal_id,
                # Live read: handles issued here must observe
                # revocation, not the grant set at construction.
                delegations=lambda: app.get("provider_key_delegations", provider_key_delegations),
            )
            # Main key first: a non-owner without a chat delegation is
            # refused before any Agent (and its brain) is constructed,
            # so the brain env fallback can never refill the owner key.
            if not diagnostic:
                api._resolve_provider_api_key(
                    main_config.provider,
                    access=key_access,
                    purpose="chat",
                    embedded_api_key=main_config.api_key,
                )
            # Embeddings key is a bounded handle, never the raw key:
            # without an embeddings delegation its use fails
            # explicitly in VectorIndex, and expiry/revocation stops
            # an already-constructed Agent at the next request.
            embeddings_key_handle = (
                no_key
                if diagnostic
                else (
                    api._provider_key_handle("openai", access=key_access, purpose="embeddings")
                    if embeddings_settings.provider == "openai"
                    else None
                )
            )
            storage = principal_storage_paths(
                principal_id=scope.principal_id,
                owner_principal_id=owner_principal_id,
                memory_root=api.PROJECT_ROOT / "memory",
            )
            fallback_root = principal_workspace_root(
                principal_id=scope.principal_id,
                owner_principal_id=owner_principal_id,
                legacy_workspace_root=api.WORKSPACE_ROOT,
            )
            if not diagnostic:
                try:
                    fallback_root.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
            workspace_kwargs: dict[str, object] = {
                "fallback_workspace_root": fallback_root,
                "fallback_sandbox_root": fallback_root.parent,
            }
            if (
                not diagnostic
                and chatgpt_plan is not None
                and scope.principal_id == owner_principal_id
            ):
                workspace_kwargs["chatgpt_plan"] = chatgpt_plan
            scoped_process_registry = app.get("workspace_process_registry")
            if not diagnostic and isinstance(scoped_process_registry, WorkspaceProcessRegistry):
                workspace_kwargs["process_registry"] = scoped_process_registry
            scoped_stop_store = app.get("task_run_store")
            if scoped_stop_store is not None:
                workspace_kwargs["run_stop_store"] = scoped_stop_store
            if workspace_pool is not None:
                workspace_kwargs["workspace_pool"] = workspace_pool
                owner: ManagedWorkspace | None = diagnostic_owner
                try:
                    if not diagnostic:
                        owner = workspace_pool.for_principal(scope.principal_id)
                except (WorkspaceUnavailable, OSError):
                    log_event(
                        logger,
                        logging.WARNING,
                        "workspace.execution_unavailable",
                        "Managed workspace unavailable for scoped Agent",
                        component="managed_workspace",
                        state="unavailable",
                        reason_code="managed_workspace_unavailable",
                        exc_info=True,
                    )
                if owner is not None:
                    workspace_kwargs["fallback_workspace_root"] = owner.root
                    workspace_kwargs["fallback_sandbox_root"] = owner.root
                    access = WorkspaceAccess(
                        owner,
                        scope.principal_id,
                        scope.session_id,
                        staging_pool.execution_revision
                        if staging_pool is not None and not diagnostic
                        else None,
                    )
                    workspace_kwargs["workspace_access"] = access
                    if (
                        not diagnostic
                        and workspace_profile is not None
                        and workspace_limits is not None
                        and staging_pool is not None
                    ):
                        output_bytes = computer_config.capture_output_bytes
                        if output_bytes is None:
                            raise ValueError("Explicit output byte limit required")
                        workspace_kwargs["workspace_executor"] = RootlessPythonExecutor(
                            workspace_profile,
                            owner,
                            workspace_limits,
                            output_bytes,
                            staging_pool=staging_pool,
                        )
            return cast(
                "AgentProtocol",
                agent_factory(
                    main_config=main_config,
                    main_api_key=None,
                    main_api_key_provider=no_key
                    if diagnostic
                    else api._provider_key_handle(
                        main_config.provider,
                        access=key_access,
                        purpose="chat",
                        embedded_api_key=main_config.api_key,
                    ),
                    **(
                        {"diagnostic_read_only": True, "enable_tools": {"safe_mode": True}}
                        if diagnostic
                        else {}
                    ),
                    user_id=scope.principal_id,
                    memory_db_path=str(storage.memory_db),
                    vectors_db_path=str(storage.vectors_db),
                    memory_companion_db_path=str(storage.memory_companion_db),
                    memory_inbox_db_path=str(storage.memory_categories_db),
                    canonical_atoms_db_path=str(storage.canonical_atoms_db),
                    embeddings_provider="openai" if diagnostic else embeddings_settings.provider,
                    embeddings_local_model=embeddings_settings.local_model,
                    embeddings_openai_model=embeddings_settings.openai_model,
                    embeddings_openai_api_key=None,
                    embeddings_openai_api_key_provider=embeddings_key_handle,
                    # Agent-internal tools (TTS/STT/image/web-search/
                    # project embeddings) get bounded handles for
                    # their own provider+purpose instead of resolving
                    # owner keys themselves (ADR-0007 route audit).
                    tool_key_handle_factory=lambda provider, purpose: (
                        no_key
                        if diagnostic
                        else api._provider_key_handle(
                            provider,
                            access=key_access,
                            purpose=purpose,
                        )
                    ),
                    desktop_policy_store=resolved_desktop_policy_store,
                    desktop_run_coordinator=desktop_run_coordinator,
                    **workspace_kwargs,
                ),
            )

        app["agent_provider"] = ScopedAgentProvider(
            factory=_factory,
            credentialless_factory=lambda scope, config, root: _factory(
                scope, config, diagnostic_root=root
            ),
        )
    else:
        # Static mode: the pre-built Agent carries construction-time
        # legacy roots/state, so it is bound to the owner principal.
        # Member/automation borrows are refused explicitly; the scoped
        # factory above is the multi-principal path.
        app["agent_provider"] = ScopedAgentProvider.from_instance(
            agent, principal_id=owner_principal_id
        )
    app["session_store"] = SessionApprovalStore()
    app["idempotency_store"] = IdempotencyStore()
    app["task_run_store"] = task_run_store or TaskRunStore(
        api.PROJECT_ROOT / ".run" / "task_runs.db"
    )
    # E04-T05 slice 3: one WorkspaceProcessRegistry per server process.
    # It is created once here, next to the other durable services, and is
    # handed to every scoped Agent and to RunStopCaller. The registry
    # tolerates several instances on one SQLite file (schema, per-call
    # connections and durable spawn-attempt marker), but the server keeps
    # exactly one and never opens a second one. A failed open degrades to
    # None: the tools then honestly answer workspace_process_registry_unavailable
    # instead of crashing the boot.
    if resolved_effects_disabled:
        resolved_process_registry: WorkspaceProcessRegistry | None = None
    elif process_registry is not None:
        if process_backend is not None:
            raise ValueError("pass process_registry or process_backend, not both")
        resolved_process_registry = process_registry
    else:
        store_path = getattr(app["task_run_store"], "path", None)
        store_dir = (
            Path(store_path).parent
            if isinstance(store_path, (str, Path))
            else api.PROJECT_ROOT / ".run"
        )
        registry_path = store_dir / "processes" / "registry.sqlite3"
        try:
            resolved_process_registry = WorkspaceProcessRegistry(
                registry_path,
                backend=process_backend or UnavailableWorkspaceProcessBackend(),
            )
        except ProcessRegistryError:
            log_event(
                logger,
                logging.WARNING,
                "workspace.process_registry_unavailable",
                "Workspace process registry unavailable",
                component="workspace_process",
                state="unavailable",
                reason_code="process_registry_unavailable",
                exc_info=True,
            )
            resolved_process_registry = None
    app["workspace_process_registry"] = resolved_process_registry
    # Effect journal (E03-T08): separate SQLite file, own
    # user_version from 1 — no migration-number collision with
    # TaskRunStore/ui_storage (C-F1).
    app["bridge_effect_store"] = bridge_effect_store or BridgeEffectStore(
        api.PROJECT_ROOT / ".run" / "bridge_effects.db"
    )
    # One lock for the generation registry and the UI hub, plus the
    # registry's synchronous peek as the hub's snapshot provider:
    # every snapshot (initial/select session, state/status, SSE
    # initial/workflow) then reads active_generation and run_stop
    # in one locked section, with no generation change in between.
    generation_snapshot_lock = asyncio.Lock()
    chat_cancellation_registry = ChatCancellationRegistry(lock=generation_snapshot_lock)
    app["chat_cancellation_registry"] = chat_cancellation_registry
    # No bridge client in the verification boot: STOP/health calls
    # would reach the daemon (and journal effects) from a boot whose
    # whole point is that nothing executes.
    app["run_stop_caller"] = None if resolved_effects_disabled else _build_run_stop_caller(app)
    app["desktop_health_reader"] = (
        None if resolved_effects_disabled else _build_desktop_health_reader(app)
    )
    app["host_processes_reader"] = (
        None if resolved_effects_disabled else _build_host_processes_reader(app)
    )
    app["host_diag_reader"] = None if resolved_effects_disabled else _build_host_diag_reader(app)
    # Read-only browser session/lease projection for target-state;
    # the reader holds no state, live BrowserService instances
    # register their projection in core.browser_service.
    app["browser_state_reader"] = BrowserStateReader()
    app["plan_cancellation_registry"] = PlanCancellationRegistry()
    app["terminal_manager"] = TerminalTool()
    app["embedding_download_manager"] = EmbeddingDownloadManager()
    destructive_reset = (
        os.environ.get("SLAVIK_UI_STORAGE_ALLOW_DESTRUCTIVE_RESET") == "true"
        and not resolved_effects_disabled
    )
    if destructive_reset:
        log_event(
            logger,
            logging.WARNING,
            "server.destructive_reset_enabled",
            "UI session storage destructive reset is ENABLED: an unsupported "
            "schema will discard all stored sessions instead of failing the start",
            component="ui_session_storage",
            state="enabled",
            reason_code="destructive_reset",
        )
    resolved_ui_storage = ui_storage or SQLiteUISessionStorage(
        api.PROJECT_ROOT / ".run" / "ui_sessions.db",
        allow_destructive_reset=destructive_reset,
    )
    provider = cast(ScopedAgentProvider[AgentProtocol], app["agent_provider"])
    approval_store = cast(SessionApprovalStore, app["session_store"])
    terminal_manager = cast(TerminalTool, app["terminal_manager"])

    def _default_session_model() -> tuple[str, str] | None:
        config = runtime_model_state.peek_global_main()
        return (config.provider, config.model) if config is not None else None

    def _on_session_pruned(principal_id: str, session_id: str) -> None:
        # One drop point for every session incarnation end: explicit
        # delete, TTL/capacity prune, import replace/merge-overwrite.
        # Every per-session in-memory store is cleared here, in the
        # same lock section that drops the session, so a session
        # recreated or imported under the same id never inherits the
        # previous incarnation's approvals (import sanitization
        # would be bypassed), model override, terminal or agent.
        # A queued or in-flight generation belongs to the old incarnation.
        # This callback holds the shared hub/registry lock, so the successor
        # cannot inherit an uncancelled worker. In particular a queued manual
        # Desktop command checks this token before dispatch.
        chat_cancellation_registry.cancel_manual_terminal_now(session_id)
        scope = AgentScope(principal_id=principal_id, session_id=session_id)
        provider.schedule_release(scope)
        # Паузы canonical plan loop хранятся отдельно от Agent: без
        # очистки store накапливал бы недоступное состояние при удалении
        # и автоматическом вытеснении сессий.
        plan_loop_checkpoints.clear_session(session_id)
        approval_store.clear_session_now(scope)
        runtime_model_state.drop_session_now(session_id)
        terminal_manager.schedule_delete_session(session_id)

    app["ui_hub"] = UIHub(
        storage=resolved_ui_storage,
        default_model_getter=_default_session_model,
        workspace_root_policy=_workspace_root_policy,
        workspace_target_root_policy=_workspace_target_root_policy,
        legacy_principal_id=owner_principal_id,
        legacy_principal_aliases=_legacy_owner_principal_aliases(),
        on_session_pruned=_on_session_pruned,
        read_only=resolved_effects_disabled,
        lock=generation_snapshot_lock,
        active_generation_provider=chat_cancellation_registry.snapshot_now,
    )

    async def _load_session_model(session_id: str) -> ModelConfig | None:
        hub = cast(UIHub, app["ui_hub"])
        state = await hub.get_session_model_and_options(session_id)
        if state is None:
            return None
        selected, options = state
        default = await runtime_model_state.get_global_main()
        if selected is None:
            # Options without a selected model still apply to the
            # default route generation would take.
            if default is not None and options is not None:
                return apply_route_options(default, options)
            return None
        return config_for_route_identity(
            provider=selected["provider"],
            model=selected["model"],
            configured=default,
            build_config=api._build_model_config,
            options=options,
        )

    app["runtime_model_resolver"] = RuntimeModelResolver(
        runtime_model_state, load_session_model=_load_session_model
    )
    app.on_cleanup.append(_close_plan_executions)
    app.on_cleanup.append(_close_chat_generations)
    app.on_cleanup.append(_close_terminal_manager)
    app.on_cleanup.append(_close_embedding_downloads)
    app.on_cleanup.append(_close_agent_provider)
    if chatgpt_plan is not None:

        async def _close_chatgpt_plan(app: web.Application) -> None:
            plan = cast(ChatGPTPlan, app["chatgpt_plan"])
            await asyncio.to_thread(plan.close)

        app.on_cleanup.append(_close_chatgpt_plan)
    if workspace_pool is not None:

        async def _close_workspace_pool(_app: web.Application) -> None:
            workspace_pool.close()

        app.on_cleanup.append(_close_workspace_pool)
    if staging_pool is not None:

        async def _close_staging_pool(_app: web.Application) -> None:
            staging_pool.close()

        app.on_cleanup.append(_close_staging_pool)
    dist_path = api.PROJECT_ROOT / "ui" / "dist"
    app["ui_dist_path"] = dist_path
    from server.http.routes import register_routes

    register_routes(app)
    assets_path = dist_path / "assets"
    if assets_path.exists():
        app.router.add_static("/ui/assets/", assets_path)
    else:
        log_event(
            logger,
            logging.WARNING,
            "ui.assets_missing",
            "UI assets directory missing; skipping static assets",
            component="ui",
            state="unavailable",
        )
    return app


def _refuse_incomplete_restore() -> None:
    """Boot must not serve a partially restored state (E08).

    A crashed restore leaves ``.run/.restore-in-progress`` and/or a
    ``.restore-staging-*`` directory; starting on that mixed state
    would create fresh journals next to restored approvals/effects.
    The operator rolls back with
    ``make restore-state-rollback CONFIRM=ROLLBACK-RESTORE`` first.
    """
    root = api.PROJECT_ROOT
    # Detection scans the whole root (a staging leftover past any
    # cap must still refuse boot), but the refusal message names
    # only the first few artifacts plus a count: a root planted
    # with thousands of staging names must not turn the boot error
    # into an unbounded string.
    named: list[str] = []
    total = 0
    if (root / ".run" / ".restore-in-progress").exists():
        named.append(".run/.restore-in-progress")
        total += 1
    if root.is_dir():
        for child in root.iterdir():
            if child.name.startswith(".restore-staging-"):
                total += 1
                if len(named) < 20:
                    named.append(child.name)
    if total:
        suffix = f" (+{total - len(named)} more)" if total > len(named) else ""
        raise RuntimeError(
            "incomplete state restore detected ("
            + ", ".join(sorted(named))
            + suffix
            + "); refusing to start on partially restored state -- "
            "roll back with make restore-state-rollback "
            "CONFIRM=ROLLBACK-RESTORE"
        )


@contextmanager
def _state_operation_shared_lock() -> Iterator[None]:
    """Serialize server lifetime against backup/restore/clean-state.

    State operations hold ``.state-operation.lock`` exclusively; the
    server holds it shared for its whole lifetime. Without this, a
    server starting while task_runs.db does not exist yet could create
    and lease the DB inside a running state operation.
    """
    lock_path = api.PROJECT_ROOT / ".state-operation.lock"
    fd = os.open(
        lock_path,
        os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "a state operation (backup/restore/clean/clean-runtime-state) "
                "is running; refusing to start the server"
            ) from exc
        yield
    finally:
        os.close(fd)


def run_server(config: HttpServerConfig) -> None:
    install_structured_logging()
    _load_project_dotenv()
    # Strict parse before the state lock / any store opens: an
    # invalid value is a boot refusal, not a silent normal boot.
    effects_disabled = resolve_effects_disabled()
    with _state_operation_shared_lock():
        _refuse_incomplete_restore()
        _run_server_locked(config, effects_disabled=effects_disabled)


def _run_server_locked(config: HttpServerConfig, *, effects_disabled: bool) -> None:
    # .env is loaded by run_server before the strict effects parse.
    auth_config = ensure_http_auth_boot_config(host=config.host)
    path = api.PROJECT_ROOT / ".run" / "task_runs.db"
    with (
        open_task_run_server(
            path, mark_unfinished_for_recovery=not effects_disabled
        ) as task_run_store,
        ThreadPoolExecutor() as workers,
        closing(asyncio.new_event_loop()) as loop,
    ):
        loop.set_default_executor(workers)
        app = create_app(
            max_request_bytes=config.max_request_bytes,
            auth_config=auth_config,
            task_run_store=task_run_store,
            effects_disabled=effects_disabled,
        )
        # aiohttp closes the loop without joining running to_thread calls.
        # The executor context drains them before the DB lease is released.
        web.run_app(
            app,
            host=config.host,
            port=config.port,
            shutdown_timeout=8.0,
            loop=loop,
        )


def main() -> None:
    install_structured_logging()
    log_event(logger, logging.INFO, "server.starting", "Starting SlavikAI HTTP server")
    _load_project_dotenv()
    config = resolve_http_server_config()
    run_server(config)
