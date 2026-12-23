from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import os
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from aiohttp import web
from yarl import URL

from config.http_server_config import HttpAuthConfig
from server.http.common.key_delegation import KeyAccessContext
from server.http.common.query_params import single_query_value
from server.http.common.request_identity import (
    CloudflareAccessTokenError,
    CloudflareAccessVerifier,
    IdentityRole,
    RequestIdentity,
)
from server.http.common.responses import error_response
from server.http.common.singleton_headers import (
    AmbiguousHeaderError,
    single_cookie_value,
    single_header,
)
from server.metrics import increment_metric
from server.observability import log_event
from server.ui_hub import MAX_SESSION_ID_LENGTH, SessionCapacityError, SessionIdTooLongError
from shared.identity import normalize_email, principal_id_for_email

if TYPE_CHECKING:
    from server.ui_hub import UIHub

AUTH_PUBLIC_PATHS: frozenset[str] = frozenset(
    {"/ui/api/auth/status", "/ui/api/auth/login", "/ui/api/auth/logout"}
)
UI_AUTH_COOKIE = "slavik_ui_auth"
_UI_AUTH_COOKIE_CONTEXT = b"slavik-ui-auth-v1"


def _single_session_header(request: web.Request) -> str:
    """The one ``X-Slavik-Session`` value, ``""`` when absent.

    A duplicated header is ambiguous even when both occurrences
    agree (same rule as a duplicated query parameter): aiohttp's
    ``headers.get`` would silently first-wins it.
    """
    try:
        value = single_header(request, "X-Slavik-Session")
    except AmbiguousHeaderError as exc:
        raise ValueError("ambiguous session binding") from exc
    return value.strip() if value else ""


def _extract_ui_session_id(request: web.Request) -> str | None:
    """The one session this request names, ``None`` when it names none.

    Ambiguity raises ``ValueError`` instead of collapsing to
    ``None``: downstream ``None`` is the command to create and
    persist a new session, so a duplicated ``session_id`` (or
    header/path/query naming different sessions) must refuse
    before that side effect, not silently create one (DOT P2 on
    #516).  Sources that agree are one binding.
    """
    declared = {
        value
        for value in (
            _single_session_header(request),
            request.match_info.get("session_id", "").strip(),
            request.match_info.get("thread_id", "").strip(),
            request.match_info.get("workspace_session_id", "").strip(),
            (single_query_value(request.query, "session_id") or "").strip(),
        )
        if value
    }
    if len(declared) > 1:
        raise ValueError("ambiguous session binding")
    return next(iter(declared), None)


def _extract_bearer_token(request: web.Request) -> str | None:
    try:
        # A duplicated credential is ambiguous, not first-wins: it
        # authenticates nothing and grants no CSRF exemption.
        auth_header = (single_header(request, "Authorization") or "").strip()
    except AmbiguousHeaderError:
        return None
    if not auth_header:
        return None
    parts = auth_header.split(" ", 1)
    if len(parts) != 2:
        return None
    scheme, token = parts
    if scheme.lower() != "bearer":
        return None
    normalized = token.strip()
    return normalized or None


def _principal_id_from_token(token: str) -> str:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return f"principal_{digest[:16]}"


def _candidate_tokens(auth_config: HttpAuthConfig) -> list[str]:
    tokens: list[str] = []
    if auth_config.api_token:
        tokens.append(auth_config.api_token)
    admin_token = os.environ.get("SLAVIK_ADMIN_TOKEN", "").strip()
    if admin_token:
        tokens.append(admin_token)
    return tokens


def _ui_auth_cookie_value(token: str) -> str:
    return hmac.new(token.encode("utf-8"), _UI_AUTH_COOKIE_CONTEXT, hashlib.sha256).hexdigest()


def _principal_id_for_presented_token(
    presented_token: str,
    auth_config: HttpAuthConfig,
) -> str | None:
    for token in _candidate_tokens(auth_config):
        if hmac.compare_digest(presented_token, token):
            return _principal_id_from_token(token)
    return None


def _principal_id_for_ui_cookie(
    presented_cookie: str,
    auth_config: HttpAuthConfig,
) -> str | None:
    for token in _candidate_tokens(auth_config):
        if hmac.compare_digest(presented_cookie, _ui_auth_cookie_value(token)):
            return _principal_id_from_token(token)
    return None


def _resolve_request_principal_id(
    request: web.Request,
    auth_config: HttpAuthConfig,
) -> str | None:
    if auth_config.allow_unauth_local:
        return "local_unauth"
    presented_cookie = single_cookie_value(request, UI_AUTH_COOKIE)
    if presented_cookie:
        return _principal_id_for_ui_cookie(presented_cookie, auth_config)
    return None


def _owner_principal_id(auth_config: HttpAuthConfig) -> str:
    if auth_config.allow_unauth_local:
        return "local_unauth"
    if auth_config.browser_auth_mode == "cloudflare":
        return principal_id_for_email(auth_config.owner_email)
    if auth_config.api_token:
        return _principal_id_from_token(auth_config.api_token)
    return "local_unauth"


def _legacy_owner_principal_aliases() -> frozenset[str]:
    """Legacy browser principal'ы, допустимые для одноразовой миграции к owner.

    Bearer/token principal'ы намеренно исключены: тот же token-derived principal
    обслуживает живые /v1 automation sessions, поэтому авто-миграция передала бы
    automation state владельцу и смешала browser и /v1 lanes. Token-era browser
    данные при необходимости мигрируются явно через SLAVIK_LEGACY_OWNER_PRINCIPAL_ALIASES.
    """
    aliases = {"legacy", "local_unauth"}
    explicit_raw = os.environ.get("SLAVIK_LEGACY_OWNER_PRINCIPAL_ALIASES", "").strip()
    for alias in explicit_raw.split(","):
        alias = alias.strip()
        if alias:
            aliases.add(alias)
    return frozenset(aliases)


def _automation_principal_id(auth_config: HttpAuthConfig) -> str:
    if auth_config.allow_unauth_local:
        return "local_unauth"
    if auth_config.api_token:
        return _principal_id_from_token(auth_config.api_token)
    raise RuntimeError("Automation principal is unavailable")


async def _resolve_ui_request_identity(
    request: web.Request,
    auth_config: HttpAuthConfig,
) -> RequestIdentity | None:
    if auth_config.allow_unauth_local:
        return RequestIdentity(
            principal_id="local_unauth",
            role="owner",
            auth_method="local",
        )
    if auth_config.browser_auth_mode == "cloudflare":
        try:
            token = (single_header(request, "Cf-Access-Jwt-Assertion") or "").strip()
        except AmbiguousHeaderError:
            token = ""
        if not token:
            return None
        verifier: CloudflareAccessVerifier = request.app["cloudflare_access_verifier"]
        try:
            claims = await verifier.verify(token)
        except CloudflareAccessTokenError:
            increment_metric("auth_denials_total", reason="assertion_rejected")
            log_event(
                logging.getLogger("SlavikAI.HttpAPI"),
                logging.WARNING,
                "auth.assertion_rejected",
                "Cloudflare Access assertion rejected",
                component="auth",
                reason_code="assertion_rejected",
            )
            return None
        except Exception:  # noqa: BLE001
            increment_metric("auth_denials_total", reason="verification_failed")
            log_event(
                logging.getLogger("SlavikAI.HttpAPI"),
                logging.ERROR,
                "auth.verification_failed",
                "Cloudflare Access verification failed closed",
                component="auth",
                reason_code="verification_failed",
                exc_info=True,
            )
            return None
        owner_email = normalize_email(auth_config.owner_email)
        role: IdentityRole = "owner" if claims.email == owner_email else "member"
        return RequestIdentity(
            principal_id=principal_id_for_email(claims.email),
            email=claims.email,
            role=role,
            auth_method="cloudflare_access",
        )
    presented_cookie = single_cookie_value(request, UI_AUTH_COOKIE)
    if presented_cookie:
        principal_id = _principal_id_for_ui_cookie(presented_cookie, auth_config)
        if principal_id is not None:
            return RequestIdentity(
                principal_id=principal_id,
                role="owner",
                auth_method="cookie",
            )
    return None


def _resolve_automation_request_identity(
    request: web.Request,
    auth_config: HttpAuthConfig,
) -> RequestIdentity | None:
    if auth_config.allow_unauth_local:
        return RequestIdentity(
            principal_id="local_unauth",
            role="automation",
            auth_method="local",
        )
    presented_token = _extract_bearer_token(request)
    if presented_token is None:
        return None
    principal_id = _principal_id_for_presented_token(presented_token, auth_config)
    if principal_id is None:
        return None
    return RequestIdentity(
        principal_id=principal_id,
        role="automation",
        auth_method="bearer",
    )


_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# Fetch-metadata values that attest the request did not come from this
# origin.  "same-site" (a sibling subdomain) is not same-origin: no
# legitimate cross-origin browser client exists for these surfaces
# (the UI is served by this app and no CORS is offered), so both are
# refused rather than only "cross-site".
_FOREIGN_FETCH_SITES: frozenset[str] = frozenset({"cross-site", "same-site"})


def _is_same_origin(origin_raw: str, host: str) -> bool:
    """True only for an exact serialized origin of this authority.

    The browser sets ``Origin`` itself, so a foreign page cannot forge
    a matching value; anything that is not exactly
    ``scheme://authority`` for the request ``Host`` (opaque ``null``,
    paths, userinfo, comma-joined duplicates, other schemes) fails.
    Authority alone is not an origin, so the scheme is checked too:
    ``https`` for any authority (a plaintext page cannot forge an
    https origin, and the public deployment is https at the edge
    while the app itself may see http behind the proxy), ``http``
    only for loopback authorities (the documented local deployment).
    A plaintext origin on a public authority is a different origin
    from the https service and is refused, matching the stricter
    chatgpt-plan origin check; plaintext LAN-hostname UI access is
    not a documented deployment and its mutations are refused.
    """
    try:
        origin = URL(origin_raw)
    except ValueError:
        return False
    if origin.raw_authority is None or origin.scheme not in {"https", "http"}:
        # A scheme-less Origin (``//host``) parses with an authority
        # but is not an absolute URL: ``origin.origin()`` below would
        # raise ValueError and turn a malformed header into a 500
        # instead of the typed refusal.  Only http/https origins can
        # ever attest same-origin here.
        return False
    # An explicit default port is the same authority: browsers omit
    # it from Origin, but a proxy may keep it in Host (or operator
    # tooling in Origin), and refusing that spelling would reject
    # legitimate same-origin mutations.  Only the scheme default is
    # canonicalized away, once, on both sides; a non-default port
    # must still match exactly.
    default_port = {"https": ":443", "http": ":80"}.get(origin.scheme)

    def canonical(authority: str) -> str:
        folded = authority.casefold()
        if default_port is not None and folded.endswith(default_port):
            return folded[: -len(default_port)]
        return folded

    if canonical(origin.raw_authority) != canonical(host):
        return False
    try:
        serialized = str(origin.origin())
    except ValueError:
        return False
    if origin_raw != serialized and not (
        default_port is not None
        and origin.explicit_port is not None
        and f":{origin.explicit_port}" == default_port
        and origin_raw == f"{origin.scheme}://{origin.raw_authority}"
    ):
        return False
    if origin.scheme == "https":
        return True
    return origin.scheme == "http" and origin.host in {"127.0.0.1", "localhost", "::1"}


def _has_bearer_header(request: web.Request) -> bool:
    """True when the request carries a Bearer ``Authorization`` header.

    Presence -- not the absence of ``Origin`` -- is the exemption
    proof: a cross-site page cannot attach a custom ``Authorization``
    header without a CORS preflight this server never grants, and a
    form cannot set it at all, so such a request is not an ambient
    browser request.  Whether the token is valid is the auth gate's
    decision (401), not the CSRF guard's; under the local bypass a
    garbage token gains nothing a local process does not already have.
    """
    return _extract_bearer_token(request) is not None


def _cross_site_refusal(request: web.Request, *, guard_reads: bool) -> web.Response | None:
    """Refuse cross-site requests to ambient-auth APIs (CSRF contract).

    These surfaces authenticate by ambient browser state (Cloudflare
    Access cookie exchanged for a JWT at the edge, the UI auth cookie)
    or, under the loopback local bypass, by no credential at all; the
    bypass also admits the automation surfaces.  Without this check a
    foreign page in the owner browser could POST mutations here (form
    or no-cors fetch with a ``text/plain`` JSON body, which handlers
    parse regardless of content type) and trigger effectful UI reads
    with an ``img``/``script`` tag.

    Mutations therefore require positive same-origin attestation --
    a same-origin ``Origin`` or ``Sec-Fetch-Site: same-origin`` --
    unless the request carries a Bearer ``Authorization`` header,
    which a cross-site page cannot attach (see
    ``_has_bearer_header``).  Absence of ``Origin`` is not treated as
    proof of a non-browser client: cookie/local-bypass mutations
    without attestation are refused, and operator tooling
    on the UI lane must send ``Origin`` like the browser does.
    Browser-attested foreign requests (``Sec-Fetch-Site``
    cross-site/same-site, or a foreign ``Origin``) are refused even
    with a Bearer token, and UI reads are refused on foreign
    attestation.  DNS rebinding -- the foreign name itself resolves
    to this server and both headers attest same-origin -- is the
    Host authority check in ``_rebinding_refusal``, not this guard.
    """
    mutating = request.method in _MUTATING_METHODS
    if not mutating and not guard_reads:
        return None
    try:
        fetch_site = single_header(request, "Sec-Fetch-Site")
        origin_raw = single_header(request, "Origin")
        # request.host is first-wins over a duplicated Host, so
        # the authority itself is ambiguous attestation too.
        single_header(request, "Host")
        ambiguous = False
    except AmbiguousHeaderError:
        # A duplicated attestation attests nothing, whichever
        # value came first.
        fetch_site = None
        origin_raw = None
        ambiguous = True
    foreign = (
        ambiguous
        or fetch_site in _FOREIGN_FETCH_SITES
        or (origin_raw is not None and not _is_same_origin(origin_raw, request.host))
    )
    if mutating and not foreign:
        attested = fetch_site == "same-origin" or (
            origin_raw is not None and _is_same_origin(origin_raw, request.host)
        )
        foreign = not attested and not _has_bearer_header(request)
    if not foreign:
        return None
    increment_metric("auth_denials_total", reason="invalid_origin")
    return error_response(
        status=403,
        message="Cross-site request refused.",
        error_type="invalid_request_error",
        code="invalid_origin",
    )


def _is_loopback_authority(authority: str) -> bool:
    """True only for a loopback ``Host`` authority, fail-closed.

    ``localhost`` (one trailing root dot tolerated, as browsers send
    it), 127.0.0.0/8 and ``::1`` -- including the IPv4-mapped
    spelling a browser normalizes to -- qualify, with or without a
    numeric port.  Everything else is not loopback: other names are
    never resolved (a DNS answer is not proof, and under rebinding
    it is the attack), non-canonical address spellings a browser
    would have normalized away (``127.1``, hex/octal forms) do not
    qualify, and userinfo, percent-encoding, a bare unbracketed
    IPv6 literal or a non-numeric port make the authority invalid
    rather than loopback.
    """
    host = authority.strip()
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return False
        name, rest = host[1:end], host[end + 1 :]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    else:
        name, sep, port = host.rpartition(":")
        if sep:
            if not port.isdigit():
                return False
        else:
            name = host
        if ":" in name:
            return False
    name = name.casefold().removesuffix(".")
    if name == "localhost":
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    mapped = getattr(address, "ipv4_mapped", None)
    return mapped is not None and mapped.is_loopback


def _rebinding_refusal(request: web.Request, auth_config: HttpAuthConfig) -> web.Response | None:
    """Refuse a foreign ``Host`` authority under the local bypass.

    The bypass grants owner identity with no credential and boot
    already accepts it only on a provably loopback bind, so the
    only legitimate authority in this mode is loopback.  A foreign
    name that resolves to this server (DNS rebinding) attests
    same-origin in both ``Origin`` and ``Sec-Fetch-Site``, which is
    why the CSRF guard cannot see it; the authority itself is the
    evidence.  A missing or duplicated ``Host`` attests nothing and
    is refused the same way.  ``X-Forwarded-Host`` is never
    consulted: it is client-presented and this mode has no proxy.

    Scoped to the bypass on purpose: the Cloudflare deployment's
    public hostname is not in config, and there the Access JWT
    audience and the host-only cookie bind the request instead.
    """
    if not auth_config.allow_unauth_local:
        return None
    try:
        host = single_header(request, "Host")
    except AmbiguousHeaderError:
        host = None
    if host is not None and _is_loopback_authority(host):
        return None
    increment_metric("auth_denials_total", reason="invalid_host")
    return error_response(
        status=403,
        message="Request host is not a loopback authority.",
        error_type="invalid_request_error",
        code="invalid_host",
    )


@web.middleware
async def auth_gate_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    is_ui_api = request.path.startswith("/ui/api/")
    is_automation_api = request.path.startswith(("/v1/", "/slavik/"))
    if not is_ui_api and not is_automation_api:
        return await handler(request)
    # Before identity and before the public auth paths: login/logout
    # are mutations too, and a cross-site request must not reach any
    # handler on ambient credentials.  UI reads are guarded as well
    # (effectful GET surfaces); automation reads require a Bearer
    # header a cross-site page cannot attach, so only their mutations
    # (ambient under the local bypass) are guarded.
    auth_config: HttpAuthConfig = request.app["auth_config"]
    refusal = _rebinding_refusal(request, auth_config)
    if refusal is not None:
        return refusal
    refusal = _cross_site_refusal(request, guard_reads=is_ui_api)
    if refusal is not None:
        return refusal
    if is_ui_api and auth_config.browser_auth_mode == "token" and request.path in AUTH_PUBLIC_PATHS:
        return await handler(request)
    identity = (
        await _resolve_ui_request_identity(request, auth_config)
        if is_ui_api
        else _resolve_automation_request_identity(request, auth_config)
    )
    if identity is not None:
        request["request_identity"] = identity
        request["principal_id"] = identity.principal_id
        return await handler(request)
    if request.path == "/ui/api/settings":
        # E08 log contract: stable codes only. The settings snapshot,
        # request path and remote address stay out of the log stream.
        logger_raw = request.app.get("http_api_logger")
        logger = (
            logger_raw
            if isinstance(logger_raw, logging.Logger)
            else logging.getLogger("SlavikAI.HttpAPI")
        )
        log_event(
            logger,
            logging.WARNING,
            "auth.access_denied",
            "Unauthorized settings access denied",
            component="auth",
            reason_code="unauthorized",
        )
    increment_metric("auth_denials_total", reason="unauthorized")
    return error_response(
        status=401,
        message="Unauthorized.",
        error_type="invalid_request_error",
        code="unauthorized",
    )


def _request_principal_id(request: web.Request) -> str | None:
    principal_raw = request.get("principal_id")
    if not isinstance(principal_raw, str):
        return None
    normalized = principal_raw.strip()
    return normalized or None


def _key_access_for_request(request: web.Request) -> KeyAccessContext:
    """Provider-key access context for this request's principal.

    Delegations come from the application seam
    (``app["provider_key_delegations"]``, empty by default): without an
    explicit grant a non-owner principal fails closed at the resolver
    (ADR-0007). A missing principal is never the owner.
    """
    app = request.app
    auth_config = app.get("auth_config")
    return KeyAccessContext(
        principal_id=_request_principal_id(request) or "",
        # No auth config means no provable owner principal: fail
        # closed rather than guess one.
        owner_principal_id=(_owner_principal_id(auth_config) if auth_config is not None else ""),
        # Read live: a credential handle built from this context must
        # observe revocation, not the grant set at request time.
        delegations=lambda: app.get("provider_key_delegations", ()),
    )


def _request_identity(request: web.Request) -> RequestIdentity | None:
    identity = request.get("request_identity")
    return identity if isinstance(identity, RequestIdentity) else None


def _require_owner(request: web.Request) -> web.Response | None:
    identity = _request_identity(request)
    if identity is not None and identity.role == "owner":
        return None
    increment_metric(
        "auth_denials_total",
        reason="unauthorized" if identity is None else "owner_required",
    )
    return error_response(
        status=403,
        message="Owner access required.",
        error_type="invalid_request_error",
        code="owner_required",
    )


def _require_verified_owner(
    request: web.Request,
) -> tuple[RequestIdentity | None, web.Response | None]:
    """Owner with a verified identity, or the denial response.

    The diagnostics/metrics boundary: the local bypass carries the
    owner role elsewhere but is not a verified identity, so it does
    not unlock these surfaces; the Bearer automation lane never
    reaches them (the middleware resolves browser identity only).
    """
    identity = _request_identity(request)
    if identity is None:
        increment_metric("auth_denials_total", reason="unauthorized")
        return None, error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    owner_error = _require_owner(request)
    if owner_error is not None:
        return None, owner_error
    if identity.auth_method == "local":
        increment_metric("auth_denials_total", reason="verified_identity_required")
        return None, error_response(
            status=403,
            message="Verified identity required.",
            error_type="invalid_request_error",
            code="verified_identity_required",
        )
    return identity, None


def _is_admin_bearer(request: web.Request) -> bool:
    """True when the presented Bearer is the configured admin token."""
    admin_token = os.environ.get("SLAVIK_ADMIN_TOKEN", "").strip()
    if not admin_token:
        return False
    presented_token = _extract_bearer_token(request)
    return presented_token is not None and hmac.compare_digest(presented_token, admin_token)


def _require_admin_bearer(request: web.Request) -> web.Response | None:
    admin_token = os.environ.get("SLAVIK_ADMIN_TOKEN", "").strip()
    if not admin_token:
        return error_response(
            status=503,
            message="Admin token is not configured.",
            error_type="configuration_error",
            code="admin_token_not_configured",
        )
    presented_token = _extract_bearer_token(request)
    if presented_token is None or not hmac.compare_digest(presented_token, admin_token):
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    return None


def _session_capacity_response() -> web.Response:
    return error_response(
        status=503,
        message="Session capacity exceeded.",
        error_type="configuration_error",
        code="session_capacity_exceeded",
    )


def _session_not_found_response() -> web.Response:
    """Explicit refusal that does not oracle session existence.

    A session owned by another principal and a session that does not
    exist are indistinguishable to the caller: both are
    ``404 session_not_found``. The refusal stays explicit (typed
    error, not an empty result) per the principal-isolation
    acceptance, it just carries no existence signal.
    """
    return error_response(
        status=404,
        message="Session not found.",
        error_type="invalid_request_error",
        code="session_not_found",
    )


# Legacy alias for call sites not yet renamed; same anti-oracle shape.
_session_forbidden_response = _session_not_found_response


async def _resolve_ui_session_id_for_principal(
    request: web.Request,
    hub: UIHub,
) -> tuple[str | None, web.Response | None]:
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return (
            None,
            error_response(
                status=401,
                message="Unauthorized.",
                error_type="invalid_request_error",
                code="unauthorized",
            ),
        )
    try:
        requested_session_id = _extract_ui_session_id(request)
    except ValueError:
        # Refuse before get_or_create_session: an ambiguous binding
        # is not an absent one and must not create a session.
        return (
            None,
            error_response(
                status=400,
                message="Все переданные session_id должны совпадать.",
                error_type="invalid_request_error",
                code="session_scope_mismatch",
            ),
        )
    try:
        session_id = await hub.get_or_create_session(
            requested_session_id,
            principal_id=principal_id,
        )
    except PermissionError:
        return None, _session_not_found_response()
    except SessionIdTooLongError:
        return (
            None,
            error_response(
                status=400,
                message=f"session_id должен быть не длиннее {MAX_SESSION_ID_LENGTH} символов.",
                error_type="invalid_request_error",
                code="session_id_too_long",
            ),
        )
    except SessionCapacityError:
        # Global budget reached: refuse the new session explicitly
        # instead of evicting another principal's sessions.
        return None, _session_capacity_response()
    return session_id, None


async def _ensure_session_owned(
    request: web.Request,
    hub: UIHub,
    session_id: str,
) -> web.Response | None:
    principal_id = _request_principal_id(request)
    if principal_id is None:
        return error_response(
            status=401,
            message="Unauthorized.",
            error_type="invalid_request_error",
            code="unauthorized",
        )
    access = await hub.get_session_access(session_id, principal_id)
    if access == "owned":
        return None
    # "missing" and "forbidden" (another principal's session) get the
    # same refusal: no existence oracle between principals.
    return _session_not_found_response()
