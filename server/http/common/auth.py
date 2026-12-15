from __future__ import annotations

import hashlib
import hmac
import logging
import os
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from aiohttp import web

from config.http_server_config import HttpAuthConfig
from server.http.common.key_delegation import KeyAccessContext, ProviderKeyDelegation
from server.http.common.request_identity import (
    CloudflareAccessTokenError,
    CloudflareAccessVerifier,
    IdentityRole,
    RequestIdentity,
)
from server.http.common.responses import error_response
from server.metrics import increment_metric
from server.observability import log_event
from server.ui_hub import SessionCapacityError
from shared.identity import normalize_email, principal_id_for_email

if TYPE_CHECKING:
    from server.ui_hub import UIHub

AUTH_PUBLIC_PATHS: frozenset[str] = frozenset(
    {"/ui/api/auth/status", "/ui/api/auth/login", "/ui/api/auth/logout"}
)
UI_AUTH_COOKIE = "slavik_ui_auth"
_UI_AUTH_COOKIE_CONTEXT = b"slavik-ui-auth-v1"


def _extract_ui_session_id(request: web.Request) -> str | None:
    header_value = request.headers.get("X-Slavik-Session", "").strip()
    if header_value:
        return header_value
    match_value = (
        request.match_info.get("session_id", "")
        or request.match_info.get("thread_id", "")
        or request.match_info.get("workspace_session_id", "")
    ).strip()
    if match_value:
        return match_value
    query_value = request.query.get("session_id", "").strip()
    if query_value:
        return query_value
    return None


def _extract_bearer_token(request: web.Request) -> str | None:
    auth_header = request.headers.get("Authorization", "").strip()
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
    presented_cookie = request.cookies.get(UI_AUTH_COOKIE, "").strip()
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
        token = request.headers.get("Cf-Access-Jwt-Assertion", "").strip()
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
    presented_cookie = request.cookies.get(UI_AUTH_COOKIE, "").strip()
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


@web.middleware
async def auth_gate_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    is_ui_api = request.path.startswith("/ui/api/")
    is_automation_api = request.path.startswith(("/v1/", "/slavik/"))
    if not is_ui_api and not is_automation_api:
        return await handler(request)
    auth_config: HttpAuthConfig = request.app["auth_config"]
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
    delegations_raw = request.app.get("provider_key_delegations", ())
    delegations = tuple(
        grant for grant in delegations_raw if isinstance(grant, ProviderKeyDelegation)
    )
    auth_config = request.app.get("auth_config")
    return KeyAccessContext(
        principal_id=_request_principal_id(request) or "",
        # No auth config means no provable owner principal: fail
        # closed rather than guess one.
        owner_principal_id=(_owner_principal_id(auth_config) if auth_config is not None else ""),
        delegations=delegations,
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
        session_id = await hub.get_or_create_session(
            _extract_ui_session_id(request),
            principal_id=principal_id,
        )
    except PermissionError:
        return None, _session_not_found_response()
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
