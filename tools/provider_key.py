"""Bounded provider-key handles for agent-internal tools (ADR-0007).

A scoped (per-principal) Agent is constructed with credential handles
issued by the application-level key-delegation resolver: each handle
re-resolves and re-gates the owner key on every provider request, so
a member/automation principal without an explicit grant is refused
before egress and expiry/revocation stops the next request. Tools
that receive a handle must use it exclusively — never refill the key
from the process environment, saved settings, or a constructor
override, which would silently spend the owner's key.

Direct/local construction without a handle keeps the legacy
self-resolving behaviour (the owner running their own process).

The refusal exception lives in the server layer; tools match it by
its stable ``code`` instead of importing server code, and surface it
as a typed :class:`ToolResult` failure. The error carries no secret,
principal id, or key-presence signal.
"""

from __future__ import annotations

from collections.abc import Callable

from shared.models import JSONValue, ToolResult

DELEGATION_REQUIRED_CODE = "provider_key_delegation_required"


def delegation_refusal(exc: BaseException) -> ToolResult | None:
    """Typed tool failure for a key-delegation refusal, else None."""
    if getattr(exc, "code", None) != DELEGATION_REQUIRED_CODE:
        return None
    meta: dict[str, JSONValue] = {"code": DELEGATION_REQUIRED_CODE}
    provider = getattr(exc, "provider", None)
    purpose = getattr(exc, "purpose", None)
    if isinstance(provider, str) and provider:
        meta["provider"] = provider
    if isinstance(purpose, str) and purpose:
        meta["purpose"] = purpose
    return ToolResult.failure(str(exc), meta)


def resolve_tool_api_key(
    handle: Callable[[], str | None] | None,
    legacy_resolver: Callable[[], str | None],
) -> tuple[str | None, ToolResult | None]:
    """Resolve one provider key for one tool request.

    With a bounded handle the handle is the only source and a
    delegation refusal is returned as a typed failure. Without one
    the legacy resolver runs (direct/local owner use only).
    """
    if handle is None:
        return legacy_resolver(), None
    try:
        return handle(), None
    except PermissionError as exc:
        refusal = delegation_refusal(exc)
        if refusal is None:
            raise
        return None, refusal
