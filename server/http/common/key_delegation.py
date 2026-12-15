"""Principal-bound provider key access (ADR-0007).

A provider key configured for the owner (saved in Settings, embedded in
the persisted model config, or present in the process environment) may
be used by the owner principal only. A member or automation principal
gets the key solely through an explicit, bounded delegation grant that
names the principal, the provider, the purpose, the issuing owner, and
an expiry; a revoked or expired grant grants nothing. There is no
wildcard provider or purpose: a grant for chat on one provider does
not authorize catalog, embeddings, STT/TTS, image generation,
web search, or another provider.

This module is the enforcement seam, not the delegation authority:
grant storage, issuance/revocation UI, usage-limit counting, and audit
records are separate Owner/TD decisions (ADR-0007 leaves the storage
and handle protocol open). Until that authority exists the application
is constructed with no grants, so every non-owner use fails closed
with :class:`ProviderKeyDelegationRequired` instead of silently
spending the owner's key. A grant carrying ``max_requests`` is
rejected outright: no counting authority exists yet, and accepting a
limit the seam cannot enforce would silently widen the grant.

Errors never carry the secret, the principal id, or whether a key is
configured for a credential-backed provider.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

KeyPurpose = Literal[
    "chat", "catalog", "embeddings", "stt", "tts", "qualification", "image", "web_search"
]


class ProviderKeyDelegationRequired(PermissionError):
    """Explicit fail-closed refusal: no delegation for this key use."""

    code = "provider_key_delegation_required"

    def __init__(self, provider: str, purpose: str) -> None:
        self.provider = provider
        self.purpose = purpose
        super().__init__(
            "Для использования ключа провайдера нужно явное "
            "делегирование владельца этому principal."
        )


@dataclass(frozen=True, slots=True)
class ProviderKeyDelegation:
    """One bounded owner grant of provider-key *use* (never export)."""

    delegation_id: str
    owner_principal_id: str
    principal_id: str
    provider: str
    purpose: KeyPurpose
    expires_at: datetime
    revoked: bool = False
    max_requests: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("delegation_id", "owner_principal_id", "principal_id", "provider"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            object.__setattr__(self, field_name, value.strip())
        if self.expires_at.tzinfo is None:
            raise ValueError("expires_at must be timezone-aware")
        if self.max_requests is not None:
            raise ValueError(
                "max_requests grants are not accepted until a counting delegation authority exists"
            )

    def allows(
        self,
        *,
        principal_id: str,
        owner_principal_id: str,
        provider: str,
        purpose: str,
        now: datetime,
    ) -> bool:
        return (
            not self.revoked
            and self.owner_principal_id == owner_principal_id
            and self.principal_id == principal_id
            and self.provider == provider
            and self.purpose == purpose
            and now < self.expires_at
        )


@dataclass(frozen=True, slots=True)
class KeyAccessContext:
    """Who is asking for a provider key, and under which grants.

    The owner is identified by principal id, not by coarse role: the
    admin Bearer/cookie principal and, in Cloudflare mode, the
    automation Bearer principal are distinct principals from the owner
    and need a grant like any member. In token mode the API-token
    principal *is* the owner principal (the existing principal model),
    so owner automation over that lane keeps working.
    """

    principal_id: str
    owner_principal_id: str
    # A tuple for one-shot checks, or a callable read on every check
    # so a bounded credential handle sees revocation (the authority
    # replacing the grant set) as well as expiry, instead of the
    # snapshot taken when the handle was issued.
    delegations: (
        tuple[ProviderKeyDelegation, ...] | Callable[[], Iterable[ProviderKeyDelegation]]
    ) = ()

    def current_delegations(self) -> tuple[ProviderKeyDelegation, ...]:
        source = self.delegations
        if callable(source):
            return tuple(grant for grant in source() if isinstance(grant, ProviderKeyDelegation))
        return source

    @property
    def is_owner_principal(self) -> bool:
        return bool(self.principal_id) and self.principal_id == self.owner_principal_id

    def allows(self, provider: str, purpose: str, *, now: datetime | None = None) -> bool:
        if self.is_owner_principal:
            return True
        moment = now if now is not None else datetime.now(UTC)
        return any(
            grant.allows(
                principal_id=self.principal_id,
                owner_principal_id=self.owner_principal_id,
                provider=provider,
                purpose=purpose,
                now=moment,
            )
            for grant in self.current_delegations()
        )

    def require(self, provider: str, purpose: str) -> None:
        if not self.allows(provider, purpose):
            raise ProviderKeyDelegationRequired(provider, purpose)
