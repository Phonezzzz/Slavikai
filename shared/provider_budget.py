"""Dormant integer budget facts, not a provider, pricing or authorization API.

One explicit unit per Run; no currency conversion, inferred pricing or token-to-cost
translation. Only trusted future integration can establish a conservative bound
and authoritative receipt. Unknown attempts are never settled by this type.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from uuid import UUID

from shared.task_run import RunScope

MAX_PROVIDER_BUDGET_AMOUNT = 2**53 - 1
MAX_PROVIDER_ATTEMPTS = 4096


class ProviderBudgetUnit(StrEnum):
    TOKENS = "tokens"
    REQUESTS = "requests"
    USD_MICROS = "usd_micros"
    EUR_MICROS = "eur_micros"


class ProviderAttemptOutcome(StrEnum):
    OBSERVED = "observed"
    REFUSED = "refused"


def checked_provider_digest(value: object) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("Invalid provider digest")
    return value


def checked_provider_uuid(value: object) -> str:
    if type(value) is not str or len(value) != 36:
        raise ValueError("Invalid provider identity")
    if str(UUID(value)) != value:
        raise ValueError("Noncanonical provider identity")
    return value


def checked_provider_time(value: object) -> datetime:
    if type(value) is not str or len(value) > 40:
        raise ValueError("Invalid provider timestamp")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.astimezone(UTC).isoformat() != value:
        raise ValueError("Noncanonical provider UTC timestamp")
    return parsed


@dataclass(frozen=True)
class ProviderBudgetEnvelope:
    scope: RunScope
    task_run_id: str
    run_attempt_id: str
    route_digest: str
    unit: ProviderBudgetUnit
    amount_cap: int
    max_attempts: int
    deadline_at: str

    def __post_init__(self) -> None:
        if type(self.scope) is not RunScope:
            raise ValueError("Invalid provider budget scope")
        # Every enrolled principal can use the existing bounded STOP identity.
        for identity in (self.scope.principal_id, self.scope.session_id):
            if (
                type(identity) is not str
                or not identity
                or identity != identity.strip()
                or len(identity) > 256
                or any(ord(char) < 32 or ord(char) == 127 for char in identity)
            ):
                raise ValueError("Invalid provider budget scope")
        checked_provider_uuid(self.task_run_id)
        checked_provider_uuid(self.run_attempt_id)
        checked_provider_digest(self.route_digest)
        checked_provider_time(self.deadline_at)
        if type(self.unit) is not ProviderBudgetUnit:
            raise ValueError("Explicit provider budget unit required")
        if (
            type(self.amount_cap) is not int
            or not 1 <= self.amount_cap <= MAX_PROVIDER_BUDGET_AMOUNT
        ):
            raise ValueError("Invalid provider amount cap")
        if (
            type(self.max_attempts) is not int
            or not 1 <= self.max_attempts <= MAX_PROVIDER_ATTEMPTS
        ):
            raise ValueError("Invalid provider attempt cap")
