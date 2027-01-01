"""Synthetic ordinary Ask protocol: no tool, host, or provider authorization.

Each reference-only result is an exact immutable digest claim. The caller must
prove the UI source and returned original in the separate transcript database.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from shared.provider_budget import (
    ProviderBudgetUnit,
    checked_provider_digest,
    checked_provider_time,
    checked_provider_uuid,
)
from shared.task_run import RunScope, canonical_json, sha256_hex

SYNTHETIC_ASK = "synthetic_deepseek_text_v1"
OFFICIAL_ASK = "official_deepseek_text_v1"

_ID = re.compile(r"[0-9a-f]{32}")
_CAS = re.compile(r"rev:[0-9a-f]{32}")
_LINEAGE = re.compile(r"lineage:[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}")


def _check(value: object, pattern: re.Pattern[str]) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError("Invalid ordinary Ask identity")


def _route_digest(max_output_tokens: int, input_budget_bytes: int, kind: str) -> str:
    if (
        type(max_output_tokens) is not int
        or not 1 <= max_output_tokens <= 4096
        or type(input_budget_bytes) is not int
        or not 1 <= input_budget_bytes <= 65536
        or kind not in (SYNTHETIC_ASK, OFFICIAL_ASK)
    ):
        raise ValueError("Invalid route bounds")
    return sha256_hex(
        canonical_json(
            {
                "provider": "deepseek",
                "model": "deepseek-flash",
                "endpoint": "https://api.deepseek.com/chat/completions",
                "context_limit": 1048576,
                "max_output_tokens": max_output_tokens,
                "input_budget_bytes": input_budget_bytes,
                "protocol": (
                    "deepseek_flash_synthetic_text_nonstream_v1"
                    if kind == SYNTHETIC_ASK
                    else "deepseek_flash_official_text_nonstream_requests_v1"
                ),
            }
        )
    )


def synthetic_route_digest(max_output_tokens: int, input_budget_bytes: int) -> str:
    return _route_digest(max_output_tokens, input_budget_bytes, SYNTHETIC_ASK)


def official_route_digest(max_output_tokens: int, input_budget_bytes: int) -> str:
    return _route_digest(max_output_tokens, input_budget_bytes, OFFICIAL_ASK)


@dataclass(frozen=True)
class OfficialAskGrant:
    """Trusted one-use deployment grant, never constructed from HTTP content.

    funding_evidence_digest identifies independent prepaid/no-spillover
    verification and Owner approval; this type does not itself verify funding.
    grant_id must remain stable for the same Owner authorization across restart.
    """

    grant_id: str
    scope: RunScope
    request_key: str
    request_digest: str
    route_digest: str
    expires_at: str
    funding_evidence_digest: str

    def __post_init__(self) -> None:
        checked_provider_uuid(self.grant_id)
        if type(self.scope) is not RunScope:
            raise ValueError("Invalid official grant scope")
        for value in (
            self.request_key,
            self.request_digest,
            self.route_digest,
            self.funding_evidence_digest,
        ):
            checked_provider_digest(value)
        checked_provider_time(self.expires_at)

    @property
    def grant_digest(self) -> str:
        # Stable one-use identity even when a changed grant is presented.
        return sha256_hex(canonical_json(["official-ask-grant-v1", self.grant_id]))

    @property
    def binding_digest(self) -> str:
        return sha256_hex(
            canonical_json(
                {
                    "grant_digest": self.grant_digest,
                    "principal_id": self.scope.principal_id,
                    "session_id": self.scope.session_id,
                    "request_key": self.request_key,
                    "request_digest": self.request_digest,
                    "route_digest": self.route_digest,
                    "expires_at": self.expires_at,
                    "funding_evidence_digest": self.funding_evidence_digest,
                }
            )
        )


@dataclass(frozen=True)
class OrdinaryAskQualification:
    max_output_tokens: int
    input_budget_bytes: int
    request_digest: str
    reserved_tokens: int | None
    deadline_at: str
    assistant_message_id: str
    qualification_kind: str = SYNTHETIC_ASK
    grant_digest: str | None = None
    grant_binding_digest: str | None = None

    def __post_init__(self) -> None:
        _route_digest(self.max_output_tokens, self.input_budget_bytes, self.qualification_kind)
        checked_provider_digest(self.request_digest)
        checked_provider_time(self.deadline_at)
        _check(self.assistant_message_id, _ID)
        if self.qualification_kind == SYNTHETIC_ASK:
            if (
                type(self.reserved_tokens) is not int
                or not self.max_output_tokens
                < self.reserved_tokens
                <= self.input_budget_bytes + self.max_output_tokens
                or self.grant_digest is not None
                or self.grant_binding_digest is not None
            ):
                raise ValueError("Invalid synthetic ordinary Ask reservation")
        elif self.reserved_tokens is not None:
            raise ValueError("Official Ask uses request count, not a token cap")
        else:
            checked_provider_digest(self.grant_digest)
            checked_provider_digest(self.grant_binding_digest)

    @property
    def route_digest(self) -> str:
        return _route_digest(
            self.max_output_tokens, self.input_budget_bytes, self.qualification_kind
        )

    @property
    def unit(self) -> ProviderBudgetUnit:
        return (
            ProviderBudgetUnit.TOKENS
            if self.qualification_kind == SYNTHETIC_ASK
            else ProviderBudgetUnit.REQUESTS
        )

    @property
    def reserved_amount(self) -> int:
        if self.qualification_kind == SYNTHETIC_ASK:
            assert self.reserved_tokens is not None
            return self.reserved_tokens
        return 1


def checked_official_usage(usage: object, max_output_tokens: int) -> tuple[int, int, int]:
    if type(usage) is not tuple or len(usage) != 3:
        raise ValueError("Official usage unavailable")
    prompt, completion, total = usage
    if (
        type(prompt) is not int
        or type(completion) is not int
        or type(total) is not int
        or not 0 < prompt <= 1048576
        or not 0 <= completion <= max_output_tokens
        or total != prompt + completion
        or total > 1048576
    ):
        raise ValueError("Invalid official usage")
    return prompt, completion, total


@dataclass(frozen=True)
class OrdinaryAskPublicationClaim:
    scope: RunScope
    task_run_id: str
    attempt_id: str
    submission_id: str
    version: int
    created_at: str
    session_lineage_id: str
    assistant_message_id: str
    parent_user_message_id: str
    source_transcript_cas: str
    provider_attempt_id: str
    request_digest: str
    receipt_digest: str
    output_digest: str
    qualification_kind: str = SYNTHETIC_ASK

    def __post_init__(self) -> None:
        if (
            type(self.scope) is not RunScope
            or type(self.version) is not int
            or self.version != 2
            or self.qualification_kind not in (SYNTHETIC_ASK, OFFICIAL_ASK)
        ):
            raise ValueError("Invalid ordinary Ask claim")
        for value in (
            self.task_run_id,
            self.attempt_id,
            self.submission_id,
            self.provider_attempt_id,
        ):
            checked_provider_uuid(value)
        checked_provider_time(self.created_at)
        _check(self.session_lineage_id, _LINEAGE)
        for value in (self.assistant_message_id, self.parent_user_message_id):
            _check(value, _ID)
        if self.assistant_message_id == self.parent_user_message_id:
            raise ValueError("Invalid ordinary Ask parent")
        _check(self.source_transcript_cas, _CAS)
        for value in (self.request_digest, self.receipt_digest, self.output_digest):
            checked_provider_digest(value)

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": 2,
            "kind": "synthetic_ordinary_ask_digest"
            if self.qualification_kind == SYNTHETIC_ASK
            else "official_ordinary_ask_digest",
            "principal_id": self.scope.principal_id,
            "session_id": self.scope.session_id,
            "task_run_id": self.task_run_id,
            "attempt_id": self.attempt_id,
            "submission_id": self.submission_id,
            "version": self.version,
            "created_at": self.created_at,
            "session_lineage_id": self.session_lineage_id,
            "assistant_message_id": self.assistant_message_id,
            "parent_user_message_id": self.parent_user_message_id,
            "source_transcript_cas": self.source_transcript_cas,
            "provider_attempt_id": self.provider_attempt_id,
            "request_digest": self.request_digest,
            "receipt_digest": self.receipt_digest,
            "output_digest": self.output_digest,
        }

    @property
    def content_digest(self) -> str:
        return sha256_hex(canonical_json(self.payload()))


@dataclass(frozen=True)
class OrdinaryAskPublicationReceipt:
    scope: RunScope
    session_lineage_id: str
    assistant_message_id: str
    parent_user_message_id: str
    source_transcript_cas: str
    persisted_transcript_cas: str
    output_digest: str
    original_digest: str

    def __post_init__(self) -> None:
        if type(self.scope) is not RunScope:
            raise ValueError("Invalid ordinary Ask receipt")
        _check(self.session_lineage_id, _LINEAGE)
        for value in (self.assistant_message_id, self.parent_user_message_id):
            _check(value, _ID)
        for value in (self.source_transcript_cas, self.persisted_transcript_cas):
            _check(value, _CAS)
        if (
            self.source_transcript_cas == self.persisted_transcript_cas
            or self.assistant_message_id == self.parent_user_message_id
        ):
            raise ValueError("Invalid ordinary Ask publication")
        for value in (self.output_digest, self.original_digest):
            checked_provider_digest(value)
