"""Trusted product enrollment for one explicit, scoped, read-only Web request.

No application-global grant and no client/provider authority claims. Metadata
is observed before a one-use grant can be consumed by the actual ADMITTED Run.
"""

from __future__ import annotations

import asyncio
import threading
from _thread import LockType
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from config.api_keys import capture_saved_deepseek_key
from core.task_run_storage import TaskRunStore
from llm.bounded_deepseek_enrollment import (
    CatalogProof,
    VerifiedBoundedMetadata,
    fetch_official_deepseek_metadata,
    verify_bounded_metadata,
)
from llm.diagnostic_deepseek_auto import (
    MAX_INPUT_BYTES,
    MAX_OUTPUT,
    DiagnosticBinding,
    DiagnosticRefused,
    qualified,
)
from llm.official_deepseek_auto_http import (
    CATALOG_MAX_OUTPUT,
    BoundDiagnosticCredential,
    OfficialDeepSeekAutoGate,
    VerifiedDiagnosticAuthorization,
    send_official_deepseek_auto_http_once,
)
from llm.types import ModelConfig
from server.http.common import ui_settings
from server.http.common.bounded_auto_scope import BoundedAutoScopeProof
from shared.task_run import RunState, TaskRun


def bounded_execution_config(selected: ModelConfig | None) -> ModelConfig:
    if selected is None:
        raise DiagnosticRefused("diagnostic_route_unavailable")
    # The explicit bounded option changes only this request's execution caps
    # and selects the documented nonthinking variant, never saved settings.
    derived = replace(
        selected,
        max_tokens=min(selected.max_tokens or MAX_OUTPUT, MAX_OUTPUT),
        input_budget_chars=min(selected.input_budget_chars or MAX_INPUT_BYTES, MAX_INPUT_BYTES),
        thinking_enabled=False,
        reasoning_effort=None,
        reasoning_summary=False,
        reasoning_summary_wait=False,
        diffusing=False,
    )
    if not qualified(derived):
        raise DiagnosticRefused("diagnostic_route_unavailable")
    return derived


def _catalog_parser(payload: object) -> CatalogProof | None:
    # The catalog parser is supplied by the actual Settings contract. On an
    # older tree which does not include it, refuse before reading credentials.
    parser = getattr(ui_settings, "_parse_model_capabilities", None)
    if not callable(parser):
        return None
    rows = parser(payload, provider="deepseek")
    row = rows.get("deepseek-flash") if isinstance(rows, dict) else None
    if not isinstance(row, dict) or row.get("basis") != "provider_catalog":
        return None
    context = row.get("context_limit_tokens")
    output = row.get("output_limit_tokens")
    nonthinking = row.get("nonthinking")
    if (
        type(context) is not int
        or type(output) is not int
        or nonthinking not in {"supported", "unsupported", "unknown"}
    ):
        return None
    return CatalogProof("deepseek-flash", context, output, nonthinking)


@dataclass(frozen=True, repr=False)
class BoundedProductMetadata:
    """Fresh metadata attached to the exact process-local proof that requested it."""

    observed: VerifiedBoundedMetadata = field(repr=False)
    proof: BoundedAutoScopeProof = field(repr=False)
    _claimed: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False, compare=False
    )
    _claim_lock: LockType = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def claim_once(self) -> None:
        with self._claim_lock:
            if self._claimed.is_set():
                raise DiagnosticRefused("diagnostic_authorization_unavailable")
            self._claimed.set()


async def observe_bounded_metadata(proof: BoundedAutoScopeProof) -> BoundedProductMetadata:
    if (
        not callable(getattr(ui_settings, "_parse_model_capabilities", None))
        or not await proof.is_current()
    ):
        raise DiagnosticRefused("diagnostic_authorization_unavailable")
    try:
        saved = capture_saved_deepseek_key()
    except Exception:
        raise DiagnosticRefused("diagnostic_authorization_unavailable") from None
    observed = await verify_bounded_metadata(
        saved,
        catalog_parser=_catalog_parser,
        current=proof.current_from_worker,
        scope_check_async=proof.is_current,
        transport=fetch_official_deepseek_metadata,
    )
    return BoundedProductMetadata(observed, proof)


async def enroll_bounded_run(
    *,
    proof: BoundedAutoScopeProof,
    metadata: BoundedProductMetadata,
    store: TaskRunStore,
    run: TaskRun,
    incarnation: str,
    config: ModelConfig,
    root: Path,
) -> DiagnosticBinding:
    if (
        run.state is not RunState.ADMITTED
        or not proof.matches_owned_scope(run.scope, incarnation, root)
        or type(metadata) is not BoundedProductMetadata
        or metadata.proof is not proof
        or not await proof.is_current()
    ):
        raise DiagnosticRefused("diagnostic_authorization_unavailable")
    # Consume this exact per-request metadata even if durable enrollment
    # subsequently fails. A second Run cannot mint a fresh grant from it.
    metadata.claim_once()
    observed = metadata.observed
    owning_loop = asyncio.get_running_loop()
    enrollment_section = False

    def current() -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is owning_loop:
            # This synchronous claim is immediately after the actual async
            # scope sample, with no owner-loop suspension until it exits.
            # The worker may never use this transient enrollment-only check.
            return (
                enrollment_section
                and datetime.now(UTC) < observed.expires_at
                and observed.binding.current()
            )
        return observed.current()

    def credential() -> BoundDiagnosticCredential | None:
        if not observed.current():
            return None
        key = observed.binding.bearer()
        if key is None:
            return None
        return BoundDiagnosticCredential(run.scope, "deepseek", observed.credential_revision, key)

    grant = VerifiedDiagnosticAuthorization(
        str(uuid4()),
        run.scope,
        incarnation,
        root,
        config,
        observed.capability_digest,
        observed.funding_digest,
        observed.credential_revision,
        CATALOG_MAX_OUTPUT,
        observed.expires_at,
        current,
        credential,
    )
    gate = OfficialDeepSeekAutoGate(grant, sender=send_official_deepseek_auto_http_once)
    enrollment_section = True
    try:
        return gate.enroll(store, run, incarnation, config, root, current=current)
    finally:
        enrollment_section = False
