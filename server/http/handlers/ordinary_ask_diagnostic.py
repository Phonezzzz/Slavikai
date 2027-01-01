"""Restricted ordinary text diagnostics for the existing chat.send handler.

Default is unchanged legacy routing. Only trusted, explicitly installed
Python gates can select one synthetic fixture or a separately qualified
official request. No HTTP/settings/environment activation or tool runtime.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Event
from uuid import NAMESPACE_URL, uuid4, uuid5

from aiohttp import web

from core.run_state_stop import RunStopError
from core.task_run_storage import (
    RunAlreadyAdmittedError,
    RunConflictError,
    TaskRunStore,
    UIReferenceAdmission,
)
from llm.dormant_deepseek_text import (
    DeepSeekSyntheticRoute,
    DormantDeepSeekTextAdapter,
    DormantSyntheticTextResult,
    DormantTextError,
    SyntheticDeepSeekReply,
    SyntheticDeepSeekWire,
    SyntheticNotSent,
    prepare_synthetic_deepseek_text,
)
from llm.official_deepseek_text import (
    DEEPSEEK_MODEL as OFFICIAL_DEEPSEEK_MODEL,
)
from llm.official_deepseek_text import (
    OfficialDeepSeekHTTPTransport,
    OfficialDeepSeekOneShot,
    OfficialDeepSeekRoute,
    OfficialTextObserved,
    OfficialTextRefused,
    OfficialTextUnknown,
    PreparedOfficialText,
    prepare_official_deepseek_text,
)
from server.http.common.auth import _owner_principal_id, _request_identity
from server.http.common.chat_cancellation import (
    ActiveChatGeneration,
    ChatCancellationRegistry,
    ChatGenerationAlreadyActive,
)
from server.http.common.idempotency import durable_ui_request_key, read_idempotency_key_header
from server.http.common.responses import error_response, json_response
from server.http.common.singleton_headers import AmbiguousHeaderError
from server.observability import log_event
from server.ui_hub import MessageHistoryConflictError, SessionReplacedError, UIHub
from shared.models import JSONValue, LLMMessage
from shared.ordinary_ask import OFFICIAL_ASK, OfficialAskGrant, OrdinaryAskQualification
from shared.provider_budget import (
    ProviderAttemptOutcome,
    ProviderBudgetEnvelope,
    ProviderBudgetUnit,
    checked_provider_digest,
    checked_provider_time,
)
from shared.task_run import (
    RunScope,
    RunState,
    TaskRun,
    TransitionAuthority,
    canonical_json,
    sha256_hex,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SyntheticOrdinaryAskFixture:
    """Only a preinstalled Python test fixture; no wire callable or live config."""

    principal_id: str
    session_id: str
    response: SyntheticDeepSeekReply | SyntheticNotSent = field(repr=False)
    route: DeepSeekSyntheticRoute = field(
        default_factory=lambda: DeepSeekSyntheticRoute(128, 65536)
    )
    wait_until_released: Event | None = field(default=None, repr=False)
    entered: Event = field(default_factory=Event, repr=False)
    call_count: int = 0

    def reply(
        self, wire: SyntheticDeepSeekWire, deadline: float
    ) -> SyntheticDeepSeekReply | SyntheticNotSent:
        # Only bounded synthetic values, no user-/config-supplied callable.
        if type(wire) is not SyntheticDeepSeekWire or type(self.response) not in (
            SyntheticDeepSeekReply,
            SyntheticNotSent,
        ):
            raise ValueError("Invalid diagnostic fixture")
        self.call_count += 1
        self.entered.set()
        if self.wait_until_released is not None and not self.wait_until_released.wait(
            max(0.0, deadline - time.monotonic())
        ):
            raise TimeoutError("Synthetic attempt outcome unknown")
        return self.response


SYNTHETIC_ORDINARY_ASK_FIXTURE = web.AppKey(
    "synthetic_ordinary_ask_fixture", SyntheticOrdinaryAskFixture
)


@dataclass(frozen=True)
class VerifiedOfficialFunding:
    """Ephemeral independent account/Owner verification, not inferred from a hash.

    Only a trusted deployment verifier can supply this fact. The corresponding
    credential identity is compared in memory after durable reservation. No raw
    account or credential data (including its fingerprint) is persisted.
    """

    grant_binding_digest: str
    funding_evidence_digest: str
    credential_digest: str = field(repr=False)
    verified_until: str
    prepaid_verified: bool
    no_auto_topup: bool
    no_credit_spillover: bool
    owner_approved_one_request: bool

    def covers(self, grant: OfficialAskGrant, deadline_at: str) -> bool:
        try:
            checked_provider_digest(self.credential_digest)
            checked_provider_digest(self.grant_binding_digest)
            checked_provider_digest(self.funding_evidence_digest)
            return (
                self.grant_binding_digest == grant.binding_digest
                and self.funding_evidence_digest == grant.funding_evidence_digest
                and self.prepaid_verified is True
                and self.no_auto_topup is True
                and self.no_credit_spillover is True
                and self.owner_approved_one_request is True
                and checked_provider_time(self.verified_until) >= checked_provider_time(deadline_at)
                and checked_provider_time(self.verified_until) > datetime.now(UTC)
            )
        except (ValueError, TypeError):
            return False


@dataclass(frozen=True)
class OfficialOrdinaryAskGate:
    """Private one-use deployment gate; absent by default.

    The grant is exact scope and request. The independent account verifier
    and already scoped credential handle have no ambient/env fallback here.
    The transport is required explicitly, never defaulted to a live sender.
    """

    grant: OfficialAskGrant
    route: OfficialDeepSeekRoute
    verify_funding: Callable[[OfficialAskGrant], VerifiedOfficialFunding | None] = field(repr=False)
    api_key_provider: Callable[[], str | None] = field(repr=False)
    transport: OfficialDeepSeekHTTPTransport = field(repr=False)

    @property
    def principal_id(self) -> str:
        return self.grant.scope.principal_id

    @property
    def session_id(self) -> str:
        return self.grant.scope.session_id


OFFICIAL_ORDINARY_ASK_GATE = web.AppKey("official_ordinary_ask_gate", OfficialOrdinaryAskGate)


@dataclass(frozen=True)
class _OfficialAcceptedText:
    text: str = field(repr=False)
    receipt_digest: str
    provider_attempt_id: str
    request_digest: str
    output_digest: str


async def _funding(
    gate: OfficialOrdinaryAskGate, deadline: float, deadline_at: str
) -> VerifiedOfficialFunding | None:
    try:
        # A deployment verifier/credential handle may block. Do not call it
        # on the event loop or hold Hub/Run transaction locks across it.
        remaining = min(
            deadline - time.monotonic(),
            (checked_provider_time(deadline_at) - datetime.now(UTC)).total_seconds(),
        )
        if remaining <= 0:
            return None
        verified = await asyncio.wait_for(
            asyncio.to_thread(gate.verify_funding, gate.grant), timeout=remaining
        )
        if type(verified) is VerifiedOfficialFunding and verified.covers(gate.grant, deadline_at):
            return verified
    except Exception:
        pass
    return None


async def _send_reserved_official(
    gate: OfficialOrdinaryAskGate,
    store: TaskRunStore,
    env: ProviderBudgetEnvelope,
    qualification: OrdinaryAskQualification,
    prepared: PreparedOfficialText,
    provider_attempt_id: str,
    nonce: str,
    deadline: float,
    generation: ActiveChatGeneration,
    verify_source: Callable[[], Awaitable[None]],
) -> _OfficialAcceptedText:
    """Only exact already-reserved REQUESTS attempt may reach the transport."""

    def closed() -> bool:
        try:
            return (
                generation.token.is_set()
                or store.run_stop_requested(env.scope.principal_id, env.task_run_id)
                or store.get(env.scope, env.task_run_id).state is not RunState.RUNNING
                or time.monotonic() >= deadline
                or checked_provider_time(env.deadline_at) <= datetime.now(UTC)
            )
        except Exception:
            return True

    def dispatch_closed() -> bool:
        if closed():
            return True
        try:
            store.check_official_ask_pending_attempt(
                env.scope,
                env.task_run_id,
                run_attempt_id=env.run_attempt_id,
                provider_attempt_id=provider_attempt_id,
                request_nonce=nonce,
                qualification=qualification,
            )
            return False
        except Exception:
            return True

    if (
        env.unit is not ProviderBudgetUnit.REQUESTS
        or env.amount_cap != 1
        or env.max_attempts != 1
        or qualification.qualification_kind != OFFICIAL_ASK
        or qualification.route_digest != gate.route.route_digest
        or prepared.request_digest != qualification.request_digest
        or env.route_digest != qualification.route_digest
        or env.scope != gate.grant.scope
        or qualification.grant_digest != gate.grant.grant_digest
        or qualification.grant_binding_digest != gate.grant.binding_digest
    ):
        raise RunConflictError("Official attempt unavailable")

    outcome: OfficialTextObserved | OfficialTextRefused | OfficialTextUnknown
    verified = await _funding(gate, deadline, env.deadline_at)
    raw_key = None
    if verified is not None and not dispatch_closed():
        try:
            remaining = min(
                deadline - time.monotonic(),
                (checked_provider_time(env.deadline_at) - datetime.now(UTC)).total_seconds(),
            )
            if remaining > 0:
                raw_key = await asyncio.wait_for(
                    asyncio.to_thread(gate.api_key_provider), timeout=remaining
                )
        except Exception:
            raw_key = None
    # Recheck the funding fact after credential retrieval. Its key binding
    # must match the exact credential to prevent a verified prepaid account
    # from authorizing accidental use of another account with credit access.
    reverified = await _funding(gate, deadline, env.deadline_at) if raw_key is not None else None
    source_current = False
    if reverified is not None and not dispatch_closed():
        try:
            # Funding/credential callbacks may have been slow. Revalidate
            # the exact durable source/CAS and generation again immediately
            # before wire setup, without holding the Hub lock during I/O.
            await verify_source()
            source_current = True
        except (MessageHistoryConflictError, SessionReplacedError, KeyError, RunStopError):
            pass
    if (
        not source_current
        or verified is None
        or reverified is None
        or dispatch_closed()
        or type(raw_key) is not str
        or not 1 <= len(raw_key) <= 4096
        or any(not 33 <= ord(char) <= 126 for char in raw_key)
        or sha256_hex(raw_key) != verified.credential_digest
        or verified.credential_digest != reverified.credential_digest
    ):
        outcome = OfficialTextRefused(
            prepared.request_digest, "official_grant_unavailable", "pre_call_refused"
        )
    else:

        def transport_closed() -> bool:
            return dispatch_closed() or not reverified.covers(gate.grant, env.deadline_at)

        # No secret retrieval or verifier callback under a Run/Hub lock.
        # The one-shot sender gets only an ephemeral, verified credential.
        sender = OfficialDeepSeekOneShot(
            gate.route,
            api_key_provider=lambda: raw_key,
            transport=gate.transport,
            cancelled=transport_closed,
        )
        outcome = await sender.send(
            prepared,
            expected_request_digest=qualification.request_digest,
            expected_route_digest=qualification.route_digest,
            deadline_monotonic=deadline,
            deadline_at=env.deadline_at,
        )
    raw_key = None
    if (
        isinstance(outcome, OfficialTextUnknown)
        or outcome.request_digest != qualification.request_digest
    ):
        raise DormantTextError("official_response_unknown")
    observed = type(outcome) is OfficialTextObserved
    receipt_outcome = (
        ProviderAttemptOutcome.OBSERVED if observed else ProviderAttemptOutcome.REFUSED
    )
    digest = sha256_hex(
        canonical_json(
            {
                "protocol": "official_text_receipt_v1",
                "route_digest": qualification.route_digest,
                "request_digest": qualification.request_digest,
                "request_nonce": nonce,
                "provider_attempt_id": provider_attempt_id,
                "receipt_kind": outcome.receipt_kind,
                "status_code": outcome.status_code,
                "response_digest": outcome.response_digest,
                "outcome": receipt_outcome.value,
                "reported_amount": outcome.reported_amount,
                "output_digest": outcome.output_digest,
                "reported_tokens": list(outcome.usage) if outcome.usage is not None else None,
            }
        )
    )
    store.finish_provider_attempt(
        env.scope,
        env.task_run_id,
        provider_attempt_id,
        run_attempt_id=env.run_attempt_id,
        route_digest=env.route_digest,
        unit=ProviderBudgetUnit.REQUESTS,
        request_nonce=nonce,
        request_digest=qualification.request_digest,
        receipt_digest=digest,
        outcome=receipt_outcome,
        reported_amount=outcome.reported_amount,
        ordinary_receipt=(
            outcome.receipt_kind,
            outcome.status_code,
            outcome.response_digest,
            outcome.output_digest,
        ),
        official_usage=outcome.usage,
    )
    if (
        type(outcome) is not OfficialTextObserved
        or type(outcome.text) is not str
        or outcome.output_digest != sha256_hex(outcome.text)
        or closed()
    ):
        raise DormantTextError("official_response_not_publishable")
    return _OfficialAcceptedText(
        outcome.text, digest, provider_attempt_id, prepared.request_digest, outcome.output_digest
    )


def _failure(status: int, code: str) -> web.Response:
    return error_response(
        status=status,
        message="Ordinary Ask diagnostic did not complete.",
        error_type="conflict_error"
        if status == 409
        else "invalid_request_error"
        if status < 500
        else "server_error",
        code=code,
    )


def _checked_text(payload: dict[str, JSONValue]) -> str | None:
    if set(payload) - {"content", "force_canvas", "web_search", "attachments", "lane"}:
        return None
    if payload.get("force_canvas") not in (None, False) or payload.get("web_search") not in (
        None,
        False,
    ):
        return None
    # Do not let integer 0 or another false-like value masquerade as a bool.
    if any(
        v is not None and type(v) is not bool
        for v in (payload.get("force_canvas"), payload.get("web_search"))
    ):
        return None
    if payload.get("attachments") not in (None, []) or payload.get("lane") not in (None, "chat"):
        return None
    content = payload.get("content")
    if type(content) is not str or not content.strip() or content.lstrip().startswith("/"):
        return None
    try:
        if len(content.encode("utf-8")) > 12 * 1024:
            return None
    except UnicodeError:
        return None
    return content


async def _run_bounded_attempt(
    attempt: Awaitable[DormantSyntheticTextResult | _OfficialAcceptedText],
    registry: ChatCancellationRegistry,
    session_id: str,
    stream_id: str,
) -> DormantSyntheticTextResult | _OfficialAcceptedText:
    """Keep the registered generation live until the bounded worker settles."""
    worker = asyncio.ensure_future(attempt)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancellation = asyncio.create_task(
            registry.request_cancel(session_id, expected_stream_id=stream_id)
        )
        while not cancellation.done():
            try:
                await asyncio.shield(cancellation)
            except asyncio.CancelledError:
                continue
        cancellation.result()
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if worker.done() and not worker.cancelled():
            worker.exception()
        raise


def _settle_nonaccepted(store: TaskRunStore, run: TaskRun, cancelled: bool) -> None:
    """Unknown or split outcomes remain unaccepted; no automatic replay."""
    current = store.get(run.scope, run.task_run_id)
    if current.state in (RunState.COMPLETED, RunState.ABORTED, RunState.RECOVERY_REQUIRED):
        return
    if cancelled:
        store.request_run_stop(run.scope.principal_id, run.task_run_id)
    # Even known refusal can be represented conservatively. It may have an
    # already committed original; never erase it or fabricate a submission.
    store.transition(
        run.scope,
        run.task_run_id,
        expected_version=current.version,
        state=RunState.RECOVERY_REQUIRED,
        authority=TransitionAuthority.RECOVERY,
        reason_code="ordinary_ask_no_replay",
    )


async def handle_synthetic_ordinary_ask(
    request: web.Request,
    payload: dict[str, JSONValue],
    *,
    fixture: SyntheticOrdinaryAskFixture | OfficialOrdinaryAskGate,
    principal_id: str,
    session_id: str,
    incarnation: str,
) -> web.Response:
    identity = _request_identity(request)
    official = fixture if type(fixture) is OfficialOrdinaryAskGate else None
    if (
        type(fixture) not in (SyntheticOrdinaryAskFixture, OfficialOrdinaryAskGate)
        or identity is None
        or identity.role != "owner"
        or identity.auth_method != "cloudflare_access"
        or identity.principal_id != principal_id
        or _owner_principal_id(request.app["auth_config"]) != principal_id
        or fixture.principal_id != principal_id
        or fixture.session_id != session_id
        or request.app.get("effects_disabled") is not False
    ):
        return _failure(404, "session_not_found")
    content = _checked_text(payload)
    if content is None:
        return _failure(400, "ordinary_ask_unsupported")
    try:
        key, legacy_key = read_idempotency_key_header(request)
    except AmbiguousHeaderError:
        return _failure(400, "ordinary_ask_identity_invalid")
    if key is None:
        return _failure(400, "ordinary_ask_identity_invalid")
    hub: UIHub = request.app["ui_hub"]
    registry: ChatCancellationRegistry = request.app["chat_cancellation_registry"]
    store = request.app.get("task_run_store")
    if type(store) is not TaskRunStore:
        return _failure(503, "ordinary_ask_unavailable")
    scope = RunScope(principal_id, session_id)
    request_key = durable_ui_request_key("ui.chat.send", session_id, key)
    previous_key = (
        durable_ui_request_key("ui.chat.send", session_id, legacy_key) if legacy_key else None
    )
    # Server-minted stable user identity from the accepted attempt key, not
    # a client message ID or content hash. Retry cannot append the same turn.
    request_id = uuid5(
        NAMESPACE_URL,
        canonical_json(["ordinary-ask-user-v1", principal_id, session_id, request_key]),
    ).hex
    stream_id = uuid4().hex
    deadline = time.monotonic() + 30.0
    wall_deadline = (datetime.now(UTC) + timedelta(seconds=30)).isoformat()
    if official is not None:
        try:
            grant = official.grant
            grant.__post_init__()
            if (
                grant.scope != scope
                or grant.request_key != request_key
                or grant.route_digest != official.route.route_digest
                or prepare_official_deepseek_text(
                    official.route, (LLMMessage(role="user", content=content),)
                ).request_digest
                != grant.request_digest
            ):
                return _failure(409, "official_grant_mismatch")
            grant_remaining = (
                checked_provider_time(grant.expires_at) - datetime.now(UTC)
            ).total_seconds()
            if grant_remaining <= 0:
                return _failure(409, "official_grant_expired")
            deadline = min(deadline, time.monotonic() + grant_remaining)
            wall_deadline = min(wall_deadline, grant.expires_at)
            if await _funding(official, deadline, wall_deadline) is None:
                return _failure(409, "official_funding_unverified")
        except Exception:
            return _failure(409, "official_grant_unavailable")
    generation = None
    run: TaskRun | None = None
    accepted = False
    try:
        selection = await hub.capture_owned_workspace_selection(session_id, principal_id)
        snapshot = await hub.get_session(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
        if (
            selection is None
            or snapshot is None
            or selection[0] != incarnation
            or selection[3] != "ask"
            or snapshot.get("connected_project") is not None
            or (
                official is not None
                and (
                    snapshot.get("selected_model")
                    not in (None, {"provider": "deepseek", "model": OFFICIAL_DEEPSEEK_MODEL})
                    or snapshot.get("route_options") is not None
                )
            )
            or any(
                snapshot.get(k) is not None
                for k in ("active_plan", "active_task", "auto_state", "decision")
            )
        ):
            return _failure(409, "ordinary_ask_unsupported")

        def start() -> ActiveChatGeneration:
            if any(
                store.find_by_request(scope, k) is not None
                for k in (request_key, previous_key)
                if k is not None
            ):
                raise RunAlreadyAdmittedError("No ordinary Ask replay")
            return registry.start_now(
                session_id=session_id, stream_id=stream_id, ordinary_text=True
            )

        generation = await hub.run_if_incarnation_current(
            session_id, principal_id, incarnation, start, expected_workspace_selection=selection
        )
        await hub.publish_generation_snapshot(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
        turn = await hub.capture_ordinary_text_turn(
            session_id=session_id,
            principal_id=principal_id,
            expected_incarnation=incarnation,
            request_id=request_id,
            generation=generation,
            deadline_monotonic=deadline,
            content=content,
            required_model=("deepseek", OFFICIAL_DEEPSEEK_MODEL) if official is not None else None,
        )
        if turn.selection != selection:
            raise MessageHistoryConflictError("Ordinary initial selection changed")
        # Use the exact bounded durable source frame, not the incoming body or a hot tail.
        frame = json.loads(turn.source_frame)
        messages = (LLMMessage(role="user", content=frame["messages"][0]["content"]),)
        proof = UIReferenceAdmission(
            scope,
            turn.session_lineage_id,
            turn.transcript_cas,
            (turn.input_reference,),
            turn.ui_goal,
        )
        if official is not None:
            official_prepared = prepare_official_deepseek_text(official.route, messages)
            if official_prepared.request_digest != official.grant.request_digest:
                raise RunConflictError("Official source grant changed")
            qualification = OrdinaryAskQualification(
                official.route.max_output_tokens,
                official.route.input_budget_bytes,
                official_prepared.request_digest,
                None,
                wall_deadline,
                turn.assistant_message_id,
                OFFICIAL_ASK,
                official.grant.grant_digest,
                official.grant.binding_digest,
            )
        else:
            assert isinstance(fixture, SyntheticOrdinaryAskFixture)
            synthetic_prepared = prepare_synthetic_deepseek_text(fixture.route, messages)
            qualification = OrdinaryAskQualification(
                fixture.route.max_output_tokens,
                fixture.route.input_budget_bytes,
                synthetic_prepared.request_digest,
                synthetic_prepared.reserved_tokens,
                wall_deadline,
                turn.assistant_message_id,
            )
        fingerprint = sha256_hex(
            canonical_json(
                {
                    "kind": "official_ordinary_ask_v1"
                    if official is not None
                    else "synthetic_ordinary_ask_v1",
                    "request_digest": qualification.request_digest,
                    "source_digest": turn.input_reference.digest,
                    "source_cas": turn.transcript_cas,
                    "lineage": turn.session_lineage_id,
                }
            )
        )

        def admit() -> tuple[TaskRun, ProviderBudgetEnvelope]:
            if official is not None:
                admitted, env = store.admit_official_ordinary_ask(
                    scope,
                    request_key=request_key,
                    request_fingerprint=fingerprint,
                    proof=proof,
                    expected_transcript_revision=turn.transcript_cas,
                    expected_session_lineage_id=turn.session_lineage_id,
                    expected_ui_goal=turn.ui_goal,
                    qualification=qualification,
                    grant=official.grant,
                )
            else:
                admitted, env = store.admit_qualified_ordinary_ask(
                    scope,
                    request_key=request_key,
                    request_fingerprint=fingerprint,
                    proof=proof,
                    expected_transcript_revision=turn.transcript_cas,
                    expected_session_lineage_id=turn.session_lineage_id,
                    expected_ui_goal=turn.ui_goal,
                    qualification=qualification,
                )
            generation.run_binding.bind(admitted.task_run_id)
            return admitted, env

        admitted_run, env = await hub.run_if_ordinary_text_current(turn, admit)
        run = admitted_run
        run_id = admitted_run.task_run_id
        if official is not None:
            nonce = str(uuid4())
            permit = await hub.run_if_ordinary_text_current(
                turn,
                lambda: store.reserve_provider_attempt(
                    scope,
                    run_id,
                    run_attempt_id=admitted_run.attempt_id,
                    route_digest=qualification.route_digest,
                    unit=ProviderBudgetUnit.REQUESTS,
                    request_nonce=nonce,
                    request_digest=qualification.request_digest,
                    reserved_amount=1,
                ),
            )
            result = await _run_bounded_attempt(
                _send_reserved_official(
                    official,
                    store,
                    env,
                    qualification,
                    official_prepared,
                    permit,
                    nonce,
                    deadline,
                    generation,
                    lambda: hub.run_if_ordinary_text_current(
                        turn,
                        lambda: store.check_official_ask_pending_attempt(
                            scope,
                            run_id,
                            run_attempt_id=admitted_run.attempt_id,
                            provider_attempt_id=permit,
                            request_nonce=nonce,
                            qualification=qualification,
                        ),
                    ),
                ),
                registry,
                session_id,
                stream_id,
            )
        else:
            assert isinstance(fixture, SyntheticOrdinaryAskFixture)
            adapter = DormantDeepSeekTextAdapter(
                store,
                fixture.route,
                env,
                qualification.request_digest,
                deadline,
                lambda wire: fixture.reply(wire, deadline),
                cancelled=generation.token.is_set,
            )
            result = await _run_bounded_attempt(
                asyncio.to_thread(adapter.generate_text, messages), registry, session_id, stream_id
            )
        claim = await hub.run_if_ordinary_text_current(
            turn,
            lambda: store.claim_ordinary_ask_publication(
                scope,
                run_id,
                expected_version=1,
                provider_attempt_id=result.provider_attempt_id,
                request_digest=result.request_digest,
                receipt_digest=result.receipt_digest,
                output_digest=result.output_digest,
                assistant_message_id=turn.assistant_message_id,
            ),
        )
        receipt = await hub.publish_ordinary_text_answer(
            turn,
            claim,
            result.text,
            check_claim_current=lambda: store.check_ordinary_ask_publication_pending(
                scope, run_id, claim=claim
            ),
            hold_claim_fence=lambda: store.hold_ordinary_ask_publication_fence(
                scope, run_id, claim=claim
            ),
        )
        completed = await hub.run_if_ordinary_text_current(
            turn,
            lambda: store.accept_ordinary_ask_publication(
                scope, run_id, claim=claim, receipt=receipt
            ),
            receipt=receipt,
        )
        if completed.state is not RunState.COMPLETED:
            raise RunConflictError("Unaccepted ordinary Ask")
        accepted = True
        # No success until exact persisted UI proof and canonical Run acceptance.
    except (KeyError, SessionReplacedError):
        return _failure(409, "ordinary_ask_source_changed")
    except (RunAlreadyAdmittedError, ChatGenerationAlreadyActive):
        return _failure(409, "ordinary_ask_no_replay")
    except (MessageHistoryConflictError, RunConflictError, RunStopError, DormantTextError):
        return _failure(409, "ordinary_ask_not_accepted")
    except asyncio.CancelledError:
        raise
    except Exception:
        # Never publish model text, exception, raw frame or credential in error.
        return _failure(503, "ordinary_ask_unconfirmed")
    finally:
        if generation is not None:
            try:
                if run is not None and not accepted:
                    try:
                        _settle_nonaccepted(store, run, generation.token.is_set())
                    except Exception:
                        log_event(
                            logger,
                            logging.WARNING,
                            "chat.send_failed",
                            "Ordinary Ask diagnostic nonacceptance settlement unavailable",
                            component="ordinary_ask_diagnostic",
                            state="unconfirmed",
                            reason_code="ordinary_ask_settlement_unavailable",
                        )
            finally:
                await registry.finish(generation)
                try:
                    await hub.publish_generation_snapshot(
                        session_id, principal_id=principal_id, expected_incarnation=incarnation
                    )
                except (KeyError, SessionReplacedError):
                    pass
    # Return only the current authenticated session snapshot, never a cached or
    # raw model result. If the incarnation changed after acceptance, no response
    # is replayed to the successor.
    try:
        final = await hub.get_session(
            session_id, principal_id=principal_id, expected_incarnation=incarnation
        )
    except (KeyError, SessionReplacedError):
        final = None
    if not accepted or run is None or final is None:
        return _failure(409, "ordinary_ask_source_changed")
    response = json_response(
        {
            **final,
            "lane": "chat",
            "canonical_run_id": run.task_run_id,
            ("official_diagnostic" if official is not None else "synthetic_diagnostic"): True,
        }
    )
    response.headers["X-Slavik-Session"] = session_id
    return response
