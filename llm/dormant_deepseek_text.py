"""Synthetic-only text transport preparation for the fixed official route.

No HTTP implementation, credentials, tool loop, provider fallback, Run admission
or publication exists here. The injected callable MUST be a synthetic stub.
An ASCII request byte bound plus explicit output reserve is the conservative
synthetic accounting contract inherited from the earlier qualified route
experiment; it is not proof of actual provider tokenization, quotas or prices.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import monotonic
from typing import Protocol
from uuid import uuid4

from core.run_state_stop import RunStopError
from core.task_run_storage import TaskRunStore
from llm.types import LLMUsage
from shared.models import LLMMessage
from shared.ordinary_ask import synthetic_route_digest
from shared.provider_budget import (
    ProviderAttemptOutcome,
    ProviderBudgetEnvelope,
    ProviderBudgetUnit,
    checked_provider_digest,
    checked_provider_time,
    checked_provider_uuid,
)
from shared.task_run import RunState, canonical_json, sha256_hex

DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-flash"
MAX_CONTEXT_TOKENS = 1_048_576
MAX_INPUT_BYTES = 65_536
MAX_OUTPUT_TOKENS = 4_096
MAX_MESSAGE_COUNT = 96
MAX_REPLY_BYTES = 128 * 1024
_LEDGER_ERRORS = frozenset(
    {
        "model_budget_ui_reference_dormant",
        "model_budget_not_enrolled",
        "model_budget_run_not_running",
        "model_budget_route_changed",
        "model_budget_deadline_exhausted",
        "model_budget_attempt_already_reserved",
        "model_budget_exhausted",
        "model_budget_attempt_mismatch",
        "model_budget_receipt_reused",
        "model_usage_unknown",
        "run_stop_fence_active",
        "run_dispatch_unresolved",
        "model_budget_corrupt",
    }
)


class DormantTextError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _not_cancelled() -> bool:
    return False


@dataclass(frozen=True)
class DeepSeekSyntheticRoute:
    """Only these explicit bounds vary on the dormant fixed protocol."""

    max_output_tokens: int
    input_budget_bytes: int

    def __post_init__(self) -> None:
        if (
            type(self.max_output_tokens) is not int
            or not 1 <= self.max_output_tokens <= MAX_OUTPUT_TOKENS
            or type(self.input_budget_bytes) is not int
            or not 1 <= self.input_budget_bytes <= MAX_INPUT_BYTES
        ):
            raise DormantTextError("model_budget_route_unqualified")

    @property
    def route_digest(self) -> str:
        self.__post_init__()
        return synthetic_route_digest(self.max_output_tokens, self.input_budget_bytes)


@dataclass(frozen=True)
class PreparedSyntheticText:
    body: bytes = field(repr=False)
    request_digest: str
    reserved_tokens: int


def prepare_synthetic_deepseek_text(
    route: DeepSeekSyntheticRoute, messages: tuple[LLMMessage, ...]
) -> PreparedSyntheticText:
    """Exact immutable bytes and their digest. No external send or persistence."""
    if type(route) is not DeepSeekSyntheticRoute:
        raise DormantTextError("model_budget_route_unqualified")
    route.__post_init__()
    if type(messages) is not tuple or not 1 <= len(messages) <= MAX_MESSAGE_COUNT:
        raise DormantTextError("text_response_input_invalid")
    copied: list[dict[str, str]] = []
    content_chars = 0
    for message in messages:
        if (
            type(message) is not LLMMessage
            or type(message.role) is not str
            or message.role not in ("system", "user", "assistant")
            or type(message.content) is not str
            or message.tool_call_id is not None
            or message.tool_calls is not None
            or message.reasoning_content is not None
            or type(message.responses_items) is not tuple
            or message.responses_items
        ):
            raise DormantTextError("text_response_input_invalid")
        content_chars += len(message.content)
        if content_chars > route.input_budget_bytes:
            raise DormantTextError("model_input_budget_exhausted")
        try:
            message.content.encode("utf-8", errors="strict")
        except UnicodeError:
            raise DormantTextError("text_response_input_invalid") from None
        copied.append({"role": message.role, "content": message.content})
    if copied[-1]["role"] != "user" or not copied[-1]["content"].strip():
        raise DormantTextError("text_response_input_invalid")
    body = json.dumps(
        {
            "model": DEEPSEEK_MODEL,
            "messages": copied,
            "thinking": {"type": "disabled"},
            "max_tokens": route.max_output_tokens,
            "stream": False,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    if len(body) > route.input_budget_bytes:
        raise DormantTextError("model_input_budget_exhausted")
    reserved = len(body) + route.max_output_tokens
    if reserved > MAX_CONTEXT_TOKENS:
        raise DormantTextError("model_input_budget_exhausted")
    return PreparedSyntheticText(body, _digest_bytes(body), reserved)


@dataclass(frozen=True)
class SyntheticDeepSeekWire:
    """Only a test-stub boundary. No auth, arbitrary URL or mutable body."""

    endpoint: str
    body: bytes = field(repr=False)
    request_digest: str
    request_nonce: str
    provider_attempt_id: str


@dataclass(frozen=True)
class SyntheticDeepSeekReply:
    status_code: int
    body: bytes = field(repr=False)


@dataclass(frozen=True)
class SyntheticNotSent:
    """Explicit trusted stub fact that its simulated send did not happen."""


class SyntheticTextTransport(Protocol):
    def __call__(
        self, wire: SyntheticDeepSeekWire
    ) -> SyntheticDeepSeekReply | SyntheticNotSent: ...


@dataclass(frozen=True)
class DormantSyntheticTextResult:
    text: str = field(repr=False)
    usage: LLMUsage
    receipt_digest: str
    provider_attempt_id: str
    request_digest: str
    output_digest: str


def _reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate response key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> object:
    raise ValueError("Nonfinite response number")


def _parse_reply(reply: SyntheticDeepSeekReply) -> dict[str, object]:
    try:
        data = json.loads(
            reply.body.decode("utf-8", errors="strict"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except (ValueError, UnicodeError, RecursionError):
        raise DormantTextError("text_response_unknown") from None
    if (
        type(data) is not dict
        or data.get("object") != "chat.completion"
        or data.get("model") != DEEPSEEK_MODEL
    ):
        raise DormantTextError("text_response_unknown")
    return data


def _observed_usage(
    data: dict[str, object], route: DeepSeekSyntheticRoute, request: PreparedSyntheticText
) -> LLMUsage:
    raw = data.get("usage")
    if not isinstance(raw, dict):
        raise DormantTextError("model_usage_unknown")
    prompt, completion, total = (
        raw.get("prompt_tokens"),
        raw.get("completion_tokens"),
        raw.get("total_tokens"),
    )
    if (
        type(prompt) is not int
        or type(completion) is not int
        or type(total) is not int
        or not 0 < prompt <= len(request.body)
        or not 0 <= completion <= route.max_output_tokens
        or total != prompt + completion
        or total > request.reserved_tokens
        or total > MAX_CONTEXT_TOKENS
    ):
        raise DormantTextError("model_usage_unknown")
    return LLMUsage(prompt, completion, total)


def _qualified_text(data: dict[str, object], usage: LLMUsage) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise DormantTextError("text_response_unqualified")
    choice = choices[0]
    if (
        not isinstance(choice, dict)
        or type(choice.get("index")) is not int
        or choice.get("index") != 0
        or choice.get("finish_reason") != "stop"
    ):
        raise DormantTextError("text_response_unqualified")
    message = choice.get("message")
    if (
        not isinstance(message, dict)
        or set(message)
        - {"role", "content", "reasoning_content", "tool_calls", "server_tool_calls"}
        or message.get("role") != "assistant"
        or message.get("reasoning_content") not in (None, "")
        or message.get("tool_calls") not in (None, [])
        or message.get("server_tool_calls") not in (None, [])
    ):
        raise DormantTextError("text_response_unqualified")
    content = message.get("content")
    if type(content) is not str or not content.strip() or usage.completion_tokens == 0:
        raise DormantTextError("text_response_unqualified")
    try:
        content.encode("utf-8", errors="strict")
    except UnicodeError:
        raise DormantTextError("text_response_unqualified") from None
    return content


def _ledger_failure(exc: Exception) -> DormantTextError:
    code = exc.code if isinstance(exc, RunStopError) else None
    return DormantTextError(
        code
        if isinstance(code, str) and code in _LEDGER_ERRORS
        else "model_budget_store_unavailable"
    )


@dataclass(frozen=True)
class DormantDeepSeekTextAdapter:
    """One already enrolled TOKENS attempt; only injected synthetic transport.

    The expected request digest and original monotonic deadline are independent
    trusted admission inputs, not model arguments. The immutable wall deadline
    is verified against the ledger. A future live caller would need a separate
    real provider qualification and atomic publication/STOP boundary.
    """

    store: TaskRunStore = field(repr=False)
    route: DeepSeekSyntheticRoute
    envelope: ProviderBudgetEnvelope
    expected_request_digest: str
    original_monotonic_deadline: float
    transport: SyntheticTextTransport = field(repr=False)
    cancelled: Callable[[], bool] = field(default=_not_cancelled, repr=False)
    monotonic_clock: Callable[[], float] = field(default=monotonic, repr=False)
    wall_clock: Callable[[], datetime] = field(default=_utc_now, repr=False)

    def _checked_request(self, messages: tuple[LLMMessage, ...]) -> PreparedSyntheticText:
        if (
            type(self.store) is not TaskRunStore
            or type(self.envelope) is not ProviderBudgetEnvelope
            or not callable(self.transport)
            or not callable(self.cancelled)
            or not callable(self.wall_clock)
            or not callable(self.monotonic_clock)
        ):
            raise DormantTextError("text_response_admission_invalid")
        try:
            self.envelope.__post_init__()
            checked_provider_digest(self.expected_request_digest)
        except (ValueError, TypeError, AttributeError):
            raise DormantTextError("text_response_admission_invalid") from None
        request = prepare_synthetic_deepseek_text(self.route, messages)
        if not hmac.compare_digest(request.request_digest, self.expected_request_digest):
            raise DormantTextError("model_budget_request_changed")
        if (
            self.envelope.route_digest != self.route.route_digest
            or self.envelope.unit is not ProviderBudgetUnit.TOKENS
            or self.envelope.max_attempts != 1
        ):
            raise DormantTextError("model_budget_route_unqualified")
        if request.reserved_tokens > self.envelope.amount_cap:
            raise DormantTextError("model_budget_exhausted")
        return request

    def _check_deadline_and_cancel(self) -> None:
        try:
            cancelled = self.cancelled()
            now = self.wall_clock()
            mono = self.monotonic_clock()
            valid = (
                type(cancelled) is bool
                and type(now) is datetime
                and now.tzinfo is not None
                and now.utcoffset() is not None
                and type(mono) in (int, float)
                and type(self.original_monotonic_deadline) in (int, float)
                and math.isfinite(mono)
                and math.isfinite(self.original_monotonic_deadline)
                and self.original_monotonic_deadline > 0
            )
        except Exception:
            raise DormantTextError("text_response_admission_invalid") from None
        if not valid:
            raise DormantTextError("text_response_admission_invalid")
        if cancelled:
            raise DormantTextError("run_stop_fence_active")
        if (
            now >= checked_provider_time(self.envelope.deadline_at)
            or mono >= self.original_monotonic_deadline
        ):
            raise DormantTextError("model_budget_deadline_exhausted")

    def _require_live(self) -> None:
        self._check_deadline_and_cancel()
        env = self.envelope
        try:
            run = self.store.get(env.scope, env.task_run_id)
            stopped = self.store.run_stop_requested(env.scope.principal_id, env.task_run_id)
        except Exception as exc:
            raise _ledger_failure(exc) from None
        if (
            run.scope != env.scope
            or run.task_run_id != env.task_run_id
            or run.attempt_id != env.run_attempt_id
            or type(stopped) is not bool
        ):
            raise DormantTextError("model_budget_attempt_mismatch")
        if stopped:
            raise DormantTextError("run_stop_fence_active")
        if run.state is not RunState.RUNNING:
            raise DormantTextError("model_budget_run_not_running")
        self._check_deadline_and_cancel()

    def _require_budget(self, request: PreparedSyntheticText, *, pending: bool) -> None:
        env = self.envelope
        try:
            status = self.store.run_provider_budget_status(env.scope, env.task_run_id)
        except Exception as exc:
            raise _ledger_failure(exc) from None
        expected = {
            "status": "unconfirmed" if pending else "not_started",
            "unit": ProviderBudgetUnit.TOKENS.value,
            "amount_cap": env.amount_cap,
            "max_attempts": 1,
            "attempt_count": 1 if pending else 0,
            "pending_attempts": 1 if pending else 0,
            "deadline_at": env.deadline_at,
            "reserved_amount": request.reserved_tokens if pending else 0,
            "observed_amount": 0,
            "conservatively_charged_amount": 0,
            "remaining_amount": env.amount_cap - (request.reserved_tokens if pending else 0),
        }
        if status != expected:
            if status.get("status") == "not_enrolled":
                raise DormantTextError("model_budget_not_enrolled")
            if status.get("pending_attempts") == 1:
                raise DormantTextError("model_usage_unknown")
            if status.get("attempt_count") == 1:
                raise DormantTextError("model_budget_exhausted")
            raise DormantTextError("model_budget_attempt_mismatch")

    def _settle(
        self,
        wire: SyntheticDeepSeekWire,
        *,
        outcome: ProviderAttemptOutcome,
        reported_amount: int | None,
        receipt_kind: str,
        status_code: int | None = None,
        response_digest: str | None = None,
        output_digest: str | None = None,
    ) -> str:
        env = self.envelope
        # The receipt binds exact identity and response-byte hash; no text
        # or provider credential is recorded in the ledger.
        qualified = self.store.ordinary_ask_qualification(env.scope, env.task_run_id) is not None
        receipt: dict[str, object] = {
            "protocol": "synthetic_text_receipt_v1",
            "route_digest": env.route_digest,
            "request_digest": wire.request_digest,
            "request_nonce": wire.request_nonce,
            "provider_attempt_id": wire.provider_attempt_id,
            "receipt_kind": receipt_kind,
            "status_code": status_code,
            "response_digest": response_digest,
            "outcome": outcome.value,
            "reported_amount": reported_amount,
        }
        if qualified:
            receipt["output_digest"] = output_digest
        digest = sha256_hex(canonical_json(receipt))
        try:
            self.store.finish_provider_attempt(
                env.scope,
                env.task_run_id,
                wire.provider_attempt_id,
                run_attempt_id=env.run_attempt_id,
                route_digest=env.route_digest,
                unit=ProviderBudgetUnit.TOKENS,
                request_nonce=wire.request_nonce,
                request_digest=wire.request_digest,
                receipt_digest=digest,
                outcome=outcome,
                reported_amount=reported_amount,
                ordinary_receipt=(receipt_kind, status_code, response_digest, output_digest)
                if qualified
                else None,
            )
        except Exception as exc:
            raise _ledger_failure(exc) from None
        return digest

    def generate_text(self, messages: tuple[LLMMessage, ...]) -> DormantSyntheticTextResult:
        request = self._checked_request(messages)
        env = self.envelope
        self._require_live()
        self._require_budget(request, pending=False)
        nonce = str(uuid4())
        try:
            permit = self.store.reserve_provider_attempt(
                env.scope,
                env.task_run_id,
                run_attempt_id=env.run_attempt_id,
                route_digest=env.route_digest,
                unit=ProviderBudgetUnit.TOKENS,
                request_nonce=nonce,
                request_digest=request.request_digest,
                reserved_amount=request.reserved_tokens,
            )
            checked_provider_uuid(permit)
        except Exception as exc:
            raise _ledger_failure(exc) from None
        wire = SyntheticDeepSeekWire(
            DEEPSEEK_ENDPOINT, request.body, request.request_digest, nonce, permit
        )
        try:
            self._require_budget(request, pending=True)
            # Last operation before handing exact immutable bytes to the
            # injected stub: recheck STOP and original wall/monotonic bounds.
            self._require_live()
        except DormantTextError:
            # We know no stub invocation occurred. Conservatively charge the
            # full reservation; this does not authorize another attempt.
            self._settle(
                wire,
                outcome=ProviderAttemptOutcome.REFUSED,
                reported_amount=None,
                receipt_kind="pre_call_refused",
            )
            raise
        try:
            reply = self.transport(wire)
        except Exception:
            # Unknown simulated dispatch/usage stays pending; no retries.
            raise DormantTextError("text_response_unknown") from None
        if type(reply) is SyntheticNotSent:
            self._settle(
                wire,
                outcome=ProviderAttemptOutcome.REFUSED,
                reported_amount=None,
                receipt_kind="not_sent",
            )
            raise DormantTextError("text_response_refused")
        if (
            type(reply) is not SyntheticDeepSeekReply
            or type(reply.status_code) is not int
            or type(reply.body) is not bytes
            or len(reply.body) > MAX_REPLY_BYTES
        ):
            raise DormantTextError("text_response_unknown")
        reply_digest = _digest_bytes(reply.body)
        if reply.status_code in (425, 429):
            self._settle(
                wire,
                outcome=ProviderAttemptOutcome.REFUSED,
                reported_amount=None,
                receipt_kind="admission_refused",
                status_code=reply.status_code,
                response_digest=reply_digest,
            )
            raise DormantTextError("text_response_refused")
        if reply.status_code != 200:
            raise DormantTextError("text_response_unknown")
        data = _parse_reply(reply)
        usage = _observed_usage(data, self.route, request)
        # Exact response proof binds the accepted content digest alongside the
        # response-byte digest. Malformed results still settle observed usage,
        # but cannot obtain an output claim.
        text = None
        try:
            text = _qualified_text(data, usage)
        except DormantTextError:
            pass
        output_digest = sha256_hex(text) if text is not None else None
        digest = self._settle(
            wire,
            outcome=ProviderAttemptOutcome.OBSERVED,
            reported_amount=usage.total_tokens,
            receipt_kind="response",
            status_code=reply.status_code,
            response_digest=reply_digest,
            output_digest=output_digest,
        )
        if text is None or output_digest is None:
            raise DormantTextError("text_response_unqualified")
        self._require_live()
        return DormantSyntheticTextResult(
            text, usage, digest, wire.provider_attempt_id, wire.request_digest, output_digest
        )
