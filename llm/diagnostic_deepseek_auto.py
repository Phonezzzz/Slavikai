"""One explicitly injected, synthetic diagnostic Auto run.

No production transport, credentials, or public selection mechanism. The
existing Run ledger counts request reservations, not tokens or monetary spend.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from _thread import LockType
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol, TypedDict
from uuid import uuid4

from llm.brain_base import Brain
from llm.cancellation import GenerationCancelled, cancellation_requested
from llm.deepseek_brain import DEEPSEEK_ENDPOINT, DeepSeekBrain
from llm.retry import ProviderRequestError
from llm.stream_model import validate_sync_result
from llm.strict_json import loads_strict
from llm.types import LLMResult, LLMUsage, ModelConfig, ToolCall, ToolSpec
from shared.models import LLMMessage
from shared.provider_budget import (
    ProviderAttemptOutcome,
    ProviderBudgetEnvelope,
    ProviderBudgetUnit,
)
from shared.task_run import RunScope, RunState, TaskRun

MODEL = "deepseek-flash"
CONTEXT_LIMIT = 1_048_576
MAX_INPUT_BYTES = 65_536
MAX_OUTPUT = 4096
MAX_REQUESTS = 4
MAX_REPLY_BYTES = 128 * 1024
TOOLS = frozenset({"workspace_list", "workspace_read", "workspace_search"})


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _body(data: object) -> bytes:
    return json.dumps(
        data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def qualified(config: ModelConfig | None) -> bool:
    return (
        config is not None
        and config.provider == "deepseek"
        and config.model == MODEL
        and config.base_url is None
        and config.api_key is None
        and not config.extra_headers
        and config.context_limit_source == "verified_capability"
        and config.context_limit_tokens == CONTEXT_LIMIT
        and config.max_tokens is not None
        and 1 <= config.max_tokens <= MAX_OUTPUT
        and config.input_budget_chars is not None
        and 1 <= config.input_budget_chars <= MAX_INPUT_BYTES
        and not config.thinking_enabled
        and config.reasoning_effort is None
        and not config.reasoning_summary
        and not config.reasoning_summary_wait
        and not config.diffusing
        and not config.web_search_enabled
        and DEEPSEEK_ENDPOINT == "https://api.deepseek.com/chat/completions"
    )


@dataclass(frozen=True)
class DiagnosticReply:
    status: int
    body: bytes = field(repr=False)


SyntheticReply = DiagnosticReply  # Previous synthetic fixture interface.


class SyntheticTransport(Protocol):
    def __call__(
        self, body: bytes, *, deadline: datetime, cancelled: Callable[[], bool]
    ) -> DiagnosticReply: ...


class Ledger(Protocol):
    def run_stop_requested(self, principal_id: str, run_id: str) -> bool: ...

    def enroll_provider_budget(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        expected_version: int,
        envelope: ProviderBudgetEnvelope,
    ) -> None: ...
    def reserve_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        run_attempt_id: str,
        route_digest: str,
        unit: ProviderBudgetUnit,
        request_nonce: str,
        request_digest: str,
        reserved_amount: int,
    ) -> str: ...
    def finish_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        provider_attempt_id: str,
        *,
        run_attempt_id: str,
        route_digest: str,
        unit: ProviderBudgetUnit,
        request_nonce: str,
        request_digest: str,
        receipt_digest: str,
        outcome: ProviderAttemptOutcome,
        reported_amount: int | None,
    ) -> None: ...


class _AttemptArgs(TypedDict):
    run_attempt_id: str
    route_digest: str
    unit: ProviderBudgetUnit
    request_nonce: str
    request_digest: str


class DiagnosticRefused(RuntimeError):
    """No additional request admitted."""


@dataclass(frozen=True)
class DiagnosticBinding:
    envelope: ProviderBudgetEnvelope
    config: ModelConfig
    workspace_root: Path
    transport: SyntheticTransport = field(repr=False)
    deadline_monotonic: float
    current: Callable[[], bool] = field(repr=False, compare=False)
    _closed: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)
    _response_ids: set[str] = field(default_factory=set, repr=False, compare=False)
    _receipt_lock: LockType = field(default_factory=threading.Lock, repr=False, compare=False)

    def matches(self, run: TaskRun, config: ModelConfig | None, workspace_root: Path) -> bool:
        return (
            (run.scope, run.task_run_id, run.attempt_id)
            == (self.envelope.scope, self.envelope.task_run_id, self.envelope.run_attempt_id)
            and config == self.config
            and qualified(config)
            and workspace_root == self.workspace_root
            and self.live()
        )

    def live(self) -> bool:
        return (
            not self._closed.is_set()
            and time.monotonic() < self.deadline_monotonic
            and datetime.now(UTC) < self.deadline
            and self.current()
        )

    def claim_response_identity(self, identity: str) -> None:
        with self._receipt_lock:
            if identity in self._response_ids or len(self._response_ids) >= MAX_REQUESTS:
                raise ValueError("Repeated diagnostic response")
            self._response_ids.add(identity)

    @property
    def deadline(self) -> datetime:
        return datetime.fromisoformat(self.envelope.deadline_at)


class SyntheticDeepSeekAutoGate:
    """Process-local test injection, scoped to one owned session and one Run."""

    def __init__(
        self,
        *,
        scope: RunScope,
        session_incarnation: str,
        config: ModelConfig,
        workspace_root: Path,
        transport: SyntheticTransport,
    ) -> None:
        if not qualified(config) or not workspace_root.is_absolute() or not session_incarnation:
            raise ValueError("Unqualified diagnostic route")
        self.scope = scope
        self.session_incarnation = session_incarnation
        self.config = config
        self.workspace_root = workspace_root
        self._transport = transport
        self._id = str(uuid4())
        self._lock = threading.Lock()
        self._used = False

    def preflight(self) -> bool:
        return not self._used

    def _route_evidence(self) -> dict[str, object]:
        return {"protocol": "synthetic_deepseek_auto_requests_v1"}

    def _deadline(self) -> datetime:
        return datetime.now(UTC) + timedelta(seconds=120)

    def eligible(
        self, scope: RunScope, session_incarnation: str, config: ModelConfig, workspace_root: Path
    ) -> bool:
        return (
            scope == self.scope
            and session_incarnation == self.session_incarnation
            and config == self.config
            and workspace_root == self.workspace_root
            and not self._used
        )

    def enroll(
        self,
        store: Ledger,
        run: TaskRun,
        session_incarnation: str,
        config: ModelConfig,
        workspace_root: Path,
        *,
        current: Callable[[], bool],
    ) -> DiagnosticBinding:
        with self._lock:
            if (
                not self.eligible(run.scope, session_incarnation, config, workspace_root)
                or run.state != RunState.ADMITTED
            ):
                raise DiagnosticRefused("diagnostic_route_unavailable")
            # Consume even if enrollment fails; no replay of a split outcome.
            self._used = True
            route = _digest(
                _body(
                    {
                        **self._route_evidence(),
                        "gate": self._id,
                        "incarnation": session_incarnation,
                        "provider": "deepseek",
                        "model": MODEL,
                        "endpoint": DEEPSEEK_ENDPOINT,
                        "context": CONTEXT_LIMIT,
                        "max_output": config.max_tokens,
                        "input_bytes": MAX_INPUT_BYTES,
                        "tools": sorted(TOOLS),
                    }
                )
            )
            envelope = ProviderBudgetEnvelope(
                run.scope,
                run.task_run_id,
                run.attempt_id,
                route,
                ProviderBudgetUnit.REQUESTS,
                MAX_REQUESTS,
                MAX_REQUESTS,
                self._deadline().isoformat(),
            )
            store.enroll_provider_budget(
                run.scope, run.task_run_id, expected_version=run.version, envelope=envelope
            )
            return DiagnosticBinding(
                envelope, config, workspace_root, self._transport, time.monotonic() + 120, current
            )


def _parse_reply(reply: SyntheticReply, tools: set[str], max_output: int) -> tuple[str, LLMResult]:
    if (
        type(reply) is not SyntheticReply
        or type(reply.status) is not int
        or reply.status != 200
        or type(reply.body) is not bytes
        or not 1 <= len(reply.body) <= MAX_REPLY_BYTES
    ):
        raise ValueError("Unconfirmed diagnostic reply")
    data = loads_strict(reply.body.decode("utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("model") != MODEL
        or "error" in data
        or data.get("object") != "chat.completion"
        or not isinstance(data.get("id"), str)
        or not data["id"]
        or len(data["id"]) > 256
        or any(not 33 <= ord(c) <= 126 for c in data["id"])
    ):
        raise ValueError("Unexpected diagnostic response identity")
    choices = data.get("choices")
    usage = data.get("usage")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(usage, dict):
        raise ValueError("Invalid response shape")
    choice = choices[0]
    if (
        not isinstance(choice, dict)
        or type(choice.get("index")) is not int
        or choice.get("index") != 0
    ):
        raise ValueError("Invalid choice")
    msg = choice.get("message")
    if (
        not isinstance(msg, dict)
        or msg.get("role") != "assistant"
        or msg.get("reasoning_content") not in (None, "")
        or msg.get("server_tool_calls") not in (None, [])
    ):
        raise ValueError("Unqualified assistant response")
    prompt, completion, total = (
        usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    )
    if (
        type(prompt) is not int
        or type(completion) is not int
        or type(total) is not int
        or prompt < 1
        or not 0 <= completion <= max_output
        or total != prompt + completion
        or total > CONTEXT_LIMIT
    ):
        raise ValueError("Unconfirmed diagnostic usage")
    details = usage.get("completion_tokens_details")
    if details is not None and (
        not isinstance(details, dict)
        or (
            "reasoning_tokens" in details
            and (type(details["reasoning_tokens"]) is not int or details["reasoning_tokens"] != 0)
        )
    ):
        raise ValueError("Unqualified reasoning usage")
    content = msg.get("content")
    raw_calls = msg.get("tool_calls")
    calls: list[ToolCall] = []
    ids: set[str] = set()
    if choice.get("finish_reason") == "tool_calls":
        if (
            not isinstance(raw_calls, list)
            or not 1 <= len(raw_calls) <= 8
            or content is not None
            and not isinstance(content, str)
        ):
            raise ValueError("Invalid tool result")
        for raw in raw_calls:
            if not isinstance(raw, dict) or raw.get("type") != "function":
                raise ValueError("Invalid tool result")
            identity, function = raw.get("id"), raw.get("function")
            if (
                not isinstance(identity, str)
                or not identity
                or len(identity) > 256
                or identity in ids
                or not isinstance(function, dict)
            ):
                raise ValueError("Invalid tool identity")
            name, args = function.get("name"), function.get("arguments")
            if not isinstance(name, str) or name not in tools or not isinstance(args, str):
                raise ValueError("Tool not in diagnostic snapshot")
            parsed = loads_strict(args)
            if not isinstance(parsed, dict):
                raise ValueError("Invalid tool arguments")
            ids.add(identity)
            calls.append(ToolCall(identity, name, parsed, args))
    elif (
        choice.get("finish_reason") != "stop"
        or raw_calls not in (None, [])
        or not isinstance(content, str)
        or not content.strip()
    ):
        raise ValueError("Unconfirmed terminal diagnostic response")
    text = content if isinstance(content, str) else ""
    validate_sync_result(text, None, calls)
    return data["id"], LLMResult(
        text=text, usage=LLMUsage(prompt, completion, total), tool_calls=calls
    )


class _ObservedRefusal(RuntimeError):
    def __init__(self, status: int) -> None:
        self.status = status
        super().__init__("provider_admission_refused")


def _conclusive_refusal(reply: DiagnosticReply) -> bool:
    if (
        type(reply) is not DiagnosticReply
        or type(reply.status) is not int
        or reply.status not in (401, 403, 429)
        or type(reply.body) is not bytes
        or not 1 <= len(reply.body) <= MAX_REPLY_BYTES
    ):
        return False
    try:
        data = loads_strict(reply.body.decode("utf-8"))
    except (ValueError, UnicodeError):
        return False
    if not isinstance(data, dict) or set(data) != {"error"}:
        return False
    error = data["error"]
    return (
        isinstance(error, dict) and isinstance(error.get("message"), str) and bool(error["message"])
    )


class DiagnosticDeepSeekBrain(Brain):
    supports_native_tools = True

    def __init__(self, binding: DiagnosticBinding, ledger: Ledger) -> None:
        self.binding = binding
        self.ledger = ledger
        # The existing exact builder is reused without a credential lookup.
        self._builder = DeepSeekBrain(api_key_provider=lambda: None)

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        raise DiagnosticRefused("diagnostic_requires_run")

    def generate_for_run(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None,
        tools: list[ToolSpec],
        cancellation_token: asyncio.Event | None,
    ) -> LLMResult:
        envelope = self.binding.envelope
        if config != self.binding.config or not qualified(config) or not self.binding.live():
            raise DiagnosticRefused("diagnostic_route_unavailable")
        assert config is not None and config.max_tokens is not None
        if cancellation_requested(cancellation_token):
            raise GenerationCancelled("Cancelled before diagnostic reservation")
        if any(tool.name not in TOOLS for tool in tools):
            raise DiagnosticRefused("diagnostic_tool_scope_mismatch")
        payload = self._builder.prepare_provider_payload(messages, config, tools, stream=False)
        if payload is None:
            raise DiagnosticRefused("diagnostic_payload_unavailable")
        payload["stream"] = False
        body = _body(payload)
        if not 1 <= len(body) <= MAX_INPUT_BYTES:
            raise DiagnosticRefused("diagnostic_input_limit")
        nonce = str(uuid4())
        digest = _digest(body)
        kwargs: _AttemptArgs = {
            "run_attempt_id": envelope.run_attempt_id,
            "route_digest": envelope.route_digest,
            "unit": ProviderBudgetUnit.REQUESTS,
            "request_nonce": nonce,
            "request_digest": digest,
        }
        try:
            attempt = self.ledger.reserve_provider_attempt(
                envelope.scope, envelope.task_run_id, reserved_amount=1, **kwargs
            )
        except Exception:
            raise DiagnosticRefused("diagnostic_reservation_refused") from None

        def closed() -> bool:
            return (
                cancellation_requested(cancellation_token)
                or not self.binding.live()
                or self.ledger.run_stop_requested(envelope.scope.principal_id, envelope.task_run_id)
            )

        try:
            if closed():
                raise RuntimeError("reservation pending")
            reply = self.binding.transport(
                body,
                deadline=self.binding.deadline,
                cancelled=closed,
            )
            if _conclusive_refusal(reply):
                self.binding._closed.set()
                # Full conservative request count. Not a monetary charge or token report.
                receipt = _digest(
                    _body(
                        {
                            "attempt": attempt,
                            "request": digest,
                            "status": reply.status,
                            "kind": "admission_refused",
                        }
                    )
                )
                self.ledger.finish_provider_attempt(
                    envelope.scope,
                    envelope.task_run_id,
                    attempt,
                    receipt_digest=receipt,
                    outcome=ProviderAttemptOutcome.REFUSED,
                    reported_amount=None,
                    **kwargs,
                )
                raise _ObservedRefusal(reply.status)
            identity, result = _parse_reply(reply, {t.name for t in tools}, config.max_tokens)
            self.binding.claim_response_identity(identity)
            assert result.usage is not None
            receipt = _digest(
                _body(
                    {
                        "attempt": attempt,
                        "request": digest,
                        "response": _digest(reply.body),
                        "status": reply.status,
                        "reported_tokens": [
                            result.usage.prompt_tokens,
                            result.usage.completion_tokens,
                            result.usage.total_tokens,
                        ],
                    }
                )
            )
            self.ledger.finish_provider_attempt(
                envelope.scope,
                envelope.task_run_id,
                attempt,
                receipt_digest=receipt,
                outcome=ProviderAttemptOutcome.OBSERVED,
                reported_amount=1,
                **kwargs,
            )
        except _ObservedRefusal as refusal:
            raise ProviderRequestError(
                provider="deepseek",
                kind="model",
                status_code=refusal.status,
                retryable=False,
                attempts=1,
                dispatch_state="responded",
            ) from None
        except Exception:
            # Unknown or unqualified response never releases an outstanding reservation.
            raise ProviderRequestError(
                provider="deepseek",
                kind="model",
                status_code=None,
                retryable=False,
                attempts=1,
                dispatch_state="unknown_sent",
            ) from None
        if cancellation_requested(cancellation_token) or self.ledger.run_stop_requested(
            envelope.scope.principal_id, envelope.task_run_id
        ):
            raise GenerationCancelled("Cancelled after diagnostic receipt")
        if not self.binding.live():
            raise DiagnosticRefused("diagnostic_deadline_exhausted")
        return result

    def tool_dispatch_guard(self, config: ModelConfig | None) -> Callable[[], None]:
        def guard() -> None:
            if config != self.binding.config or not self.binding.live():
                raise DiagnosticRefused("diagnostic_deadline_exhausted")

        return guard
