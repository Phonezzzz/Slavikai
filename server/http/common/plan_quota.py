"""ChatGPT-plan quota lock: preflight, proof and proven-success clear.

One seam for every generation entrypoint where a ChatGPT-plan route
can really run (UI chat/workspace send and its decision resumes,
approval/user-auth/restart continue, project command, plan draft,
plan runner, /v1 chat completions with a session plan override and
session-end summary). The lock is principal+provider scoped in the
hub storage; this module only decides when it may be read, set or
cleared:

- preflight: a locked plan provider refuses before the provider is
  dispatched (callers map the refusal to their own response shape);
- set: only a producer-typed ``quota_exhausted`` proof attributed to
  this plan provider (the generic ``chatgpt-plan`` attribution the
  plan brain emits, or the exact selected provider id). A bare 429,
  ``usage_unavailable``, ``outcome_unknown`` and a quota proof from a
  different (fallback) provider never set the plan lock;
- clear: only a proven provider success on the same selected plan
  provider. Local answers, cancellations, failures and results with
  no provider-backed runtime outcome never clear it. Fallback routes
  cannot contain a plan provider (route contract) and no fallback
  execution exists today, so a provider-backed success on the
  selected plan route is attributable to that provider; a nested
  typed error from another provider still blocks the clear.
"""

from __future__ import annotations

import math
from typing import Protocol

from aiohttp import web

from core.agent_response import AgentResponse
from core.auto_preset import AutoRunOutcome
from core.desktop_runtime import DesktopRunOutcome
from core.tool_loop import AgentToolLoopResult
from llm.types import LLMResult, is_chatgpt_plan_provider
from server.http.common.responses import error_response
from shared.auto_models import AutoRunStatus
from shared.models import JSONValue

PLAN_QUOTA_LOCKED_CODE = "chatgpt_plan_quota_locked"
PLAN_QUOTA_LOCKED_MESSAGE = (
    "Лимит ChatGPT plan исчерпан. Остаток и время сброса "
    "провайдер не сообщает; проверьте ChatGPT Usage и "
    "снимите блокировку вручную."
)

# Producer-typed contract fields (llm.route_contract.TypedProviderError
# .to_ui_dict). Anything else is not forwarded: an unbounded dict from
# a producer must not become an unbounded UI payload.
_TYPED_ERROR_KEYS = (
    "code",
    "provider",
    "retryable",
    "dispatch_state",
    "outcome_unknown",
    "status_code",
    "retry_after_seconds",
    "provider_error_code",
)
_MAX_TYPED_STRING_CHARS = 256
_MAX_TYPED_CODE_CHARS = 64
_MAX_TYPED_NUMBER = 10**15

# Documented provider codes that prove plan quota exhaustion. The
# typed ``code`` alone is a classification; the lock additionally
# requires the documented cause and a known (responded) outcome.
_PLAN_QUOTA_PROVIDER_CODES = frozenset(
    {"subscription_sharing_usage_limit_exceeded", "chatgpt_plan_quota"}
)


class PlanQuotaHub(Protocol):
    async def get_plan_quota_lock(self, principal_id: str, provider: str) -> str | None: ...

    async def set_plan_quota_lock(self, principal_id: str, provider: str) -> None: ...

    async def clear_plan_quota_lock(self, principal_id: str, provider: str) -> None: ...


def bounded_typed_error_payload(value: object) -> dict[str, JSONValue] | None:
    """Bounded typed-error block, or None when there is no usable code.

    Allowlisted keys only, bounded string lengths, finite bounded
    numbers, exact scalar types (bool is not int here). Overlong or
    non-finite fields are dropped, never truncated into a claim; an
    unusable ``code`` drops the whole block.
    """
    if not isinstance(value, dict):
        return None
    code = value.get("code")
    if (
        not isinstance(code, str)
        or not code
        or len(code) > _MAX_TYPED_CODE_CHARS
        or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_-." for char in code)
    ):
        return None
    payload: dict[str, JSONValue] = {"code": code}
    for key in _TYPED_ERROR_KEYS[1:]:
        if key not in value:
            continue
        item = value[key]
        if type(item) is bool:
            payload[key] = item
        elif type(item) is int:
            if abs(item) <= _MAX_TYPED_NUMBER:
                payload[key] = item
        elif type(item) is float:
            if math.isfinite(item) and abs(item) <= _MAX_TYPED_NUMBER:
                payload[key] = item
        elif isinstance(item, str) and len(item) <= _MAX_TYPED_STRING_CHARS:
            payload[key] = item
    return payload


def is_plan_quota_proof(value: object, provider: str) -> bool:
    """True only for a producer-proven quota exhaustion on ``provider``."""
    if not is_chatgpt_plan_provider(provider):
        return False
    typed = bounded_typed_error_payload(value)
    if typed is None:
        return False
    return (
        typed.get("code") == "quota_exhausted"
        and typed.get("provider") in {provider, "chatgpt-plan"}
        and typed.get("retryable") is False
        and typed.get("outcome_unknown") is False
        and typed.get("dispatch_state") == "responded"
        and typed.get("provider_error_code") in _PLAN_QUOTA_PROVIDER_CODES
    )


def plan_quota_locked_details(provider: str) -> dict[str, JSONValue]:
    return {
        "provider": provider,
        "typed_error": {"code": "quota_exhausted", "provider": provider},
    }


def plan_quota_locked_response(provider: str) -> web.Response:
    return error_response(
        status=409,
        message=PLAN_QUOTA_LOCKED_MESSAGE,
        error_type="conflict_error",
        code=PLAN_QUOTA_LOCKED_CODE,
        details=plan_quota_locked_details(provider),
    )


async def plan_quota_is_locked(hub: PlanQuotaHub, principal_id: str, provider: str) -> bool:
    """Preflight read: locked plan route for this principal+provider."""
    if not principal_id or not is_chatgpt_plan_provider(provider):
        return False
    return await hub.get_plan_quota_lock(principal_id, provider) is not None


def _loop_proven_success(result: AgentToolLoopResult) -> bool:
    # A clean loop with at least one iteration means the provider
    # answered (sync generate returned, or the stream reached Done);
    # error/cancelled/typed-error loops prove nothing about quota.
    return (
        result.error is None
        and not result.cancelled
        and result.typed_error is None
        and result.iterations >= 1
    )


def proven_provider_success(response: AgentResponse, *, cancelled: bool = False) -> bool:
    """True only when the provider demonstrably answered successfully.

    Local outcomes, cancellations, failures, approval pauses without
    a completed provider outcome and missing runtime results are not
    proof that quota is available again.
    """
    if cancelled or response.failure is not None:
        return False
    result = response.runtime_result
    if isinstance(result, LLMResult):
        return True
    if isinstance(result, AgentToolLoopResult):
        return _loop_proven_success(result)
    if isinstance(result, DesktopRunOutcome):
        return result.cleanup_failure is None and _loop_proven_success(result.loop_result)
    if isinstance(result, AutoRunOutcome):
        return (
            result.status is AutoRunStatus.COMPLETED
            and result.canonical_outcome is not None
            and result.canonical_outcome.is_full_done
        )
    # LocalResponseOutcome and None: no provider dispatch is proven.
    return False


async def record_plan_quota_outcome(
    hub: PlanQuotaHub,
    principal_id: str,
    provider: str,
    *,
    typed_error: object = None,
    proven_success: bool = False,
) -> str | None:
    """Set on quota proof, clear on proven success; else touch nothing.

    Returns ``"locked"``/``"cleared"`` when the lock was written, so
    callers/tests can observe the decision without re-reading storage.
    """
    if not principal_id or not is_chatgpt_plan_provider(provider):
        return None
    if is_plan_quota_proof(typed_error, provider):
        await hub.set_plan_quota_lock(principal_id, provider)
        return "locked"
    if proven_success:
        await hub.clear_plan_quota_lock(principal_id, provider)
        return "cleared"
    return None
