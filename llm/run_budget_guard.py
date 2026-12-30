"""S1 at-wire reservation for the explicitly qualified local model route.

The scope is bound only by the trusted synchronized Run loop, never by model
arguments. A transport retry uses the same durable cap. Unknown results leave
an outstanding reservation and must not be automatically repeated.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

from llm.cancellation import GenerationCancelled
from llm.ollama_native import native_ollama_route
from llm.prompt_budget import measure_provider_payload
from llm.types import LLMUsage, ModelConfig
from shared.models import JSONValue
from shared.task_run import RunScope, canonical_json, sha256_hex


class ModelBudgetRefused(RuntimeError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class ProviderBudgetAuthority(Protocol):
    def reserve_provider_attempt(
        self,
        scope: RunScope,
        task_run_id: str,
        *,
        route_digest: str,
        token_cap: int,
        reserved_tokens: int,
    ) -> str: ...

    def finish_provider_attempt(
        self, scope: RunScope, task_run_id: str, attempt_id: str, *, reported_tokens: int | None
    ) -> None: ...


_CODES = frozenset(
    {
        "model_budget_route_unqualified",
        "model_budget_run_not_running",
        "model_budget_route_changed",
        "model_token_budget_exhausted",
        "model_usage_unknown",
        "run_stop_fence_active",
        "run_dispatch_unresolved",
        "model_budget_attempt_mismatch",
    }
)


def _budget_error(exc: Exception) -> ModelBudgetRefused:
    code = getattr(exc, "code", None)
    return ModelBudgetRefused(
        code if isinstance(code, str) and code in _CODES else "model_budget_store_unavailable"
    )


@dataclass
class RunProviderBudget:
    authority: ProviderBudgetAuthority
    scope: RunScope
    run_id: str
    token_cap: int
    cancelled: Callable[[], bool] | None = None
    expires_at_monotonic: float | None = None
    wire_attempts: int = 0

    def reserve_local(self, config: ModelConfig, url: str, payload: dict[str, JSONValue]) -> str:
        # Only the selected, independently qualified local route may use this
        # contract; configurable char estimates are not exact token bounds.
        if self.cancelled is not None and self.cancelled():
            raise GenerationCancelled("Cancelled before provider wire attempt")
        if self.expires_at_monotonic is not None and time.monotonic() >= self.expires_at_monotonic:
            raise ModelBudgetRefused("runtime_budget_exhausted")
        try:
            parsed = urlsplit(url)
            options = payload.get("options")
            if (
                config.provider != "local"
                or parsed.scheme not in {"http", "https"}
                or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or config.context_limit_source != "verified_capability"
                or type(config.context_limit_tokens) is not int
                or type(config.max_tokens) is not int
                or not 1 <= config.max_tokens < config.context_limit_tokens
                or payload.get("model") != config.model
                or not native_ollama_route(config, url)
                or payload.get("truncate") is not False
                or payload.get("shift") is not False
                or payload.get("think") is not False
                or payload.get("stream") is not False
                or not isinstance(options, dict)
                or type(options.get("num_ctx")) is not int
                or options.get("num_ctx") != config.context_limit_tokens
                or type(options.get("num_predict")) is not int
                or options.get("num_predict") != config.max_tokens
            ):
                raise ModelBudgetRefused("model_budget_route_unqualified")
            # Exact ASCII-escaped JSON body size, equal to bytes sent by
            # the default requests/aiohttp JSON serializers. Not a token count.
            if type(config.input_budget_chars) is not int or config.input_budget_chars <= 0:
                raise ModelBudgetRefused("model_input_budget_unknown")
            if measure_provider_payload(
                payload, budget_chars=config.input_budget_chars
            ).over_budget:
                raise ModelBudgetRefused("model_input_budget_exhausted")
            bound = config.context_limit_tokens
            route = sha256_hex(
                canonical_json(
                    {
                        "provider": config.provider,
                        "model": config.model,
                        "endpoint": url,
                        "context_limit": bound,
                        "max_output_tokens": config.max_tokens,
                        "input_budget_chars": config.input_budget_chars,
                        "protocol": "ollama_native_no_truncate_v1",
                    }
                )
            )
            attempt = self.authority.reserve_provider_attempt(
                self.scope,
                self.run_id,
                route_digest=route,
                token_cap=self.token_cap,
                reserved_tokens=bound,
            )
            self.wire_attempts += 1
            return attempt
        except ModelBudgetRefused:
            raise
        except Exception as exc:
            raise _budget_error(exc) from exc

    def finish_refused(self, attempt: str) -> None:
        try:
            self.authority.finish_provider_attempt(
                self.scope, self.run_id, attempt, reported_tokens=None
            )
        except Exception as exc:
            raise _budget_error(exc) from exc

    def finish_observed(self, attempt: str, config: ModelConfig, usage: LLMUsage | None) -> None:
        if (
            usage is None
            or config.max_tokens is None
            or config.context_limit_tokens is None
            or usage.completion_tokens > config.max_tokens
            or usage.total_tokens > config.context_limit_tokens
        ):
            raise ModelBudgetRefused("model_usage_unknown")
        try:
            self.authority.finish_provider_attempt(
                self.scope,
                self.run_id,
                attempt,
                reported_tokens=usage.total_tokens,
            )
        except Exception as exc:
            raise _budget_error(exc) from exc


_SCOPE: ContextVar[RunProviderBudget | None] = ContextVar("run_provider_budget", default=None)


def current_provider_budget() -> RunProviderBudget | None:
    return _SCOPE.get()


@contextmanager
def bind_provider_budget(guard: RunProviderBudget) -> Iterator[None]:
    token = _SCOPE.set(guard)
    try:
        yield
    finally:
        _SCOPE.reset(token)
