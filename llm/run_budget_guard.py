"""S1 at-wire reservation for explicitly qualified model routes.

The scope is bound only by the trusted synchronized Run loop, never by model
arguments. A transport retry uses the same durable cap. Unknown results leave
an outstanding reservation and must not be automatically repeated.

Two routes are qualified, each by one gate in this module: the local native
Ollama route and, temporarily for S1, the DeepSeek Flash route
(``qualified_deepseek_route``). Route name/endpoint/capability checks live
only here, never spread through core.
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

#: Temporary S1 qualified DeepSeek route identity. The endpoint is fixed in
#: ``llm.deepseek_brain``; a config may not move it.
DEEPSEEK_QUALIFIED_PROVIDER = "deepseek"
DEEPSEEK_QUALIFIED_MODEL = "deepseek-flash"
DEEPSEEK_QUALIFIED_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_QUALIFIED_CONTEXT_TOKENS = 1_048_576
DEEPSEEK_QUALIFIED_MAX_OUTPUT_TOKENS = 4096
DEEPSEEK_QUALIFIED_MAX_INPUT_CHARS = 65_536


def qualified_deepseek_route(config: ModelConfig | None) -> bool:
    """Exact S1 DeepSeek Flash qualification gate; pure, no I/O, no secrets.

    True only for the one temporary qualified route: provider ``deepseek``,
    model ``deepseek-flash``, fixed official endpoint (``base_url`` unset),
    no extra headers and no per-config API key override, non-thinking
    (``thinking_enabled`` False, no reasoning effort/summary), no web
    search, verified context bound exactly 1_048_576 tokens
    (``context_limit_source == "verified_capability"``), explicit output
    reserve 1..4096 tokens and explicit input char budget 1..65536.
    Anything missing or different is honestly unqualified (False); no
    default, estimate or fallback is substituted.
    """
    if config is None:
        return False
    return (
        config.provider == DEEPSEEK_QUALIFIED_PROVIDER
        and config.model == DEEPSEEK_QUALIFIED_MODEL
        and config.base_url is None
        and config.api_key is None
        and not config.extra_headers
        and config.thinking_enabled is False
        and config.reasoning_effort is None
        and config.reasoning_summary is not True
        and config.diffusing is not True
        and config.web_search_enabled is False
        and config.context_limit_source == "verified_capability"
        and type(config.context_limit_tokens) is int
        and config.context_limit_tokens == DEEPSEEK_QUALIFIED_CONTEXT_TOKENS
        and type(config.max_tokens) is int
        and 1 <= config.max_tokens <= DEEPSEEK_QUALIFIED_MAX_OUTPUT_TOKENS
        and type(config.input_budget_chars) is int
        and 1 <= config.input_budget_chars <= DEEPSEEK_QUALIFIED_MAX_INPUT_CHARS
    )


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

    def _check_live(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise GenerationCancelled("Cancelled before provider wire attempt")
        if self.expires_at_monotonic is not None and time.monotonic() >= self.expires_at_monotonic:
            raise ModelBudgetRefused("runtime_budget_exhausted")

    def reserve_local(self, config: ModelConfig, url: str, payload: dict[str, JSONValue]) -> str:
        # Only the selected, independently qualified local route may use this
        # contract; configurable char estimates are not exact token bounds.
        self._check_live()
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

    def reserve_deepseek(self, config: ModelConfig, payload: dict[str, JSONValue]) -> str:
        """Durable pre-wire reservation for the qualified DeepSeek route.

        The reserved token bound is conservative for the exact wire body:
        the ASCII-escaped JSON size in chars equals bytes sent, every token
        is at least one byte, plus the full explicit output reserve. It is
        never a chars<->tokens estimate of the prompt itself. Unknown
        outcomes keep the reservation outstanding (no finish call), so the
        attempt is never silently repeated or released.
        """
        self._check_live()
        try:
            if (
                not qualified_deepseek_route(config)
                or payload.get("model") != DEEPSEEK_QUALIFIED_MODEL
                or payload.get("thinking") != {"type": "disabled"}
                or "reasoning_effort" in payload
                or payload.get("stream") is True
                or type(payload.get("max_tokens")) is not int
                or payload.get("max_tokens") != config.max_tokens
            ):
                raise ModelBudgetRefused("model_budget_route_unqualified")
            assert config.input_budget_chars is not None and config.max_tokens is not None
            measured = measure_provider_payload(payload, budget_chars=config.input_budget_chars)
            if measured.over_budget:
                raise ModelBudgetRefused("model_input_budget_exhausted")
            bound = measured.payload_chars + config.max_tokens
            if bound > DEEPSEEK_QUALIFIED_CONTEXT_TOKENS:
                raise ModelBudgetRefused("model_input_budget_exhausted")
            route = sha256_hex(
                canonical_json(
                    {
                        "provider": config.provider,
                        "model": config.model,
                        "endpoint": DEEPSEEK_QUALIFIED_ENDPOINT,
                        "context_limit": DEEPSEEK_QUALIFIED_CONTEXT_TOKENS,
                        "max_output_tokens": config.max_tokens,
                        "input_budget_chars": config.input_budget_chars,
                        "protocol": "deepseek_flash_non_thinking_v1",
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
