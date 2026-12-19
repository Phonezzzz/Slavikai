"""Consumer for the Execution generation-request observer seam (Slice 17).

Execution built ``on_generation_request`` in ``core/tool_loop.py`` so
Intelligence can measure every tool-loop iteration, not only the first.
This module is the Intelligence side of that seam: a callable observer
that turns each frozen adapter-input view into a frozen observation
(chars per component, prefix stability against the previous iteration,
explicit-budget verdict) and keeps only bounded aggregates.

Boundaries, mirroring the seam contract:

- Observe-only. The observer receives copies; nothing it computes can
  reach the provider, and it never mutates the view.
- Adapter input, not provider body. The brain adapter may inject a
  system prompt, serialize schemas and set limits afterwards; those
  bytes are not visible here and are not claimed.
- Chars, not tokens, and no invented budget: ``over_budget`` is ``None``
  unless an explicit char budget is known — either ``budget_chars`` or a
  ``RouteContextBudget`` with ``input_budget_chars`` (K-13,
  ``llm/route_limits.py``). A token-only limit stays ``partial`` and
  yields no char verdict; chars are never converted to tokens.
- Wiring (passing the observer into the loop) is Execution composition;
  this module deliberately does not import ``core.tool_loop``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from llm.prefix_stability import (
    PrefixSegment,
    PrefixSnapshot,
    PrefixStabilityReport,
    compare_prefixes,
    tool_schemas_segment,
)
from llm.prompt_budget import message_chars, tool_schemas_chars
from llm.route_limits import RouteContextBudget
from llm.types import ToolSpec
from shared.models import LLMMessage


class GenerationRequestViewLike(Protocol):
    """Structural shape of ``core.tool_loop.GenerationRequestView``."""

    @property
    def iteration(self) -> int: ...

    @property
    def stream(self) -> bool: ...

    @property
    def messages(self) -> Sequence[LLMMessage]: ...

    @property
    def tools(self) -> Sequence[ToolSpec] | None: ...


@dataclass(frozen=True)
class GenerationObservation:
    """One measured iteration. Only data, chars."""

    iteration: int
    stream: bool
    message_count: int
    system_chars: int
    history_chars: int
    tool_schema_chars: int
    total_chars: int
    tool_count: int
    prefix: PrefixStabilityReport | None
    over_budget: bool | None
    fixed_chars: int = 0
    budget_chars: int | None = None
    budget_state: Literal["unknown", "partial", "known", "explicit_chars"] = "unknown"
    context_limit_tokens: int | None = None
    output_reserve_tokens: int | None = None
    output_reserve_sent: bool | None = None
    limit_source: str | None = None


@dataclass(frozen=True)
class GenerationObserverSummary:
    """Bounded aggregate over all observed iterations of a run."""

    observations: int
    max_total_chars: int
    min_prefix_reuse_ratio: float | None
    over_budget_iterations: int
    unknown_budget_iterations: int
    last: GenerationObservation | None


class GenerationObserver:
    """Callable observer for ``on_generation_request``.

    Keeps the previous snapshot for prefix comparison and bounded
    aggregates only; a long tool loop cannot grow observer memory with
    per-iteration history.
    """

    def __init__(
        self,
        *,
        budget_chars: int | None = None,
        route_budget: RouteContextBudget | None = None,
        fixed_chars: int = 0,
    ) -> None:
        if isinstance(fixed_chars, bool) or not isinstance(fixed_chars, int) or fixed_chars < 0:
            raise ValueError("fixed_chars must be a non-negative int")
        self._fixed_chars = fixed_chars
        if budget_chars is not None and (
            isinstance(budget_chars, bool) or not isinstance(budget_chars, int) or budget_chars <= 0
        ):
            raise ValueError("budget_chars must be > 0 when configured")
        if (
            route_budget is not None
            and budget_chars is not None
            and route_budget.input_budget_chars != budget_chars
        ):
            raise ValueError("budget_chars conflicts with route_budget input_budget_chars")
        self._route_budget = route_budget
        self._budget_chars = (
            budget_chars
            if budget_chars is not None
            else (route_budget.input_budget_chars if route_budget is not None else None)
        )
        self._previous: PrefixSnapshot | None = None
        self._observations = 0
        self._max_total_chars = 0
        self._min_reuse: float | None = None
        self._over_budget_iterations = 0
        self._unknown_budget_iterations = 0
        self._last: GenerationObservation | None = None

    def __call__(self, view: GenerationRequestViewLike) -> GenerationObservation:
        snapshot = _snapshot(view)
        prefix = compare_prefixes(self._previous, snapshot) if self._previous is not None else None
        # Budget verdict uses the same unit as the transform consumer
        # (llm.prompt_budget.message_chars + tool_schemas_chars + fixed
        # adapter chars), so observer and transform cannot disagree on
        # over_budget for the same input. Prefix stability keeps its
        # own serialized-text unit inside the prefix report.
        system_chars = sum(
            _observed_message_chars(message)
            for message in view.messages
            if message.role == "system"
        )
        history_chars = sum(
            _observed_message_chars(message)
            for message in view.messages
            if message.role != "system"
        )
        tool_schema_chars = tool_schemas_chars(view.tools)
        total_chars = system_chars + history_chars + tool_schema_chars + self._fixed_chars
        over_budget = None if self._budget_chars is None else total_chars > self._budget_chars
        observation = GenerationObservation(
            iteration=view.iteration,
            stream=view.stream,
            message_count=len(view.messages),
            system_chars=system_chars,
            history_chars=history_chars,
            fixed_chars=self._fixed_chars,
            tool_schema_chars=tool_schema_chars,
            total_chars=total_chars,
            tool_count=len(view.tools or ()),
            prefix=prefix,
            over_budget=over_budget,
            budget_chars=self._budget_chars,
            budget_state=(
                self._route_budget.state
                if self._route_budget is not None
                else ("explicit_chars" if self._budget_chars is not None else "unknown")
            ),
            context_limit_tokens=(
                self._route_budget.context_limit_tokens if self._route_budget is not None else None
            ),
            output_reserve_tokens=(
                self._route_budget.effective_output_reserve_tokens
                if self._route_budget is not None
                else None
            ),
            output_reserve_sent=(
                self._route_budget.output_reserve_sent if self._route_budget is not None else None
            ),
            limit_source=(
                self._route_budget.limit_source if self._route_budget is not None else None
            ),
        )
        self._previous = snapshot
        self._observations += 1
        self._max_total_chars = max(self._max_total_chars, total_chars)
        if prefix is not None:
            reuse = prefix.current_reuse_ratio
            self._min_reuse = reuse if self._min_reuse is None else min(self._min_reuse, reuse)
        if over_budget:
            self._over_budget_iterations += 1
        if over_budget is None:
            self._unknown_budget_iterations += 1
        self._last = observation
        return observation

    def summary(self) -> GenerationObserverSummary:
        return GenerationObserverSummary(
            observations=self._observations,
            max_total_chars=self._max_total_chars,
            min_prefix_reuse_ratio=self._min_reuse,
            over_budget_iterations=self._over_budget_iterations,
            unknown_budget_iterations=self._unknown_budget_iterations,
            last=self._last,
        )


def _snapshot(view: GenerationRequestViewLike) -> PrefixSnapshot:
    segments: list[PrefixSegment] = []
    for index, message in enumerate(view.messages):
        segments.append(
            PrefixSegment(
                name=f"message:{index}:{message.role}",
                kind="system" if message.role == "system" else "history",
                text=_message_text(message),
                stable=message.role == "system",
            )
        )
    if view.tools:
        segments.append(tool_schemas_segment(view.tools))
    return PrefixSnapshot(segments=tuple(segments))


def _message_text(message: LLMMessage) -> str:
    payload = message.to_provider_dict()
    if message.responses_items:
        # to_provider_dict omits stateless Responses context, but the
        # adapter does send it; measuring without it would undercount
        # exactly the long tool loops this observer exists for.
        payload = {**payload, "responses_items": list(message.responses_items)}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _observed_message_chars(message: LLMMessage) -> int:
    """Transform-unit size of one message, incl. Responses items."""
    total = message_chars(message)
    if message.responses_items:
        total += len(json.dumps(list(message.responses_items), ensure_ascii=False))
    return total
