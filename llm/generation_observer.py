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
  unless the caller explicitly configured ``budget_chars`` (the model
  context limit source is TD contract K-13).
- Wiring (passing the observer into the loop) is Execution composition;
  this module deliberately does not import ``core.tool_loop``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from llm.prefix_stability import (
    PrefixSegment,
    PrefixSnapshot,
    PrefixStabilityReport,
    compare_prefixes,
    tool_schemas_segment,
)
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


@dataclass(frozen=True)
class GenerationObserverSummary:
    """Bounded aggregate over all observed iterations of a run."""

    observations: int
    max_total_chars: int
    min_prefix_reuse_ratio: float | None
    over_budget_iterations: int
    last: GenerationObservation | None


class GenerationObserver:
    """Callable observer for ``on_generation_request``.

    Keeps the previous snapshot for prefix comparison and bounded
    aggregates only; a long tool loop cannot grow observer memory with
    per-iteration history.
    """

    def __init__(self, *, budget_chars: int | None = None) -> None:
        if budget_chars is not None and budget_chars <= 0:
            raise ValueError("budget_chars must be > 0 when configured")
        self._budget_chars = budget_chars
        self._previous: PrefixSnapshot | None = None
        self._observations = 0
        self._max_total_chars = 0
        self._min_reuse: float | None = None
        self._over_budget_iterations = 0
        self._last: GenerationObservation | None = None

    def __call__(self, view: GenerationRequestViewLike) -> GenerationObservation:
        snapshot = _snapshot(view)
        prefix = compare_prefixes(self._previous, snapshot) if self._previous is not None else None
        system_chars = sum(
            len(segment.text) for segment in snapshot.segments if segment.kind == "system"
        )
        tool_schema_chars = sum(
            len(segment.text) for segment in snapshot.segments if segment.kind == "tool_schemas"
        )
        total_chars = snapshot.total_chars
        over_budget = None if self._budget_chars is None else total_chars > self._budget_chars
        observation = GenerationObservation(
            iteration=view.iteration,
            stream=view.stream,
            message_count=len(view.messages),
            system_chars=system_chars,
            history_chars=total_chars - system_chars - tool_schema_chars,
            tool_schema_chars=tool_schema_chars,
            total_chars=total_chars,
            tool_count=len(view.tools or ()),
            prefix=prefix,
            over_budget=over_budget,
        )
        self._previous = snapshot
        self._observations += 1
        self._max_total_chars = max(self._max_total_chars, total_chars)
        if prefix is not None:
            reuse = prefix.current_reuse_ratio
            self._min_reuse = reuse if self._min_reuse is None else min(self._min_reuse, reuse)
        if over_budget:
            self._over_budget_iterations += 1
        self._last = observation
        return observation

    def summary(self) -> GenerationObserverSummary:
        return GenerationObserverSummary(
            observations=self._observations,
            max_total_chars=self._max_total_chars,
            min_prefix_reuse_ratio=self._min_reuse,
            over_budget_iterations=self._over_budget_iterations,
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
