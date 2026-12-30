"""Consumer for the Execution K-9 context transform seam (Slice 84).

Execution built ``transform_generation_request`` in ``core/tool_loop.py``
(PR #510): once per real generation iteration the callback receives a
deep-copied adapter-input view and returns ``None`` (no change) or a
``GenerationTransformResult`` replacing only the messages of that one
adapter call. A callback fault fails closed before the provider.

This module is the Intelligence side of that seam: it connects the pure
context pipeline (compaction -> working set -> preserved manifest ->
budget, ``llm.context_pipeline``) to the seam without importing the
Execution runtime. The composition root injects ``result_factory``
(``core.tool_loop.GenerationTransformResult`` in production), the route
budget (K-13, ``llm.route_limits``) and the preserved manifest.

Boundaries:

- Unknown char budget is observe-only. Without a verified
  ``input_budget_chars`` for the route the consumer measures and
  records an explicit unknown; it never compacts against an invented
  limit and never claims admission (K-9/K-13). A token-only limit
  stays ``partial``: chars are never converted to tokens, and the
  output reserve stays separately in tokens.
- A known char budget is enforced fail-closed. Tool schemas and the
  caller-declared fixed chars (adapter-injected system/policy text
  that is not in the view) are counted before generation through
  ``plan_route_prompt_assembly``; the remaining budget is the history
  budget for the pipeline. If the fixed part alone is infeasible, if
  the preserved set does not fit, or if a preserved manifest entry is
  missing after the pipeline, the consumer raises instead of sending
  an over-budget request or dropping protected facts; the seam turns
  that into ``generation_transform_failed`` and the provider is not
  called.
- Preserved set and tool pairs survive through the pipeline's own
  guarantees; roles and trust are not raised. A manifest entry of kind
  ``approval`` is a fact to preserve verbatim, not an approval, and
  the checkpoint produced by the pipeline is not an approval either.
- History carrying ``responses_items`` is not transformed: the
  checkpoint format cannot serialize stateless Responses context, so
  compaction could silently drop it. With an unknown budget the
  consumer records ``unsupported_history`` (measured including the
  ``responses_items`` JSON, never undercounted) and returns ``None``.
  With a known budget the limit is still enforced fail-closed: an
  over-budget or infeasible request raises instead of being sent
  untransformed; only a within-budget request passes unchanged.
  Supporting transformation of that shape is a separate slice.
- No durable storage: the last pipeline checkpoint payload/digest is
  exposed for the composition root; storing it and deciding resume
  stay with Execution (K-7). Wiring the consumer into Agent/Auto Run
  composition is Execution's step; this module only proves the
  consumer against the seam contract.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, NoReturn, Protocol, TypeVar

from llm.context_checkpoint import MemoryProvenanceRef
from llm.context_pipeline import ContextPipelineResult, run_context_pipeline
from llm.generation_observer import GenerationRequestViewLike
from llm.prefix_stability import PrefixSnapshot
from llm.preserved_manifest import PreservedManifest
from llm.prompt_assembly import plan_route_prompt_assembly
from llm.prompt_budget import message_chars, tool_schemas_chars
from llm.route_limits import RouteContextBudget
from llm.working_set import DEFAULT_MIN_STUB_CHARS
from shared.models import JSONValue, LLMMessage

#: Version of the consumer observation contract.
CONTEXT_TRANSFORM_VERSION = 1

TransformState = Literal[
    "observe_only",
    "unsupported_history",
    "within_budget_no_change",
    "transformed",
    "infeasible",
    "over_budget",
    "preserved_missing",
    "error",
]

TransformResultT = TypeVar("TransformResultT")
TransformResultCoT = TypeVar("TransformResultCoT", covariant=True)


class ContextTransformError(RuntimeError):
    """Known-budget transform cannot be honoured; fail closed.

    Raised instead of sending an over-budget request or dropping
    preserved facts. The Execution seam converts any callback fault
    into ``generation_transform_failed`` before the provider call.
    """


@dataclass(frozen=True)
class ContextTransformObservation:
    """One transform decision. Only data, chars; no message content."""

    version: int
    iteration: int
    stream: bool
    state: TransformState
    budget_state: Literal["unknown", "partial", "known"]
    input_budget_chars: int | None
    history_budget_chars: int | None
    fixed_chars: int
    tool_schema_chars: int
    original_chars: int
    final_chars: int | None
    over_budget: bool | None
    checkpoint_digest: str | None
    preserved_missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextTransformSummary:
    """Bounded aggregate over all transform decisions of a run."""

    decisions: int
    transformed: int
    observe_only: int
    failed: int
    last: ContextTransformObservation | None


class _ResultFactory(Protocol[TransformResultCoT]):
    def __call__(self, *, messages: tuple[LLMMessage, ...]) -> TransformResultCoT: ...


class ContextTransform[TransformResultT]:
    """Callable consumer for ``transform_generation_request``.

    One instance per run: it keeps the previous prefix snapshot for
    stability measurement inside the pipeline, the last checkpoint
    payload for the composition root, and bounded aggregates only, so
    a long tool loop cannot grow its memory per iteration.
    """

    def __init__(
        self,
        *,
        result_factory: _ResultFactory[TransformResultT],
        route_budget: RouteContextBudget | None = None,
        preserved_manifest: PreservedManifest | None = None,
        preserve_indices: Sequence[int] = (),
        memory_refs: Sequence[MemoryProvenanceRef] = (),
        fixed_chars: int = 0,
        min_stub_chars: int = DEFAULT_MIN_STUB_CHARS,
        measure_wire: Callable[[Sequence[LLMMessage], GenerationRequestViewLike], int]
        | None = None,
    ) -> None:
        if isinstance(fixed_chars, bool) or not isinstance(fixed_chars, int) or fixed_chars < 0:
            raise ValueError("fixed_chars must be a non-negative int")
        if (
            isinstance(min_stub_chars, bool)
            or not isinstance(min_stub_chars, int)
            or min_stub_chars <= 0
        ):
            raise ValueError("min_stub_chars must be a positive int")
        preserve = tuple(preserve_indices)
        for index in preserve:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError("preserve_indices must contain non-negative ints")
        self._result_factory = result_factory
        self._route_budget = route_budget
        self._preserved_manifest = preserved_manifest
        self._preserve_indices = preserve
        self._memory_refs = tuple(memory_refs)
        self._fixed_chars = fixed_chars
        self._min_stub_chars = min_stub_chars
        self._measure_wire = measure_wire
        self._previous_snapshot: PrefixSnapshot | None = None
        self._last_checkpoint_payload: dict[str, JSONValue] | None = None
        self._decisions = 0
        self._transformed = 0
        self._observe_only = 0
        self._failed = 0
        self._last: ContextTransformObservation | None = None

    @property
    def last_checkpoint_payload(self) -> dict[str, JSONValue] | None:
        """Serialized checkpoint of the last pipeline run, if any.

        Data for the composition root only: storing it and deciding
        resume belong to Execution (K-7); the payload is not an
        approval and raises no trust.
        """
        return deepcopy(self._last_checkpoint_payload)

    def summary(self) -> ContextTransformSummary:
        return ContextTransformSummary(
            decisions=self._decisions,
            transformed=self._transformed,
            observe_only=self._observe_only,
            failed=self._failed,
            last=self._last,
        )

    def _fit_pipeline(
        self,
        messages: Sequence[LLMMessage],
        view: GenerationRequestViewLike,
        history_budget: int,
        input_budget: int,
    ) -> ContextPipelineResult:
        # Pure bounded refitting of the same original history. No provider
        # calls, checkpoint writes, or replay during the fit. Preserve all
        # manifest entries. The final transport guard measures again.
        target = history_budget
        for _ in range(4):
            result = run_context_pipeline(
                messages,
                budget_chars=target,
                preserve_indices=self._preserve_indices,
                memory_refs=self._memory_refs,
                previous_prefix_snapshot=self._previous_snapshot,
                min_stub_chars=self._min_stub_chars,
                retain_observations=True,
                preserved_manifest=self._preserved_manifest,
            )
            if self._measure_wire is None:
                return result
            measured = self._measure_wire(result.messages, view)
            if measured <= input_budget or target <= 1 or result.over_budget:
                return result
            # Raw history length and escaped wire size differ by more
            # than a constant; reduce the raw target proportionally,
            # then measure the actual result again (never infer tokens).
            raw = sum(message_chars(m) for m in result.messages)
            target = max(1, min(target - 1, raw * input_budget // measured))
        return result

    def __call__(self, view: GenerationRequestViewLike) -> TransformResultT | None:
        messages = tuple(view.messages)
        tool_chars = tool_schemas_chars(view.tools)
        original_chars = sum(message_chars(message) for message in messages)
        budget = self._route_budget
        budget_state: Literal["unknown", "partial", "known"] = (
            budget.state if budget is not None else "unknown"
        )
        input_budget = budget.input_budget_chars if budget is not None else None

        if any(message.responses_items for message in messages):
            # Stateless Responses context cannot round-trip through
            # the checkpoint format; transforming could drop it
            # silently. Measure it honestly (including the
            # responses_items JSON) and still enforce a known
            # budget fail-closed; only unknown stays observe-only.
            full_chars = sum(_full_message_chars(message) for message in messages)
            if input_budget is None:
                self._record(
                    view,
                    state="unsupported_history",
                    budget_state=budget_state,
                    input_budget_chars=None,
                    history_budget_chars=None,
                    tool_schema_chars=tool_chars,
                    original_chars=full_chars,
                    final_chars=full_chars,
                    over_budget=None,
                    checkpoint_digest=None,
                )
                self._observe_only += 1
                return None
            history_budget = input_budget - tool_chars - self._fixed_chars
            if history_budget <= 0:
                self._fail(
                    view,
                    state="infeasible",
                    budget_state=budget_state,
                    input_budget_chars=input_budget,
                    history_budget_chars=None,
                    tool_schema_chars=tool_chars,
                    original_chars=full_chars,
                    final_chars=full_chars,
                    message=(
                        "context transform infeasible: fixed chars and tool "
                        "schemas leave no history budget within the known "
                        f"input budget ({input_budget} chars)"
                    ),
                )
            if full_chars > history_budget:
                self._fail(
                    view,
                    state="over_budget",
                    budget_state=budget_state,
                    input_budget_chars=input_budget,
                    history_budget_chars=history_budget,
                    tool_schema_chars=tool_chars,
                    original_chars=full_chars,
                    final_chars=full_chars,
                    message=(
                        "context transform cannot transform responses_items "
                        f"history ({full_chars} chars) and it exceeds the "
                        f"known history budget ({history_budget} chars)"
                    ),
                )
            self._record(
                view,
                state="unsupported_history",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=history_budget,
                tool_schema_chars=tool_chars,
                original_chars=full_chars,
                final_chars=full_chars,
                over_budget=False,
                checkpoint_digest=None,
            )
            self._observe_only += 1
            return None

        if budget is None or input_budget is None:
            # K-9/K-13: no verified char budget -> observe-only with
            # an explicit unknown, no invented limit, no compaction.
            self._record(
                view,
                state="observe_only",
                budget_state=budget_state,
                input_budget_chars=None,
                history_budget_chars=None,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                final_chars=original_chars,
                over_budget=None,
                checkpoint_digest=None,
            )
            self._observe_only += 1
            return None

        route_plan = plan_route_prompt_assembly(budget, tools=view.tools)
        plan = route_plan.plan
        if plan is None or not plan.feasible or plan.history_budget_chars is None:
            self._fail(
                view,
                state="infeasible",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=None,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                message=(
                    "context transform infeasible: tool schemas alone "
                    f"({tool_chars} chars) leave no history budget within "
                    f"the known input budget ({input_budget} chars)"
                ),
            )
        assert plan is not None and plan.history_budget_chars is not None
        history_budget = plan.history_budget_chars - self._fixed_chars
        if history_budget <= 0:
            self._fail(
                view,
                state="infeasible",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=None,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                message=(
                    "context transform infeasible: fixed chars "
                    f"({self._fixed_chars}) and tool schemas ({tool_chars}) "
                    f"leave no history budget within {input_budget} chars"
                ),
            )

        try:
            result = self._fit_pipeline(messages, view, history_budget, input_budget)
        except Exception:
            self._record(
                view,
                state="error",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=history_budget,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                final_chars=None,
                over_budget=None,
                checkpoint_digest=None,
            )
            self._failed += 1
            raise
        self._previous_snapshot = result.prefix_snapshot
        final_chars = sum(message_chars(message) for message in result.messages)
        wire_over = (
            self._measure_wire(result.messages, view) > input_budget
            if self._measure_wire is not None
            else False
        )
        missing = (
            result.preserved_verification.missing
            if result.preserved_verification is not None
            else ()
        )
        if missing:
            self._fail(
                view,
                state="preserved_missing",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=history_budget,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                final_chars=final_chars,
                checkpoint_digest=result.digest,
                preserved_missing=missing,
                message=("context transform lost preserved entries: " + ", ".join(missing)),
            )
        if result.over_budget if self._measure_wire is None else wire_over:
            self._fail(
                view,
                state="over_budget",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=history_budget,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                final_chars=final_chars,
                checkpoint_digest=result.digest,
                message=(
                    "context transform cannot fit preserved history "
                    f"({final_chars} chars) within the known history "
                    f"budget ({history_budget} chars) or exact wire cap ({input_budget} chars)"
                ),
            )

        self._last_checkpoint_payload = result.serialized_payload
        if result.messages == messages:
            self._record(
                view,
                state="within_budget_no_change",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=history_budget,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                final_chars=final_chars,
                over_budget=False,
                checkpoint_digest=result.digest,
            )
            return None

        try:
            transformed = self._result_factory(messages=result.messages)
        except Exception:
            self._record(
                view,
                state="error",
                budget_state=budget_state,
                input_budget_chars=input_budget,
                history_budget_chars=history_budget,
                tool_schema_chars=tool_chars,
                original_chars=original_chars,
                final_chars=final_chars,
                over_budget=False,
                checkpoint_digest=result.digest,
            )
            self._failed += 1
            raise
        self._record(
            view,
            state="transformed",
            budget_state=budget_state,
            input_budget_chars=input_budget,
            history_budget_chars=history_budget,
            tool_schema_chars=tool_chars,
            original_chars=original_chars,
            final_chars=final_chars,
            over_budget=False,
            checkpoint_digest=result.digest,
        )
        self._transformed += 1
        return transformed

    def _record(
        self,
        view: GenerationRequestViewLike,
        *,
        state: TransformState,
        budget_state: Literal["unknown", "partial", "known"],
        input_budget_chars: int | None,
        history_budget_chars: int | None,
        tool_schema_chars: int,
        original_chars: int,
        final_chars: int | None,
        over_budget: bool | None,
        checkpoint_digest: str | None,
        preserved_missing: tuple[str, ...] = (),
    ) -> ContextTransformObservation:
        observation = ContextTransformObservation(
            version=CONTEXT_TRANSFORM_VERSION,
            iteration=view.iteration,
            stream=view.stream,
            state=state,
            budget_state=budget_state,
            input_budget_chars=input_budget_chars,
            history_budget_chars=history_budget_chars,
            fixed_chars=self._fixed_chars,
            tool_schema_chars=tool_schema_chars,
            original_chars=original_chars,
            final_chars=final_chars,
            over_budget=over_budget,
            checkpoint_digest=checkpoint_digest,
            preserved_missing=preserved_missing,
        )
        self._decisions += 1
        self._last = observation
        return observation

    def _fail(
        self,
        view: GenerationRequestViewLike,
        *,
        state: TransformState,
        budget_state: Literal["unknown", "partial", "known"],
        input_budget_chars: int | None,
        history_budget_chars: int | None,
        tool_schema_chars: int,
        original_chars: int,
        message: str,
        final_chars: int | None = None,
        checkpoint_digest: str | None = None,
        preserved_missing: tuple[str, ...] = (),
    ) -> NoReturn:
        self._record(
            view,
            state=state,
            budget_state=budget_state,
            input_budget_chars=input_budget_chars,
            history_budget_chars=history_budget_chars,
            tool_schema_chars=tool_schema_chars,
            original_chars=original_chars,
            final_chars=final_chars,
            over_budget=True if state in ("over_budget", "infeasible") else None,
            checkpoint_digest=checkpoint_digest,
            preserved_missing=preserved_missing,
        )
        self._failed += 1
        raise ContextTransformError(message)


def _full_message_chars(message: LLMMessage) -> int:
    """Message size including stateless Responses context.

    ``message_chars`` omits ``responses_items``; the adapter does
    send them, so measuring without them would undercount exactly
    the long native tool loops this consumer exists for (same
    precedent as ``llm.generation_observer``).
    """
    if not message.responses_items:
        return message_chars(message)
    payload = {**message.to_provider_dict(), "responses_items": list(message.responses_items)}
    return len(json.dumps(payload, ensure_ascii=False, sort_keys=True))


__all__ = [
    "CONTEXT_TRANSFORM_VERSION",
    "ContextTransform",
    "ContextTransformError",
    "ContextTransformObservation",
    "ContextTransformSummary",
]
