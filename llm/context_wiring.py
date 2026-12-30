"""Production composition for K-9/K-13 context management (Slice 85).

Thin Intelligence layer binding the existing mechanisms to the Execution
transform seam (PR #510) at the Agent and Auto Run composition roots:

- ``llm.route_limits.route_context_budget`` — budget of the effective
  route from its ``ModelConfig`` (unknown/partial stay honest, chars are
  never converted to tokens, ``max_tokens`` is only the output reserve);
- ``llm.context_transform.ContextTransform`` — the seam consumer running
  the existing compaction/working-set pipeline under a known char
  budget and observing only otherwise;
- ``llm.generation_observer.GenerationObserver`` — adapter-input
  observation of the transformed request;
- ``llm.preserved_manifest`` — verbatim preservation proof for system
  instructions and the initial user task of this run.

Boundaries:

- One instance per run. Checkpoint payload, prefix snapshot, observer
  state and memory provenance live on the instance and never cross
  run/session/principal boundaries.
- No authority is inferred from message text: the manifest marks system
  instructions and the initial task as text that must survive verbatim,
  it does not create approvals or raise trust.
- The canonical Execution history, RunState, approvals and qualified
  tools are untouched; the seam replaces only one adapter input.
- Diagnostics are bounded aggregates without message content, private
  memory or credentials. Adapter-level observation is not the exact
  provider request body.
- A route without a configured char budget is observe-only: that is
  not an activated K-9 guarantee for the route, and the summary says so
  (``k9_active`` is False). Native Responses history
  (``responses_items``) is unsupported for compaction and is reported
  as such by the transform instead of being dropped or rewritten.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol

from config.system_prompts import THINKING_PROMPT
from llm.context_checkpoint import MemoryProvenanceRef
from llm.context_transform import ContextTransform
from llm.generation_observer import GenerationObserver, GenerationRequestViewLike
from llm.local_http_brain import DEFAULT_LOCAL_ENDPOINT, build_local_request_payload
from llm.preserved_manifest import PreservedManifest
from llm.preserved_selection import PreservedSelection
from llm.prompt_budget import measure_provider_payload
from llm.route_limits import RouteContextBudget, route_context_budget
from llm.types import ModelConfig, is_custom_provider_id
from shared.models import JSONValue, LLMMessage

if TYPE_CHECKING:
    from core.tool_loop import GenerationTransformResult


#: Providers whose brain injects ``THINKING_PROMPT`` as a system message
#: when ``thinking_enabled`` (verified in llm/*_brain.py ``_inject_system``).
#: DeepSeek sends a thinking field instead; ChatGPT plan sends
#: ``instructions``. Counting a prompt the adapter does not send would
#: shrink the history budget for no reason; missing one it does send
#: would break the budget guarantee, so the set mirrors the adapters.
_THINKING_PROMPT_PROVIDERS = frozenset({"openrouter", "inception", "local", "xai"})


def adapter_fixed_chars(config: ModelConfig | None) -> int:
    """Chars the brain adapter adds outside the loop messages.

    The model system prompt is injected by the adapter (it is not in
    the loop history), plus ``THINKING_PROMPT`` on routes whose adapter
    injects it. Components already present in messages (memory slots,
    policy instructions) are not counted again.
    """
    if config is None:
        return 0
    fixed = len(config.system_prompt) if config.system_prompt else 0
    if config.thinking_enabled and (
        config.provider in _THINKING_PROMPT_PROVIDERS or is_custom_provider_id(config.provider)
    ):
        fixed += len(THINKING_PROMPT)
    if config.provider == "xai" and config.web_search_enabled:
        # Adapter adds tools=[{"type": "web_search"}] + include fields
        # outside the loop tool list (llm/xai_brain.py).
        fixed += len('{"tools": [{"type": "web_search"}], "include": []}')
    return fixed


def preserved_manifest_for(messages: Sequence[LLMMessage]) -> PreservedManifest:
    """Manifest of verbatim-preserved text for one run.

    Derived from the single protected-message selection
    (``llm.preserved_selection``) that compaction, the working set
    and the pipeline also consume, so the manifest can never name a
    goal that compaction does not protect (DOT P2 on #517).
    """
    return PreservedSelection.select(messages).manifest(messages)


class _ContinuationLike(Protocol):
    """Structural view of ``core.tool_loop.ToolLoopContinuation``."""

    @property
    def config(self) -> ModelConfig | None: ...


def effective_route_config(
    current_config: ModelConfig | None,
    continuation: _ContinuationLike | None,
) -> ModelConfig | None:
    """Route config the generation will actually use for this run.

    Single source for the transform budget on resume (Slice 86):
    ``AgentToolLoop.run`` replaces the caller config with
    ``continuation.config`` when resuming, so building the production
    context from the current ``main_config`` applied another route's
    budget after a model switch between pause and resume. Every
    continuation composition root resolves its config through here.
    """
    if continuation is not None:
        return continuation.config
    return current_config


class ProductionContext[TransformResultT]:
    """Per-run transform + observer pair for one effective route."""

    def __init__(
        self,
        *,
        config: ModelConfig | None,
        initial_messages: Sequence[LLMMessage],
        result_factory: Callable[..., TransformResultT],
        memory_refs: Sequence[MemoryProvenanceRef] = (),
        preserved_manifest: PreservedManifest | None = None,
        extra_preserve_indices: Sequence[int] = (),
    ) -> None:
        self._config = config
        self.route_budget: RouteContextBudget | None = (
            route_context_budget(config) if config is not None else None
        )
        self.fixed_chars = adapter_fixed_chars(config)
        # One selection for manifest and preserve_indices: the exact
        # initial/current task indices compaction must keep, even
        # when a saved-preferences message precedes the real task.
        selection = PreservedSelection.select(initial_messages)

        # Pure projection of the native local request. The transport guard
        # repeats measurement on the actual payload immediately before send.
        def measure_wire(messages: Sequence[LLMMessage], view: GenerationRequestViewLike) -> int:
            assert config is not None
            payload = build_local_request_payload(
                config,
                list(messages),
                list(view.tools or ()),
                endpoint=config.base_url or DEFAULT_LOCAL_ENDPOINT,
                stream=view.stream,
            )
            return measure_provider_payload(payload).payload_chars

        self._transform: ContextTransform[TransformResultT] = ContextTransform(
            result_factory=result_factory,
            route_budget=self.route_budget,
            preserve_indices=tuple(
                sorted(set(selection.protected_indices) | set(extra_preserve_indices))
            ),
            preserved_manifest=(
                preserved_manifest
                if preserved_manifest is not None
                else selection.manifest(initial_messages)
            ),
            memory_refs=memory_refs,
            fixed_chars=self.fixed_chars,
            measure_wire=(
                measure_wire
                if config is not None
                and config.provider == "local"
                and config.context_limit_source == "verified_capability"
                else None
            ),
        )
        self._observer = GenerationObserver(
            route_budget=self.route_budget,
            fixed_chars=self.fixed_chars,
        )

    @property
    def k9_active(self) -> bool:
        """True only when a configured char budget is enforced."""
        return self.route_budget is not None and self.route_budget.input_budget_chars is not None

    def transform(self, view: GenerationRequestViewLike) -> TransformResultT | None:
        """Seam callback: ``transform_generation_request``."""
        return self._transform(view)

    def observe(self, view: GenerationRequestViewLike) -> None:
        """Seam callback: ``on_generation_request`` (transformed input)."""
        self._observer(view)

    @property
    def last_checkpoint_payload(self) -> dict[str, JSONValue] | None:
        """Checkpoint data for the composition root; not durable resume."""
        return self._transform.last_checkpoint_payload

    def summary_dict(self) -> dict[str, JSONValue]:
        """Bounded, content-free diagnostics for tracer/state."""
        budget = self.route_budget
        transform = self._transform.summary()
        observer = self._observer.summary()
        last_transform = transform.last
        last_observation = observer.last
        return {
            "provider": self._config.provider if self._config else None,
            "model": self._config.model if self._config else None,
            "k9_active": self.k9_active,
            "budget_state": budget.state if budget else "unknown",
            "limit_source": budget.limit_source if budget else None,
            "input_budget_chars": budget.input_budget_chars if budget else None,
            "context_limit_tokens": budget.context_limit_tokens if budget else None,
            "output_reserve_tokens": (budget.effective_output_reserve_tokens if budget else None),
            "output_reserve_sent": budget.output_reserve_sent if budget else None,
            "fixed_chars": self.fixed_chars,
            "transform_decisions": transform.decisions,
            "transformed": transform.transformed,
            "observe_only": transform.observe_only,
            "transform_failed": transform.failed,
            "last_transform_state": last_transform.state if last_transform else None,
            "last_original_chars": last_transform.original_chars if last_transform else None,
            "last_final_chars": last_transform.final_chars if last_transform else None,
            "last_over_budget": last_transform.over_budget if last_transform else None,
            "checkpoint_digest": (last_transform.checkpoint_digest if last_transform else None),
            "preserved_missing": (list(last_transform.preserved_missing) if last_transform else []),
            "observations": observer.observations,
            "max_total_chars": observer.max_total_chars,
            "over_budget_iterations": observer.over_budget_iterations,
            "unknown_budget_iterations": observer.unknown_budget_iterations,
            "min_prefix_reuse_ratio": observer.min_prefix_reuse_ratio,
            "last_observed_total_chars": (
                last_observation.total_chars if last_observation else None
            ),
            "last_observed_over_budget": (
                last_observation.over_budget if last_observation else None
            ),
        }


def log_context_summary(tracer: object, context: ProductionContext[object], route: str) -> None:
    """Persist the content-free transform summary; never break a run.

    Every production composition root (Agent, Auto, Desktop, resume,
    plan step/compiler) records the same bounded diagnostics so the
    K-9/K-13 outcome is observable after the run, not only in Agent
    chat and Auto state.
    """
    try:
        log = getattr(tracer, "log", None)
        if log is None:
            return
        log("context_transform", f"route={route}", {"route": route, **context.summary_dict()})
    except Exception:  # noqa: BLE001 - diagnostics never break a run
        pass


def build_production_context(
    *,
    config: ModelConfig | None,
    initial_messages: Sequence[LLMMessage],
    result_factory: Callable[..., GenerationTransformResult],
    memory_refs: Sequence[MemoryProvenanceRef] = (),
    preserved_manifest: PreservedManifest | None = None,
    extra_preserve_indices: Sequence[int] = (),
) -> ProductionContext[GenerationTransformResult]:
    """Build the per-run context pair for Agent / Auto Run composition."""
    return ProductionContext(
        config=config,
        initial_messages=initial_messages,
        result_factory=result_factory,
        memory_refs=memory_refs,
        preserved_manifest=preserved_manifest,
        extra_preserve_indices=extra_preserve_indices,
    )
