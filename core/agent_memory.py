from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from core.batch_review import BatchReviewer
from core.response_preferences import ResponsePreferences, compose_response_preferences
from llm.capability_catalog import catalog_budget_chars, select_capabilities
from llm.context_checkpoint import MemoryProvenanceRef
from memory.canonical_aggregator import atom_display_summary
from memory.claim_extractor import ClaimExtractor
from memory.memory_retrieval import build_memory_capsule as build_memory_capsule_payload
from memory.memory_retrieval import display_atom_key
from shared.batch_review_models import (
    BatchReviewRun,
    CandidateStatus,
    PolicyRuleCandidate,
)
from shared.canonical_atom_models import (
    AtomStatus,
    CanonicalAtom,
    Claim,
    ClaimExtractionInput,
    ClaimType,
)
from shared.memory_companion_models import (
    FeedbackEvent,
    FeedbackLabel,
    FeedbackRating,
    InteractionLog,
)
from shared.models import JSONValue, LLMMessage, MemoryKind, ToolRequest, ToolResult
from shared.policy_models import (
    PolicyRule,
    PolicyScope,
    policy_action_from_json,
    policy_trigger_from_json,
)

if TYPE_CHECKING:
    from config.memory_config import MemoryConfig
    from core.run_contract import RunBudget
    from core.tool_gateway import ToolGateway
    from core.tracer import Tracer
    from memory.atom_embedding_index import AtomEmbeddingIndex
    from memory.canonical_aggregator import CanonicalAggregator
    from memory.canonical_atom_store import CanonicalAtomStore
    from memory.memory_companion_store import MemoryCompanionStore
    from memory.memory_manager import MemoryManager
    from memory.memory_retrieval import RetrievalConfig
    from memory.session_summarizer import SessionSummarizer
    from memory.vector_index import VectorIndex


_DEFAULT_POLICY_DECAY_HALF_LIFE_DAYS = 30
_EXPLICIT_MEMORY_PREFIX = re.compile(r"^\s*(?:запомни|remember)\b[:\-\s]*", re.IGNORECASE)
_FEEDBACK_LABEL_HINTS: dict[FeedbackLabel, tuple[str, str]] = {
    FeedbackLabel.OFF_TOPIC: ("fatal", "Держись темы вопроса."),
    FeedbackLabel.HALLUCINATION: ("major", "Проверь факты и избегай галлюцинаций."),
    FeedbackLabel.INCORRECT: ("major", "Проверяй корректность ответа."),
    FeedbackLabel.NO_SOURCES: ("major", "Добавляй источники при необходимости."),
    FeedbackLabel.TOO_LONG: ("minor", "Делай ответ короче."),
    FeedbackLabel.TOO_COMPLEX: ("minor", "Упрощай объяснение."),
    FeedbackLabel.OTHER: ("minor", "Улучшай качество ответа."),
}


class AgentMemoryMixin:
    if TYPE_CHECKING:
        logger: logging.Logger
        tracer: Tracer
        user_id: str
        session_id: str | None
        conversation_id: str
        response_preferences: ResponsePreferences
        short_term: list[LLMMessage]
        memory_config: MemoryConfig
        memory: MemoryManager
        vectors: VectorIndex
        _interaction_store: MemoryCompanionStore
        _claim_extractor: ClaimExtractor
        _canonical_aggregator: CanonicalAggregator
        _canonical_store: CanonicalAtomStore
        _atom_embedding_index: AtomEmbeddingIndex
        _session_summarizer: SessionSummarizer
        _retrieval_config: RetrievalConfig
        workspace_file_path: str | None
        workspace_file_content: str | None
        workspace_selection: str | None
        last_context_text: str | None
        last_hints_used: list[str]
        last_hints_meta: list[dict[str, str]]

        def _build_tool_gateway(
            self,
            *,
            pre_call: Callable[[ToolRequest], object | None] | None = None,
            post_call: Callable[[ToolRequest, ToolResult, object | None], None] | None = None,
            safe_mode_override: bool | None = None,
            confirmed_decision: bool = False,
            budget: RunBudget | None = None,
        ) -> ToolGateway: ...
        def _log_tool_interaction(
            self,
            raw_input: str,
            request: ToolRequest,
            result: ToolResult,
        ) -> None: ...

    def get_recent_feedback_events(self, limit: int = 50) -> list[FeedbackEvent]:
        return self._interaction_store.get_recent_feedback(user_id=self.user_id, limit=limit)

    def get_feedback_stats(self) -> dict[FeedbackRating, int]:
        return self._interaction_store.get_feedback_stats(user_id=self.user_id)

    def get_interaction_log(self, interaction_id: str) -> InteractionLog | None:
        return self._interaction_store.get_interaction(interaction_id)

    def run_batch_review(self, *, period_days: int) -> BatchReviewRun:
        reviewer = BatchReviewer(self._interaction_store)
        result = reviewer.run(user_id=self.user_id, period_days=period_days)
        self.tracer.log(
            "batch_review_completed",
            f"candidates={result.run.candidate_count}",
            {"run_id": result.run.batch_review_run_id, "period_days": period_days},
        )
        return result.run

    def get_recent_batch_review_runs(self, limit: int = 20) -> list[BatchReviewRun]:
        return self._interaction_store.get_recent_batch_review_runs(
            user_id=self.user_id,
            limit=limit,
        )

    def list_policy_rule_candidates(
        self,
        *,
        run_id: str | None = None,
        status: CandidateStatus | None = None,
        limit: int = 200,
    ) -> list[PolicyRuleCandidate]:
        return self._interaction_store.list_policy_rule_candidates(
            user_id=self.user_id,
            run_id=run_id,
            status=status,
            limit=limit,
        )

    def approve_policy_rule_candidate(
        self,
        *,
        candidate_id: str,
        scope: PolicyScope = PolicyScope.USER,
        decay_half_life_days: int = _DEFAULT_POLICY_DECAY_HALF_LIFE_DAYS,
        override_trigger_json: str | None = None,
        override_action_json: str | None = None,
        override_priority: int | None = None,
        override_confidence: float | None = None,
    ) -> PolicyRule:
        candidate = self._interaction_store.get_policy_rule_candidate(candidate_id=candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate not found: {candidate_id!r}")
        if candidate.user_id != self.user_id:
            raise ValueError("Candidate принадлежит другому user_id.")
        if candidate.status is not CandidateStatus.PROPOSED:
            raise ValueError(f"Candidate status must be proposed, got: {candidate.status.value!r}")
        if decay_half_life_days <= 0:
            raise ValueError("decay_half_life_days должен быть > 0.")

        trigger = (
            policy_trigger_from_json(override_trigger_json)
            if override_trigger_json is not None
            else candidate.proposed_trigger
        )
        action = (
            policy_action_from_json(override_action_json)
            if override_action_json is not None
            else candidate.proposed_action
        )
        priority = (
            override_priority if override_priority is not None else candidate.priority_suggestion
        )
        confidence = (
            float(override_confidence)
            if override_confidence is not None
            else candidate.confidence_suggestion
        )
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence должен быть в диапазоне 0..1.")

        feedback_ids = sorted({e.feedback_id for e in candidate.evidence if e.feedback_id})
        provenance = (
            f"batch_review_run_id:{candidate.batch_review_run_id};"
            f"candidate_id:{candidate.candidate_id}"
        )
        if len(feedback_ids) == 1:
            provenance += f";feedback_id:{feedback_ids[0]}"
        elif feedback_ids:
            provenance += f";feedback_ids:{','.join(feedback_ids)}"

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        rule = PolicyRule(
            rule_id=str(uuid.uuid4()),
            user_id=self.user_id,
            scope=scope,
            trigger=trigger,
            action=action,
            priority=priority,
            confidence=confidence,
            decay_half_life_days=decay_half_life_days,
            provenance=provenance,
            created_at=now,
            updated_at=now,
        )

        self._interaction_store.approve_policy_rule_candidate(
            candidate_id=candidate_id,
            user_id=self.user_id,
            approved_rule=rule,
            final_trigger=trigger,
            final_action=action,
            final_priority=priority,
            final_confidence=confidence,
            updated_at=now,
        )
        self.tracer.log(
            "policy_rule_approved",
            rule.rule_id,
            {"candidate_id": candidate_id, "run_id": candidate.batch_review_run_id},
        )
        return rule

    def update_policy_rule_candidate_suggestion(
        self,
        *,
        candidate_id: str,
        proposed_trigger_json: str,
        proposed_action_json: str,
        priority_suggestion: int,
        confidence_suggestion: float,
    ) -> PolicyRuleCandidate:
        candidate = self._interaction_store.get_policy_rule_candidate(candidate_id=candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate not found: {candidate_id!r}")
        if candidate.user_id != self.user_id:
            raise ValueError("Candidate принадлежит другому user_id.")
        if candidate.status is not CandidateStatus.PROPOSED:
            raise ValueError(f"Candidate status must be proposed, got: {candidate.status.value!r}")

        trigger = policy_trigger_from_json(proposed_trigger_json)
        action = policy_action_from_json(proposed_action_json)
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self._interaction_store.update_policy_rule_candidate_suggestion(
            candidate_id=candidate_id,
            user_id=self.user_id,
            proposed_trigger=trigger,
            proposed_action=action,
            priority_suggestion=priority_suggestion,
            confidence_suggestion=confidence_suggestion,
            updated_at=now,
        )
        self.tracer.log("policy_candidate_updated", candidate_id)
        updated = self._interaction_store.get_policy_rule_candidate(candidate_id=candidate_id)
        if updated is None:
            raise RuntimeError("Candidate missing after update (unexpected).")
        return updated

    def reject_policy_rule_candidate(self, *, candidate_id: str) -> None:
        candidate = self._interaction_store.get_policy_rule_candidate(candidate_id=candidate_id)
        if candidate is None:
            raise ValueError(f"Candidate not found: {candidate_id!r}")
        if candidate.user_id != self.user_id:
            raise ValueError("Candidate принадлежит другому user_id.")
        if candidate.status is not CandidateStatus.PROPOSED:
            raise ValueError(f"Candidate status must be proposed, got: {candidate.status.value!r}")

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        self._interaction_store.reject_policy_rule_candidate(
            candidate_id=candidate_id,
            user_id=self.user_id,
            updated_at=now,
        )
        self.tracer.log("policy_candidate_rejected", candidate_id)

    def build_memory_save_preview(
        self,
        text: str,
        *,
        source_kind: str,
        source_id: str | None = None,
        lang_hint: str | None = None,
        deterministic_only: bool = False,
    ) -> dict[str, JSONValue]:
        cleaned = text.strip()
        if not cleaned:
            return {"text": "", "claims": []}
        capture_text = (
            cleaned if self.is_explicit_memory_request(cleaned) else f"remember {cleaned}"
        )
        resolved_source_id = source_id or self.session_id or self.conversation_id
        claims = self._extract_memory_claims_from_text(
            capture_text,
            source_kind=source_kind,
            source_id=resolved_source_id,
            lang_hint=lang_hint,
            deterministic_only=deterministic_only,
        )
        memory_text = _EXPLICIT_MEMORY_PREFIX.sub("", capture_text, count=1).strip()
        return {
            "text": memory_text,
            "claims": [self._claim_to_preview_payload(claim) for claim in claims],
        }

    def apply_confirmed_memory_save(
        self,
        proposed_action: dict[str, JSONValue],
        *,
        source_kind: str,
        source_id: str | None = None,
    ) -> ToolResult:
        request = ToolRequest(
            name="memory_save_confirmed",
            args={
                "proposed_action": proposed_action,
                "source_kind": source_kind,
                "source_id": source_id,
            },
        )
        result = self._build_tool_gateway(confirmed_decision=True).call(request)
        try:
            self._log_tool_interaction("ui:memory.confirm", request, result)
        except Exception:  # noqa: BLE001
            self.logger.exception("Confirmed Memory tool observation failed")
            self.tracer.log(
                "memory_tool_observation_failed",
                "Confirmed Memory result could not be stored in Memory Companion",
                {"tool": request.name, "result_ok": result.ok},
            )
        return result

    def _handle_confirmed_memory_save_tool(self, request: ToolRequest) -> ToolResult:
        proposed_raw = request.args.get("proposed_action")
        source_kind_raw = request.args.get("source_kind")
        source_id_raw = request.args.get("source_id")
        if not isinstance(proposed_raw, dict):
            return ToolResult.failure(
                "Memory preview должен быть объектом.",
                meta={"code": "memory_preview_invalid"},
            )
        if not isinstance(source_kind_raw, str) or not source_kind_raw.strip():
            return ToolResult.failure(
                "Memory source_kind обязателен.",
                meta={"code": "memory_preview_invalid"},
            )
        if source_id_raw is not None and not isinstance(source_id_raw, str):
            return ToolResult.failure(
                "Memory source_id должен быть строкой или null.",
                meta={"code": "memory_preview_invalid"},
            )
        proposed_action = {str(key): value for key, value in proposed_raw.items()}
        try:
            claims = self._claims_from_memory_save_preview(
                proposed_action,
                source_kind=source_kind_raw.strip(),
                source_id=source_id_raw,
            )
        except (TypeError, ValueError) as exc:
            return ToolResult.failure(
                "Memory preview недействителен.",
                meta={"code": "memory_preview_invalid", "message": str(exc)},
            )
        try:
            atoms = self._canonical_aggregator.upsert_claims(claims)
        except Exception:  # noqa: BLE001
            self.logger.exception("Confirmed Memory canonical write failed")
            return ToolResult.failure(
                "Не удалось сохранить canonical Memory.",
                meta={"code": "memory_write_failed"},
            )

        applied = [self._applied_atom_payload(atom) for atom in atoms]
        index_errors: list[dict[str, JSONValue]] = []
        for atom in atoms:
            try:
                if not self._atom_embedding_index.sync_atom(atom):
                    index_errors.append(
                        {"stable_key": atom.stable_key, "code": "canonical_revision_changed"}
                    )
            except Exception:  # noqa: BLE001
                self.logger.exception(
                    "Confirmed Memory vector sync failed for %s",
                    atom.stable_key,
                )
                index_errors.append({"stable_key": atom.stable_key, "code": "vector_sync_failed"})
        index_status = "complete" if not index_errors else "partial"
        self.tracer.log(
            "memory_claims_applied",
            f"Applied {len(applied)} confirmed claims",
            {
                "claims": applied,
                "source_kind": source_kind_raw.strip(),
                "source_id": source_id_raw,
                "index_status": index_status,
                "index_errors": index_errors,
            },
        )
        return ToolResult.success(
            {
                "saved": True,
                "claims": applied,
                "index_status": index_status,
                "index_errors": index_errors,
            }
        )

    def _claims_from_memory_save_preview(
        self,
        proposed_action: dict[str, JSONValue],
        *,
        source_kind: str,
        source_id: str | None,
    ) -> list[Claim]:
        claims_raw = proposed_action.get("claims")
        if not isinstance(claims_raw, list) or not claims_raw:
            raise ValueError("Memory preview не содержит claims.")
        resolved_source_id = source_id or self.session_id or self.conversation_id
        created_at = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
        claims: list[Claim] = []
        for item in claims_raw:
            if not isinstance(item, dict):
                raise ValueError("Memory preview claim должен быть объектом.")
            claim_type_raw = item.get("claim_type")
            stable_key_raw = item.get("stable_key")
            summary_raw = item.get("summary_text")
            confidence_raw = item.get("confidence")
            if not isinstance(claim_type_raw, str):
                raise ValueError("Memory preview claim_type обязателен.")
            if not isinstance(stable_key_raw, str) or not stable_key_raw.strip():
                raise ValueError("Memory preview stable_key обязателен.")
            if not isinstance(summary_raw, str) or not summary_raw.strip():
                raise ValueError("Memory preview summary_text обязателен.")
            if isinstance(confidence_raw, bool) or not isinstance(confidence_raw, (int, float)):
                raise ValueError("Memory preview confidence должен быть числом.")
            try:
                claim_type = ClaimType(claim_type_raw.strip())
            except ValueError as exc:
                raise ValueError("Memory preview claim_type недействителен.") from exc
            claims.append(
                Claim(
                    claim_type=claim_type,
                    stable_key=stable_key_raw.strip(),
                    value_json=cast(JSONValue, item.get("value_json")),
                    confidence=float(confidence_raw),
                    summary_text=summary_raw.strip(),
                    is_explicit=True,
                    source_kind=source_kind,
                    source_id=resolved_source_id,
                    created_at=created_at,
                )
            )
        return claims

    def _extract_memory_claims_from_text(
        self,
        text: str,
        *,
        source_kind: str,
        source_id: str,
        lang_hint: str | None,
        deterministic_only: bool = False,
    ) -> list[Claim]:
        payload = ClaimExtractionInput(
            text=text,
            source_kind=source_kind,
            source_id=source_id,
            lang_hint=lang_hint,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        )
        extractor = ClaimExtractor() if deterministic_only else self._claim_extractor
        return [
            claim
            for claim in extractor.extract(payload)
            if self._claim_passes_preview_rating(claim)
        ]

    @staticmethod
    def _applied_atom_payload(atom: CanonicalAtom) -> dict[str, JSONValue]:
        return {
            "stable_key": atom.stable_key,
            "status": atom.status.value,
            "claim_type": atom.claim_type.value,
            "confidence": atom.confidence,
        }

    @staticmethod
    def _claim_to_preview_payload(claim: Claim) -> dict[str, JSONValue]:
        return {
            "claim_type": claim.claim_type.value,
            "stable_key": claim.stable_key,
            "value_json": claim.value_json,
            "confidence": claim.confidence,
            "summary_text": claim.summary_text,
        }

    def is_explicit_memory_request(self, text: str) -> bool:
        return _EXPLICIT_MEMORY_PREFIX.match(text.strip()) is not None

    def build_memory_capsule(
        self,
        query: str,
        *,
        for_mwv: bool = False,
        allow_vector_runtime_init: bool = True,
    ) -> dict[str, JSONValue]:
        return build_memory_capsule_payload(
            query=query,
            store=self._canonical_store,
            vector_index=self.vectors,
            for_mwv=for_mwv,
            config=self._retrieval_config,
            allow_vector_runtime_init=allow_vector_runtime_init,
        )

    def list_memory_conflicts(self, limit: int = 50) -> list[dict[str, JSONValue]]:
        atoms = self._canonical_store.list_conflicts(limit=limit)
        return [self._atom_to_payload(atom) for atom in atoms]

    def list_pinned_memory_atoms(self, limit: int = 20) -> list[dict[str, JSONValue]]:
        atoms = self._canonical_store.list_pinned(limit=limit)
        return [self._atom_to_payload(atom) for atom in atoms]

    def _sync_atom_best_effort(self, atom: CanonicalAtom) -> str:
        """Sync derived vector; indexing failure must not fail the
        canonical operation that already committed (pin/unpin/resolve).
        Returns index_status for tracing: complete or partial."""
        try:
            if self._atom_embedding_index.sync_atom(atom):
                return "complete"
        except Exception:  # noqa: BLE001
            self.logger.exception("Memory vector sync failed for %s", atom.stable_key)
        return "partial"

    def pin_memory_atom(self, stable_key: str) -> dict[str, JSONValue] | None:
        if not self._canonical_store.set_pinned(stable_key, True):
            return None
        atom = self._canonical_store.get_by_stable_key(stable_key)
        if atom is None:
            return None
        # set_pinned bumps revision; keep vector meta revision in sync or
        # retrieval ranking would treat the row as stale (Slice 16).
        index_status = self._sync_atom_best_effort(atom)
        self.tracer.log(
            "memory_atom_pinned",
            stable_key,
            {"stable_key": stable_key, "index_status": index_status},
        )
        return self._atom_to_payload(atom)

    def unpin_memory_atom(self, stable_key: str) -> dict[str, JSONValue] | None:
        if not self._canonical_store.set_pinned(stable_key, False):
            return None
        atom = self._canonical_store.get_by_stable_key(stable_key)
        if atom is None:
            return None
        index_status = self._sync_atom_best_effort(atom)
        self.tracer.log(
            "memory_atom_unpinned",
            stable_key,
            {"stable_key": stable_key, "index_status": index_status},
        )
        return self._atom_to_payload(atom)

    def close_session_context(self) -> None:
        self.short_term.clear()

    def prepare_session_summary(
        self,
        messages: list[LLMMessage],
        *,
        cancellation_token: asyncio.Event | None = None,
    ) -> dict[str, JSONValue] | None:
        """Подготавливает preview; запись выполняет только confirmed Memory tool."""
        summary = self._session_summarizer.summarize(
            messages, cancellation_token=cancellation_token
        )
        if summary is None:
            return None
        return {
            "text": summary.text,
            "claims": [self._claim_to_preview_payload(summary.claim)],
        }

    def resolve_memory_conflict(
        self,
        *,
        stable_key: str,
        action: str,
        value_json: JSONValue | None = None,
    ) -> dict[str, JSONValue] | None:
        atom = self._canonical_aggregator.resolve_conflict(
            stable_key=stable_key,
            action=action,
            value_json=value_json,
        )
        if atom is None:
            return None
        index_status = self._sync_atom_best_effort(atom)
        self.tracer.log(
            "memory_conflict_resolved",
            stable_key,
            {
                "action": action,
                "status": atom.status.value,
                "index_status": index_status,
            },
        )
        return self._atom_to_payload(atom)

    def _claim_passes_preview_rating(self, claim: Claim) -> bool:
        """Rating-фильтр preview, не promotion authority (K-8).

        Класс claim и explicit-флаг только решают, что показать в
        preview; запись в curated memory возможна лишь после явного
        confirm конкретной записи через memory_save_confirmed.
        """
        if claim.is_explicit:
            return True
        return claim.claim_type in {
            ClaimType.PREFERENCE,
            ClaimType.ENVIRONMENT,
            ClaimType.FACT,
        }

    def _atom_to_payload(self, atom: CanonicalAtom) -> dict[str, JSONValue]:
        return {
            "atom_id": atom.atom_id,
            "stable_key": atom.stable_key,
            "claim_type": atom.claim_type.value,
            "value_json": atom.value_json,
            "confidence": atom.confidence,
            "support_count": atom.support_count,
            "contradict_count": atom.contradict_count,
            "last_seen_at": atom.last_seen_at,
            "status": atom.status.value,
            "summary_text": atom.summary_text,
            "pinned": atom.pinned,
        }

    def _build_context_messages(self, messages: list[LLMMessage], query: str) -> list[LLMMessage]:
        # Provenance of memory actually placed into slots, for the K-9
        # checkpoint of this run (Slice 85). Reset every build so a
        # later run never inherits refs from an earlier context.
        self.last_memory_refs: tuple[MemoryProvenanceRef, ...] = ()
        _memory_refs: list[MemoryProvenanceRef] = []
        messages = compose_response_preferences(messages, self.response_preferences)
        budget = self.memory_config.context_budget
        allow_vector_runtime_init = getattr(self, "runtime_mode", "ask") != "ask"
        remaining = budget.total_chars
        filled_slots: list[str] = []
        slot_sizes: dict[str, int] = {}

        def _append_slot(name: str, raw_text: str, max_chars: int) -> str:
            nonlocal remaining
            text = raw_text.strip()
            if not text or max_chars <= 0:
                slot_sizes[name] = 0
                return ""
            if remaining <= 0:
                slot_sizes[name] = 0
                self.tracer.log("context_budget_exhausted", name, {"slot": name})
                return ""

            text = text[:max_chars].rstrip()
            prefix = f"[[SLOT:{name}]]\n"
            suffix = "\n[[/SLOT]]"
            separator_len = 2 if filled_slots else 0
            overhead = separator_len + len(prefix) + len(suffix)
            if remaining <= overhead:
                slot_sizes[name] = 0
                self.tracer.log(
                    "context_budget_exhausted",
                    name,
                    {"slot": name, "remaining": remaining},
                )
                return ""

            allowed_payload = min(len(text), remaining - overhead)
            text = text[:allowed_payload].rstrip()
            if not text:
                slot_sizes[name] = 0
                return ""
            slot = f"{prefix}{text}{suffix}"
            filled_slots.append(slot)
            slot_sizes[name] = len(slot)
            remaining -= len(slot) + separator_len
            return slot

        def _append_slot_entries(
            name: str,
            header: str,
            entries: list[tuple[str, MemoryProvenanceRef | None]],
            max_chars: int,
        ) -> tuple[list[MemoryProvenanceRef], list[str]]:
            """Pack whole entries into a slot; return refs/lines placed.

            Provenance must name only memory whose whole entry reached
            the model input. Char-truncating a joined slot could keep
            an atom's ``key:`` marker while dropping its value, and
            inferring refs from the surviving text then claimed a fact
            the model never saw (DOT P2 on #521). Entries that do not
            fit whole are skipped, later smaller entries may still fit
            (same policy as ``pack_context``).
            """
            nonlocal remaining
            if max_chars <= 0 or not entries:
                slot_sizes[name] = 0
                return [], []
            if remaining <= 0:
                slot_sizes[name] = 0
                self.tracer.log("context_budget_exhausted", name, {"slot": name})
                return [], []
            prefix = f"[[SLOT:{name}]]\n"
            suffix = "\n[[/SLOT]]"
            separator_len = 2 if filled_slots else 0
            overhead = separator_len + len(prefix) + len(suffix)
            payload_budget = min(max_chars, remaining - overhead)
            if payload_budget <= len(header):
                slot_sizes[name] = 0
                self.tracer.log(
                    "context_budget_exhausted",
                    name,
                    {"slot": name, "remaining": remaining},
                )
                return [], []
            lines = [header]
            used = len(header)
            refs: list[MemoryProvenanceRef] = []
            for line, ref in entries:
                if not line.strip():
                    continue
                cost = len(line) + 1
                if used + cost > payload_budget:
                    continue
                lines.append(line)
                used += cost
                if ref is not None:
                    refs.append(ref)
            if len(lines) == 1:
                slot_sizes[name] = 0
                return [], []
            slot = f"{prefix}" + "\n".join(lines) + f"{suffix}"
            filled_slots.append(slot)
            slot_sizes[name] = len(slot)
            remaining -= len(slot) + separator_len
            return refs, lines[1:]

        pinned_atoms = self._canonical_store.list_pinned(limit=20)
        if pinned_atoms:
            edited_pinned = self._canonical_store.edited_atom_keys(
                [atom.stable_key for atom in pinned_atoms]
            )
            _memory_refs.extend(
                _append_slot_entries(
                    "pinned_atoms",
                    "Закрепленная память:",
                    [
                        (
                            f"- [{atom.claim_type.value}] "
                            f"{display_atom_key(atom.stable_key, edited_pinned)}: "
                            + atom_display_summary(atom, edited=atom.stable_key in edited_pinned),
                            MemoryProvenanceRef(atom.stable_key, atom.revision or None),
                        )
                        for atom in pinned_atoms
                    ],
                    budget.pinned_atoms_chars,
                )[0]
            )

        session_atoms = self._canonical_store.list_atoms(
            statuses={AtomStatus.ACTIVE},
            claim_types={ClaimType.FACT},
            stable_key_prefix="session:",
            limit=3,
        )
        if session_atoms:
            edited_sessions = self._canonical_store.edited_atom_keys(
                [atom.stable_key for atom in session_atoms]
            )
            session_entries: list[tuple[str, MemoryProvenanceRef | None]] = []
            for atom in session_atoms:
                summary_text = atom_display_summary(atom, edited=atom.stable_key in edited_sessions)
                value = atom.value_json
                if isinstance(value, dict):
                    raw_text = value.get("text")
                    if isinstance(raw_text, str) and raw_text.strip():
                        summary_text = raw_text.strip()
                session_entries.append(
                    (
                        f"- {display_atom_key(atom.stable_key, edited_sessions)}: "
                        f"{summary_text[:500]}",
                        MemoryProvenanceRef(atom.stable_key, atom.revision or None),
                    )
                )
            _memory_refs.extend(
                _append_slot_entries(
                    "session_summary",
                    "Резюме прошлых сессий:",
                    session_entries,
                    budget.session_summary_chars,
                )[0]
            )

        recent_notes = self.memory.get_recent(
            max(1, budget.legacy_notes_chars // 200),
            kind=MemoryKind.NOTE,
        )
        if recent_notes:
            _append_slot_entries(
                "legacy_notes",
                "Недавняя память:",
                [(f"- {note.content[:200]}", None) for note in recent_notes],
                budget.legacy_notes_chars,
            )

        hints_meta = self._collect_feedback_hints(
            budget.feedback_max_items,
            severity_filter=["major", "fatal"],
        )
        if hints_meta:
            hint_lines = [f"- ({h.get('severity')}) {h.get('hint')}" for h in hints_meta]
            _, placed_hint_lines = _append_slot_entries(
                "feedback",
                "Подсказки от пользователя:",
                [(line, None) for line in hint_lines],
                budget.feedback_chars,
            )
            placed_counts = Counter(placed_hint_lines)
            used_meta = []
            for h, line in zip(hints_meta, hint_lines, strict=True):
                if placed_counts[line] > 0:
                    placed_counts[line] -= 1
                    used_meta.append(h)
            self.last_hints_used = [h["hint"] for h in used_meta]
            self.last_hints_meta = used_meta
            if used_meta:
                self.tracer.log("auto_hint_applied", "Использованы подсказки", {"hints": used_meta})
        else:
            self.last_hints_used = []
            self.last_hints_meta = []

        prefs_all = self.memory.get_user_prefs()
        prefs = prefs_all[: budget.prefs_max_items]
        if len(prefs_all) > len(prefs):
            self.tracer.log(
                "prefs_truncated",
                f"{len(prefs_all)} -> {len(prefs)}",
                {"total": len(prefs_all), "kept": len(prefs)},
            )
        if prefs:
            _append_slot_entries(
                "prefs",
                "Предпочтения пользователя:",
                [
                    (f"- {(pref.meta or {}).get('key')}: {(pref.meta or {}).get('value')}", None)
                    for pref in prefs
                ],
                budget.prefs_chars,
            )

        try:
            retrieval_config = replace(
                self._retrieval_config,
                max_context_chars=budget.canonical_memory_chars,
            )
            memory_capsule = build_memory_capsule_payload(
                query=query,
                store=self._canonical_store,
                vector_index=self.vectors,
                for_mwv=False,
                config=retrieval_config,
                allow_vector_runtime_init=allow_vector_runtime_init,
            )
            # Whole entries paired with refs come from the capsule
            # builder (pack_context). Never recover them by splitting
            # the joined text: a value containing a Unicode line
            # separator (U+2028/U+2029/NEL) would fragment one entry,
            # and a fragment fitting the slot budget would claim the
            # ref of a fact the model never saw whole (DOT P2 on
            # #527). Malformed entries are skipped, not placed.
            raw_entries = memory_capsule.get("entries")
            if isinstance(raw_entries, list) and raw_entries:
                canonical_entries: list[tuple[str, MemoryProvenanceRef | None]] = []
                for entry in raw_entries:
                    if not isinstance(entry, dict):
                        continue
                    text = entry.get("text")
                    stable_key = entry.get("stable_key")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    if not isinstance(stable_key, str) or not stable_key:
                        continue
                    revision = entry.get("revision")
                    canonical_entries.append(
                        (
                            text,
                            MemoryProvenanceRef(
                                stable_key,
                                revision if isinstance(revision, str) and revision else None,
                            ),
                        )
                    )
                _memory_refs.extend(
                    _append_slot_entries(
                        "canonical_memory",
                        "Каноническая память:",
                        canonical_entries,
                        budget.canonical_memory_chars,
                    )[0]
                )
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Canonical memory retrieval failed: %s", exc)

        # Векторный поиск по проектному индексу (code + docs)
        try:
            code_top_k = max(1, budget.vector_code_chars // 400)
            docs_top_k = max(1, budget.vector_docs_chars // 400)
            vec_results_code = self.vectors.search(
                query,
                namespace="code",
                top_k=code_top_k,
                allow_runtime_init=allow_vector_runtime_init,
            )
            vec_results_docs = self.vectors.search(
                query,
                namespace="docs",
                top_k=docs_top_k,
                allow_runtime_init=allow_vector_runtime_init,
            )
            if vec_results_code:
                code_parts = ["Контекст проекта (code):"]
                for res in vec_results_code:
                    code_parts.append(f"- {res.path}: {res.snippet}")
                _append_slot("vectors_code", "\n".join(code_parts), budget.vector_code_chars)
            if vec_results_docs:
                docs_parts = ["Контекст проекта (docs):"]
                for res in vec_results_docs:
                    docs_parts.append(f"- {res.path}: {res.snippet}")
                _append_slot("vectors_docs", "\n".join(docs_parts), budget.vector_docs_chars)
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Vector search failed: %s", exc)

        if self.workspace_file_path and self.workspace_file_content is not None:
            workspace_parts = ["Текущий файл:", f"- path: {self.workspace_file_path}"]
            if self.workspace_selection:
                selection_snippet = self.workspace_selection[: budget.workspace_file_chars]
                workspace_parts.append(f"- выделение:\n{selection_snippet}")
            content_snippet = self.workspace_file_content
            if len(content_snippet) > budget.workspace_file_chars:
                content_snippet = content_snippet[: budget.workspace_file_chars]
            workspace_parts.append(f"- содержимое:\n{content_snippet}")
            _append_slot("workspace_file", "\n".join(workspace_parts), budget.workspace_file_chars)

        self.last_memory_refs = tuple(_memory_refs)
        # Capability catalog (#693): selective whole-document reference
        # for this request, bounded separately from the memory slot
        # budget. Fail-closed for injection: a malformed/stale catalog
        # yields no block and the pre-catalog behaviour is preserved.
        catalog_msg = self._capability_catalog_message(query)
        parts = list(filled_slots)
        if catalog_msg is not None:
            parts.append(catalog_msg.content)
        if parts:
            context_msg = "\n\n".join(parts)
            self.last_context_text = context_msg
            self.tracer.log(
                "context_built",
                f"total_chars={len(context_msg)}",
                {"total_chars": len(context_msg), "slots": slot_sizes},
            )
            return [LLMMessage(role="system", content=context_msg), *messages]
        self.last_context_text = None
        return messages

    def _capability_catalog_message(self, query: str) -> LLMMessage | None:
        try:
            registry = getattr(self, "tool_registry", None)
            available = None
            if registry is not None:
                # Annotate against what this mode actually publishes to
                # the model, not mere registration: Ask publishes only
                # enabled chat-exposed read tools (same filter as
                # _chat_read_tool_specs); other chat modes use the
                # enabled model-exposed set. Auto passes its live
                # policy snapshot separately.
                mode = getattr(self, "runtime_mode", "ask")
                names = []
                for name, enabled in registry.list_tools().items():
                    if not enabled:
                        continue
                    descriptor = registry.get_descriptor(name)
                    if descriptor is None:
                        continue
                    if mode == "ask":
                        if descriptor.capability != "read" or not descriptor.chat_exposed:
                            continue
                    elif not descriptor.model_exposed:
                        continue
                    names.append(name)
                available = frozenset(names)
            skill_match = getattr(self, "_last_skill_match", None)
            skill_ids = (skill_match.entry.id,) if skill_match is not None else ()
            config = getattr(self, "main_config", None)
            input_budget = getattr(config, "input_budget_chars", None)
            selection = select_capabilities(
                query,
                available_tools=available,
                skill_ids=skill_ids,
                max_chars=catalog_budget_chars(input_budget),
            )
            self.last_capability_catalog = selection.summary_dict()
            self.tracer.log(
                "capability_catalog",
                selection.state,
                selection.summary_dict(),
            )
            instruction = selection.system_instruction()
            if not instruction:
                return None
            return LLMMessage(role="system", content=instruction)
        except Exception as exc:  # noqa: BLE001 - catalog never breaks a run
            self.logger.warning("Capability catalog selection failed: %s", exc)
            return None

    def _collect_feedback_hints(
        self,
        limit: int,
        severity_filter: list[str] | None = None,
    ) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        scan_limit = max(limit * 5, limit)
        events = self._interaction_store.get_recent_feedback(user_id=self.user_id, limit=scan_limit)
        hints: list[dict[str, str]] = []
        for event in events:
            meta = self._feedback_event_to_hint(event)
            if not meta:
                continue
            severity = meta.get("severity")
            if severity_filter and severity not in severity_filter:
                continue
            hints.append(meta)
            if len(hints) >= limit:
                break
        return hints

    def _feedback_event_to_hint(self, event: FeedbackEvent) -> dict[str, str] | None:
        if event.rating is FeedbackRating.GOOD:
            return None
        free_text = event.free_text.strip() if event.free_text else ""
        label_hint = self._best_label_hint(event.labels)
        severity = label_hint[0] if label_hint else "minor"
        hint = label_hint[1] if label_hint else ""
        if event.rating is FeedbackRating.BAD:
            severity = self._max_severity(severity, "major")
            if not hint:
                hint = "Проверь факты и избегай галлюцинаций."
        if free_text:
            hint = free_text
        if not hint:
            return None
        return {
            "severity": severity,
            "hint": hint,
            "timestamp": event.created_at,
            "feedback_id": event.feedback_id,
            "interaction_id": event.interaction_id,
            "rating": event.rating.value,
        }

    def _best_label_hint(self, labels: list[FeedbackLabel]) -> tuple[str, str] | None:
        best: tuple[str, str] | None = None
        best_rank = -1
        for label in labels:
            severity, hint = _FEEDBACK_LABEL_HINTS.get(label, ("minor", "Улучшай качество ответа."))
            rank = self._severity_rank(severity)
            if rank > best_rank:
                best = (severity, hint)
                best_rank = rank
        return best

    def _max_severity(self, current: str, incoming: str) -> str:
        if self._severity_rank(incoming) > self._severity_rank(current):
            return incoming
        return current

    def _severity_rank(self, severity: str) -> int:
        ranks = {"minor": 0, "major": 1, "fatal": 2}
        return ranks.get(severity, 0)
