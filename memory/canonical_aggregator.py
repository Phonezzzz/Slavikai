from __future__ import annotations

import json
import uuid
from datetime import datetime

from memory.canonical_atom_store import (
    CanonicalAtomStore,
    ClaimSourceRelation,
    claim_value_fingerprint,
)
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, Claim, utc_now_iso
from shared.models import JSONValue


class CanonicalAggregator:
    def __init__(self, store: CanonicalAtomStore) -> None:
        self._store = store

    def upsert_claim(self, claim: Claim) -> CanonicalAtom:
        return self.upsert_claims([claim])[0]

    def upsert_claims(self, claims: list[Claim]) -> list[CanonicalAtom]:
        with self._store.transaction():
            pending: dict[str, CanonicalAtom] = {}
            unchanged: dict[str, CanonicalAtom] = {}
            order: list[str] = []
            sources: list[tuple[Claim, ClaimSourceRelation]] = []
            seen_identities: set[tuple[str, str, str, str, str]] = set()
            for claim in claims:
                # Идентичность claim: ключ+тип+значение+источник. Повтор
                # (дубль в батче, retry confirm, двойной клик) — без
                # новых сведений: support/confidence/revision и
                # claim_count не растут. Новый источник с тем же
                # значением — настоящий support и считается.
                identity = (
                    claim.stable_key,
                    claim.claim_type.value,
                    claim_value_fingerprint(claim.value_json),
                    claim.source_kind,
                    claim.source_id,
                )
                if identity in seen_identities:
                    if claim.stable_key not in order:
                        order.append(claim.stable_key)
                    continue
                seen_identities.add(identity)
                # Проверка по состоянию БД независимо от pending: повтор
                # ранее записанного claim не считается и после нового
                # claim того же ключа в том же батче.
                if self._store.has_claim_source(
                    claim.stable_key,
                    source_kind=claim.source_kind,
                    source_id=claim.source_id,
                    claim_type=claim.claim_type,
                    value_fingerprint=identity[2],
                ):
                    existing_atom = self._store.get_by_stable_key(claim.stable_key)
                    if existing_atom is not None:
                        unchanged[claim.stable_key] = existing_atom
                        if claim.stable_key not in order:
                            order.append(claim.stable_key)
                        continue
                existing = pending.get(claim.stable_key)
                if existing is None:
                    existing = self._store.get_by_stable_key(claim.stable_key)
                    if claim.stable_key not in order:
                        order.append(claim.stable_key)
                    if existing is not None and existing.status is AtomStatus.DEPRECATED:
                        # No write at all: even a revision bump would
                        # invalidate the atom's vector meta for no change.
                        unchanged[claim.stable_key] = existing
                        continue
                sources.append((claim, self._relation(existing, claim)))
                edited = existing is not None and bool(
                    self._store.edited_atom_keys([claim.stable_key])
                )
                pending[claim.stable_key] = self._merge_claim(existing, claim, edited=edited)
            written = {
                atom.stable_key: atom
                for atom in self._store.upsert_many(
                    [pending[key] for key in order if key in pending]
                )
            }
            # Provenance в той же транзакции, что и атомы: источник не
            # может появиться без атома или потеряться при откате.
            for claim, relation in sources:
                self._store.record_claim_source(claim, relation)
            return [written.get(key) or unchanged[key] for key in order]

    @staticmethod
    def _relation(existing: CanonicalAtom | None, claim: Claim) -> ClaimSourceRelation:
        if existing is None:
            return "support"
        if existing.claim_type is not claim.claim_type:
            return "type_conflict"
        if _values_equal(existing.value_json, claim.value_json):
            return "support"
        return "contradict"

    @staticmethod
    def _merge_claim(
        existing: CanonicalAtom | None, claim: Claim, *, edited: bool = False
    ) -> CanonicalAtom:
        if existing is None:
            return CanonicalAtom(
                atom_id=f"atom-{uuid.uuid4().hex}",
                stable_key=claim.stable_key,
                claim_type=claim.claim_type,
                value_json=claim.value_json,
                confidence=claim.confidence,
                support_count=1,
                contradict_count=0,
                last_seen_at=claim.created_at,
                status=AtomStatus.ACTIVE,
                summary_text=claim.summary_text,
            )

        if existing.status is AtomStatus.DEPRECATED:
            # Deprecation is an explicit resolution; automatic claims must
            # not grow support/confidence on it or flip it to conflict.
            # Resurrection stays an explicit resolve/promotion decision.
            return existing

        if existing.claim_type is not claim.claim_type:
            # Same stable_key, different claim type: not support for the
            # existing atom even if values happen to be equal. Surface as
            # a conflict for explicit resolution, keep existing identity.
            return CanonicalAtom(
                revision=existing.revision,
                atom_id=existing.atom_id,
                stable_key=existing.stable_key,
                claim_type=existing.claim_type,
                value_json=existing.value_json,
                confidence=max(0.0, min(existing.confidence, claim.confidence) - 0.15),
                support_count=existing.support_count,
                contradict_count=existing.contradict_count + 1,
                last_seen_at=_latest(existing.last_seen_at, claim.created_at),
                status=AtomStatus.CONFLICT,
                summary_text=_merge_summary(existing, edited=edited),
            )

        if _values_equal(existing.value_json, claim.value_json):
            boosted_confidence = min(1.0, max(existing.confidence, claim.confidence) + 0.03)
            next_status = (
                AtomStatus.ACTIVE if existing.status is AtomStatus.CONFLICT else existing.status
            )
            return CanonicalAtom(
                revision=existing.revision,
                atom_id=existing.atom_id,
                stable_key=existing.stable_key,
                claim_type=existing.claim_type,
                value_json=existing.value_json,
                confidence=boosted_confidence,
                support_count=existing.support_count + 1,
                contradict_count=existing.contradict_count,
                last_seen_at=_latest(existing.last_seen_at, claim.created_at),
                status=next_status,
                summary_text=_merge_summary(existing, edited=edited),
            )

        downgraded_confidence = max(0.0, min(existing.confidence, claim.confidence) - 0.15)
        return CanonicalAtom(
            revision=existing.revision,
            atom_id=existing.atom_id,
            stable_key=existing.stable_key,
            claim_type=existing.claim_type,
            value_json=existing.value_json,
            confidence=downgraded_confidence,
            support_count=existing.support_count,
            contradict_count=existing.contradict_count + 1,
            last_seen_at=_latest(existing.last_seen_at, claim.created_at),
            status=AtomStatus.CONFLICT,
            summary_text=_merge_summary(existing, edited=edited),
        )

    def resolve_conflict(
        self,
        *,
        stable_key: str,
        action: str,
        value_json: JSONValue | None = None,
        summary_text: str | None = None,
    ) -> CanonicalAtom | None:
        with self._store.transaction():
            current = self._store.get_by_stable_key(stable_key)
            if current is None:
                return None
            edited = bool(self._store.edited_atom_keys([stable_key]))
            if action == "activate":
                return self._store.resolve_conflict(
                    stable_key=stable_key,
                    resolution=AtomStatus.ACTIVE,
                    value_json=current.value_json,
                    summary_text=summary_text or _merge_summary(current, edited=edited),
                )
            if action == "deprecate":
                return self._store.resolve_conflict(
                    stable_key=stable_key,
                    resolution=AtomStatus.DEPRECATED,
                    value_json=current.value_json,
                    summary_text=summary_text or atom_display_summary(current, edited=edited),
                )
            if action == "set_value":
                if value_json is None:
                    raise ValueError("value_json обязателен для action=set_value")
                return self._store.resolve_conflict(
                    stable_key=stable_key,
                    resolution=AtomStatus.ACTIVE,
                    value_json=value_json,
                    summary_text=summary_text
                    or _deterministic_summary("" if edited else current.stable_key, value_json),
                )
            raise ValueError(f"Неизвестный action: {action}")


def _values_equal(left: object, right: object) -> bool:
    return json.dumps(left, ensure_ascii=False, sort_keys=True) == json.dumps(
        right,
        ensure_ascii=False,
        sort_keys=True,
    )


def _deterministic_summary(stable_key: str, value_json: object) -> str:
    compact_value = json.dumps(value_json, ensure_ascii=False, sort_keys=True)
    if len(compact_value) > 200:
        compact_value = compact_value[:200]
    return f"{stable_key}={compact_value}" if stable_key else compact_value


def atom_display_summary(atom: CanonicalAtom, *, edited: bool) -> str:
    """Preserve reviewed text; repair the exact old generated-key format.

    An atom's identity may include its prior value. Never treat that identity
    as a factual summary after an explicit edit. Do not remove occurrences
    inside the actual accepted value or arbitrary user-authored summary.
    """
    if edited and atom.summary_text == _deterministic_summary(atom.stable_key, atom.value_json):
        return _deterministic_summary("", atom.value_json)
    return atom.summary_text


def _merge_summary(atom: CanonicalAtom, *, edited: bool) -> str:
    if edited:
        return atom_display_summary(atom, edited=True)
    return _deterministic_summary(atom.stable_key, atom.value_json)


def touch_last_seen_iso() -> str:
    return utc_now_iso()


def _latest(left: str, right: str) -> str:
    """Monotonic last_seen: an out-of-order older claim must not move
    recency backwards (retrieval filters and ranks by it)."""
    return left if datetime.fromisoformat(left) >= datetime.fromisoformat(right) else right
