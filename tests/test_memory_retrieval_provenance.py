"""Slice 5: retrieval provenance рядом с капсулой, текст капсулы неизменен."""

from __future__ import annotations

from dataclasses import replace

from memory.canonical_atom_store import CanonicalAtomStore
from memory.memory_retrieval import (
    PROVENANCE_SOURCE_STORE,
    PROVENANCE_VERSION,
    RetrievalConfig,
    atom_provenance,
    build_memory_capsule,
    pack_context,
)
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, ClaimType


class _EmptyVectorIndex:
    def search(self, *args, **kwargs):
        del args, kwargs
        return []


def _atom(**overrides) -> CanonicalAtom:
    base = CanonicalAtom(
        atom_id="a1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "short"},
        confidence=0.9,
        support_count=3,
        contradict_count=1,
        last_seen_at="2026-12-01T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text="prefer short responses",
        pinned=True,
        revision="rev-123",
    )
    return replace(base, **overrides) if overrides else base


def _capsule(store: CanonicalAtomStore, *, include_conflicts: bool = False):
    return build_memory_capsule(
        query="коротко",
        store=store,
        vector_index=_EmptyVectorIndex(),  # type: ignore[arg-type]
        for_mwv=False,
        config=RetrievalConfig(
            min_confidence=0.5, top_k=5, max_context_chars=500, recency_days=3650
        ),
        include_conflicts=include_conflicts,
        allow_vector_runtime_init=False,
    )


def test_atom_provenance_carries_stored_fields_only() -> None:
    provenance = atom_provenance(_atom())
    assert provenance == {
        "version": PROVENANCE_VERSION,
        "stable_key": "preference:response_length",
        "atom_id": "a1",
        "revision": "rev-123",
        "source_store": PROVENANCE_SOURCE_STORE,
        "source_kind": None,  # legacy-атом без записей источников: unknown
        "source_id": None,
        "source_count": 0,
        "sources_truncated": False,
        "relation_basis": "at_claim_time",
        "sources": [],
        "claim_type": "preference",
        "status": "active",
        "confidence": 0.9,
        "support_count": 3,
        "contradict_count": 1,
        "last_seen_at": "2026-12-01T00:00:00+00:00",
        "pinned": True,
    }


def test_atom_provenance_missing_revision_is_none_not_empty() -> None:
    assert atom_provenance(_atom(revision=""))["revision"] is None


def test_pack_context_text_unchanged_and_provenance_attached() -> None:
    text, items = pack_context([_atom()], max_chars=500)
    assert text == (
        '- [preference] preference:response_length: {"value": "short"} '
        "(confidence=0.90, support=3, contradict=1, status=active)"
    )
    assert items[0]["provenance"] == atom_provenance(_atom())
    # Существующие поля item сохранены как были.
    assert items[0]["stable_key"] == "preference:response_length"
    assert items[0]["summary_text"] == "prefer short responses"


def test_pack_context_keeps_provenance_for_conflict_and_deprecated() -> None:
    conflict = _atom(
        atom_id="a2", stable_key="policy:x", status=AtomStatus.CONFLICT, revision="rev-c"
    )
    deprecated = _atom(
        atom_id="a3", stable_key="fact:y", status=AtomStatus.DEPRECATED, revision="rev-d"
    )
    _, items = pack_context([conflict, deprecated], max_chars=2000)
    by_key = {item["stable_key"]: item["provenance"] for item in items}
    assert by_key["policy:x"]["status"] == "conflict"  # type: ignore[index]
    assert by_key["policy:x"]["revision"] == "rev-c"  # type: ignore[index]
    assert by_key["fact:y"]["status"] == "deprecated"  # type: ignore[index]
    assert by_key["fact:y"]["revision"] == "rev-d"  # type: ignore[index]


def test_capsule_provenance_matches_store_revision(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    created = store.create_atom(
        atom_id="a1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "short"},
        confidence=0.9,
        support_count=3,
        contradict_count=0,
        last_seen_at="2026-12-01T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text="prefer short responses",
    )
    capsule = _capsule(store)
    provenance = capsule["provenance"]
    assert isinstance(provenance, list) and len(provenance) == 1
    entry = provenance[0]
    assert isinstance(entry, dict)
    assert entry["stable_key"] == "preference:response_length"
    assert entry["revision"] == created.revision
    assert entry["revision"]  # непустая ревизия store
    items = capsule["items"]
    assert isinstance(items, list)
    assert items[0]["provenance"] == entry  # type: ignore[index]
    assert capsule["count"] == 1

    # После записи новой ревизии provenance отражает именно её.
    updated = store.create_atom(
        atom_id="a1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "very short"},
        confidence=0.95,
        support_count=4,
        contradict_count=0,
        last_seen_at="2026-12-02T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text="prefer very short responses",
    )
    assert updated.revision != created.revision
    entry2 = _capsule(store)["provenance"][0]  # type: ignore[index]
    assert entry2["revision"] == updated.revision  # type: ignore[index]


def test_capsule_excludes_deprecated_and_conflict_by_default(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    for atom_id, key, status in (
        ("a1", "fact:old", AtomStatus.DEPRECATED),
        ("a2", "policy:clash", AtomStatus.CONFLICT),
    ):
        store.create_atom(
            atom_id=atom_id,
            stable_key=key,
            claim_type=ClaimType.FACT if key.startswith("fact") else ClaimType.POLICY,
            value_json={"value": key},
            confidence=0.9,
            last_seen_at="2026-12-01T00:00:00+00:00",
            status=status,
            summary_text=key,
        )
    capsule = _capsule(store)
    assert capsule["count"] == 0
    assert capsule["provenance"] == []
    with_conflicts = _capsule(store, include_conflicts=True)
    keys = [entry["stable_key"] for entry in with_conflicts["provenance"]]  # type: ignore[union-attr]
    assert keys == ["policy:clash"]  # deprecated не возвращается и с conflicts


def test_capsule_provenance_does_not_cross_principal_stores(tmp_path) -> None:
    store_a = CanonicalAtomStore(str(tmp_path / "a.db"))
    store_b = CanonicalAtomStore(str(tmp_path / "b.db"))
    for store, key in ((store_a, "fact:only_a"), (store_b, "fact:only_b")):
        store.create_atom(
            atom_id=key,
            stable_key=key,
            claim_type=ClaimType.FACT,
            value_json={"value": key},
            confidence=0.9,
            last_seen_at="2026-12-01T00:00:00+00:00",
            status=AtomStatus.ACTIVE,
            summary_text=key,
        )
    capsule_a = _capsule(store_a)
    keys_a = [entry["stable_key"] for entry in capsule_a["provenance"]]  # type: ignore[union-attr]
    assert keys_a == ["fact:only_a"]
    assert "only_b" not in str(capsule_a)
