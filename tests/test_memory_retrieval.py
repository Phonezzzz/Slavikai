from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from memory.atom_embedding_index import AtomEmbeddingIndex
from memory.canonical_atom_store import CanonicalAtomStore
from memory.memory_retrieval import (
    RetrievalConfig,
    build_memory_capsule,
    filter_atoms,
    pack_context,
)
from memory.vector_index import VectorIndex
from shared.canonical_atom_models import AtomStatus, ClaimType


class DummyModel:
    def encode(self, texts):
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


class FailingVectorIndex:
    def search(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError("vector unavailable")


def test_retrieval_filter_rank_pack_excludes_conflicts(tmp_path, monkeypatch) -> None:
    atoms_db = tmp_path / "atoms.db"
    vectors_db = tmp_path / "vectors.db"

    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: DummyModel(),
    )

    store = CanonicalAtomStore(str(atoms_db))
    vectors = VectorIndex(str(vectors_db))
    atom_index = AtomEmbeddingIndex(vectors, store)

    recent = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    active = store.create_atom(
        atom_id="a1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "short"},
        confidence=0.9,
        support_count=3,
        contradict_count=0,
        last_seen_at=recent,
        status=AtomStatus.ACTIVE,
        summary_text="prefer short responses",
    )
    conflict = store.create_atom(
        atom_id="a2",
        stable_key="policy:avoid_emoji",
        claim_type=ClaimType.POLICY,
        value_json={"rule": "avoid emoji"},
        confidence=0.8,
        support_count=1,
        contradict_count=2,
        last_seen_at=recent,
        status=AtomStatus.CONFLICT,
        summary_text="avoid emoji",
    )
    atom_index.sync_atom(active)
    atom_index.sync_atom(conflict)

    filtered = filter_atoms(
        [active, conflict],
        min_confidence=0.5,
        allowed_types={ClaimType.PREFERENCE, ClaimType.POLICY},
        include_conflicts=False,
        recency_days=365,
    )
    assert [item.stable_key for item in filtered] == ["preference:response_length"]

    capsule = build_memory_capsule(
        query="коротко",
        store=store,
        vector_index=vectors,
        for_mwv=False,
        config=RetrievalConfig(
            min_confidence=0.5,
            top_k=5,
            max_context_chars=500,
            recency_days=365,
        ),
        include_conflicts=False,
    )

    items_raw = capsule.get("items")
    assert isinstance(items_raw, list)
    assert len(items_raw) == 1
    first = items_raw[0]
    assert isinstance(first, dict)
    assert first.get("stable_key") == "preference:response_length"
    text_raw = capsule.get("text")
    assert isinstance(text_raw, str)
    assert "preference:response_length" in text_raw


def test_retrieval_logs_vector_failure_and_keeps_deterministic_fallback(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    recent = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    store.create_atom(
        atom_id="a1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "short"},
        confidence=0.9,
        support_count=3,
        contradict_count=0,
        last_seen_at=recent,
        status=AtomStatus.ACTIVE,
        summary_text="prefer short responses",
    )

    with caplog.at_level("WARNING", logger="SlavikAI.MemoryRetrieval"):
        capsule = build_memory_capsule(
            query="коротко",
            store=store,
            vector_index=FailingVectorIndex(),  # type: ignore[arg-type]
            for_mwv=False,
            config=RetrievalConfig(
                min_confidence=0.5,
                top_k=5,
                max_context_chars=500,
                recency_days=365,
            ),
            include_conflicts=False,
            allow_vector_runtime_init=True,
        )

    assert "Vector memory ranking failed" in caplog.text
    items_raw = capsule.get("items")
    assert isinstance(items_raw, list)
    assert len(items_raw) == 1
    first = items_raw[0]
    assert isinstance(first, dict)
    assert first.get("stable_key") == "preference:response_length"


def test_rank_atoms_skips_stale_vector_revision(tmp_path) -> None:
    from memory.memory_retrieval import rank_atoms
    from shared.canonical_atom_models import CanonicalAtom
    from shared.models import VectorSearchResult

    def _atom(key: str, revision: str) -> CanonicalAtom:
        return CanonicalAtom(
            atom_id=f"atom-{key}",
            stable_key=key,
            claim_type=ClaimType.PREFERENCE,
            value_json={"value": key},
            confidence=0.9,
            support_count=1,
            contradict_count=0,
            last_seen_at="2026-01-02T00:00:00+00:00",
            status=AtomStatus.ACTIVE,
            summary_text=key,
            revision=revision,
        )

    stale = _atom("preference:stale", "rev-new")
    fresh = _atom("preference:fresh", "rev-1")

    class FakeVectorIndex:
        def search(self, *args, **kwargs):
            del args, kwargs
            return [
                VectorSearchResult(
                    path="preference:stale",
                    snippet="stale",
                    score=0.99,
                    meta={"stable_key": "preference:stale", "revision": "rev-old"},
                ),
                VectorSearchResult(
                    path="preference:fresh",
                    snippet="fresh",
                    score=0.5,
                    meta={"stable_key": "preference:fresh", "revision": "rev-1"},
                ),
            ]

    ranked = rank_atoms(
        "query",
        [stale, fresh],
        vector_index=FakeVectorIndex(),  # type: ignore[arg-type]
        namespace="atoms",
        top_k=2,
        allow_vector_runtime_init=False,
    )

    # Fresh semantic hit first; stale atom only via deterministic fallback.
    assert [atom.stable_key for atom in ranked] == [
        "preference:fresh",
        "preference:stale",
    ]


def test_capsule_conflicts_do_not_starve_active(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    for i in range(401):
        store.create_atom(
            atom_id=f"c{i}",
            stable_key=f"fact:c{i}",
            claim_type=ClaimType.FACT,
            value_json={"v": i},
            confidence=0.9,
            support_count=1,
            contradict_count=1,
            last_seen_at="2026-12-17T00:00:00+00:00",
            status=AtomStatus.CONFLICT,
            summary_text="conflict",
        )
    store.create_atom(
        atom_id="a",
        stable_key="fact:active",
        claim_type=ClaimType.FACT,
        value_json={"v": "x"},
        confidence=0.9,
        support_count=1,
        contradict_count=0,
        last_seen_at="2026-01-01T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text="active",
    )
    capsule = build_memory_capsule(
        query="active",
        store=store,
        vector_index=FailingVectorIndex(),  # type: ignore[arg-type]
        for_mwv=False,
        config=RetrievalConfig(
            min_confidence=0.5, top_k=5, max_context_chars=500, recency_days=3650
        ),
        include_conflicts=False,
    )
    assert capsule["count"] == 1


def test_pack_skips_oversized_and_exact_fit(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    big = store.create_atom(
        atom_id="b",
        stable_key="fact:big",
        claim_type=ClaimType.FACT,
        value_json={"v": "x" * 500},
        confidence=0.9,
        support_count=1,
        contradict_count=0,
        last_seen_at="2026-01-01T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text="big",
    )
    small = store.create_atom(
        atom_id="s",
        stable_key="fact:small",
        claim_type=ClaimType.FACT,
        value_json={"v": "y"},
        confidence=0.9,
        support_count=1,
        contradict_count=0,
        last_seen_at="2026-01-01T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text="small",
    )
    text, items, _entries = pack_context([big, small], max_chars=200)
    assert [i["stable_key"] for i in items] == ["fact:small"]
    exact, exact_items, _exact_entries = pack_context([small], max_chars=len(text))
    assert exact == text and len(exact_items) == 1
