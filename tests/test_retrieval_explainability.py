"""Slice 25: retrieval explainability рядом с капсулой, текст неизменен."""

from __future__ import annotations

from datetime import UTC, datetime

from memory.canonical_atom_store import CanonicalAtomStore
from memory.memory_retrieval import (
    RetrievalConfig,
    build_memory_capsule,
    filter_atoms_explained,
    rank_atoms_explained,
)
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, ClaimType
from shared.models import VectorSearchResult

NOW = datetime(2026, 1, 10, tzinfo=UTC)


def _atom(key: str, **overrides: object) -> CanonicalAtom:
    values: dict[str, object] = {
        "atom_id": f"atom-{key}",
        "stable_key": key,
        "claim_type": ClaimType.PREFERENCE,
        "value_json": {"value": key},
        "confidence": 0.9,
        "support_count": 1,
        "contradict_count": 0,
        "last_seen_at": "2026-01-09T00:00:00+00:00",
        "status": AtomStatus.ACTIVE,
        "summary_text": key,
        "revision": "rev-1",
    }
    values.update(overrides)
    return CanonicalAtom(**values)  # type: ignore[arg-type]


def test_filter_explanation_counts_each_reason_once() -> None:
    atoms = [
        _atom("preference:kept"),
        _atom("preference:conflict", status=AtomStatus.CONFLICT),
        _atom("decision:type", claim_type=ClaimType.DECISION),
        _atom("preference:low", confidence=0.1),
        _atom("preference:old", last_seen_at="2020-01-01T00:00:00+00:00"),
    ]
    filtered, explanation = filter_atoms_explained(
        atoms,
        min_confidence=0.45,
        allowed_types={ClaimType.PREFERENCE},
        include_conflicts=False,
        recency_days=365,
        now=NOW,
    )
    assert [atom.stable_key for atom in filtered] == ["preference:kept"]
    assert explanation.as_dict() == {
        "kept": 1,
        "excluded_status": 1,
        "excluded_claim_type": 1,
        "excluded_confidence": 1,
        "excluded_recency_invalid": 0,
        "excluded_recency_old": 1,
    }


class _FakeVectorIndex:
    def search(self, *args: object, **kwargs: object) -> list[VectorSearchResult]:
        del args, kwargs
        return [
            VectorSearchResult(
                path="preference:stale",
                snippet="s",
                score=0.99,
                meta={"stable_key": "preference:stale", "revision": "rev-old"},
            ),
            VectorSearchResult(
                path="preference:fresh",
                snippet="f",
                score=0.5,
                meta={"stable_key": "preference:fresh", "revision": "rev-1"},
            ),
            VectorSearchResult(
                path="preference:fresh",
                snippet="f",
                score=0.4,
                meta={"stable_key": "preference:fresh", "revision": "rev-1"},
            ),
            VectorSearchResult(path="preference:ghost", snippet="g", score=0.3, meta={}),
        ]


def test_rank_explanation_semantic_fallback_stale() -> None:
    stale = _atom("preference:stale", revision="rev-new")
    fresh = _atom("preference:fresh")
    ranked, explanation = rank_atoms_explained(
        "query",
        [stale, fresh],
        vector_index=_FakeVectorIndex(),  # type: ignore[arg-type]
        namespace="atoms",
        top_k=2,
        allow_vector_runtime_init=False,
    )
    assert [atom.stable_key for atom in ranked] == [
        "preference:fresh",
        "preference:stale",
    ]
    assert explanation.as_dict() == {
        "ranked": [
            {"stable_key": "preference:fresh", "basis": "semantic", "score": 0.5},
            {"stable_key": "preference:stale", "basis": "fallback", "score": None},
        ],
        "semantic_results": 4,
        "semantic_examined": 4,
        "semantic_unexamined": 0,
        "stale_skipped": ["preference:stale"],
        "unknown_path_results": 1,
        "duplicate_results": 1,
        "vector_error": None,
    }


class _FailingVectorIndex:
    def search(self, *args: object, **kwargs: object) -> list[VectorSearchResult]:
        del args, kwargs
        raise RuntimeError("vector unavailable")


def test_capsule_explanation_pack_drop_and_vector_error(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    for number in range(3):
        store.create_atom(
            atom_id=f"a{number}",
            stable_key=f"preference:{number}",
            claim_type=ClaimType.PREFERENCE,
            value_json={"value": "x" * 80},
            confidence=0.9,
            support_count=1,
            contradict_count=0,
            last_seen_at=datetime.now(UTC).isoformat(),
            status=AtomStatus.ACTIVE,
            summary_text=f"preference {number}",
        )
    capsule = build_memory_capsule(
        query="q",
        store=store,
        vector_index=_FailingVectorIndex(),  # type: ignore[arg-type]
        for_mwv=False,
        config=RetrievalConfig(min_confidence=0.5, top_k=3, max_context_chars=200),
    )
    explanation = capsule["explanation"]
    assert isinstance(explanation, dict)
    assert explanation["candidate_count"] == 3
    assert explanation["candidates_truncated"] is False
    rank = explanation["rank"]
    assert isinstance(rank, dict)
    assert rank["vector_error"] == "RuntimeError"
    assert all(item["basis"] == "fallback" for item in rank["ranked"])
    packed = explanation["packed_keys"]
    dropped = explanation["pack_dropped_keys"]
    assert isinstance(packed, list) and isinstance(dropped, list)
    assert len(packed) + len(dropped) == 3
    assert dropped, "pack limit must drop explicitly, not silently"
    assert capsule["count"] == len(packed)


def test_rank_explanation_names_unexamined_semantic_tail() -> None:
    atoms = [_atom("preference:a"), _atom("preference:b", revision="rev-new")]

    class _TailVectorIndex:
        def search(self, *args: object, **kwargs: object) -> list[VectorSearchResult]:
            del args, kwargs
            return [
                VectorSearchResult(
                    path="preference:a",
                    snippet="a",
                    score=float("nan"),
                    meta={"stable_key": "preference:a", "revision": "rev-1"},
                ),
                VectorSearchResult(path="preference:ghost", snippet="g", score=0.9, meta={}),
                VectorSearchResult(
                    path="preference:b",
                    snippet="b",
                    score=0.8,
                    meta={"stable_key": "preference:b", "revision": "rev-old"},
                ),
            ]

    ranked, explanation = rank_atoms_explained(
        "query",
        atoms,
        vector_index=_TailVectorIndex(),  # type: ignore[arg-type]
        namespace="atoms",
        top_k=1,
        allow_vector_runtime_init=False,
    )
    assert [atom.stable_key for atom in ranked] == ["preference:a"]
    data = explanation.as_dict()
    assert data["semantic_results"] == 3
    assert data["semantic_examined"] == 1
    assert data["semantic_unexamined"] == 2
    # Не-конечный score нормализован в unknown, капсула — строгий JSON.
    assert data["ranked"] == [{"stable_key": "preference:a", "basis": "semantic", "score": None}]
    import json

    json.dumps(data, allow_nan=False)

    empty, empty_explanation = rank_atoms_explained(
        "query",
        atoms,
        vector_index=_TailVectorIndex(),  # type: ignore[arg-type]
        namespace="atoms",
        top_k=0,
        allow_vector_runtime_init=False,
    )
    assert empty == []
    assert empty_explanation.ranked == ()
