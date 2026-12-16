"""Slice 29: повреждённая строка vector index не роняет search/капсулу.

DOT obligation по #411: meta не в форме объекта возвращалась из
индекса и retrieval обращался к ней как к объекту вне fallback.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from memory.canonical_atom_store import CanonicalAtomStore
from memory.memory_retrieval import RetrievalConfig, build_memory_capsule
from memory.vector_index import VectorIndex
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, ClaimType
from shared.models import VectorSearchResult


class _DummyModel:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def _index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> VectorIndex:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda self, name: _DummyModel(),
    )
    return VectorIndex(str(tmp_path / "vec.db"))


def _insert_raw(db_path: Path, path: object, content: object, meta: object) -> None:
    embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES ('atoms', ?, ?, ?, ?)",
            (path, content, embedding, meta),
        )


@pytest.mark.parametrize(
    "meta",
    ['["not", "object"]', '"just a string"', "42", "{broken json"],
)
def test_search_skips_non_object_or_broken_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, meta: str
) -> None:
    index = _index(tmp_path, monkeypatch)
    index.index_text("good", "good content", namespace="atoms", meta={"stable_key": "good"})
    _insert_raw(tmp_path / "vec.db", "bad", "bad content", meta)

    results = index.search("query", namespace="atoms", top_k=5)

    assert [result.path for result in results] == ["good"]
    # Строгий list_namespace по-прежнему называет повреждение проблемой
    # для rebuild/verify, а не прячет его.
    with pytest.raises(ValueError):
        index.list_namespace("atoms")


def test_search_skips_null_path_and_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _index(tmp_path, monkeypatch)
    index.index_text("good", "good content", namespace="atoms")
    _insert_raw(tmp_path / "vec.db", None, "orphan", "{}")
    _insert_raw(tmp_path / "vec.db", "nocontent", None, "{}")

    results = index.search("query", namespace="atoms", top_k=5)

    assert [result.path for result in results] == ["good"]


class _CorruptMetaIndex:
    """Чужой/повреждённый индекс: meta не объект вопреки контракту типа."""

    def __init__(self, meta: object) -> None:
        self._meta = meta

    def search(self, *args: object, **kwargs: object) -> list[VectorSearchResult]:
        del args, kwargs
        return [
            VectorSearchResult(
                path="fact:server",
                snippet="сервер",
                score=0.99,
                meta=self._meta,  # type: ignore[arg-type]
            )
        ]


@pytest.mark.parametrize("meta", [["not", "object"], [], "", 0, False])
def test_capsule_survives_non_object_meta_from_index(tmp_path: Path, meta: object) -> None:
    store = CanonicalAtomStore(str(tmp_path / "canonical.db"))
    store.upsert(
        CanonicalAtom(
            atom_id="atom-1",
            stable_key="fact:server",
            claim_type=ClaimType.FACT,
            value_json={"value": "vilnius"},
            confidence=0.9,
            support_count=1,
            contradict_count=0,
            last_seen_at="2026-12-16T00:00:00+00:00",
            status=AtomStatus.ACTIVE,
            summary_text="сервер в Вильнюсе",
        )
    )

    capsule = build_memory_capsule(
        query="сервер",
        store=store,
        vector_index=_CorruptMetaIndex(meta),  # type: ignore[arg-type]
        for_mwv=False,
        config=RetrievalConfig(),
    )

    # Атом не потерян и не продвинут повреждённым хитом: fallback-порядок,
    # хит назван stale в explanation.
    assert "fact:server" in str(capsule["text"])
    explanation = capsule["explanation"]
    assert isinstance(explanation, dict)
    ranking = explanation["rank"]
    assert isinstance(ranking, dict)
    assert ranking["stale_skipped"] == ["fact:server"]
    ranked = ranking["ranked"]
    assert isinstance(ranked, list)
    assert ranked[0]["basis"] == "fallback"


def test_search_skips_null_embedding_and_bad_blob_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _index(tmp_path, monkeypatch)
    index.index_text("good", "good content", namespace="atoms")
    with sqlite3.connect(tmp_path / "vec.db") as conn:
        conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES ('atoms', 'nullemb', 'x', NULL, '{}')"
        )
        conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES ('atoms', 'oddemb', 'x', ?, '{}')",
            (b"\x00\x00\x00",),
        )
        conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES ('atoms', 'badmeta', 'x', ?, ?)",
            (np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes(), b"\xff\xfe"),
        )

    results = index.search("query", namespace="atoms", top_k=5)

    assert [result.path for result in results] == ["good"]


def _insert_embedding(db_path: Path, path: str, values: list[float], meta: str) -> None:
    embedding = np.array(values, dtype=np.float32).tobytes()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO vectors (namespace, path, content, embedding, meta) "
            "VALUES ('atoms', ?, 'content', ?, ?)",
            (path, embedding, meta),
        )


@pytest.mark.parametrize(
    "values",
    [[float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0], [1.0, float("nan"), 0.0]],
)
def test_search_skips_non_finite_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, values: list[float]
) -> None:
    index = _index(tmp_path, monkeypatch)
    index.index_text("good", "good content", namespace="atoms", meta={"stable_key": "good"})
    _insert_embedding(tmp_path / "vec.db", "bad", values, '{"stable_key": "bad"}')

    results = index.search("query", namespace="atoms", top_k=5)

    assert [result.path for result in results] == ["good"]
    assert all(result.score == result.score for result in results)  # no NaN scores


def test_capsule_atom_id_mismatch_falls_back(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "canonical.db"))
    store.upsert(
        CanonicalAtom(
            atom_id="atom-1",
            stable_key="fact:server",
            claim_type=ClaimType.FACT,
            value_json={"value": "vilnius"},
            confidence=0.9,
            support_count=1,
            contradict_count=0,
            last_seen_at="2026-12-16T00:00:00+00:00",
            status=AtomStatus.ACTIVE,
            summary_text="сервер в Вильнюсе",
        )
    )

    class _WrongAtomIndex:
        def search(self, *args: object, **kwargs: object) -> list[VectorSearchResult]:
            del args, kwargs
            return [
                VectorSearchResult(
                    path="fact:server",
                    snippet="сервер",
                    score=0.99,
                    meta={
                        "stable_key": "fact:server",
                        "atom_id": "atom-other",
                    },
                )
            ]

    capsule = build_memory_capsule(
        query="сервер",
        store=store,
        vector_index=_WrongAtomIndex(),  # type: ignore[arg-type]
        for_mwv=False,
        config=RetrievalConfig(),
    )
    explanation = capsule["explanation"]
    assert isinstance(explanation, dict)
    ranking = explanation["rank"]
    assert isinstance(ranking, dict)
    assert ranking["stale_skipped"] == ["fact:server"]
    ranked = ranking["ranked"]
    assert isinstance(ranked, list)
    assert ranked[0]["basis"] == "fallback"
