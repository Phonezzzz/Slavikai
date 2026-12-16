"""Slice 29: verified относится к названному снимку канона (#409 DOT)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from memory.atom_embedding_index import AtomEmbeddingIndex
from memory.canonical_atom_store import CanonicalAtomStore
from memory.vector_index import VectorIndex
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, ClaimType


class _DummyModel:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def _atom(stable_key: str) -> CanonicalAtom:
    return CanonicalAtom(
        atom_id=f"atom-{stable_key}",
        stable_key=stable_key,
        claim_type=ClaimType.FACT,
        value_json={"value": stable_key},
        confidence=0.9,
        support_count=1,
        contradict_count=0,
        last_seen_at="2026-12-16T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text=f"summary {stable_key}",
    )


def _index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[AtomEmbeddingIndex, CanonicalAtomStore]:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: _DummyModel(),
    )
    vectors = VectorIndex(str(tmp_path / "vec.db"))
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    return AtomEmbeddingIndex(vectors, store), store


def test_rebuild_from_store_names_snapshot_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index, store = _index(tmp_path, monkeypatch)
    store.upsert(_atom("fact:a"))

    report = index.rebuild_from_store()

    assert report.verified
    assert report.snapshot_stale is False
    assert len(report.snapshot_digest) == 64
    verify = index.verify_from_store()
    assert verify.verified
    assert verify.snapshot_digest == report.snapshot_digest


def test_verify_from_store_marks_snapshot_stale_on_concurrent_insert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index, store = _index(tmp_path, monkeypatch)
    store.upsert(_atom("fact:a"))
    assert index.rebuild_from_store().verified

    original_verify = index.verify

    def verify_then_insert(atoms: list[CanonicalAtom]):  # type: ignore[no-untyped-def]
        report = original_verify(atoms)
        # Атом без вектора появился после снимка, до возврата отчёта.
        store.upsert(_atom("fact:b"))
        return report

    monkeypatch.setattr(index, "verify", verify_then_insert)
    report = index.verify_from_store()

    assert report.snapshot_stale is True
    assert report.verified is False
    assert any("snapshot changed during verify" in p for p in report.problems)
    assert report.snapshot_digest in report.problems[-1]


def test_rebuild_from_store_marks_snapshot_stale_on_concurrent_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index, store = _index(tmp_path, monkeypatch)
    store.upsert(_atom("fact:a"))

    original_rebuild = index.rebuild

    def rebuild_then_insert(atoms, *, allow_remote_egress=False):  # type: ignore[no-untyped-def]
        report = original_rebuild(atoms, allow_remote_egress=allow_remote_egress)
        store.upsert(_atom("fact:b"))
        return report

    monkeypatch.setattr(index, "rebuild", rebuild_then_insert)
    report = index.rebuild_from_store()

    assert report.snapshot_stale is True
    assert report.verified is False
    assert any("snapshot changed during rebuild" in p for p in report.problems)


def test_direct_verify_names_caller_snapshot_without_freshness_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index, store = _index(tmp_path, monkeypatch)
    atom = store.upsert(_atom("fact:a"))
    index.sync_atom(atom)

    report = index.verify([atom])

    assert report.verified
    assert report.snapshot_stale is False
    assert len(report.snapshot_digest) == 64


def test_snapshot_digest_properties(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index, store = _index(tmp_path, monkeypatch)
    a = store.upsert(_atom("fact:a"))
    b = store.upsert(_atom("fact:b"))
    index.sync_atom(a)
    index.sync_atom(b)
    base = index.verify([a, b]).snapshot_digest
    # Порядок входного списка не важен.
    assert index.verify([b, a]).snapshot_digest == base
    # Добавление меняет digest.
    assert index.verify([a]).snapshot_digest != base
    # Правка (новая revision) меняет digest.
    edited = store.upsert(replace(a, summary_text="edited summary"))
    assert edited.revision != a.revision
    assert index.verify([edited, b]).snapshot_digest != base
    # Deprecate меняет digest.
    deprecated = store.resolve_conflict(stable_key="fact:b", resolution=AtomStatus.DEPRECATED)
    assert deprecated is not None
    assert index.verify([edited, deprecated]).snapshot_digest != base
