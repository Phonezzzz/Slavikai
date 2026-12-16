from __future__ import annotations

import numpy as np
import pytest

from memory.atom_embedding_index import (
    AtomEmbeddingIndex,
    VectorRebuildEgressError,
)
from memory.canonical_atom_store import CanonicalAtomStore
from memory.vector_index import VectorIndex
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, ClaimType


class DummyModel:
    def encode(self, texts):
        return np.array([[1.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def _atom(*, status: AtomStatus) -> CanonicalAtom:
    return CanonicalAtom(
        atom_id="atom-1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "short"},
        confidence=0.8,
        support_count=3,
        contradict_count=0,
        last_seen_at="2026-01-01T00:00:00+00:00",
        status=status,
        summary_text="preference:response_length=short",
    )


def test_atom_embedding_index_sync_upsert_and_delete(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "vec.db"
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: DummyModel(),
    )
    vectors = VectorIndex(str(db_path))
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    index = AtomEmbeddingIndex(vectors, store)

    index.sync_atom(store.upsert(_atom(status=AtomStatus.ACTIVE)))
    results = vectors.search("response", namespace="atoms", top_k=5)
    assert len(results) == 1
    assert results[0].path == "preference:response_length"

    index.sync_atom(
        store.resolve_conflict(
            stable_key="preference:response_length", resolution=AtomStatus.DEPRECATED
        )
    )
    after = vectors.search("response", namespace="atoms", top_k=5)
    assert after == []


class HashModel:
    """Deterministic embedding: same text, same vector, across rebuilds."""

    def encode(self, texts):
        import hashlib

        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            rows.append([digest[0] / 255.0, digest[1] / 255.0, 1.0])
        return np.array(rows, dtype=np.float32)


def _named_atom(stable_key: str, value: str) -> CanonicalAtom:
    return CanonicalAtom(
        atom_id=f"atom-{stable_key}",
        stable_key=stable_key,
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": value},
        confidence=0.8,
        support_count=1,
        contradict_count=0,
        last_seen_at="2026-01-01T00:00:00+00:00",
        status=AtomStatus.ACTIVE,
        summary_text=f"{stable_key}={value}",
    )


def _index(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: HashModel(),
    )
    vectors = VectorIndex(str(tmp_path / "vec.db"))
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    return vectors, store, AtomEmbeddingIndex(vectors, store)


def test_rebuild_from_scratch_reproduces_digest(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    atoms = [
        store.upsert(_named_atom("preference:a", "one")),
        store.upsert(_named_atom("preference:b", "two")),
    ]

    first = index.rebuild(atoms)
    assert first.verified
    assert first.indexed == ("preference:a", "preference:b")
    assert first.removed_stale == ()

    vectors.clear_namespace("atoms")
    assert index.verify(atoms).problems == (
        "missing vector for preference:a",
        "missing vector for preference:b",
    )

    second = index.rebuild(atoms)
    assert second.verified
    assert second.digest == first.digest


def test_rebuild_removes_stale_and_deprecated_rows(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    keep = store.upsert(_named_atom("preference:keep", "yes"))
    gone = store.upsert(_named_atom("preference:gone", "no"))
    index.rebuild([keep, gone])
    vectors.upsert_text("preference:ghost", "leftover", namespace="atoms")

    deprecated = store.resolve_conflict(
        stable_key="preference:gone", resolution=AtomStatus.DEPRECATED
    )
    report = index.rebuild([keep, deprecated])

    assert report.verified
    assert report.removed_stale == ("preference:ghost",)
    assert report.indexed == ("preference:keep",)


def test_verify_names_tampered_content_and_revision(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    atom = store.upsert(_named_atom("preference:a", "one"))
    assert index.rebuild([atom]).verified

    with vectors.conn:
        vectors.conn.execute("UPDATE vectors SET content = 'tampered' WHERE namespace = 'atoms'")
    problems = index.verify([atom]).problems
    assert "stale content for preference:a" in problems

    index.rebuild([atom])
    with vectors.conn:
        vectors.conn.execute(
            "UPDATE vectors SET meta = ? WHERE namespace = 'atoms'",
            ('{"stable_key": "preference:a", "revision": "old"}',),
        )
    problems = index.verify([atom]).problems
    assert "meta revision mismatch for preference:a" in problems


def test_rebuild_rejects_conflicting_duplicate_input(tmp_path, monkeypatch) -> None:
    _vectors, store, index = _index(tmp_path, monkeypatch)
    atom = store.upsert(_named_atom("preference:a", "one"))
    conflicting = _named_atom("preference:a", "other")

    import pytest

    with pytest.raises(ValueError, match="conflicting atoms"):
        index.rebuild([atom, conflicting])
    report = index.rebuild([atom, atom])
    assert report.verified
    assert report.requested == 1


def test_rebuild_reports_stale_revision_atom(tmp_path, monkeypatch) -> None:
    _vectors, store, index = _index(tmp_path, monkeypatch)
    stale = store.upsert(_named_atom("preference:a", "one"))
    from dataclasses import replace

    store.upsert(replace(stale, value_json={"value": "two"}, summary_text="preference:a=two"))

    report = index.rebuild([stale])

    assert report.skipped_stale == ("preference:a",)
    assert not report.verified
    assert "missing vector for preference:a" in report.problems


def test_rebuild_cleanup_keeps_concurrently_created_atom_vector(tmp_path, monkeypatch) -> None:
    _vectors, store, index = _index(tmp_path, monkeypatch)
    first = store.upsert(_named_atom("preference:a", "one"))
    other = store.upsert(_named_atom("preference:b", "two"))
    index.sync_atom(other)

    # Snapshot contains only A; B was created after the snapshot and its
    # vector must survive cleanup, surfacing as unexpected instead.
    report = index.rebuild([first])

    assert report.removed_stale == ()
    assert not report.verified
    assert "unexpected vector for preference:b" in report.problems
    assert index.verify([first, other]).verified


def test_verify_names_malformed_embedding(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    atom = store.upsert(_named_atom("preference:a", "one"))
    assert index.rebuild([atom]).verified

    with vectors.conn:
        vectors.conn.execute("UPDATE vectors SET embedding = ? WHERE namespace = 'atoms'", (b"x",))
    report = index.verify([atom])
    assert not report.verified
    assert "malformed embedding for preference:a" in report.problems


def test_rebuild_from_store_paginates_beyond_list_limit(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    for number in range(250):
        store.upsert(_named_atom(f"preference:{number:03d}", f"value-{number}"))
    # Чужие namespace recovery не трогает.
    vectors.index_text("docs/readme", "hello", namespace="docs")

    first = index.rebuild_from_store()
    assert first.verified
    assert first.requested == 250
    assert len(first.indexed) == 250

    vectors.clear_namespace("atoms")
    missing = index.verify_from_store()
    assert len(missing.problems) == 250

    second = index.rebuild_from_store()
    assert second.verified
    assert second.digest == first.digest
    assert [record.path for record in vectors.list_namespace("docs")] == ["docs/readme"]


def test_rebuild_from_store_refuses_remote_egress_by_default(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: HashModel(),
    )
    credential_calls = []
    vectors = VectorIndex(
        str(tmp_path / "vec.db"),
        provider="openai",
        openai_api_key=lambda: credential_calls.append(1) or "secret",
    )
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    store.upsert(_named_atom("preference:a", "one"))
    index = AtomEmbeddingIndex(vectors, store)

    def forbidden_encode(text):
        raise AssertionError("encode must not run before egress opt-in")

    monkeypatch.setattr(vectors, "encode_text", forbidden_encode)
    with pytest.raises(VectorRebuildEgressError) as raised:
        index.rebuild_from_store()
    assert raised.value.code == "vector_rebuild_remote_egress_not_allowed"
    assert credential_calls == []
    assert vectors.list_namespace("atoms") == []

    # Явный opt-in поверх credential handle — rebuild проходит.
    monkeypatch.setattr(vectors, "encode_text", lambda text: b"\x00\x00\x80\x3f" * 3)
    report = index.rebuild_from_store(allow_remote_egress=True)
    assert report.verified
    assert report.indexed == ("preference:a",)


def test_rebuild_partial_failure_is_reported_not_silent(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    store.upsert(_named_atom("preference:good", "one"))
    store.upsert(_named_atom("preference:bad", "boom"))
    real_encode = vectors.encode_text

    def flaky_encode(text):
        if "preference:bad" in text:
            raise RuntimeError("encoder exploded")
        return real_encode(text)

    monkeypatch.setattr(vectors, "encode_text", flaky_encode)
    report = index.rebuild_from_store()
    assert not report.verified
    assert report.indexed == ("preference:good",)
    assert any(problem.startswith("sync failed for preference:bad") for problem in report.problems)
    assert "missing vector for preference:bad" in report.problems


def test_rebuild_from_store_is_principal_scoped(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: HashModel(),
    )
    owner_vectors = VectorIndex(str(tmp_path / "owner-vec.db"))
    owner_store = CanonicalAtomStore(str(tmp_path / "owner-atoms.db"))
    owner_store.upsert(_named_atom("preference:owner", "one"))
    member_vectors = VectorIndex(str(tmp_path / "member-vec.db"))
    member_store = CanonicalAtomStore(str(tmp_path / "member-atoms.db"))
    member_store.upsert(_named_atom("preference:member", "two"))

    owner_report = AtomEmbeddingIndex(owner_vectors, owner_store).rebuild_from_store()
    assert owner_report.indexed == ("preference:owner",)
    assert member_vectors.list_namespace("atoms") == []

    member_report = AtomEmbeddingIndex(member_vectors, member_store).rebuild_from_store()
    assert member_report.indexed == ("preference:member",)
    assert [r.path for r in owner_vectors.list_namespace("atoms")] == ["preference:owner"]


def test_rebuild_from_store_repairs_corrupt_rows(tmp_path, monkeypatch) -> None:
    vectors, store, index = _index(tmp_path, monkeypatch)
    store.upsert(_named_atom("preference:a", "one"))
    with vectors.conn:
        vectors.conn.execute(
            "INSERT INTO vectors(namespace, path, content, embedding, meta) "
            "VALUES ('atoms', 'ghost', 'x', X'0000803F', 'not-json')"
        )
        vectors.conn.execute(
            "INSERT INTO vectors(namespace, path, content, embedding, meta) "
            "VALUES ('atoms', NULL, 'x', X'0000803F', '{}')"
        )

    report = index.rebuild_from_store()
    assert report.verified
    assert report.indexed == ("preference:a",)
    assert set(report.removed_stale) == {"ghost", ""}


def test_rebuild_total_cap_never_evicts_other_namespaces(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: HashModel(),
    )
    vectors = VectorIndex(str(tmp_path / "vec.db"), max_total_records=5)
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    for number in range(4):
        vectors.index_text(f"docs/{number}", "hello", namespace="docs")
    for number in range(4):
        store.upsert(_named_atom(f"preference:{number}", f"value-{number}"))

    report = AtomEmbeddingIndex(vectors, store).rebuild_from_store()
    assert report.verified
    assert len(vectors.list_namespace("docs")) == 4


def test_direct_rebuild_remote_guard_and_empty_store(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "memory.vector_index.VectorIndex.load_local_model",
        lambda _self, _name: HashModel(),
    )
    vectors = VectorIndex(str(tmp_path / "vec.db"), provider="openai", openai_api_key="secret")
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    index = AtomEmbeddingIndex(vectors, store)

    # Пустой store: encode не было бы, guard не срабатывает.
    assert index.rebuild_from_store().verified

    atom = store.upsert(_named_atom("preference:a", "one"))
    with pytest.raises(VectorRebuildEgressError):
        index.rebuild([atom])
    with pytest.raises(VectorRebuildEgressError):
        index.rebuild_from_store(allow_remote_egress="false")  # type: ignore[arg-type]
