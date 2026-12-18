"""Slice 21: персистентный provenance canonical memory + K-8 без bypass."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from memory.canonical_aggregator import CanonicalAggregator
from memory.canonical_atom_store import CanonicalAtomStore
from memory.memory_retrieval import RetrievalConfig, build_memory_capsule
from shared.canonical_atom_models import AtomStatus, Claim, ClaimType


class _EmptyVectorIndex:
    def search(self, *args, **kwargs):
        del args, kwargs
        return []


def _claim(
    *,
    value: str = "short",
    source_kind: str = "chat.explicit_remember",
    source_id: str = "session-1",
    claim_type: ClaimType = ClaimType.PREFERENCE,
    created_at: str = "2026-12-01T00:00:00+00:00",
    is_explicit: bool = True,
) -> Claim:
    return Claim(
        claim_type=claim_type,
        stable_key="preference:response_length",
        value_json={"value": value},
        confidence=0.9,
        summary_text=f"prefer {value} responses",
        is_explicit=is_explicit,
        source_kind=source_kind,
        source_id=source_id,
        created_at=created_at,
    )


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


def test_confirmed_claim_source_persists_and_reaches_capsule(tmp_path: Path) -> None:
    path = str(tmp_path / "atoms.db")
    store = CanonicalAtomStore(path)
    CanonicalAggregator(store).upsert_claim(_claim())
    store.close()

    reopened = CanonicalAtomStore(path)
    sources = reopened.list_atom_sources("preference:response_length")
    assert len(sources) == 1
    assert sources[0].source_kind == "chat.explicit_remember"
    assert sources[0].source_id == "session-1"
    assert sources[0].relation == "support"
    assert sources[0].claim_count == 1

    capsule = _capsule(reopened)
    provenance = capsule["provenance"][0]  # type: ignore[index]
    assert provenance["version"] == 2
    assert provenance["source_kind"] == "chat.explicit_remember"
    assert provenance["source_id"] == "session-1"
    assert provenance["source_count"] == 1
    assert provenance["sources"][0]["relation"] == "support"
    # Текст капсулы не несёт provenance и не меняется от источников.
    assert "session-1" not in capsule["text"]  # type: ignore[operator]


def test_sources_aggregate_by_relation_with_monotonic_times(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim(created_at="2026-12-02T00:00:00+00:00"))
    aggregator.upsert_claim(_claim(created_at="2026-12-01T00:00:00+00:00"))
    aggregator.upsert_claim(
        _claim(value="long", source_id="session-2", created_at="2026-12-03T00:00:00+00:00")
    )
    aggregator.upsert_claim(
        _claim(
            claim_type=ClaimType.FACT,
            source_id="session-3",
            created_at="2026-12-04T00:00:00+00:00",
        )
    )

    sources = store.list_atom_sources("preference:response_length")
    by_relation = {source.relation: source for source in sources}
    assert set(by_relation) == {"support", "contradict", "type_conflict"}
    # Повтор того же claim тем же источником идемпотентен (Slice 34):
    # claim_count и времена не двигаются без новых сведений.
    assert by_relation["support"].claim_count == 1
    assert by_relation["support"].first_claim_at == "2026-12-02T00:00:00+00:00"
    assert by_relation["support"].last_claim_at == "2026-12-02T00:00:00+00:00"

    capsule = _capsule(store, include_conflicts=True)
    provenance = capsule["provenance"][0]  # type: ignore[index]
    # Несколько различных источников: сводка честно None, список полный.
    assert provenance["source_kind"] is None
    assert provenance["source_id"] is None
    assert provenance["source_count"] == 3
    assert len(provenance["sources"]) == 3


def test_deprecated_atom_sources_not_mutated_by_automatic_claim(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim())
    store.delete_atom("preference:response_length")
    before = store.list_atom_sources("preference:response_length")

    aggregator.upsert_claim(_claim(source_id="session-late"))

    assert store.list_atom_sources("preference:response_length") == before
    atom = store.get_by_stable_key("preference:response_length")
    assert atom is not None and atom.status is AtomStatus.DEPRECATED


def test_legacy_atom_without_sources_is_explicit_unknown(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    store.create_atom(
        atom_id="a1",
        stable_key="preference:response_length",
        claim_type=ClaimType.PREFERENCE,
        value_json={"value": "short"},
        confidence=0.9,
        last_seen_at="2026-12-01T00:00:00+00:00",
        summary_text="prefer short responses",
    )
    capsule = _capsule(store)
    provenance = capsule["provenance"][0]  # type: ignore[index]
    assert provenance["sources"] == []
    assert provenance["source_count"] == 0
    assert provenance["source_kind"] is None


def test_delete_confirmed_removes_sources_atomically(tmp_path: Path) -> None:
    atoms_path = str(tmp_path / "atoms.db")
    vectors_path = str(tmp_path / "vectors.db")
    sqlite3.connect(vectors_path).execute(
        "CREATE TABLE vectors (namespace TEXT, path TEXT)"
    ).connection.commit()
    store = CanonicalAtomStore(atoms_path)
    store.bind_vectors(vectors_path)
    atom = CanonicalAggregator(store).upsert_claim(_claim())
    assert store.list_atom_sources(atom.stable_key)

    import time

    result = store.delete_confirmed(
        f"  {atom.stable_key}  ",
        atom.revision,
        "op-1",
        expires_at=time.time() + 60,
    )
    assert result == "deleted"
    assert store.get_by_stable_key(atom.stable_key) is None
    assert store.list_atom_sources(atom.stable_key) == []

    # Повторное создание того же stable_key не наследует старый источник.
    CanonicalAggregator(store).upsert_claim(_claim(source_id="session-new"))
    sources = store.list_atom_sources(atom.stable_key)
    assert [source.source_id for source in sources] == ["session-new"]


def test_principal_stores_do_not_share_sources(tmp_path: Path) -> None:
    owner = CanonicalAtomStore(str(tmp_path / "owner.db"))
    member = CanonicalAtomStore(str(tmp_path / "member.db"))
    CanonicalAggregator(owner).upsert_claim(_claim(source_id="owner-session"))

    assert member.list_atom_sources("preference:response_length") == []
    assert member.sources_for_atoms(["preference:response_length"]) == {
        "preference:response_length": []
    }


def test_capsule_source_count_is_true_total_when_list_truncated(
    tmp_path: Path,
) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    for index in range(25):
        aggregator.upsert_claim(_claim(source_id=f"session-{index}"))

    capsule = _capsule(store)
    provenance = capsule["provenance"][0]  # type: ignore[index]
    # Список обрезан капом, но count честный и обрезка помечена.
    assert len(provenance["sources"]) == 20
    assert provenance["source_count"] == 25
    assert provenance["sources_truncated"] is True
    assert provenance["source_kind"] is None
    assert provenance["source_id"] is None
    assert store.source_counts_for_atoms(["preference:response_length"]) == {
        "preference:response_length": (25, 25)
    }


def test_claim_type_is_part_of_source_aggregation_key(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim())
    aggregator.upsert_claim(
        _claim(claim_type=ClaimType.FACT, created_at="2026-12-05T00:00:00+00:00")
    )
    aggregator.upsert_claim(
        _claim(claim_type=ClaimType.GOAL, created_at="2026-12-03T00:00:00+00:00")
    )

    conflicts = [
        source
        for source in store.list_atom_sources("preference:response_length")
        if source.relation == "type_conflict"
    ]
    # Один источник, два типа: две строки, тип не перезаписывается.
    assert {source.claim_type for source in conflicts} == {
        ClaimType.FACT,
        ClaimType.GOAL,
    }
    assert all(source.claim_count == 1 for source in conflicts)


def test_record_claim_source_without_atom_is_rejected(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    with pytest.raises(ValueError, match="provenance без атома"):
        store.record_claim_source(_claim(), "support")
    assert store.list_atom_sources("preference:response_length") == []


def test_relation_basis_is_at_claim_time_after_set_value(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim())
    aggregator.upsert_claim(_claim(value="long", source_id="session-2"))
    aggregator.resolve_conflict(
        stable_key="preference:response_length",
        action="set_value",
        value_json={"value": "long"},
    )

    capsule = _capsule(store)
    provenance = capsule["provenance"][0]  # type: ignore[index]
    # Исторические relation не переписываются под новое значение;
    # контракт прямо называет базу сравнения.
    assert provenance["relation_basis"] == "at_claim_time"
    by_source = {source["source_id"]: source["relation"] for source in provenance["sources"]}
    assert by_source == {"session-1": "support", "session-2": "contradict"}


def test_legacy_source_table_without_claim_type_in_pk_is_migrated(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "atoms.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE atom_claim_source ("
        "stable_key TEXT NOT NULL, source_kind TEXT NOT NULL, "
        "source_id TEXT NOT NULL, claim_type TEXT NOT NULL, "
        "relation TEXT NOT NULL, is_explicit INTEGER NOT NULL, "
        "claim_count INTEGER NOT NULL, first_claim_at TEXT NOT NULL, "
        "last_claim_at TEXT NOT NULL, "
        "PRIMARY KEY (stable_key, source_kind, source_id, relation))"
    )
    conn.execute(
        "INSERT INTO atom_claim_source VALUES (?, ?, ?, ?, ?, 1, 1, ?, ?)",
        (
            "preference:response_length",
            "chat.explicit_remember",
            "session-1",
            "preference",
            "support",
            "2026-12-01T00:00:00+00:00",
            "2026-12-01T00:00:00+00:00",
        ),
    )
    conn.commit()
    conn.close()

    store = CanonicalAtomStore(path)
    sources = store.list_atom_sources("preference:response_length")
    assert len(sources) == 1
    assert sources[0].claim_type is ClaimType.PREFERENCE
    pk = [
        row[1]
        for row in sorted(
            (
                row
                for row in store.conn.execute("PRAGMA table_info(atom_claim_source)")
                if row[5] > 0
            ),
            key=lambda row: row[5],
        )
    ]
    assert pk == [
        "stable_key",
        "source_kind",
        "source_id",
        "claim_type",
        "relation",
        "value_fingerprint",
    ]


def test_legacy_source_table_gains_value_fingerprint(tmp_path: Path) -> None:
    db_path = tmp_path / "atoms.db"
    store = CanonicalAtomStore(str(db_path))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim())
    store.close()
    # Откатить схему к legacy: без value_fingerprint.
    conn = sqlite3.connect(db_path)
    conn.execute("ALTER TABLE atom_claim_source RENAME TO legacy_source")
    conn.execute(
        "CREATE TABLE atom_claim_source ("
        "stable_key TEXT NOT NULL, source_kind TEXT NOT NULL, "
        "source_id TEXT NOT NULL, claim_type TEXT NOT NULL, "
        "relation TEXT NOT NULL, is_explicit INTEGER NOT NULL, "
        "claim_count INTEGER NOT NULL, first_claim_at TEXT NOT NULL, "
        "last_claim_at TEXT NOT NULL, "
        "PRIMARY KEY (stable_key, source_kind, source_id, claim_type, relation))"
    )
    conn.execute(
        "INSERT INTO atom_claim_source SELECT stable_key, source_kind, source_id, "
        "claim_type, relation, is_explicit, claim_count, first_claim_at, "
        "last_claim_at FROM legacy_source"
    )
    conn.execute("DROP TABLE legacy_source")
    conn.commit()
    conn.close()

    reopened = CanonicalAtomStore(str(db_path))
    sources = reopened.list_atom_sources("preference:response_length")
    assert len(sources) == 1
    # Legacy-строка без fingerprint: повтор посчитается один раз,
    # следующий уже идемпотентен.
    agg = CanonicalAggregator(reopened)
    agg.upsert_claim(_claim())
    atom = agg.upsert_claim(_claim())
    assert atom.support_count == 2
    sources = reopened.list_atom_sources("preference:response_length")
    assert sum(source.claim_count for source in sources) == 2


def test_alternating_values_repeat_is_idempotent(tmp_path: Path) -> None:
    """Slice 46: provenance помнит все значения источника, не последнее."""
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    for value in ("1", "2", "3", "2"):
        atom = aggregator.upsert_claim(_claim(value=value))
    # Повтор v=2 не вырос: contradict только от v=2 и v=3 по одному разу.
    assert atom.support_count == 1
    assert atom.contradict_count == 2
    sources = store.list_atom_sources("preference:response_length", limit=50)
    assert sum(source.claim_count for source in sources) == 3


def test_many_values_one_source_presented_as_one_source(tmp_path: Path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    for i in range(25):
        aggregator.upsert_claim(_claim(value=str(i)))
    sources = store.sources_for_atoms(["preference:response_length"])["preference:response_length"]
    assert len(sources) == 2  # support + contradict, не 25 значений
    assert store.source_counts_for_atoms(["preference:response_length"]) == {
        "preference:response_length": (1, 2)
    }


def test_list_atoms_empty_filter_matches_nothing(tmp_path) -> None:
    store = CanonicalAtomStore(tmp_path / "c.db")
    CanonicalAggregator(store).upsert_claim(_claim())
    assert store.list_atoms(statuses=set()) == []
    assert store.list_atoms(stable_key_prefix=" ") == []


def test_sources_for_atoms_padded_key(tmp_path) -> None:
    store = CanonicalAtomStore(tmp_path / "c.db")
    CanonicalAggregator(store).upsert_claim(_claim())
    key = "preference:response_length"
    assert store.sources_for_atoms([f" {key} "])[key]
    assert store.source_counts_for_atoms([f" {key} "])[key][0] == 1


def test_set_pinned_idempotent_revision(tmp_path) -> None:
    store = CanonicalAtomStore(tmp_path / "c.db")
    CanonicalAggregator(store).upsert_claim(_claim())
    key = "preference:response_length"
    assert store.set_pinned(key, True)
    rev = store.get_by_stable_key(key).revision
    assert store.set_pinned(key, True)
    assert store.get_by_stable_key(key).revision == rev
    assert not store.set_pinned("fact:missing", True)


def test_claim_padded_source_rejected() -> None:
    with pytest.raises(ValueError):
        _claim(source_id=" s1")
    with pytest.raises(ValueError):
        _claim(is_explicit="false")  # type: ignore[arg-type]


def test_claim_value_json_finite() -> None:
    with pytest.raises(ValueError):
        _claim(value=float("nan"))  # type: ignore[arg-type]
