from __future__ import annotations

import sqlite3

from memory.canonical_atom_store import CanonicalAtomStore
from memory.categorized_memory_store import CategorizedMemoryStore, MemoryCategory
from memory.vector_index import VectorIndex


def test_vector_prune_large_excess(tmp_path) -> None:  # type: ignore[no-untyped-def]
    index = VectorIndex(tmp_path / "v.db", max_records=10, max_total_records=10)
    conn = sqlite3.connect(tmp_path / "v.db")
    conn.executemany(
        "INSERT INTO vectors(namespace,path,content,embedding,meta) VALUES(?,?,?,?,?)",
        [("default", f"p{i}", "c", b"\x00" * 4, "{}") for i in range(40000)],
    )
    conn.commit()
    index._prune_namespace("default")
    index._prune_total()
    count = index.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
    assert count == 10
    newest = index.conn.execute("SELECT MAX(path) FROM vectors").fetchone()[0]
    assert newest == "p39999"


def test_cleanup_inbox_large_overflow(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = CategorizedMemoryStore(tmp_path / "c.db")
    for i in range(300):
        store.add_item(MemoryCategory.INBOX, f"item {i}", "agent")
    removed = store.cleanup_inbox(max_items=5, ttl_days=3650)
    assert removed == 295
    rows = store.conn.execute(
        "SELECT COUNT(*) FROM memory_item WHERE category = ?",
        (MemoryCategory.INBOX.value,),
    ).fetchone()[0]
    assert rows == 5


def test_sources_for_atoms_limit_in_sql(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = CanonicalAtomStore(tmp_path / "a.db")
    conn = sqlite3.connect(tmp_path / "a.db")
    cols = [r[1] for r in conn.execute("PRAGMA table_info(atom_claim_source)")]
    assert "stable_key" in cols
    rows = []
    for i in range(100):
        rows.append(
            (
                "key1",
                "chat",
                f"s{i}",
                "fact",
                "supports",
                1,
                1,
                "2026-01-01T00:00:00+00:00",
                f"2026-01-{(i % 28) + 1:02d}T00:00:00+00:00",
                "fp",
            )
        )
    conn.executemany(
        "INSERT INTO atom_claim_source(stable_key,source_kind,source_id,"
        "claim_type,relation,is_explicit,claim_count,first_claim_at,"
        "last_claim_at,value_fingerprint) VALUES(?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    result = store.sources_for_atoms(["key1"], per_atom_limit=3)
    assert len(result["key1"]) == 3
    counts = store.source_counts_for_atoms(["key1"])
    assert counts["key1"][0] == 100
