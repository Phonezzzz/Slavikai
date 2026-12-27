from __future__ import annotations

from memory.canonical_aggregator import CanonicalAggregator
from memory.canonical_atom_store import CanonicalAtomStore
from shared.canonical_atom_models import AtomStatus, Claim, ClaimType, utc_now_iso


def _claim(*, value: str, created_at: str, source_id: str = "s-1") -> Claim:
    return Claim(
        claim_type=ClaimType.PREFERENCE,
        stable_key="preference:response_length",
        value_json={"value": value},
        confidence=0.7,
        summary_text=f"preference:response_length={value}",
        is_explicit=True,
        source_kind="chat.user_input",
        source_id=source_id,
        created_at=created_at,
    )


def test_aggregator_support_growth(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)

    first = aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))
    # Новый источник с тем же значением — настоящий support.
    second = aggregator.upsert_claim(
        _claim(value="short", created_at=utc_now_iso(), source_id="s-2")
    )

    assert first.support_count == 1
    assert second.support_count == 2
    assert second.status is AtomStatus.ACTIVE


def test_aggregator_marks_conflict_on_contradiction(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)

    initial = aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))
    conflicted = aggregator.upsert_claim(_claim(value="long", created_at=utc_now_iso()))

    assert initial.value_json == {"value": "short"}
    assert conflicted.value_json == {"value": "short"}
    assert conflicted.contradict_count == 1
    assert conflicted.status is AtomStatus.CONFLICT


def test_aggregator_updates_last_seen(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)

    first_ts = "2026-01-01T00:00:00+00:00"
    second_ts = "2026-01-02T00:00:00+00:00"

    first = aggregator.upsert_claim(_claim(value="short", created_at=first_ts))
    second = aggregator.upsert_claim(_claim(value="short", created_at=second_ts, source_id="s-2"))

    assert first.last_seen_at == first_ts
    assert second.last_seen_at == second_ts


def test_aggregator_resolve_conflict(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)

    aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))
    aggregator.upsert_claim(_claim(value="long", created_at=utc_now_iso()))

    resolved = aggregator.resolve_conflict(
        stable_key="preference:response_length",
        action="set_value",
        value_json={"value": "concise"},
    )
    assert resolved is not None
    assert resolved.status is AtomStatus.ACTIVE
    assert resolved.value_json == {"value": "concise"}


def test_aggregator_type_mismatch_is_conflict_not_support(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))

    mismatched = Claim(
        claim_type=ClaimType.FACT,
        stable_key="preference:response_length",
        value_json={"value": "short"},
        confidence=0.7,
        summary_text="fact with same key and value",
        is_explicit=True,
        source_kind="chat.user_input",
        source_id="s-1",
        created_at=utc_now_iso(),
    )
    result = aggregator.upsert_claim(mismatched)

    assert result.status is AtomStatus.CONFLICT
    assert result.claim_type is ClaimType.PREFERENCE
    assert result.support_count == 1
    assert result.contradict_count == 1


def test_aggregator_last_seen_is_monotonic(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim(value="short", created_at="2026-01-02T00:00:00+00:00"))

    result = aggregator.upsert_claim(
        _claim(value="short", created_at="2026-01-01T00:00:00+00:00", source_id="s-2")
    )

    assert result.last_seen_at == "2026-01-02T00:00:00+00:00"
    assert result.support_count == 2


def test_aggregator_does_not_mutate_deprecated_atom(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))
    deprecated = store.resolve_conflict(
        stable_key="preference:response_length", resolution=AtomStatus.DEPRECATED
    )

    result = aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))

    assert result.status is AtomStatus.DEPRECATED
    assert result.revision == deprecated.revision
    assert result.support_count == deprecated.support_count
    assert result.confidence == deprecated.confidence


def test_repeat_same_claim_is_idempotent(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    claim = _claim(value="short", created_at="2026-01-01T00:00:00+00:00")

    first = aggregator.upsert_claim(claim)
    second = aggregator.upsert_claim(claim)
    third = aggregator.upsert_claims([claim, claim])[0]

    assert second == first
    assert third == first
    assert second.support_count == 1
    sources = store.list_atom_sources(claim.stable_key)
    assert len(sources) == 1
    assert sources[0].claim_count == 1


def test_duplicate_claims_in_one_batch_count_once(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    claim = _claim(value="short", created_at=utc_now_iso())

    atoms = aggregator.upsert_claims([claim, claim])

    assert len(atoms) == 1
    assert atoms[0].support_count == 1
    assert store.list_atom_sources(claim.stable_key)[0].claim_count == 1


def test_repeat_contradict_is_idempotent_but_new_value_counts(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    aggregator.upsert_claim(_claim(value="short", created_at=utc_now_iso()))
    contradict = _claim(value="long", created_at=utc_now_iso())

    first = aggregator.upsert_claim(contradict)
    second = aggregator.upsert_claim(contradict)
    assert first.contradict_count == 1
    assert second == first

    # Другое значение того же источника — новые сведения.
    third = aggregator.upsert_claim(_claim(value="medium", created_at=utc_now_iso()))
    assert third.contradict_count == 2


def test_repeat_then_new_claim_in_one_batch(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    claim = _claim(value="short", created_at=utc_now_iso())
    aggregator.upsert_claim(claim)

    atoms = aggregator.upsert_claims(
        [claim, _claim(value="long", created_at=utc_now_iso(), source_id="s-2")]
    )

    assert len(atoms) == 1
    assert atoms[0].status is AtomStatus.CONFLICT
    assert atoms[0].contradict_count == 1


def test_new_then_repeat_in_one_batch_counts_repeat_once(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    claim = _claim(value="short", created_at=utc_now_iso())
    aggregator.upsert_claim(claim)

    atoms = aggregator.upsert_claims(
        [_claim(value="short", created_at=utc_now_iso(), source_id="s-2"), claim]
    )

    assert len(atoms) == 1
    assert atoms[0].support_count == 2
    counts = {s.source_id: s.claim_count for s in store.list_atom_sources(claim.stable_key)}
    assert counts == {"s-1": 1, "s-2": 1}


def test_repeat_after_contradict_in_batch_does_not_resolve_conflict(tmp_path) -> None:
    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    aggregator = CanonicalAggregator(store)
    claim = _claim(value="short", created_at=utc_now_iso())
    aggregator.upsert_claim(claim)

    atoms = aggregator.upsert_claims(
        [_claim(value="long", created_at=utc_now_iso(), source_id="s-2"), claim]
    )

    assert atoms[0].status is AtomStatus.CONFLICT
    assert atoms[0].support_count == 1
    assert atoms[0].contradict_count == 1


def test_edited_summary_keeps_an_old_token_when_owner_accepts_it_as_content(tmp_path):
    import json
    from dataclasses import replace

    from memory.canonical_aggregator import atom_display_summary
    from memory.vector_index import VectorIndex

    store = CanonicalAtomStore(str(tmp_path / "atoms.db"))
    vectors = VectorIndex(str(tmp_path / "vectors.db"))
    store.bind_vectors(vectors.db_path)
    try:
        aggregate = CanonicalAggregator(store)
        previous = aggregate.upsert_claim(
            replace(_claim(value="old", created_at=utc_now_iso()), stable_key="fact:old")
        )
        accepted = {"value": "old is the actual accepted value in a quote"}
        corrected = store.edit_confirmed(
            previous.atom_id, previous.revision, accepted, "Owner accepted this quotation"
        )
        assert atom_display_summary(corrected, edited=True) == corrected.summary_text
        # The generated identity prefix is removed, not matching tokens from
        # accepted value. Internal stable key and provenance stay available.
        polluted = replace(corrected, summary_text=f"{corrected.stable_key}={json.dumps(accepted)}")
        assert atom_display_summary(polluted, edited=True) == json.dumps(accepted)
    finally:
        store.close()
        vectors.close()
