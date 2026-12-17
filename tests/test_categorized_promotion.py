"""Slice 28: categorized -> canonical promotion только через явный confirm."""

from __future__ import annotations

from pathlib import Path

from memory.canonical_aggregator import CanonicalAggregator
from memory.canonical_atom_store import CanonicalAtomStore
from memory.categorized_memory_store import CategorizedMemoryStore
from memory.categorized_promotion import (
    preview_categorized_promotion,
    promote_categorized_item,
    promotion_stable_key,
)
from shared.canonical_atom_models import AtomStatus, Claim, ClaimType
from shared.memory_category_models import MemoryCategory, MemoryItem

NOW = "2026-12-16T12:00:00+00:00"


def _stores(tmp_path: Path) -> tuple[CategorizedMemoryStore, CanonicalAtomStore]:
    return (
        CategorizedMemoryStore(tmp_path / "categories.db"),
        CanonicalAtomStore(str(tmp_path / "canonical.db")),
    )


def _item(
    categorized: CategorizedMemoryStore,
    category: MemoryCategory = MemoryCategory.FACTS,
    content: str = "fact: сервер стоит в Вильнюсе",
) -> MemoryItem:
    return categorized.add_item(category, content, "triage", title="Сервер")


def test_preview_writes_nothing_and_shows_claim(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)

    preview = preview_categorized_promotion(item, store=canonical)

    assert preview.promotable is True
    assert preview.blocked_reason is None
    assert preview.dangerous is False
    assert preview.claim_type is ClaimType.FACT
    assert preview.stable_key == promotion_stable_key(item)
    assert preview.claim_payload is not None
    assert preview.claim_payload["stable_key"] == preview.stable_key
    assert canonical.get_by_stable_key(preview.stable_key or "") is None


def test_promotion_without_confirm_writes_nothing(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)

    result = promote_categorized_item(item, store=canonical, now_iso=NOW)
    truthy = promote_categorized_item(
        item,
        store=canonical,
        confirmed=1,  # type: ignore[arg-type]
        now_iso=NOW,
    )

    assert result.status == "blocked_unconfirmed"
    assert truthy.status == "blocked_unconfirmed"
    assert canonical.get_by_stable_key(promotion_stable_key(item) or "") is None


def test_confirmed_promotion_records_provenance(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)

    result = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)

    assert result.status == "promoted"
    assert result.atom is not None
    assert result.atom.status is AtomStatus.ACTIVE
    assert result.atom.claim_type is ClaimType.FACT
    assert result.atom.revision
    sources = canonical.list_atom_sources(result.stable_key or "")
    assert len(sources) == 1
    assert sources[0].source_kind == "categorized_item"
    assert sources[0].source_id == item.fingerprint
    assert sources[0].relation == "support"
    assert sources[0].is_explicit is True
    # Staging-запись не мутирует и не удаляется.
    assert categorized.get_item(item.id) == item


def test_repeat_confirm_is_idempotent(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)
    first = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert first.atom is not None

    second = promote_categorized_item(
        item, store=canonical, confirmed=True, now_iso="2026-12-17T12:00:00+00:00"
    )

    assert second.status == "already_promoted"
    assert second.atom == first.atom
    sources = canonical.list_atom_sources(first.stable_key or "")
    assert sources[0].claim_count == 1
    preview = preview_categorized_promotion(item, store=canonical)
    assert preview.promotable is False
    assert preview.blocked_reason == "already_promoted"
    assert preview.existing_atom_revision == first.atom.revision


def test_inbox_is_not_promotable_until_triaged(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized, MemoryCategory.INBOX, "сырая заметка")

    preview = preview_categorized_promotion(item, store=canonical)
    result = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)

    assert preview.promotable is False
    assert preview.blocked_reason == "inbox_not_triaged"
    assert preview.stable_key is None
    assert result.status == "blocked_inbox"
    assert canonical.list_atoms(limit=10) == []


def test_dangerous_categories_need_allow_dangerous(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    rules = _item(categorized, MemoryCategory.RULES, "rule: всегда отвечай коротко")
    prefs = _item(categorized, MemoryCategory.PREFERENCES, "preference: тёмная тема")

    blocked = promote_categorized_item(rules, store=canonical, confirmed=True, now_iso=NOW)
    assert blocked.status == "blocked_dangerous"
    assert blocked.dangerous is True
    assert canonical.get_by_stable_key(promotion_stable_key(rules) or "") is None

    allowed = promote_categorized_item(
        rules, store=canonical, confirmed=True, allow_dangerous=True, now_iso=NOW
    )
    assert allowed.status == "promoted"
    assert allowed.atom is not None
    assert allowed.atom.claim_type is ClaimType.POLICY

    preview = preview_categorized_promotion(prefs, store=canonical)
    assert preview.dangerous is True
    assert preview.claim_type is ClaimType.PREFERENCE


def test_deprecated_atom_is_not_resurrected_by_promotion(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)
    promoted = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert promoted.stable_key is not None
    CanonicalAggregator(canonical).resolve_conflict(
        stable_key=promoted.stable_key, action="deprecate"
    )
    deprecated = canonical.get_by_stable_key(promoted.stable_key)
    assert deprecated is not None and deprecated.status is AtomStatus.DEPRECATED

    # Другой item с тем же fingerprint недостижим через store dedup,
    # поэтому проверяем preview/повтор того же item после deprecate:
    # promotion не воскрешает и не мутирует deprecated-атом.
    result = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert result.status == "blocked_deprecated"
    assert canonical.get_by_stable_key(promoted.stable_key) == deprecated
    preview = preview_categorized_promotion(item, store=canonical)
    assert preview.blocked_reason == "deprecated_atom"


def test_conflicting_existing_atom_repeat_does_not_grow_counters(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)
    stable_key = promotion_stable_key(item)
    assert stable_key is not None
    CanonicalAggregator(canonical).upsert_claim(
        Claim(
            claim_type=ClaimType.FACT,
            stable_key=stable_key,
            value_json={"content": "другое значение"},
            confidence=0.9,
            summary_text="другое значение",
            is_explicit=True,
            source_kind="chat.explicit_remember",
            source_id="session-1",
            created_at=NOW,
        )
    )

    preview = preview_categorized_promotion(item, store=canonical)
    assert preview.promotable is False
    assert preview.blocked_reason == "conflicting_atom"
    first = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert first.status == "blocked_conflict"
    assert first.atom is not None
    assert first.atom.contradict_count == 0

    second = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert second.status == "blocked_conflict"
    assert second.atom == first.atom


def test_delete_and_recreate_same_content_is_idempotent(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)
    first = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert first.atom is not None

    assert categorized.delete_item(item.id)
    recreated = categorized.add_item(
        MemoryCategory.FACTS,
        item.content,
        "triage",
        title="Другой заголовок",
        tags=["other"],
    )
    assert recreated.id != item.id
    assert recreated.fingerprint == item.fingerprint

    second = promote_categorized_item(recreated, store=canonical, confirmed=True, now_iso=NOW)
    assert second.status == "already_promoted"
    assert second.atom == first.atom
    sources = canonical.list_atom_sources(first.stable_key or "")
    assert len(sources) == 1
    assert sources[0].claim_count == 1


def test_title_tags_edit_does_not_change_curated_value(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)
    first = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert first.atom is not None
    assert isinstance(first.atom.value_json, dict)
    assert "title" not in first.atom.value_json
    assert "tags" not in first.atom.value_json

    edited = categorized.update_item(item.id, title="  ", tags=["x"])
    assert edited is not None
    second = promote_categorized_item(edited, store=canonical, confirmed=True, now_iso=NOW)
    assert second.status == "already_promoted"
    assert second.atom == first.atom


def test_notes_glossary_and_preferences_mapping(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    for category, claim_type in (
        (MemoryCategory.NOTES, ClaimType.FACT),
        (MemoryCategory.GLOSSARY, ClaimType.FACT),
        (MemoryCategory.PREFERENCES, ClaimType.PREFERENCE),
    ):
        item = _item(categorized, category, f"{category.value}: содержимое")
        preview = preview_categorized_promotion(item, store=canonical)
        assert preview.claim_type is claim_type
        assert preview.requires_allow_dangerous is (category is MemoryCategory.PREFERENCES)
        result = promote_categorized_item(
            item,
            store=canonical,
            confirmed=True,
            allow_dangerous=True,
            now_iso=NOW,
        )
        assert result.status == "promoted"


def test_allow_dangerous_must_be_exact_true_and_repeat_needs_no_allow(
    tmp_path: Path,
) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized, MemoryCategory.RULES, "rule: коротко")

    truthy = promote_categorized_item(
        item,
        store=canonical,
        confirmed=True,
        allow_dangerous=1,  # type: ignore[arg-type]
        now_iso=NOW,
    )
    assert truthy.status == "blocked_dangerous"

    promoted = promote_categorized_item(
        item, store=canonical, confirmed=True, allow_dangerous=True, now_iso=NOW
    )
    assert promoted.status == "promoted"
    repeat = promote_categorized_item(item, store=canonical, confirmed=True, now_iso=NOW)
    assert repeat.status == "already_promoted"
    assert repeat.atom == promoted.atom


def test_confirm_bound_to_previewed_record(tmp_path: Path) -> None:
    categorized, canonical = _stores(tmp_path)
    item = _item(categorized)
    preview = preview_categorized_promotion(item, store=canonical)
    assert preview.fingerprint == item.fingerprint

    stale_fingerprint = promote_categorized_item(
        item,
        store=canonical,
        confirmed=True,
        expected_fingerprint="0" * 64,
        now_iso=NOW,
    )
    assert stale_fingerprint.status == "blocked_stale_preview"
    assert canonical.get_by_stable_key(promotion_stable_key(item) or "") is None

    edited = categorized.update_item(item.id, title="Новый заголовок")
    assert edited is not None and edited.updated_at is not None
    stale_updated = promote_categorized_item(
        edited,
        store=canonical,
        confirmed=True,
        expected_fingerprint=preview.fingerprint,
        expected_item_updated_at=preview.item_updated_at,
        now_iso=NOW,
    )
    # preview показывал запись без updated_at (пустая строка); правка
    # после preview — согласие на неё не распространяется.
    assert preview.item_updated_at == ""
    assert stale_updated.status == "blocked_stale_preview"

    fresh = preview_categorized_promotion(edited, store=canonical)
    promoted = promote_categorized_item(
        edited,
        store=canonical,
        confirmed=True,
        expected_fingerprint=fresh.fingerprint,
        expected_item_updated_at=fresh.item_updated_at,
        now_iso=NOW,
    )
    assert promoted.status == "promoted"
