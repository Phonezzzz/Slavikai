"""Categorized -> canonical promotion (E07, сведение хранилищ по смыслу).

Смысловая схема трёх хранилищ памяти:

- canonical (``CanonicalAtomStore``) — единственная curated memory:
  только она читается retrieval-капсулой, только в неё пишется после
  явного подтверждения (K-8);
- categorized (``CategorizedMemoryStore``) — staging: inbox и triage.
  Откатегоризированные записи сами по себе не curated knowledge и
  retrieval их не читает; попасть в canonical они могут только этим
  promotion-путём и только через явный confirm;
- companion (``MemoryCompanionStore``) — история Run и feedback, не
  curated memory (K-8: история Run отдельно); promotion из companion
  здесь нет и не предполагается.

Promotion — не авто-промоушен: preview ничего не пишет, запись делает
только ``promote_categorized_item(..., confirmed=True)``. Dangerous
категории (rules/preferences, та же граница, что в triage) требуют
отдельного ``allow_dangerous=True`` поверх confirm. Inbox не
промоутится: сначала triage в конкретную категорию.

Идентичность promotion — (category, fingerprint), а не item.id:
stable_key детерминирован от них, provenance пишется как
source_kind="categorized_item", source_id=fingerprint (staging-запись
находится по get_by_fingerprint(category, fingerprint)). Удаление и
пересоздание staging-записи с тем же content и тем же source
(fingerprint включает source; другой source — параллельный атом), а
также правка только
title/tags (staging-метаданные, не curated value) повторной записи не
создают: проверка provenance и upsert выполняются в одной
immediate-транзакции canonical store, support/confidence/revision и
claim_count при повторе не растут. Правка content или category — уже
другая идентичность и другой атом; прежний атом сам не supersede'ится,
его судьба — явный resolve/deprecate. История Run не меняется,
categorized-запись не удаляется и не мутирует.

Контракт вызывающего: item должен быть прочитан из principal-scoped
CategorizedMemoryStore того же principal, что и canonical store;
механизм снапшот item не перепроверяет по staging и principal не
выводит. claim_payload preview — только для показа в confirm-UI;
подавать его напрямую в memory_save apply нельзя: это обошло бы
dangerous-гейт, идемпотентность и provenance этого модуля.
Подтверждение обязано быть привязано к показанной записи: preview
несёт category, fingerprint и updated_at записи, confirm принимает
expected_fingerprint/expected_item_updated_at и при расхождении
возвращает blocked_stale_preview без записи — изменившуюся запись
надо показать заново, а не промоутить по старому согласию.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from memory.canonical_aggregator import CanonicalAggregator
from memory.canonical_atom_store import CanonicalAtomStore
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, Claim, ClaimType, utc_now_iso
from shared.memory_category_models import DANGEROUS_CATEGORIES, MemoryCategory, MemoryItem
from shared.models import JSONValue

PROMOTION_SOURCE_KIND: Final[str] = "categorized_item"
# Подтверждён дословный текст записи, а не доверие к её источнику:
# confirm — authority (K-8), confidence не выводится из source.
PROMOTION_CONFIDENCE: Final[float] = 0.9
_CATEGORY_CLAIM_TYPES: Final[dict[MemoryCategory, ClaimType]] = {
    MemoryCategory.FACTS: ClaimType.FACT,
    MemoryCategory.NOTES: ClaimType.FACT,
    MemoryCategory.GLOSSARY: ClaimType.FACT,
    MemoryCategory.PREFERENCES: ClaimType.PREFERENCE,
    MemoryCategory.RULES: ClaimType.POLICY,
}

PromotionStatus = Literal[
    "promoted",
    "already_promoted",
    "blocked_unconfirmed",
    "blocked_inbox",
    "blocked_dangerous",
    "blocked_deprecated",
    "blocked_stale_preview",
    "blocked_conflict",
]


@dataclass(frozen=True)
class CategorizedPromotionPreview:
    """Что произойдёт при confirm; preview ничего не пишет."""

    item_id: str
    category: MemoryCategory
    fingerprint: str
    item_updated_at: str
    dangerous: bool
    requires_allow_dangerous: bool
    promotable: bool
    blocked_reason: str | None
    stable_key: str | None
    claim_type: ClaimType | None
    # Payload, совместимый с claims существующего memory_save preview:
    # вызывающий может показать его тем же confirm-контуром.
    claim_payload: dict[str, JSONValue] | None
    existing_atom_status: AtomStatus | None
    existing_atom_revision: str | None


@dataclass(frozen=True)
class CategorizedPromotionResult:
    status: PromotionStatus
    item_id: str
    category: MemoryCategory
    dangerous: bool
    stable_key: str | None
    atom: CanonicalAtom | None


def promotion_stable_key(item: MemoryItem) -> str | None:
    """Детерминированный ключ атома; None для inbox (нет claim_type)."""
    if item.category not in _CATEGORY_CLAIM_TYPES:
        return None
    return f"categorized:{item.category.value}:{item.fingerprint}"


def preview_categorized_promotion(
    item: MemoryItem,
    *,
    store: CanonicalAtomStore,
) -> CategorizedPromotionPreview:
    dangerous = item.category in DANGEROUS_CATEGORIES
    claim_type = _CATEGORY_CLAIM_TYPES.get(item.category)
    stable_key = promotion_stable_key(item)
    if claim_type is None or stable_key is None:
        return CategorizedPromotionPreview(
            item_id=item.id,
            category=item.category,
            fingerprint=item.fingerprint,
            item_updated_at=item.updated_at.isoformat() if item.updated_at else "",
            dangerous=dangerous,
            requires_allow_dangerous=dangerous,
            promotable=False,
            blocked_reason="inbox_not_triaged",
            stable_key=None,
            claim_type=None,
            claim_payload=None,
            existing_atom_status=None,
            existing_atom_revision=None,
        )
    existing = store.get_by_stable_key(stable_key)
    blocked_reason: str | None = None
    if existing is not None and existing.status is AtomStatus.DEPRECATED:
        # Resurrection deprecated-атома — явный resolve, не promotion.
        blocked_reason = "deprecated_atom"
    elif _already_recorded(store, item, stable_key, claim_type):
        blocked_reason = "already_promoted"
    elif existing is not None and (
        existing.claim_type is not claim_type or existing.value_json != _value_json(item)
    ):
        # Ключ занят другим значением: promotion не resolve, ложное
        # promoted не возвращаем и конфликт счётчиками не создаём.
        blocked_reason = "conflicting_atom"
    return CategorizedPromotionPreview(
        item_id=item.id,
        category=item.category,
        fingerprint=item.fingerprint,
        item_updated_at=item.updated_at.isoformat() if item.updated_at else "",
        dangerous=dangerous,
        requires_allow_dangerous=dangerous,
        promotable=blocked_reason is None,
        blocked_reason=blocked_reason,
        stable_key=stable_key,
        claim_type=claim_type,
        claim_payload=_claim_payload(item, stable_key, claim_type),
        existing_atom_status=existing.status if existing is not None else None,
        existing_atom_revision=existing.revision if existing is not None else None,
    )


def promote_categorized_item(
    item: MemoryItem,
    *,
    store: CanonicalAtomStore,
    confirmed: bool = False,
    allow_dangerous: bool = False,
    expected_fingerprint: str | None = None,
    expected_item_updated_at: str | None = None,
    now_iso: str | None = None,
) -> CategorizedPromotionResult:
    """Записать categorized-запись в canonical только по явному confirm.

    Без ``confirmed=True`` (строго ``is True``) записи нет: preview и
    triage сами по себе authority не дают (K-8). Dangerous категории
    дополнительно требуют ``allow_dangerous=True``. Повторный confirm
    того же item — ``already_promoted`` без единой записи.
    """
    dangerous = item.category in DANGEROUS_CATEGORIES
    claim_type = _CATEGORY_CLAIM_TYPES.get(item.category)
    stable_key = promotion_stable_key(item)

    def blocked(
        status: PromotionStatus, atom: CanonicalAtom | None = None
    ) -> CategorizedPromotionResult:
        return CategorizedPromotionResult(
            status=status,
            item_id=item.id,
            category=item.category,
            dangerous=dangerous,
            stable_key=stable_key,
            atom=atom,
        )

    if confirmed is not True:
        return blocked("blocked_unconfirmed")
    # Привязка согласия к показанной записи: fingerprint покрывает
    # content+source, updated_at — правки title/tags/category после
    # preview. Расхождение — показать заново, а не писать.
    if expected_fingerprint is not None and expected_fingerprint != item.fingerprint:
        return blocked("blocked_stale_preview")
    current_updated_at = item.updated_at.isoformat() if item.updated_at else ""
    if expected_item_updated_at is not None and expected_item_updated_at != current_updated_at:
        return blocked("blocked_stale_preview")
    if claim_type is None or stable_key is None:
        return blocked("blocked_inbox")
    claim = Claim(
        claim_type=claim_type,
        stable_key=stable_key,
        value_json=_value_json(item),
        confidence=PROMOTION_CONFIDENCE,
        summary_text=_summary_text(item),
        is_explicit=True,
        source_kind=PROMOTION_SOURCE_KIND,
        source_id=item.fingerprint,
        created_at=now_iso or utc_now_iso(),
    )
    # Проверка идемпотентности и upsert в одной immediate-транзакции:
    # конкурентный повторный confirm не успеет вклиниться между ними.
    with store.transaction():
        existing = store.get_by_stable_key(stable_key)
        if existing is not None and existing.status is AtomStatus.DEPRECATED:
            return blocked("blocked_deprecated", existing)
        if _already_recorded(store, item, stable_key, claim_type):
            return blocked("already_promoted", existing)
        if existing is not None and (
            existing.claim_type is not claim_type or existing.value_json != _value_json(item)
        ):
            return blocked("blocked_conflict", existing)
        if dangerous and allow_dangerous is not True:
            return blocked("blocked_dangerous", existing)
        atom = CanonicalAggregator(store).upsert_claim(claim)
    return CategorizedPromotionResult(
        status="promoted",
        item_id=item.id,
        category=item.category,
        dangerous=dangerous,
        stable_key=stable_key,
        atom=atom,
    )


def _already_recorded(
    store: CanonicalAtomStore,
    item: MemoryItem,
    stable_key: str,
    claim_type: ClaimType,
) -> bool:
    """Этот item уже давал claim этому атому (любой relation).

    Relation не важен: support, contradict и type_conflict одинаково
    означают, что confirm уже применялся и повтор не должен растить
    счётчики или спорить с последующим явным resolve.
    """
    return store.has_claim_source(
        stable_key,
        source_kind=PROMOTION_SOURCE_KIND,
        source_id=item.fingerprint,
        claim_type=claim_type,
    )


def _value_json(item: MemoryItem) -> dict[str, JSONValue]:
    return {
        "category": item.category.value,
        "content": item.content,
        "item_source": item.source,
        "fingerprint": item.fingerprint,
    }


def _summary_text(item: MemoryItem) -> str:
    text = " ".join(item.content.split())
    return text[:200]


def _claim_payload(
    item: MemoryItem,
    stable_key: str,
    claim_type: ClaimType,
) -> dict[str, JSONValue]:
    return {
        "claim_type": claim_type.value,
        "stable_key": stable_key,
        "value_json": _value_json(item),
        "confidence": PROMOTION_CONFIDENCE,
        "summary_text": _summary_text(item),
    }
