from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from memory.canonical_atom_store import AtomClaimSource, CanonicalAtomStore
from memory.vector_index import VectorIndex
from shared.canonical_atom_models import AtomStatus, CanonicalAtom, ClaimType
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.MemoryRetrieval")

#: Версия формата provenance в капсуле retrieval (Slice 5). Provenance —
#: метаданные РЯДОМ с текстом капсулы: сам текст (то, что уходит в prompt
#: слотом canonical_memory) не меняется, чтобы не менять поведение prompt
#: и не повышать доверие к retrieved-контенту.
PROVENANCE_VERSION = 2

#: Источник атомов капсулы. Slice 21: canonical store персистит
#: агрегированные источники claims (atom_claim_source) в той же
#: транзакции, что и атом; legacy-атомы без записей честно несут
#: пустой список источников, а не выдуманный источник.
PROVENANCE_SOURCE_STORE = "canonical_atom_store"


@dataclass(frozen=True)
class RetrievalConfig:
    min_confidence: float = 0.45
    top_k: int = 8
    max_context_chars: int = 1800
    recency_days: int = 365


_DEFAULT_CHAT_TYPES = {
    ClaimType.PREFERENCE,
    ClaimType.POLICY,
    ClaimType.FACT,
    ClaimType.GOAL,
    ClaimType.CONSTRAINT,
    ClaimType.ENVIRONMENT,
}

_DEFAULT_MWV_TYPES = {
    ClaimType.PREFERENCE,
    ClaimType.POLICY,
    ClaimType.CONSTRAINT,
    ClaimType.ENVIRONMENT,
    ClaimType.DECISION,
    ClaimType.FACT,
}


def filter_atoms(
    atoms: list[CanonicalAtom],
    *,
    min_confidence: float,
    allowed_types: set[ClaimType],
    include_conflicts: bool,
    recency_days: int,
    now: datetime | None = None,
) -> list[CanonicalAtom]:
    reference = now or datetime.now(UTC)
    cutoff = reference - timedelta(days=recency_days)
    allowed_statuses = {AtomStatus.ACTIVE}
    if include_conflicts:
        allowed_statuses.add(AtomStatus.CONFLICT)
    filtered: list[CanonicalAtom] = []
    for atom in atoms:
        if atom.status not in allowed_statuses:
            continue
        if atom.claim_type not in allowed_types:
            continue
        if atom.confidence < min_confidence:
            continue
        try:
            seen_at = datetime.fromisoformat(atom.last_seen_at)
        except ValueError:
            continue
        if seen_at.tzinfo is None:
            continue
        if seen_at < cutoff:
            continue
        filtered.append(atom)
    filtered.sort(
        key=lambda item: (item.confidence, item.last_seen_at, item.support_count, item.stable_key),
        reverse=True,
    )
    return filtered


def rank_atoms(
    query: str,
    atoms: list[CanonicalAtom],
    *,
    vector_index: VectorIndex,
    namespace: str,
    top_k: int,
    allow_vector_runtime_init: bool,
) -> list[CanonicalAtom]:
    if not atoms:
        return []
    key_to_atom = {atom.stable_key: atom for atom in atoms}
    ranked: list[CanonicalAtom] = []
    seen: set[str] = set()
    try:
        semantic = vector_index.search(
            query,
            namespace=namespace,
            top_k=max(top_k * 3, top_k),
            allow_runtime_init=allow_vector_runtime_init,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Vector memory ranking failed; falling back to deterministic atom order: %s",
            exc,
        )
        semantic = []

    for result in semantic:
        atom = key_to_atom.get(result.path)
        if atom is None or atom.stable_key in seen:
            continue
        if not _vector_matches_atom(result.meta or {}, atom):
            # Stale derived row (built from an older atom revision, or a
            # different atom): its similarity says nothing about the
            # current atom, so it must not promote it in ranking. The
            # atom still appears via deterministic fallback below.
            continue
        ranked.append(atom)
        seen.add(atom.stable_key)
        if len(ranked) >= top_k:
            return ranked

    for atom in atoms:
        if atom.stable_key in seen:
            continue
        ranked.append(atom)
        seen.add(atom.stable_key)
        if len(ranked) >= top_k:
            break
    return ranked


def _vector_matches_atom(meta: dict[str, JSONValue], atom: CanonicalAtom) -> bool:
    meta_key = meta.get("stable_key")
    if meta_key is not None and meta_key != atom.stable_key:
        return False
    meta_revision = meta.get("revision")
    # Rows published before revision entered vector meta have none; they
    # are accepted until rebuilt. A present-but-different revision is
    # positive evidence the row is stale.
    if meta_revision is not None and meta_revision != atom.revision:
        return False
    return True


def atom_provenance(
    atom: CanonicalAtom,
    sources: Sequence[AtomClaimSource] = (),
    *,
    source_count: int | None = None,
    sources_truncated: bool = False,
) -> dict[str, JSONValue]:
    """Provenance одного атома: ревизия store и персистентные источники.

    ``revision`` — ревизия canonical store на момент retrieval (пустая
    строка у ещё не сохранённого атома нормализуется в ``None``).
    ``sources`` — агрегированные источники claims (support/contradict/
    type_conflict); пустой список у legacy-атомов означает unknown, а не
    отсутствие источника в истории. ``relation`` каждого источника —
    отношение claim к значению атома на момент claim
    (``relation_basis="at_claim_time"``): после явного resolve
    ``set_value`` исторические relation не переписываются и не обязаны
    описывать текущее значение. Список может быть обрезан вызывающим;
    тогда ``source_count`` несёт истинное число различных источников, а
    ``sources_truncated=True`` помечает неполноту списка. Верхнеуровневые
    ``source_kind``/``source_id`` заполнены только при ровно одном
    различном источнике и полном списке, иначе ``None`` — сводка не
    должна прятать множественность.
    """
    distinct = {(source.source_kind, source.source_id) for source in sources}
    total = len(distinct) if source_count is None else source_count
    single = (
        next(iter(distinct))
        if len(distinct) == 1 and total == 1 and not sources_truncated
        else None
    )
    return {
        "version": PROVENANCE_VERSION,
        "stable_key": atom.stable_key,
        "atom_id": atom.atom_id,
        "revision": atom.revision or None,
        "source_store": PROVENANCE_SOURCE_STORE,
        "source_kind": single[0] if single else None,
        "source_id": single[1] if single else None,
        "source_count": total,
        "sources_truncated": sources_truncated,
        "relation_basis": "at_claim_time",
        "sources": [
            {
                "source_kind": source.source_kind,
                "source_id": source.source_id,
                "claim_type": source.claim_type.value,
                "relation": source.relation,
                "is_explicit": source.is_explicit,
                "claim_count": source.claim_count,
                "first_claim_at": source.first_claim_at,
                "last_claim_at": source.last_claim_at,
            }
            for source in sources
        ],
        "claim_type": atom.claim_type.value,
        "status": atom.status.value,
        "confidence": atom.confidence,
        "support_count": atom.support_count,
        "contradict_count": atom.contradict_count,
        "last_seen_at": atom.last_seen_at,
        "pinned": atom.pinned,
    }


def _provenance_for(
    atom: CanonicalAtom,
    sources_by_key: Mapping[str, Sequence[AtomClaimSource]] | None,
    source_counts_by_key: Mapping[str, tuple[int, int]] | None,
) -> dict[str, JSONValue]:
    sources = (sources_by_key or {}).get(atom.stable_key, ())
    counts = (source_counts_by_key or {}).get(atom.stable_key)
    if counts is None:
        return atom_provenance(atom, sources)
    source_count, row_count = counts
    return atom_provenance(
        atom,
        sources,
        source_count=source_count,
        sources_truncated=row_count > len(sources),
    )


def pack_context(
    atoms: list[CanonicalAtom],
    *,
    max_chars: int,
    sources_by_key: Mapping[str, Sequence[AtomClaimSource]] | None = None,
    source_counts_by_key: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[str, list[dict[str, JSONValue]]]:
    lines: list[str] = []
    items: list[dict[str, JSONValue]] = []
    used = 0
    for atom in atoms:
        compact_value = json.dumps(atom.value_json, ensure_ascii=False, sort_keys=True)
        line = (
            f"- [{atom.claim_type.value}] {atom.stable_key}: {compact_value} "
            f"(confidence={atom.confidence:.2f}, support={atom.support_count}, "
            f"contradict={atom.contradict_count}, status={atom.status.value})"
        )
        line_len = len(line) + 1
        if used + line_len > max_chars:
            break
        lines.append(line)
        used += line_len
        items.append(
            {
                "stable_key": atom.stable_key,
                "claim_type": atom.claim_type.value,
                "value_json": atom.value_json,
                "confidence": atom.confidence,
                "status": atom.status.value,
                "support_count": atom.support_count,
                "contradict_count": atom.contradict_count,
                "last_seen_at": atom.last_seen_at,
                "summary_text": atom.summary_text,
                "provenance": _provenance_for(atom, sources_by_key, source_counts_by_key),
            }
        )
    return "\n".join(lines), items


def build_memory_capsule(
    *,
    query: str,
    store: CanonicalAtomStore,
    vector_index: VectorIndex,
    for_mwv: bool,
    config: RetrievalConfig,
    include_conflicts: bool = False,
    allow_vector_runtime_init: bool = True,
) -> dict[str, JSONValue]:
    allowed_types = _DEFAULT_MWV_TYPES if for_mwv else _DEFAULT_CHAT_TYPES
    all_atoms = store.list_atoms(statuses={AtomStatus.ACTIVE, AtomStatus.CONFLICT}, limit=400)
    filtered = filter_atoms(
        all_atoms,
        min_confidence=config.min_confidence,
        allowed_types=allowed_types,
        include_conflicts=include_conflicts,
        recency_days=config.recency_days,
    )
    ranked = rank_atoms(
        query,
        filtered,
        vector_index=vector_index,
        namespace="atoms",
        top_k=config.top_k,
        allow_vector_runtime_init=allow_vector_runtime_init,
    )
    ranked_keys = [atom.stable_key for atom in ranked]
    sources_by_key = store.sources_for_atoms(ranked_keys)
    packed_text, packed_items = pack_context(
        ranked,
        max_chars=config.max_context_chars,
        sources_by_key=sources_by_key,
        source_counts_by_key=store.source_counts_for_atoms(ranked_keys),
    )
    return {
        "query": query,
        "items": packed_items,
        "count": len(packed_items),
        "text": packed_text,
        # Provenance в том же порядке, что items/text: потребитель может
        # объяснить retrieval (источник+ревизия), не парся текст капсулы.
        "provenance": [item["provenance"] for item in packed_items],
    }
