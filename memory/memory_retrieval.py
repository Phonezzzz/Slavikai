from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from memory.canonical_aggregator import atom_display_summary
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


@dataclass(frozen=True)
class FilterExplanation:
    """Почему кандидаты retrieval отфильтрованы: счётчики по причинам.

    Каждый исключённый атом считается ровно в одной причине — первой
    сработавшей в порядке status → claim_type → confidence → recency,
    поэтому сумма счётчиков + ``kept`` равна числу кандидатов.
    """

    kept: int
    excluded_status: int = 0
    excluded_claim_type: int = 0
    excluded_confidence: int = 0
    excluded_recency_invalid: int = 0
    excluded_recency_old: int = 0

    def as_dict(self) -> dict[str, JSONValue]:
        return {
            "kept": self.kept,
            "excluded_status": self.excluded_status,
            "excluded_claim_type": self.excluded_claim_type,
            "excluded_confidence": self.excluded_confidence,
            "excluded_recency_invalid": self.excluded_recency_invalid,
            "excluded_recency_old": self.excluded_recency_old,
        }


def filter_atoms_explained(
    atoms: list[CanonicalAtom],
    *,
    min_confidence: float,
    allowed_types: set[ClaimType],
    include_conflicts: bool,
    recency_days: int,
    now: datetime | None = None,
) -> tuple[list[CanonicalAtom], FilterExplanation]:
    reference = now or datetime.now(UTC)
    cutoff = reference - timedelta(days=recency_days)
    allowed_statuses = {AtomStatus.ACTIVE}
    if include_conflicts:
        allowed_statuses.add(AtomStatus.CONFLICT)
    filtered: list[CanonicalAtom] = []
    excluded = {
        "excluded_status": 0,
        "excluded_claim_type": 0,
        "excluded_confidence": 0,
        "excluded_recency_invalid": 0,
        "excluded_recency_old": 0,
    }
    for atom in atoms:
        if atom.status not in allowed_statuses:
            excluded["excluded_status"] += 1
            continue
        if atom.claim_type not in allowed_types:
            excluded["excluded_claim_type"] += 1
            continue
        if atom.confidence < min_confidence:
            excluded["excluded_confidence"] += 1
            continue
        try:
            seen_at = datetime.fromisoformat(atom.last_seen_at)
        except ValueError:
            excluded["excluded_recency_invalid"] += 1
            continue
        if seen_at.tzinfo is None:
            excluded["excluded_recency_invalid"] += 1
            continue
        if seen_at < cutoff:
            excluded["excluded_recency_old"] += 1
            continue
        filtered.append(atom)
    filtered.sort(
        key=lambda item: (item.confidence, item.last_seen_at, item.support_count, item.stable_key),
        reverse=True,
    )
    return filtered, FilterExplanation(kept=len(filtered), **excluded)


def filter_atoms(
    atoms: list[CanonicalAtom],
    *,
    min_confidence: float,
    allowed_types: set[ClaimType],
    include_conflicts: bool,
    recency_days: int,
    now: datetime | None = None,
) -> list[CanonicalAtom]:
    filtered, _ = filter_atoms_explained(
        atoms,
        min_confidence=min_confidence,
        allowed_types=allowed_types,
        include_conflicts=include_conflicts,
        recency_days=recency_days,
        now=now,
    )
    return filtered


@dataclass(frozen=True)
class RankedAtomBasis:
    """Основание попадания атома в ranked-выдачу."""

    stable_key: str
    basis: str  # "semantic" | "fallback"
    score: float | None

    def as_dict(self) -> dict[str, JSONValue]:
        return {"stable_key": self.stable_key, "basis": self.basis, "score": self.score}


@dataclass(frozen=True)
class RankExplanation:
    """Объяснение ranking: основание каждого атома и пропуски semantic.

    ``stale_skipped`` — semantic-строки, чья ревизия не совпала с атомом
    (similarity устаревшей derived-строки не продвигает атом; сам атом
    может попасть через fallback). ``vector_error`` — тип исключения
    поиска: выдача целиком fallback, а не тихий semantic-порядок.
    """

    ranked: tuple[RankedAtomBasis, ...]
    semantic_results: int = 0
    semantic_examined: int = 0
    stale_skipped: tuple[str, ...] = ()
    unknown_path_results: int = 0
    duplicate_results: int = 0
    vector_error: str | None = None

    @property
    def semantic_unexamined(self) -> int:
        """Semantic-хиты после раннего заполнения top_k: не классифицированы.

        Счётчики stale/unknown/duplicate описывают только просмотренный
        префикс (``semantic_examined``); хвост назван числом, а не
        молчаливо читается как «таких хитов не было».
        """
        return self.semantic_results - self.semantic_examined

    def as_dict(self) -> dict[str, JSONValue]:
        return {
            "ranked": [item.as_dict() for item in self.ranked],
            "semantic_results": self.semantic_results,
            "semantic_examined": self.semantic_examined,
            "semantic_unexamined": self.semantic_unexamined,
            "stale_skipped": list(self.stale_skipped),
            "unknown_path_results": self.unknown_path_results,
            "duplicate_results": self.duplicate_results,
            "vector_error": self.vector_error,
        }


def _lexical_terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def rank_atoms_explained(
    query: str,
    atoms: list[CanonicalAtom],
    *,
    vector_index: VectorIndex,
    namespace: str,
    top_k: int,
    allow_vector_runtime_init: bool,
    edited_keys: set[str] | None = None,
) -> tuple[list[CanonicalAtom], RankExplanation]:
    if not atoms or top_k <= 0:
        return [], RankExplanation(ranked=())
    key_to_atom = {atom.stable_key: atom for atom in atoms}
    ranked: list[CanonicalAtom] = []
    basis: list[RankedAtomBasis] = []
    seen: set[str] = set()
    stale_skipped: list[str] = []
    unknown_path_results = 0
    duplicate_results = 0
    vector_error: str | None = None
    # An explicitly edited value has no current vector until an authorized
    # reindex. Reserve relevant lexical hits before competing semantic rows.
    # Do not use the historical key here: it can contain the replaced value.
    query_terms = _lexical_terms(query)
    substantive = {term for term in query_terms if len(term) >= 4}
    edited_keys = edited_keys or set()

    def lexical_text(atom: CanonicalAtom) -> str:
        edited = atom.stable_key in edited_keys
        key = "" if edited else atom.stable_key
        return f"{key} {atom_display_summary(atom, edited=edited)} " + json.dumps(
            atom.value_json, ensure_ascii=False, sort_keys=True
        )

    edited_candidates = [
        atom
        for atom in atoms
        if atom.stable_key in edited_keys and substantive & _lexical_terms(lexical_text(atom))
    ]
    edited_candidates.sort(
        key=lambda atom: len(substantive & _lexical_terms(lexical_text(atom))),
        reverse=True,
    )
    for edited_atom in edited_candidates[:top_k]:
        ranked.append(edited_atom)
        basis.append(
            RankedAtomBasis(stable_key=edited_atom.stable_key, basis="fallback", score=None)
        )
        seen.add(edited_atom.stable_key)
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
        vector_error = type(exc).__name__

    semantic_examined = 0
    for result in semantic:
        if len(ranked) >= top_k:
            break
        semantic_examined += 1
        atom = key_to_atom.get(result.path)
        if atom is None:
            unknown_path_results += 1
            continue
        if atom.stable_key in seen:
            duplicate_results += 1
            continue
        # Только None — легитимное отсутствие meta (legacy); falsy
        # не-объект ([], "", 0) обязан дойти до проверки формы как есть.
        if not _vector_matches_atom(result.meta if result.meta is not None else {}, atom):
            # Stale derived row (built from an older atom revision, or a
            # different atom): its similarity says nothing about the
            # current atom, so it must not promote it in ranking. The
            # atom still appears via deterministic fallback below.
            stale_skipped.append(atom.stable_key)
            continue
        ranked.append(atom)
        basis.append(
            RankedAtomBasis(
                stable_key=atom.stable_key,
                basis="semantic",
                # Не-конечный score (повреждённый embedding) — unknown,
                # а не невалидный JSON-токен в капсуле; basis semantic
                # отличает это от fallback с score=None.
                score=result.score if math.isfinite(result.score) else None,
            )
        )
        seen.add(atom.stable_key)
        if len(ranked) >= top_k:
            break

    if len(ranked) < top_k:
        # Cold Ask must not initialize/download embeddings. Rank remaining
        # canonical content by query overlap instead of recency alone.
        # Ties retain the filtered atom order (confidence/recency/key).
        query_terms = _lexical_terms(query)
        fallback = sorted(
            atoms,
            key=lambda atom: len(query_terms & _lexical_terms(lexical_text(atom))),
            reverse=True,
        )
        for atom in fallback:
            if atom.stable_key in seen:
                continue
            ranked.append(atom)
            basis.append(RankedAtomBasis(stable_key=atom.stable_key, basis="fallback", score=None))
            seen.add(atom.stable_key)
            if len(ranked) >= top_k:
                break
    return ranked, RankExplanation(
        ranked=tuple(basis),
        semantic_results=len(semantic),
        semantic_examined=semantic_examined,
        stale_skipped=tuple(stale_skipped),
        unknown_path_results=unknown_path_results,
        duplicate_results=duplicate_results,
        vector_error=vector_error,
    )


def rank_atoms(
    query: str,
    atoms: list[CanonicalAtom],
    *,
    vector_index: VectorIndex,
    namespace: str,
    top_k: int,
    allow_vector_runtime_init: bool,
) -> list[CanonicalAtom]:
    ranked, _ = rank_atoms_explained(
        query,
        atoms,
        vector_index=vector_index,
        namespace=namespace,
        top_k=top_k,
        allow_vector_runtime_init=allow_vector_runtime_init,
    )
    return ranked


def _vector_matches_atom(meta: object, atom: CanonicalAtom) -> bool:
    # Defense in depth на границе индекс -> retrieval: meta не объект
    # (повреждённая строка или чужой индекс) — не совпадение, а не
    # падение капсулы на .get; атом дойдёт через fallback.
    if not isinstance(meta, dict):
        return False
    meta_key = meta.get("stable_key")
    if meta_key is not None and meta_key != atom.stable_key:
        return False
    meta_atom_id = meta.get("atom_id")
    if meta_atom_id is not None and meta_atom_id != atom.atom_id:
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


def display_atom_key(stable_key: str, edited_keys: set[str]) -> str:
    return "edited memory" if stable_key in edited_keys else stable_key


def pack_context(
    atoms: list[CanonicalAtom],
    *,
    max_chars: int,
    sources_by_key: Mapping[str, Sequence[AtomClaimSource]] | None = None,
    source_counts_by_key: Mapping[str, tuple[int, int]] | None = None,
    edited_keys: set[str] | None = None,
) -> tuple[str, list[dict[str, JSONValue]], list[dict[str, JSONValue]]]:
    lines: list[str] = []
    items: list[dict[str, JSONValue]] = []
    entries: list[dict[str, JSONValue]] = []
    used = 0
    for atom in atoms:
        compact_value = json.dumps(atom.value_json, ensure_ascii=False, sort_keys=True)
        # Fact keys may contain the original (now corrected) value.
        # Preserve internal identity/provenance, do not feed a retired key
        # as factual content after an explicit edit.
        display_key = display_atom_key(atom.stable_key, edited_keys or set())
        line = (
            f"- [{atom.claim_type.value}] {display_key}: {compact_value} "
            f"(confidence={atom.confidence:.2f}, support={atom.support_count}, "
            f"contradict={atom.contradict_count}, status={atom.status.value})"
        )
        line_len = len(line) + (1 if lines else 0)
        if used + line_len > max_chars:
            continue
        lines.append(line)
        used += line_len
        # Whole entry paired with its ref by construction: a value may
        # contain Unicode line separators (U+2028/U+2029/NEL), so a
        # consumer must never recover entries by splitting the joined
        # text -- a fragment could fit a slot budget while the whole
        # entry does not, yet carry the ref (DOT P2 on #527).
        entries.append(
            {
                "text": line,
                "stable_key": atom.stable_key,
                "revision": atom.revision or None,
            }
        )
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
    return "\n".join(lines), items, entries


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
    # limit+1: усечение кандидатов видно явно, а не молча на 400.
    statuses = (
        {AtomStatus.ACTIVE, AtomStatus.CONFLICT} if include_conflicts else {AtomStatus.ACTIVE}
    )
    fetched = store.list_atoms(statuses=statuses, limit=401)
    candidates_truncated = len(fetched) > 400
    all_atoms = fetched[:400]
    filtered, filter_explanation = filter_atoms_explained(
        all_atoms,
        min_confidence=config.min_confidence,
        allowed_types=allowed_types,
        include_conflicts=include_conflicts,
        recency_days=config.recency_days,
    )
    ranked, rank_explanation = rank_atoms_explained(
        query,
        filtered,
        vector_index=vector_index,
        namespace="atoms",
        top_k=config.top_k,
        allow_vector_runtime_init=allow_vector_runtime_init,
        edited_keys=store.edited_atom_keys([atom.stable_key for atom in filtered]),
    )
    ranked_keys = [atom.stable_key for atom in ranked]
    sources_by_key = store.sources_for_atoms(ranked_keys)
    packed_text, packed_items, packed_entries = pack_context(
        ranked,
        max_chars=config.max_context_chars,
        sources_by_key=sources_by_key,
        source_counts_by_key=store.source_counts_for_atoms(ranked_keys),
        edited_keys=store.edited_atom_keys(ranked_keys),
    )
    packed_keys = [str(item["stable_key"]) for item in packed_items]
    return {
        "query": query,
        "items": packed_items,
        "count": len(packed_items),
        "text": packed_text,
        # Whole entries with refs, in text order; slot packing must
        # use these, never split "text" (values may contain Unicode
        # line separators).
        "entries": packed_entries,
        # Provenance в том же порядке, что items/text: потребитель может
        # объяснить retrieval (источник+ревизия), не парся текст капсулы.
        "provenance": [item["provenance"] for item in packed_items],
        # Объяснение retrieval рядом с капсулой: текст не меняется,
        # доверие к retrieved-контенту не повышается.
        "explanation": {
            "candidate_limit": 400,
            "candidate_count": len(all_atoms),
            "candidates_truncated": candidates_truncated,
            "filter": filter_explanation.as_dict(),
            "rank": rank_explanation.as_dict(),
            "packed_keys": packed_keys,
            "pack_dropped_keys": [
                atom.stable_key for atom in ranked if atom.stable_key not in set(packed_keys)
            ],
        },
    }
