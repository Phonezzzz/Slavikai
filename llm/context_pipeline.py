"""Интеграционный чистый pipeline контекста (Intelligence, Slice 8).

Композиция существующих механизмов в один детерминированный путь без
подключения к runtime:

    history + явный budget_chars + preserve_indices + memory refs
        -> llm.history_compaction.compact_history
        -> llm.working_set.apply_working_set
        -> llm.context_checkpoint.ContextCheckpoint
        -> serialize/deserialize roundtrip validation
        -> измерение бюджета (llm.prompt_budget) и, при наличии
           previous snapshot, стабильности префикса
           (llm.prefix_stability)

Что это НЕ делает
-----------------
- Не подключается к runtime: transform-seam в ``core/tool_loop.py``
  принадлежит Execution (K-9); существующий seam observe-only.
  Этот модуль — механизм и его контракт на фикстурах.
- Не определяет политику и не выдумывает источник бюджета:
  ``budget_chars`` — обязательный явный аргумент вызывающей стороны,
  источника лимита контекста модели в репозитории нет (K-13, TD).
  По умолчанию один и тот же бюджет применяется к compaction и
  working set; вызывающая сторона может явно задать более жёсткий
  ``working_set_budget_chars`` (например, резерв под tool schemas),
  иначе вторая стадия после успешной compaction обычно no-op.
  Финальный факт превышения измеряется отдельно и не маскируется.
- Не включает cache control и не гарантирует cache hit: измерение
  префикса — диагностика в chars (Slice 6), включение требует
  capability-gate провайдера.
- Не пишет в curated memory и не делает promotion
  (B-2026-09-24-02). Checkpoint не является approval: доверие к
  содержимому не повышается, роли сообщений не меняются —
  retrieved/injection-контент остаётся в своей исходной роли
  (единственные новые сообщения — служебные stub'ы compaction
  в роли ``user`` и working set в исходной роли ``tool``).

Гарантии композиции
-------------------
- Preserved set переживает pipeline: system, первое ``user`` и явные
  ``preserve_indices`` не выбрасываются compaction и не stub'ятся
  working set. Индексы ``preserve_indices`` задаются в координатах
  исходной истории; pipeline переводит их в координаты после
  compaction (stub сдвигает индексы), иначе working set защищал бы
  чужие сообщения.
- Tool-пары не рвутся: compaction сохраняет ``assistant`` с
  ``tool_calls`` и следующие ``tool`` результаты одной единицей,
  working set заменяет только содержимое ``tool`` сообщений,
  структура и ``tool_call_id`` сохраняются.
- ``over_budget`` не маскируется: отчёты каждой стадии возвращаются
  как есть, финальный ``over_budget`` измеряется по итоговым
  сообщениям, а ``any_stage_over_budget`` показывает, что превышение
  было хотя бы на одной стадии, даже если следующая стадия уложилась.
- ``responses_items`` честно отклоняются до compaction: иначе
  сообщение с ними могло бы быть выброшено compaction и checkpoint
  молча потерял бы stateless Responses-контекст вместо явной ошибки
  существующего checkpoint-формата (Slice 7).
- Детерминированность: одинаковый вход даёт одинаковый checkpoint
  payload и digest (нет timestamps, случайности и зависимости от
  порядка ключей dict в tool_calls).
- Roundtrip validation: сериализованный payload проходит
  ``json.dumps``/``json.loads`` и строгий ``deserialize_checkpoint``;
  восстановленный checkpoint обязан равняться исходному.

Отчёты стадий относительны входу своей стадии: индексы в stub'е
compaction — исходная история, ``stubbed_indices`` working set —
история после compaction.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from llm.context_checkpoint import (
    ContextCheckpoint,
    MemoryProvenanceRef,
    deserialize_checkpoint,
    memory_refs_from_provenance,
    serialize_checkpoint,
)
from llm.history_compaction import CompactionReport, compact_history, is_compaction_stub
from llm.prefix_stability import (
    PrefixSegment,
    PrefixSnapshot,
    PrefixStabilityReport,
    compare_prefixes,
)
from llm.preserved_manifest import (
    PreservedManifest,
    PreservedVerification,
    verify_preserved_manifest,
)
from llm.prompt_budget import (
    PromptBudgetReport,
    measure_prompt_budget,
    split_history_chars,
)
from llm.working_set import DEFAULT_MIN_STUB_CHARS, WorkingSetReport, apply_working_set
from shared.models import JSONValue, LLMMessage

#: Версия контракта pipeline (не формата checkpoint: у него своя).
CONTEXT_PIPELINE_VERSION = 1

_ROLES = {"system", "user", "assistant", "tool"}


@dataclass(frozen=True)
class ContextPipelineResult:
    """Результат pipeline. Только данные; политику решает вызывающий.

    ``over_budget`` — финальный факт по итоговым сообщениям.
    Превышение на промежуточной стадии видно в отчётах стадий и в
    ``any_stage_over_budget``: оно не маскируется тем, что следующая
    стадия уложилась в бюджет.
    """

    version: int
    checkpoint: ContextCheckpoint
    serialized_payload: dict[str, JSONValue]
    digest: str
    compaction_report: CompactionReport
    working_set_report: WorkingSetReport
    budget_report: PromptBudgetReport
    prefix_snapshot: PrefixSnapshot
    prefix_report: PrefixStabilityReport | None
    over_budget: bool
    preserved_verification: PreservedVerification | None = None

    @property
    def messages(self) -> tuple[LLMMessage, ...]:
        """Итоговые сообщения после compaction и working set."""
        return self.checkpoint.messages

    @property
    def any_stage_over_budget(self) -> bool:
        """Превышение бюджета хотя бы на одной стадии pipeline."""
        return (
            self.compaction_report.over_budget
            or self.working_set_report.over_budget
            or self.budget_report.over_budget
        )


def prefix_snapshot_for_messages(messages: Sequence[LLMMessage]) -> PrefixSnapshot:
    """Детерминированный snapshot префикса для списка сообщений.

    Одно сообщение — один сегмент; текст — канонический JSON
    provider-представления сообщения (роль включена, ключи
    отсортированы), поэтому смена роли или tool_calls видна в
    измерении префикса, а порядок ключей dict — нет. Snapshot
    результата pipeline можно передать как ``previous_prefix_snapshot``
    следующему вызову. ``responses_items`` отклоняются: provider-
    представление их не содержит, и snapshot молча потерял бы их.
    """
    _validate_messages(messages)
    segments = tuple(
        PrefixSegment(
            name=f"message_{index}_{message.role}",
            kind="system" if message.role == "system" else "history",
            text=json.dumps(
                message.to_provider_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            # stable не декларируем: system-сообщение может быть
            # volatile слотами памяти, а не стабильной политикой —
            # различить их здесь нельзя.
        )
        for index, message in enumerate(messages)
    )
    return PrefixSnapshot(segments=segments)


def _validate_messages(messages: Sequence[LLMMessage]) -> None:
    for message in messages:
        if message.role not in _ROLES:
            raise ValueError(f"LLMMessage.role недопустим: {message.role!r}")
        if message.responses_items:
            # Та же честная ошибка, что в serialize_checkpoint, но до
            # compaction: выброшенное сообщение не должно молча терять
            # Responses-контекст.
            raise ValueError(
                "responses_items не сериализуются в checkpoint: это контекст "
                "одного native tool loop, а не восстанавливаемая история"
            )


def _expand_preserved_units(
    original: Sequence[LLMMessage],
    preserve_indices: Sequence[int],
) -> tuple[int, ...]:
    """Расширить preserve_indices до целых tool-пар исходной истории.

    Compaction сохраняет tool-пару целиком, если помечено любое её
    сообщение; working set защищает только перечисленные индексы.
    Без расширения пометка ``assistant`` с ``tool_calls`` не защитила
    бы его ``tool`` результат от stub'а на второй стадии.
    """
    marked = set(preserve_indices)
    # Авто-preserved compaction (system + первое user) тоже расширяется
    # до tool-пары: working set сам защищает только сами эти сообщения.
    first_user_seen = False
    for index, message in enumerate(original):
        if message.role == "system":
            marked.add(index)
        elif message.role == "user" and not first_user_seen and not is_compaction_stub(message):
            marked.add(index)
            first_user_seen = True
    expanded = set(marked)
    index = 0
    while index < len(original):
        message = original[index]
        unit = [index]
        if message.role == "assistant" and message.tool_calls:
            following = index + 1
            while following < len(original) and original[following].role == "tool":
                unit.append(following)
                following += 1
        if marked.intersection(unit):
            expanded.update(unit)
        index = unit[-1] + 1
    return tuple(sorted(expanded))


def _map_preserved_indices(
    original: Sequence[LLMMessage],
    kept_positions: Sequence[int | None],
    preserve_indices: Sequence[int],
) -> tuple[int, ...]:
    """Перевести preserve_indices исходной истории в координаты compaction.

    Используется карта позиций ``CompactionResult.kept_positions``,
    а не идентичность объектов: один объект ``LLMMessage`` может
    встречаться в истории несколько раз, и защищать нужно именно
    указанное вхождение. Preserved сообщение обязано пережить
    compaction — отсутствие означает нарушение инварианта механизма,
    а не штатный исход.
    """
    if len(kept_positions) != len(original):
        raise RuntimeError("kept_positions compaction не соответствует исходной истории")
    mapped: list[int] = []
    for index in _expand_preserved_units(original, preserve_indices):
        position = kept_positions[index]
        if position is None:
            raise RuntimeError(
                f"preserved сообщение с исходным индексом {index} потеряно при compaction"
            )
        mapped.append(position)
    return tuple(mapped)


def run_context_pipeline(
    messages: Sequence[LLMMessage],
    *,
    budget_chars: int,
    preserve_indices: Iterable[int] = (),
    memory_refs: Sequence[MemoryProvenanceRef] = (),
    provenance: Sequence[Mapping[str, JSONValue]] | None = None,
    previous_prefix_snapshot: PrefixSnapshot | None = None,
    working_set_budget_chars: int | None = None,
    min_stub_chars: int = DEFAULT_MIN_STUB_CHARS,
    preserved_manifest: PreservedManifest | None = None,
) -> ContextPipelineResult:
    """Прогнать историю через compaction → working set → checkpoint.

    Args:
        messages: исходная история в порядке отправки провайдеру.
        budget_chars: явный бюджет истории в символах; применяется к
            compaction, финальному измерению и (по умолчанию) к
            working set. Источника лимита в репозитории нет (K-13) —
            fallback запрещён.
        preserve_indices: индексы исходной истории, которые обязаны
            пережить pipeline целиком (обязательства, approvals,
            открытые postconditions помечает владелец Run).
        memory_refs: provenance-ссылки памяти (Slice 5/7) для checkpoint.
        provenance: альтернатива ``memory_refs`` — provenance капсулы
            retrieval как mappings со ``stable_key``/``revision``.
            Передавать оба источника одновременно нельзя: неясно,
            какой из них авторитетен.
        previous_prefix_snapshot: snapshot предыдущего запроса для
            измерения стабильности префикса; ``None`` — измерение
            префикса не выполняется (``prefix_report is None``).
        working_set_budget_chars: явный бюджет стадии working set;
            ``None`` — тот же ``budget_chars``. Финальный
            ``over_budget`` всегда измеряется против ``budget_chars``.
        min_stub_chars: порог stub'а working set (см. Slice 4).

    Returns:
        ``ContextPipelineResult`` с checkpoint, сериализованным
        payload (roundtrip провалидирован), отчётами стадий,
        измерением бюджета и явными over_budget фактами. Превышение
        бюджета — данные, не исключение; preserved при этом возвращён
        целиком.

    Raises:
        ValueError: невалидный бюджет/индексы (стадии), невалидная
            роль, ``responses_items`` в истории, оба источника
            memory refs одновременно, невалидная provenance.
        RuntimeError: нарушение инварианта композиции (preserved
            потерян, roundtrip checkpoint не сошёлся).
    """
    history = tuple(messages)
    _validate_messages(history)
    if provenance is not None and memory_refs:
        raise ValueError("memory_refs и provenance нельзя передавать одновременно")
    refs = memory_refs_from_provenance(provenance) if provenance is not None else tuple(memory_refs)
    # Материализуем один раз: preserve_indices нужен и compaction
    # (валидация диапазона — её), и переводу координат для working set.
    preserve = tuple(preserve_indices)

    compacted = compact_history(
        history,
        budget_chars=budget_chars,
        preserve_indices=preserve,
    )
    working = apply_working_set(
        compacted.messages,
        budget_chars=(
            budget_chars if working_set_budget_chars is None else working_set_budget_chars
        ),
        preserve_indices=_map_preserved_indices(history, compacted.kept_positions, preserve),
        min_stub_chars=min_stub_chars,
    )

    checkpoint = ContextCheckpoint(
        messages=working.messages,
        compaction=compacted.report,
        working_set=working.report,
        memory_refs=refs,
        preserved_manifest=preserved_manifest,
    )
    payload = serialize_checkpoint(checkpoint)
    # Roundtrip через настоящий JSON: payload обязан переживать
    # хранилище, которое выберет Execution, а не только dict в памяти.
    restored = deserialize_checkpoint(json.loads(json.dumps(payload, ensure_ascii=False)))
    if restored != checkpoint:
        raise RuntimeError("roundtrip checkpoint не сошёлся с исходным checkpoint")
    digest = payload["digest"]
    if not isinstance(digest, str):  # serialize_checkpoint гарантирует str
        raise RuntimeError("checkpoint payload без строкового digest")

    budget_report = measure_prompt_budget(
        split_history_chars(working.messages),
        budget_chars,
    )
    snapshot = prefix_snapshot_for_messages(working.messages)
    prefix_report = (
        compare_prefixes(previous_prefix_snapshot, snapshot)
        if previous_prefix_snapshot is not None
        else None
    )
    preserved_verification = (
        verify_preserved_manifest(preserved_manifest, working.messages)
        if preserved_manifest is not None
        else None
    )
    return ContextPipelineResult(
        version=CONTEXT_PIPELINE_VERSION,
        checkpoint=checkpoint,
        serialized_payload=payload,
        digest=digest,
        compaction_report=compacted.report,
        working_set_report=working.report,
        budget_report=budget_report,
        prefix_snapshot=snapshot,
        prefix_report=prefix_report,
        over_budget=budget_report.over_budget,
        preserved_verification=preserved_verification,
    )
