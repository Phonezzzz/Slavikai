"""Валидация восстановления контекста из checkpoint (Intelligence, Slice 10).

Slice 7 дал формат checkpoint, Slice 8 — pipeline, который его
производит. Этот модуль — чистая проверка перед resume: можно ли
восстановленный контекст честно продолжить, и что в нём устарело.

Что проверяется
---------------
- Строгая десериализация Slice 7: версия, kind, digest, лишние поля,
  роли. Подменённый или битый payload — ``ValueError``, не тихий resume.
- Provenance памяти: если вызывающая сторона передала текущие ревизии
  атомов, ссылки checkpoint сверяются с ними. Устаревшая ревизия
  (``stale_refs``) и непроверяемая ссылка (``unknown_refs``: ключа нет
  в текущей карте или ревизия ссылки/атома неизвестна) — явные факты,
  а не молчаливое доверие к старому контексту.
- Обязательное содержимое: ``required_contents`` (цель, approvals,
  открытые обязательства — помечает владелец Run) обязано присутствовать
  дословно; отсутствующее перечисляется в ``missing_required``.
- Целостность tool-пар: ``tool`` сообщение без предшествующего
  ``assistant`` с тем же ``tool_call_id`` (orphan) и вызов без результата
  (dangling) — дефекты восстановления, провайдер такой истории может
  отказать или, хуже, модель достроит результат сама.
- Число system-сообщений против явного лимита вызывающей стороны:
  рост system-роли при восстановлении — сигнал повышения доверия
  к содержимому, которое system не было.

Что это НЕ делает
-----------------
- Не решает, продолжать ли Run: хранилище checkpoint, RunState и
  решение о resume принадлежат Execution (K-7). Результат — данные
  для этого решения, не approval и не grant.
- Не повышает доверие: роли сообщений возвращаются как в checkpoint;
  injection-контент в ``tool``/``user`` остаётся в своей роли.
- Не читает память сам: текущие ревизии передаёт вызывающая сторона,
  модуль не ходит в хранилища и не делает promotion (B-2026-09-24-02).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from llm.context_checkpoint import (
    ContextCheckpoint,
    MemoryProvenanceRef,
    deserialize_checkpoint,
)
from llm.preserved_manifest import verify_preserved_manifest
from shared.models import JSONValue, LLMMessage

#: Версия контракта валидации resume.
CONTEXT_RESUME_VERSION = 1


@dataclass(frozen=True)
class ResumeValidation:
    """Результат валидации checkpoint перед resume. Только данные.

    ``ok`` — нет ни одной проблемы из проверенных категорий. Категория
    памяти проверяется только при переданной карте текущих ревизий
    (``memory_checked``); без неё ``ok`` ничего не утверждает о памяти.
    """

    version: int
    checkpoint: ContextCheckpoint
    memory_checked: bool
    stale_refs: tuple[MemoryProvenanceRef, ...]
    unknown_refs: tuple[MemoryProvenanceRef, ...]
    missing_required: tuple[str, ...]
    orphan_tool_indices: tuple[int, ...]
    dangling_call_ids: tuple[str, ...]
    invalid_call_indices: tuple[int, ...]
    system_message_count: int
    system_limit_exceeded: bool
    ok: bool
    missing_preserved: tuple[str, ...] = ()

    @property
    def messages(self) -> tuple[LLMMessage, ...]:
        """Сообщения восстановленного контекста, роли как в checkpoint."""
        return self.checkpoint.messages


def _tool_pair_issues(
    messages: Sequence[LLMMessage],
) -> tuple[tuple[int, ...], tuple[str, ...], tuple[int, ...]]:
    """Orphan tool-сообщения и dangling вызовы в порядке истории.

    Результаты валидны только непрерывным блоком непосредственно после
    ``assistant`` с tool_calls: промежуточное сообщение другого типа
    закрывает блок, незакрытые вызовы становятся dangling, а поздний
    ``tool`` с тем же id — orphan. Иначе история с нарушенным порядком
    native tool calling объявлялась бы пригодной для восстановления.
    """
    pending: dict[str, int] = {}
    dangling: set[str] = set()
    orphans: list[int] = []
    invalid_calls: list[int] = []

    def close_block() -> None:
        dangling.update(pending)
        pending.clear()

    for index, message in enumerate(messages):
        if message.role == "assistant" and message.tool_calls:
            close_block()
            for call in message.tool_calls:
                call_id = call.get("id") if isinstance(call, dict) else None
                if isinstance(call_id, str) and call_id:
                    pending[call_id] = pending.get(call_id, 0) + 1
                else:
                    # Вызов без непустого id нельзя сопоставить
                    # результату: явный дефект, а не пропуск проверки.
                    invalid_calls.append(index)
        elif message.role == "tool":
            call_id = message.tool_call_id
            if call_id is not None and pending.get(call_id, 0) > 0:
                pending[call_id] -= 1
                if pending[call_id] == 0:
                    del pending[call_id]
            else:
                orphans.append(index)
        else:
            close_block()
    close_block()
    return tuple(orphans), tuple(sorted(dangling)), tuple(invalid_calls)


def validate_resume(
    payload: Mapping[str, JSONValue],
    *,
    current_memory_revisions: Mapping[str, str | None] | None = None,
    required_contents: Sequence[str] = (),
    max_system_messages: int | None = None,
) -> ResumeValidation:
    """Провалидировать checkpoint payload перед восстановлением.

    Raises:
        ValueError: payload не проходит строгую десериализацию Slice 7
            (версия/kind/digest/поля/роли) или невалиден лимит system.
    """
    if max_system_messages is not None:
        if isinstance(max_system_messages, bool) or not isinstance(max_system_messages, int):
            raise ValueError("max_system_messages должен быть int")
        if max_system_messages < 0:
            raise ValueError("max_system_messages не может быть отрицательным")

    checkpoint = deserialize_checkpoint(payload)
    messages = checkpoint.messages

    stale: list[MemoryProvenanceRef] = []
    unknown: list[MemoryProvenanceRef] = []
    memory_checked = current_memory_revisions is not None
    if current_memory_revisions is not None:
        for ref in checkpoint.memory_refs:
            if ref.stable_key not in current_memory_revisions:
                unknown.append(ref)
                continue
            current = current_memory_revisions[ref.stable_key]
            if ref.revision is None or current is None:
                # Ревизия неизвестна с одной из сторон: совпадение
                # доказать нельзя, это unknown, а не stale и не ok.
                unknown.append(ref)
            elif current != ref.revision:
                stale.append(ref)

    contents = {message.content for message in messages}
    missing = tuple(text for text in required_contents if text not in contents)
    # Manifest из checkpoint проверяется сам, без required_contents:
    # потерянная обязательная запись — дефект resume, а не ok.
    missing_preserved: tuple[str, ...] = ()
    if checkpoint.preserved_manifest is not None:
        missing_preserved = verify_preserved_manifest(
            checkpoint.preserved_manifest, messages
        ).missing

    orphans, dangling, invalid_calls = _tool_pair_issues(messages)
    system_count = sum(1 for message in messages if message.role == "system")
    system_exceeded = max_system_messages is not None and system_count > max_system_messages

    ok = not (
        stale
        or unknown
        or missing
        or missing_preserved
        or orphans
        or dangling
        or invalid_calls
        or system_exceeded
    )
    return ResumeValidation(
        version=CONTEXT_RESUME_VERSION,
        checkpoint=checkpoint,
        memory_checked=memory_checked,
        stale_refs=tuple(stale),
        unknown_refs=tuple(unknown),
        missing_required=missing,
        missing_preserved=missing_preserved,
        orphan_tool_indices=orphans,
        dangling_call_ids=dangling,
        invalid_call_indices=invalid_calls,
        system_message_count=system_count,
        system_limit_exceeded=system_exceeded,
        ok=ok,
    )
