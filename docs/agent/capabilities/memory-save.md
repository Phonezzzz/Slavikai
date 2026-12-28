---
id: memory-save
title: "Память: запись с подтверждением"
summary: "Preview claims, явное decision confirmation и сохранение согласованной canonical версии."
read_when: ["Пользователь просит запомнить факт", "Проверить, записалось ли именно подтверждённое"]
related_tools: ["memory_save_confirmed"]
dependencies: []
related_docs: ["docs/agent/capabilities/memory-retrieval.md", "docs/agent/capabilities/memory-management.md", "docs/USABLE.md", "docs/agent/capabilities/public-api.md", "docs/agent/capabilities/approvals.md"]
---

# Память: запись с подтверждением

При явном запросе запомнить — извлеки claim preview с источником; не объявляй факт сохранённым. UI должен показать человеку данные, которые будут записаны. В browser UI POST `/ui/api/decision/respond` привязан к текущим session/decision ID и одному из предложенных confirm/edit_and_confirm/reject; stale/replay не выдаёт нового разрешения. После confirm или edit-and-confirm внутренний decision handler вызывает hidden memory_save_confirmed, а не модель. В `/v1/chat/completions` извлечённые claims могут дать serialized memory_save preview в тексте HTTP 200; публичного route подтверждения нет, поэтому сохранить через тот же API нельзя. Edit-and-confirm использует согласованный preview без скрытого повторного enrichment. Reject оставляет curated state неизменным.

Ошибки memory_preview_invalid или memory_write_failed — не успех. После успеха проверяй returned claims и index_status; partial означает canonical запись есть, но индекс не полностью синхронизирован. Не пытайся повторно записать ради индекса: см. memory-embeddings.

Пример: «Запомни: синтетический проект Луна использует код слова ЛИПА». Preview → confirm → новая сессия с вопросом о проекте. Сравни canonical claim и последующее извлечение; reject-контроль не должен записать факт.

## Ограничения
- Preview не является записью; отклонение не разрешает сохранение.
- Успешная canonical запись может иметь index_status=partial; semantic recall не гарантирован.
- Подтверждённое сохранение может выполнять embedding sync; выбранный remote backend требует отдельного учёта egress.

## Проверка и источники
Код:
- `core/agent_memory.py:build_memory_save_preview`
- `core/agent_memory.py:apply_confirmed_memory_save`
- `core/agent_memory.py:_handle_confirmed_memory_save_tool`
- `core/agent.py:984`
- `memory/canonical_aggregator.py`
- `memory/canonical_atom_store.py`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_agent_canonical_memory.py:test_agent_explicit_remember_response_builds_preview_without_write`
- `tests/test_agent_canonical_memory.py:test_agent_confirmed_preview_persists_exact_claim`
- `tests/test_agent_canonical_memory.py:test_edited_memory_confirmation_never_runs_model_enrichment`
- `tests/ui_api/test_memory_confirmation.py`
- `tests/test_tool_registry.py`

Целевая совместная проверка: 159 passed, EXIT 0, без full-repo coverage (route contract/capability/limits, context pipeline, engineering skills/index, cold canonical recall; mock/local fixtures). Не Owner live acceptance.
