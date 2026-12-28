---
id: memory-retrieval
title: "Память после рестарта: retrieval и provenance"
summary: "Долговечные canonical atoms, lexical ranking и ограниченная semantic retrieval независимо от текущей истории."
read_when: ["Новая сессия или холодный restart, надо вспомнить подтверждённый факт", "Проверить, почему память отсутствует или показана как conflict", "Проверить fresh-context USABLE #5"]
related_tools: ["memory_save_confirmed"]
dependencies: ["memory-save"]
related_docs: ["docs/agent/capabilities/memory-save.md", "docs/agent/capabilities/memory-management.md", "docs/agent/capabilities/memory-embeddings.md", "docs/USABLE.md", "docs/agent/capabilities/context-assembly.md"]
---

# Память после рестарта: retrieval и provenance

Предпочитай canonical memory для согласованных фактов. Retrieval фильтрует и ранжирует atoms; lexical overlap с запросом помогает выбрать их даже без загруженной embedding-модели. Semantic ranking использует актуальный vector, revision/metadata mismatch не означает подтверждённый semantic hit. Pinned включаются при наличии места; context slots пакуют целые записи. Старые edited keys маскируются при показе и summary, чтобы прежнее значение не вернулось как подтверждённое.

Fresh-context проверка: на изолированном principal записать уникальный синтетический факт через preview/confirm. Перезапустить agent/server без передачи истории, открыть новую сессию Ask и задать вопрос по ключевым словам. Позиция теста: canonical store persisted, lexical hit попадает в captured generation input; embeddings инициализировать нельзя. Отдельно reject/edit/delete и чужой principal должны не вернуть старый факт. Не использовать реальную персональную память для теста.

Если модель не вспоминает факт, сначала проверь наличие правильного atom/revision, relevant wording, slots/provenance и бюджет. Если semantic индекс pending/stale, lexical работает независимо; не обещай немедленную semantic retrieval. Проверка mock input не заменяет Owner live сценарий #5.

## Ограничения
- В Ask cold agent не инициализирует embedding runtime; lexical fallback является нормальным путём.
- Не всё из durable state помещается в prompt: лимиты, статус и relevance влияют на отбор.
- Memory provenance показывает включённое в input, не причинное влияние на ответ.

## Проверка и источники
Код:
- `core/agent_memory.py:_build_context_messages`
- `core/agent_memory.py:build_memory_capsule`
- `memory/memory_retrieval.py:rank_atoms_explained`
- `memory/memory_retrieval.py:pack_context`
- `memory/memory_retrieval.py:_vector_matches_atom`
- `memory/memory_retrieval.py:atom_provenance`
- `memory/canonical_atom_store.py`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_agent_canonical_memory.py:test_confirmed_memory_recalled_on_cold_agent_without_chat_history`
- `tests/test_memory_retrieval.py`
- `tests/test_memory_retrieval_provenance.py`
- `tests/ui_api/test_memory_budget_preservation.py`

Целевая совместная проверка: 159 passed, EXIT 0, без full-repo coverage (route contract/capability/limits, context pipeline, engineering skills/index, cold canonical recall; mock/local fixtures). Не Owner live acceptance.
