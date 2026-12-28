---
id: memory-management
title: "Управление canonical memory"
summary: "Просмотр, pin/conflict/triage, точное редактирование и подтверждённое удаление principal-scoped atoms."
read_when: ["Посмотреть или исправить существующий факт", "Разрешить конфликт, закрепить, удалить факт", "Проверить stale operation, undo и изоляцию"]
related_tools: ["memory_delete_confirmed", "memory_edit_confirmed"]
dependencies: ["memory-save", "memory-retrieval"]
related_docs: ["docs/agent/capabilities/memory-save.md", "docs/agent/capabilities/memory-embeddings.md"]
---

# Управление canonical memory

GET /ui/api/memory/items возвращает paginated principal list с atom_id, revision и subject-bound cursor. Для удаления сначала POST /ui/api/memory/delete/preview с точным JSON `{atom_id,revision}`; полученный operation_id имеет expiry. POST `/ui/api/memory/delete/confirm` с `{operation_id,confirm:true}` выполняет только reviewed operation; stale/expired/foreign operation отвергается, replay не создаёт второй эффект. Для edit используйте `/ui/api/memory/edit/confirm` с `{atom_id,revision,value_json,summary_text,confirm:true}` и явно reviewed значениями; gateway receipt сообщает новый item и index_status=pending; не запускает модель и инвалидирует прежний vector.

Отдельные endpoints /conflicts, /pinned, /pin, /unpin, /conflicts/resolve, /triage/preview, /triage/apply, /triage/undo реализуют соответствующие операции, а не дают разрешение на массовые удаления. При stale revision обнови список и попроси подтвердить новую версию. При 404 не исследуй чужой principal. Не обещай удаление всей исторической копии; пользователь видит scope/retained в preview.

Пример: исправление выдуманного адреса в синтетическом atom, повторный edit со старой revision должен отказать; запрос новой сессии должен видеть исправленное, затем проверка delete/readback.

## Ограничения
- Delete касается canonical atom и его atom vector; не удаляет историю чатов/inbox/preferences/traces/backups и не является secure erase.
- Edit оставляет index_status=pending; reindex отдельно.
- Triage и conflict resolve не следует считать заменой точной revision-bound правки.

## Проверка и источники
Код:
- `server/http/handlers/memory_management.py:_handle`
- `server/http/handlers/memory.py:handle_ui_memory_conflicts_resolve`
- `server/http/handlers/memory.py:handle_ui_memory_triage_apply`
- `memory/management.py:MemoryManagement`
- `memory/management.py:edit`
- `memory/management.py:_delete`
- `memory/canonical_atom_store.py`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/ui_api/test_memory_management.py`
- `tests/ui_api/test_memory_triage.py`
- `tests/test_memory_triage_preview.py`
- `tests/test_memory_storage_atomic.py`

Целевая совместная проверка: 159 passed, EXIT 0, без full-repo coverage (route contract/capability/limits, context pipeline, engineering skills/index, cold canonical recall; mock/local fixtures). Не Owner live acceptance.
