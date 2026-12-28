---
id: memory-embeddings
title: "Embeddings и восстановление индекса"
summary: "Status локальной модели, согласованная загрузка, проверяемый reindex canonical atoms."
read_when: ["Семантическая память отсутствует или stale", "Загрузить local embedding model", "Проверить возможность reindex после edit"]
related_tools: ["project"]
dependencies: ["memory-retrieval", "memory-management"]
related_docs: ["docs/agent/capabilities/memory-retrieval.md", "docs/agent/capabilities/memory-management.md"]
---

# Embeddings и восстановление индекса

GET /ui/api/embeddings/status показывает provider/state/runtime_ready/can_download/can_activate. Owner с выбранным local provider и сохранённой local model может инициировать POST .../download с confirm=true; это загрузка внешнего ресурса, не бездействие. Ошибки package_missing, missing, error требуют устранить prerequisite, не автоматически скачивать. Non-owner видит ограниченный status без локальных путей ошибок.

AtomEmbeddingIndex.rebuild_from_store читает canonical snapshot, перестраивает scoped index; verify сравнивает содержимое/metadata и snapshot freshness. Concurrent revision change может оставить snapshot stale, итог нельзя считать verified. Remote egress default false. После edit canonical уже обновлён, вектор инвалидирован; пока нет доступного user reindex flow, используй lexical retrieval и честно покажи pending. Не выполнять Python maintenance на production без отдельного разрешения.

Пример: fake embedder, edit atom, rebuild и verify_from_store на tmp DB; сравнить revisions, не пересылать факты онлайн.

## Ограничения
- Наличие local model на диске не равно runtime_ready.
- Rebuild/verify implemented как внутренний Python service, но пользовательский HTTP route для reindex не найден на данном SHA.
- Remote egress для rebuild по умолчанию запрещён; нельзя подменять согласие на download согласием на отправку памяти.

## Проверка и источники
Код:
- `server/http/handlers/embeddings.py:handle_embeddings_status`
- `server/http/handlers/embeddings.py:handle_embeddings_download`
- `server/embedding_download.py:EmbeddingDownloadManager`
- `memory/atom_embedding_index.py:rebuild_from_store`
- `memory/atom_embedding_index.py:verify_from_store`
- `memory/vector_index.py`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_atom_embedding_index.py`
- `tests/test_snapshot_freshness.py`
- `tests/ui_api/test_embeddings_download_consent.py`
- `tests/test_embeddings_defaults.py`
