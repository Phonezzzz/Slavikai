# Инвентаризация памяти — хранилища, readers/writers, границы (E07-T01)

- **База:** `main` `c0aa657095a9bb2e14b9352f8a733a21e6dd1913` (2026-12-11).
  Все привязки `файл:строка` — к этому коммиту.
- **Метод:** только чтение кода; grep по всему репозиторию (кроме `tests/`,
  `venv/`). «Нет вызовов в prod» означает: вызовов вне `tests/` и вне файла
  определения не найдено. Вызовы только из тестов отдельно не перечисляются.
- **Владелец путей** — Intelligence Engine (`docs/team/ENGINES.md` §3):
  `memory/*`, `core/agent_memory.py`, `llm/*`. Контракт K-8: история Run
  отдельно от curated memory; vector index — rebuildable derived.
- **Статус:** Slice 1 (E07-T01) — инвентаризация + проба полного бюджета
  prompt. Документ фиксирует факт, а не предлагает сведение хранилищ:
  решение «сводить ли три хранилища» — за Intelligence в пределах мандата.

## 0. Физическое расположение и principal-scoping

| Хранилище | Файл по умолчанию | Principal-scoped путь (HTTP-режим) |
|---|---|---|
| CanonicalAtomStore | `memory/canonical_atoms.db` (`memory/canonical_atom_store.py:25`) | `server/principal_storage.py:40` → `<root>/canonical_atoms.db` |
| CategorizedMemoryStore | `memory/memory_categories.db` (`memory/categorized_memory_store.py:15`) | `server/principal_storage.py:39` → `<root>/memory_categories.db` |
| MemoryCompanionStore | `memory/memory_companion.db` (`memory/memory_companion_store.py:43`) | `server/principal_storage.py:38` → `<root>/memory_companion.db` |
| VectorIndex | `memory/vectors.db` (`memory/vector_index.py:32`) | `server/principal_storage.py:37` → `<root>/vectors.db` |
| (legacy, вне scope) MemoryManager | `memory/memory.db` (`memory/memory_manager.py:11`) | `server/principal_storage.py:36` → `<root>/memory.db` |
| (legacy, вне scope) FeedbackManager | `memory/feedback.db` (`memory/feedback_manager.py:9`) | нет в `PrincipalStoragePaths` — **не подтверждено** scoped |

Scoping-механика — `server/principal_storage.py:17-41`: owner получает
`memory_root` напрямую, не-owner — `memory_root/principals/<sha256(principal_id)>/`.
Проводка в Agent — `server/http/app.py:271-275` →
`core/agent.py:173-176, 302-327` (конструктор `Agent.__init__` создаёт все
store-объекты). Внутри `user_id` агента = `scope.principal_id`
(`server/http/app.py:270`); запросы companion store фильтруются по
`user_id`, но таблицы физически общие на principal (один SQLite-файл,
фильтрация только по колонке `user_id`).

Исключения из scoping — см. §5 (риск R1).

## 1. CanonicalAtomStore — `memory/canonical_atom_store.py` (569 строк)

Таблицы: `canonical_atom` (`:36`, `atom_id, stable_key UNIQUE, claim_type,
value_json, confidence, support_count, contradict_count, last_seen_at, status,
summary_text, pinned, revision`), `atom_delete_receipt` (`:78`),
`atom_delete_preview` (`:83`). `bind_vectors()` (`:372`) + `transaction()`
(`:397`) делают `ATTACH DATABASE <vectors.db> AS atom_vectors` — атомарная
связка canonical ↔ vectors; `publish_vector()` (`:390`) и `_clear_vector()`
(`:384`) пишут напрямую в `atom_vectors.vectors`
(`namespace='atoms', path=stable_key`).

### 1.1 Writers (prod)

| # | Call site | Функция / условие |
|---|---|---|
| W-C1 | `memory/canonical_aggregator.py:32` | `CanonicalAggregator.upsert_claims()` — единственный путь массовой записи; merge в `_merge_claim()` (`:35-95`): совпадение value → +support/confidence, расхождение → `CONFLICT`, contradict+1. Вызывается из `core/agent_memory.py:389` и `:501` |
| W-C2 | `memory/canonical_aggregator.py:113,122,131` | `CanonicalAggregator.resolve_conflict()`, actions `activate` / `deprecate` / `set_value`. Вызывается из `core/agent_memory.py:610` (`resolve_memory_conflict`) |
| W-C3 | `core/agent_memory.py:566,575` | `pin_memory_atom()` / `unpin_memory_atom()` — только флаг `pinned` + новая `revision`; вызывается из HTTP `server/http/handlers/memory.py:216` |
| W-C4 | `memory/management.py:92` | `MemoryManagement.preview()` — строка в `atom_delete_preview`, TTL 300 с; HTTP `server/http/handlers/memory_management.py:83-110` |
| W-C5 | `memory/management.py:125` | `MemoryManagement._delete()` (`:112-134`) — только через `ToolGateway(confirmed_decision=True)`, tool `memory_delete_confirmed`; hard-DELETE атома + `_clear_vector` + receipt; HTTP action `confirm` |
| W-C6 | `memory/atom_embedding_index.py:27` | `AtomEmbeddingIndex.sync_atom()` — запись вектора атома в `vectors.db` (namespace `atoms`); вызывается из `core/agent_memory.py:401,504,617` |
| W-C7 | `core/agent_memory.py:389,501` | (a) `:389` — `_handle_confirmed_memory_save_tool()` (`:357`), tool `memory_save_confirmed` (зарегистрирован `core/agent.py:689-690`), только после подтверждённого `DecisionPacket` `memory_save`; (b) `:501` — `_apply_memory_claims()` (`:500`), только из `capture_memory_claims_from_text()` (`:287-301`) — мёртвый путь, см. §4 (удалён Slice 21) |
| W-C8 | `memory/canonical_atom_store.py:203` | `_clear_vector()` при `status == DEPRECATED` — удаление вектора атома как побочный эффект upsert |

Мёртвые (нет вызовов в prod, только тесты): `create_atom()` (`:241`);
`delete_atom()` (`:336`, soft-delete) — deprecate идёт только через
`resolve_conflict`.

### 1.2 Readers (prod)

| # | Call site | Функция / условие |
|---|---|---|
| R-C1 | `memory/memory_retrieval.py:175` | `build_memory_capsule()` — `list_atoms(statuses={ACTIVE,CONFLICT}, limit=400)`; далее `filter_atoms()` (confidence ≥0.45, recency 365 дн.) и `rank_atoms()` |
| R-C2 | `core/agent_memory.py:558` | `list_memory_conflicts()` → HTTP `server/http/handlers/memory.py:136-140` |
| R-C3 | `core/agent_memory.py:562,692` | `:562` `list_pinned_memory_atoms()` → HTTP `:183`; `:692` слот `pinned_atoms` в `_build_context_messages()` |
| R-C4 | `core/agent_memory.py:701` | слот `session_summary` в `_build_context_messages()` (`list_atoms(statuses={ACTIVE}, claim_types={FACT}, stable_key_prefix="session:", limit=3)`) |
| R-C5 | `core/agent_memory.py:568,577` | чтение после `set_pinned` для ответа pin/unpin |
| R-C6 | `memory/management.py:79` | `MemoryManagement.list_items()` — пагинация для UI удаления |
| R-C7 | `memory/canonical_aggregator.py:24,103` | внутренние чтения перед merge/resolve (часть W-C1/W-C2) |
| R-C8 | `core/agent_memory.py:547-555` | метод миксина `build_memory_capsule()` — **не подтверждён живым вызовом**; `_build_context_messages()` (`:769`) вызывает `build_memory_capsule_payload` напрямую, минуя метод |

### 1.3 Граница владения

Все записи идут из Intelligence-кода, **кроме триггеров**: точка входа записи —
Execution-owned `core/agent.py:689-690` (регистрация confirmed tool) и
Interaction-owned HTTP (`server/http/handlers/decision.py:1074-1080` — resolve
`memory.save`; `server/http/common/session_end.py:259` — `session.summary`;
`server/http/handlers/memory.py`, `memory_management.py`). Семантика записи
(approve-gate через `DecisionPacket`) принадлежит Interaction/Execution,
механизм — Intelligence. Прямых записей из чужого двигателя в обход store API нет.

## 2. CategorizedMemoryStore — `memory/categorized_memory_store.py` (370 строк)

Таблица: `memory_item` (`:199`, `id, category, created_at, updated_at, title,
content, tags, source, fingerprint`, unique `(category, fingerprint)`).
Категории (`shared/memory_category_models.py`): `INBOX, RULES, PREFERENCES,
GLOSSARY, FACTS, NOTES`. Дедупликация по `sha256(source + ":" + normalized_content)`
(`add_item`, `:40-70`).

### 2.1 Writers (prod)

| # | Call site | Функция / условие |
|---|---|---|
| W-G1 | `memory/memory_inbox_writer.py:51,61` | `MemoryInboxWriter.write_once()` — только категория `INBOX`; dedup по fingerprint; rate-limit `writes_per_minute` (default 6, `config/memory_config.py:10`); cleanup: TTL 30 дн., max 200 items |
| W-G2 | `core/agent_tools.py:1163` | `_record_tool_error_inbox()` (`:1148`) — **только** при пороге повторных ошибок одного tool (`_track_tool_error()`, `:1027-1038`, post-call hook `:1000`); meta `reason=tool_error` |
| W-G3 | `memory/triage.py:174` | `triage_apply()` — перевод INBOX → RULES/PREFERENCES/GLOSSARY/FACTS/NOTES; `dangerous` (RULES/PREFERENCES) блокируются без `allow_dangerous`; вызывается из HTTP `server/http/handlers/memory.py:368` |
| W-G4 | `memory/triage.py:219` | `triage_undo()` — откат по `triage_tx_id` в meta; вызывается из HTTP `server/http/handlers/memory.py:414` |

Мёртвые: `delete_item()` (`:107`) — удаление inbox-записей в prod невозможно,
только TTL/overflow в `cleanup_inbox`; `add_item()` напрямую — только через
`MemoryInboxWriter`; `_record_unknown_inbox()` (`core/agent_tools.py:1090`,
вызов W-G1 по `:1101`) — **мёртвый путь**: вызовов `_record_unknown_inbox`
в prod не найдено (только `TYPE_CHECKING`-stub `core/agent_routing.py:186`).

### 2.2 Readers (prod)

| # | Call site | Функция / условие |
|---|---|---|
| R-G1 | `server/http/handlers/memory.py:308` | `handle_ui_memory_triage_preview()` — построение `triage_preview` |
| R-G2 | `memory/triage.py:300` | `_iter_all_items()` — только из `triage_undo()` |
| R-G3 | `memory/triage.py:163` | `triage_apply()` — проверка, что item ещё в INBOX |
| R-G4 | `memory/memory_inbox_writer.py:45` | dedup-чтение внутри `write_once()` (часть W-G1) |

**Ключевое расхождение:** категории `RULES / PREFERENCES / GLOSSARY / FACTS / NOTES`
после triage **никогда не читаются** в runtime: нет ни одного вызова `list_items`
с категорией ≠ INBOX вне `_iter_all_items` (только для undo).
Откатегоризированные знания — write-only архив. Канонический путь чтения
(`build_memory_capsule`) их не видит.

### 2.3 Граница владения

Writers: Intelligence (`memory/memory_inbox_writer.py`, `memory/triage.py`) +
триггеры из Execution (`core/agent_tools.py:1163`) и Interaction
(`server/http/handlers/memory.py:368,414`). Чтение triage — только Interaction
(HTTP). Прямых записей из чужого двигателя в обход store API нет.

## 3. MemoryCompanionStore — `memory/memory_companion_store.py` (1287 строк)

Таблицы (`_create_schema`, `:701-847`): `schema_meta` (версионирование),
`interaction_log` (`:717`, chat+tool в одной таблице), `policy_rule` (`:746`),
`feedback_event` (`:767`), `batch_review_run` (`:789`),
`policy_rule_candidate` (`:807`). Строгая проверка схемы при открытии
(`_ensure_schema`, `:848`, `SchemaVersionMismatchError` при несовпадении
версии; миграция только с backup `.db.v<from>.bak`, `:895-926`).
Все запросы фильтруются по `user_id`, но файл один на principal (см. §0).

### 3.1 Writers (prod)

| # | Call site | Функция / условие |
|---|---|---|
| W-M1 | `core/agent_tools.py:1368` | `_log_chat_interaction()` (`:1348`) — каждый chat-ответ/ошибка; 10 call sites в `core/agent_routing.py:309,320,349,372,418,479,721,751,974,1203` + 10 в `core/agent_tools.py:271,284,297,310,412,599,717,822,1786,1822` |
| W-M2 | `core/agent_tools.py:1405` | `_log_tool_interaction()` (`:1377`) — каждый tool call (ok/error/blocked); call sites: `core/agent_tools.py:291,1341,1345`, `core/agent_memory.py:347` |
| W-M3 | `core/agent_tools.py:1495` | `record_feedback_event()` (`:1467`) — только из HTTP `server/http/handlers/slavik.py:195`; также `server/http/common/runtime_contract.py:257` — только Protocol-stub |
| W-M4 | `core/batch_review.py:269,270` | `BatchReviewer.run()` (`:211`) — читает `count_chat_interactions` + `list_feedback_events_between`, строит кандидатов из feedback labels; вызывается из `core/agent_memory.py:122-128` (`run_batch_review()`) — **мёртвая цепочка**: вызовов `run_batch_review` в prod не найдено |
| W-M5 | `core/agent_memory.py:218,255,280` | `approve_policy_rule_candidate()` / `update_policy_rule_candidate_suggestion()` / `reject_policy_rule_candidate()` — **мёртвая цепочка**: вызовов этих методов в prod не найдено (нет HTTP handler) |
| W-M6 | `core/agent_memory.py:218` | создание approved `PolicyRule` внутри approve — часть той же мёртвой цепочки W-M5 |

Мёртвые: `add_policy_rule()` (`:269`, прямая вставка правила) — 0 вызовов;
`get_recent()` (`:236`) — 0 вызовов.

### 3.2 Readers (prod)

| # | Call site | Функция / условие |
|---|---|---|
| R-M1 | `core/agent_tools.py:1451` | `_apply_policies()` — `list_policy_rules(self.user_id)`; применяется к каждому user message в `core/agent_routing.py:636,896`; единственный живой потребитель `policy_rule` |
| R-M2 | `core/agent_memory.py:848` | `_collect_feedback_hints()` — слот `feedback` в `_build_context_messages()`, только severity major/fatal |
| R-M3 | `core/batch_review.py:219,222` | только внутри мёртвой цепочки W-M4 |
| R-M4 | `core/agent_memory.py:113,116,119,132,144,162,244,265,271` | публичные getters миксина — **мёртвые**: вызовов в prod не найдено |

**Итог:** живой контур — append-only лог взаимодействий (W-M1/W-M2) + feedback
(W-M3) + чтение политик и хинтов (R-M1/R-M2). Весь batch-review/policy-candidate
контур (W-M4/W-M5/R-M3/R-M4) — код без prod-входов: кандидаты никогда не
создаются, не approve'ятся и не читаются. `policy_rule` пополняется только
через этот мёртвый контур (прямой `add_policy_rule` тоже мёртв), т.е. живые
чтения R-M1 читают таблицу, в которую в prod никто не пишет (кроме
исторических данных, если они есть в БД).

### 3.3 Граница владения

Writers — почти полностью Execution-owned `core/agent_tools.py` и
`core/agent_routing.py` (tool loop / chat routing пишут историю Run напрямую
в Intelligence-хранилище, минуя Intelligence API-слой: вызовы идут напрямую
к `self._interaction_store`, поле создаётся в Execution-owned
`core/agent.py:223-225`). Это пересечение, предусмотренное ENGINES.md §4
(K-8: «история Run отдельно от curated memory» — companion и есть история
Run), но wiring принадлежит Execution, а не Intelligence. Readers —
Intelligence (`core/agent_memory.py`) + Execution (`core/agent_tools.py:1451`).

## 4. VectorIndex + AtomEmbeddingIndex — `memory/vector_index.py` (404 строки), `memory/atom_embedding_index.py` (50 строк)

Таблица: `vectors` (`vector_index.py:95`, `id, namespace, path, content,
embedding BLOB, meta`). Namespaces: `default`, `code`, `docs`, `atoms`.
Лимиты: `max_records=5000` на namespace, `max_total_records=20000` (`:33-34`);
prune при каждой записи (`_prune_namespace`, `_prune_total`). Провайдеры:
`local` (sentence-transformers, default `all-MiniLM-L6-v2`) / `openai`
(`text-embedding-3-small`).

### 4.1 Writers (prod)

| # | Call site | Функция / namespace / условие |
|---|---|---|
| W-V1 | `memory/atom_embedding_index.py:27` | `sync_atom()` — namespace `atoms`, path=`stable_key`; revision-checked, deprecated → только clear; вызывается из `core/agent_memory.py:401,504,617` |
| W-V2 | `memory/canonical_atom_store.py:387` | `_clear_vector()` — при DEPRECATED-upsert и при `delete_confirmed` |
| W-V3 | `tools/project_tool.py:96` | `handle_project_request()`, cmd `index` — namespaces `code`/`docs`, файлы из `sandbox/project`; путь БД захардкожен `memory/vectors.db` (`:39-40`), **без principal-scoping**; вызывается как tool `project` и из `server/http/common/github_import.py:110` |
| W-V4 | `server/http/common/workspace_index.py:155` | `index_workspace_root()` (`:62`) — namespaces `code`/`docs`; путь БД — principal-scoped `vectors_db_path` из аргумента; вызывается из `server/http/handlers/workspace.py:252` |

Мёртвые: `index_batch()`, `delete_path()`, `clear_namespace()`.
`AtomEmbeddingIndex.rebuild()` (`atom_embedding_index.py:35-37`) — **0 вызовов
в prod**: заявленная в K-8 rebuildability derived-индекса не имеет живого entrypoint.

### 4.2 Readers (prod)

| # | Call site | Функция / namespace / условие |
|---|---|---|
| R-V1 | `memory/memory_retrieval.py:96` | `rank_atoms()` — `vector_index.search(query, namespace="atoms", top_k=3*top_k)`; при ошибке — fallback к детерминированному порядку |
| R-V2 | `core/agent_memory.py:792,798` | слоты `vectors_code` / `vectors_docs` в `_build_context_messages()` |
| R-V3 | `tools/project_tool.py:127-128` | `handle_project_request()`, cmd `find` — тот же захардкоженный `memory/vectors.db` |
| R-V4 | `server/http/handlers/embeddings.py:18` | только проверка загрузки модели, без доступа к БД |
| R-V5 | `server/embedding_download.py:59,63` | только загрузка модели (download/cache), без доступа к БД |

### 4.3 Граница владения

Writers: Intelligence (W-V1/W-V2, через canonical) + Execution
(`tools/project_tool.py`, W-V3 — пишет в тот же `vectors.db`, что и canonical,
но по другому пути и без scoping) + Interaction
(`server/http/common/workspace_index.py`, W-V4 — scoped). **Один файл
`vectors.db` на principal смешивает три namespace с разными владельцами и
разными правилами scoping** (`atoms` — principal-scoped через Agent;
`code`/`docs` — scoped в W-V4, но НЕ scoped в W-V3). Prune-лимиты общие на
файл (`max_total_records=20000`): записи `code`/`docs` могут вытеснять записи
`atoms` и наоборот (`_prune_total`, `vector_index.py:238-252`; аналогично в
`publish_vector`, `canonical_atom_store.py:430-439`).

## 5. Главные выводы и зафиксированные риски

1. **Три хранилища расходятся по связности.** Canonical — единственный живой
   curated-контур: запись только через confirmed DecisionPacket (`memory.save`,
   `session.summary`), чтение — капсула + pinned + конфликты. Categorized —
   write-only архив: triage пишет категории, которые никто не читает.
   Companion — живой только как append-only лог + политики; batch-review
   контур полностью мёртв, а `policy_rule` в prod никем не пополняется.
2. **Дублирования путей записи в canonical — нет; в `vectors.db` — есть.**
   Canonical пишется только через `CanonicalAggregator` (W-C1/W-C2) +
   pin/delete (W-C3..W-C5) + vector-sync (W-C6). В `vectors.db` пишут три
   независимых пути: `atoms` (canonical sync), `code`/`docs` через
   `project_tool` (не scoped) и через `workspace_index` (scoped) — с общим
   prune-бюджетом 20000 записей на файл.
3. **R1 — cross-principal риск (единственный найденный):**
   `tools/project_tool.py:39-40` — прямой `VectorIndex("memory/vectors.db")`,
   захардкоженный путь, мимо principal-scoping. Non-owner principal через
   tool `project` читает/пишет owner-legacy `memory/vectors.db` (W-V3/R-V3).
   Исправление — вне Slice 1 (требует scoped пути из Execution/Interaction).
4. **R2 — K-8 частично не выполняется в коде:** `AtomEmbeddingIndex.rebuild()`
   существует, но не вызывается ниоткуда в prod — derived-индекс фактически
   не перестраивается; при потере/сбое `vectors.db` (`atoms`) восстановление
   не предусмотрено живым кодом.
5. **Мёртвый код — системный, не точечный.** Без prod-входов:
   `create_atom`, `delete_atom`, `CategorizedMemoryStore.delete_item`,
   `MemoryCompanionStore.add_policy_rule`, `get_recent` (companion),
   `VectorIndex.index_batch/delete_path/clear_namespace`,
   `AtomEmbeddingIndex.rebuild`, `capture_memory_claims_from_text` (удалён Slice 21; + весь
   implicit capture без approve — единственный путь записи canonical без
   DecisionPacket мёртв, что согласуется с B-2026-09-24-02),
   `_record_unknown_inbox`, `run_batch_review` + весь policy-candidate API,
   `AgentMemoryMixin.build_memory_capsule` (метод; payload вызывается напрямую).
6. **Четвёртое хранилище вне scope — legacy `memory.db` (`MemoryManager`).**
   Инстанцируется в `core/agent.py:302`, но записи в prod нет:
   `save()` / `save_user_pref()` / `save_project_fact()` — 0 вызовов в prod.
   Живые чтения только `get_recent(kind=NOTE)` (`core/agent_memory.py:723`) и
   `get_user_prefs()` (`:749`) в `_build_context_messages`. Пятый,
   `FeedbackManager` (`memory/feedback.db`) — 0 инстанциаций в prod вообще
   (только определение класса). Оба — кандидаты на удаление/миграцию, но это
   вне Slice 1.
7. **Граница владения фактически соблюдена по API, нарушена по wiring.**
   Все записи идут через store API Intelligence. Но создание store-объектов и
   прямые вызовы — в Execution (`core/agent.py:223-327`) и Interaction
   (HTTP handlers). Единственное место, где чужой двигатель пишет в
   Intelligence-файл напрямую без store API, — `tools/project_tool.py:39-40` (R1).

### Счётчики (prod, без тестов)

| Хранилище | Writers (distinct call sites) | Readers (distinct call sites) | Мёртвых методов/путей |
|---|---|---|---|
| CanonicalAtomStore | 8 групп (W-C1..W-C8) | 8 групп (R-C1..R-C8) | 3 (`create_atom`, `delete_atom`, метод `build_memory_capsule`) |
| CategorizedMemoryStore | 4 (W-G1..W-G4) | 4 (R-G1..R-G4) | 2 (`delete_item`, `_record_unknown_inbox`) |
| MemoryCompanionStore | 6 групп (W-M1..W-M6; живые только W-M1/W-M2/W-M3) | 4 группы (R-M1..R-M4; живые только R-M1/R-M2) | 8+ (batch-review API, candidate API, `add_policy_rule`, `get_recent`) |
| VectorIndex (+AtomEmbeddingIndex) | 4 (W-V1..W-V4) | 5 (R-V1..R-V5; с БД — R-V1..R-V3) | 4 (`index_batch`, `delete_path`, `clear_namespace`, `rebuild`) |

## 6. Точка сборки списка сообщений и проба полного бюджета

Единой точки сборки списка сообщений для LLM нет — их минимум пять
(chat sync/stream, desktop, auto, plan step, plan compile); только chat-путь
принадлежит Intelligence полностью. Точка пробы Slice 1 — chat-путь,
`core/agent_routing.py`: `_run_chat_response` (после сборки
`messages_with_context`, `:637-648`) и `_run_chat_response_stream` (`:897-905`).
С PR #316 замер идёт на каждой итерации tool loop (см. seam ниже).

- Модуль измерения: `llm/prompt_budget.py` — `measure_provider_payload`,
  `ProviderPayloadBudgetReport`, `PromptBudgetSample`; базовые функции
  (`measure_prompt_budget`, `measure_request_budget`, `probe_request_chars`,
  `split_history_chars`, `tool_schemas_chars`) сохранены. Единица — chars
  (`unit="chars"`); `budget_chars` — явный аргумент, в production — `None`,
  поэтому `over_budget` тоже `None`; превышение — данные
  (`over_budget`/`over_by_chars`), а не исключение; без обрезки/компакции.
  Тесты: `tests/test_prompt_budget.py`.
- Замер в tool loop: hook `on_before_generate` получает `PromptBudgetSample`
  на каждой итерации, перед каждым настоящим generate (sync и stream).
  Resume-итерация не генерирует запрос и не замеряется. `core/agent_routing.py`
  пишет tracer-событие `prompt_budget_request` на каждую итерацию.
- Проба в routing: `_probe_prompt_budget()` — только для direct-generate пути
  (первая итерация, tracer-событие `prompt_budget_probe`), чтобы не было двух
  разных чисел для одной итерации.
- Источника лимита контекста модели по-прежнему нет: `ModelConfig.max_tokens`
  — лимит output-токенов, не бюджет входа; `config/model_store.py` /
  `config/settings.py` context window не содержат; `RunBudget.max_model_tokens`
  — кумулятивный cap reported токенов за run. По принятому K-13 нужна проверенная capability или конфигурация маршрута.
  Без неё бюджет неизвестен, допустимо только наблюдение. `output_reserve_tokens` — значение
  `max_tokens` в токенах, без пересчёта в символы.
- Покрытие: chat-путь для DeepSeek и local OpenAI-compatible HTTP.
  Desktop/plan пути `_build_context_messages` не вызывают; Auto Run
  (`core/auto_preset.py`) вызывает тот же `AgentToolLoop` без callback.
  Для local HTTP без SSE stream-chat уходит plain completion без поля
  `stream`, и `prepare_provider_payload` принимает то же решение
  (`_uses_sse_stream`), что и отправка.

### Seam от Execution (реализован, PR #316)

Seam реализован в `core/tool_loop.py`; Intelligence измеряет, Execution вызывает:

```python
# AgentToolLoop.run(...) и run_stream_events(...):
on_before_generate: Callable[[PromptBudgetSample], None] | None = None
prompt_budget_chars: int | None = None  # только диагностический вердикт
```

- Перед каждым настоящим generate loop передаёт sample с телом от
  `brain.prepare_provider_payload(messages, config, tools, stream=...)` и
  флагами `iteration`/`stream`; resume-итерация не генерирует запрос.
- Hook — только наблюдение; loop не зависит от его результата, сбой пробы
  или callback гасится и даёт `report=None` с причиной.
- Для провайдеров без раскрытого тела (xAI, Inception, ChatGPT-plan,
  OpenRouter) sample идёт с `unavailable_reason="provider_payload_not_exposed"`.
- Auto Run и замер того же объекта в точке отправки — отдельный evidence
  для K-13, в этом срезе не закрываются.

## 7. Не подтверждено (требует проверки вне кода / следующим шагом)

- Содержимое живых БД в текущем deployment (сколько атомов/записей, есть ли
  `policy_rule`, созданные до мёртвого контура) — в снимке runtime-БД нет.
- `FeedbackManager` (`memory/feedback.db`): scoped-путь не найден в
  `PrincipalStoragePaths`; инстанциаций в prod нет — мёртв или вызывается
  динамически (через `getattr`/конфиг) — grep динамических вызовов не проводился.
- `MemoryManager` (`memory.db`): запись только из тестов или исторических
  скриптов — не проверялось, есть ли внешние (не-Python) писатели.
