# RunState в Execution: опись и предложение по границам доступа для Muse

**Статус:** предложение Execution. Не контракт и не согласованный интерфейс.
Поля, которые можно отдавать Muse 1/Muse 2, и владелец записи — решает Техдиректор.
Ниже — только факты из кода на `main` = `2191b830bdfaca05f8e9d88459e619f4bee3432c`
и предложение, что из этих фактов можно открыть на чтение.

**Что уже существует.** RunState есть как структура и как durable-хранилище: типы в
`shared/task_run.py`, запись и чтение в `core/task_run_storage.py`, пишущий адаптер в
`core/run_state_recorder.py`, восстановление паузы в `core/run_state_recovery.py`.
Отдельного объекта «RunState для других двигателей» нет: есть таблица
`run_state_records` с шестью видами записей (`shared/task_run.py:126-135`):
`policy`, `continuation`, `postconditions`, `approvals`, `processes`, `outcome`.

## 1. Где живёт RunState

| Что | Где | Факт |
|---|---|---|
| Идентичность прогона | `shared/task_run.py:25-32` | `RunScope(principal_id, session_id)`, оба непустые и нормализованные |
| Запись прогона | `shared/task_run.py:36-45` | `TaskRun`: `task_run_id`, `attempt_id`, `scope`, `state`, `version`, `created_at`, `terminal_at` |
| Состояния | `shared/task_run.py:7-14` | `admitted`, `running`, `result_submitted`, `accepted`, `completed`, `recovery_required`, `aborted` |
| Кто вправе менять состояние | `shared/task_run.py:17-21` | `runtime`, `acceptance`, `recovery`, `user` |
| Создание прогона | `core/task_run_storage.py:839` (`admit`), вызовы — `server/http/handlers/ui_chat.py:948`, `server/http/handlers/chat.py:246` | прогон создаёт серверный слой, не модель |
| Переходы состояния | `core/task_run_storage.py:916` (`transition`), вызовы — `ui_chat.py:983`, `chat.py:272` | переход пишется с authority и reason |
| Операционные записи | `core/run_state_recorder.py:301-330` | `RunOperatingStateRecorder` пишет от имени durable run, «never raises into the run» |
| Чтение после рестарта | `core/task_run_storage.py:1443-1461` (`run_state`) | читает последнюю запись каждого вида, сверяет digest |
| Восстановление паузы | `core/run_state_recovery.py:40-64`, `:143` | читает состояние строго в scope привязки |
| Claim паузы | `core/task_run_storage.py:1300-1342` (`claim_pause`) | compare-and-swap по версии записи: из двух resume выигрывает один |
| Версия для CAS | `shared/task_run.py:881-883` | `continuation_version` — ревизия, по которой идёт claim |
| Ownership | `core/task_run_storage.py:1501-1509` (`_owned_row`) | строки прогона видны только при совпадении `principal_id` и `session_id` |
| Доверенная привязка исполнения | `shared/tool_capture.py:177-187` (`CaptureBinding`) | требует `RunState.RUNNING`, копируется как неизменяемый |
| Ограничение размера | `shared/task_run.py:120-124`, `_record_bounded` `:196-198` | запись RunState ≤ 64 КиБ, ≤ 256 ссылок |
| Битые записи | `shared/task_run.py:137-145` | `RunStateCorruptError`: отказ, а не «пустое состояние» |

## 2. Поля и кто их пишет

| Поле | Тип | Владелец записи | Кто читает сейчас |
|---|---|---|---|
| `RunScope` (`principal_id`, `session_id`) | `shared/task_run.py:25` | `TaskRunStore.admit` из серверного контекста (`ui_chat.py:948`) | `_owned_row` (`task_run_storage.py:1501`), восстановление паузы (`run_state_recovery.py:58`) |
| `TaskRun.state`, `version` | `shared/task_run.py:42-44` | `TaskRunStore.transition` с `TransitionAuthority` | `ui_chat.py`, recovery, acceptance |
| `RunPolicyState(projection, sha256)` | `shared/task_run.py:227-234` | `RunOperatingStateRecorder.record_policy` (`run_state_recorder.py:336-353`) | recovery/PauseReader |
| `PausedCallFacts` | `shared/task_run.py:257-276` | `record_pause` (`run_state_recorder.py:376+`) | восстановление паузы (`run_state_recovery.py:143`) |
| `RunContinuationState` | `shared/task_run.py:376-434` | `record_pause`, `claim_pause` | `auto_preset._durable_pause_of` (`auto_preset.py:359-379`) |
| `RunPostconditionRecord` | `shared/task_run.py:681-691` | `record_postconditions` (с фильтром `§9-N3`) | `run_state_recovery._restored_postconditions` (`:123`) |
| `RunApprovalState` | `shared/task_run.py:724-729` | `record_approvals` (`task_run_storage.py:1353`) | recovery, resume |
| `RunProcessRef` | `shared/task_run.py:756-761` | `record_processes` (`task_run_storage.py:1361`) | recovery evidence |
| `RunOutcomeState` | `shared/task_run.py:786-800` | `record_outcome` (`task_run_storage.py:1369`) | `core/run_outcome`, чтение итога |
| `RunOperatingState` (чтение) | `shared/task_run.py:877-888` | — (сборочная структура) | `task_run_storage.run_state` |
| `RunSubmission` | `shared/task_run.py:91-101` | `TaskRunStore.submit_result` (`:647`) | acceptance |
| `RunTransition` (история) | `shared/task_run.py:48-56` | `transition` | `events` (`:1268`), recovery evidence |

## 3. Граница доверия

- **От модели:** только текст ответа и аргументы инструментов. Модель не пишет состояние
  прогона и не меняет `RunState`. Текст модели помечен как недоверенный:
  `ProducerReport` — «Untrusted producer text, not canonical tool evidence or acceptance»
  (`shared/task_run.py:69-76`), и он хранится рядом с digest (`RunSubmission.content_digest`, `:101`).
- **Аргументы инструментов** попадают в `PausedCallFacts.request_json` только как точный
  subject с ограничением размера (`shared/task_run.py:264-268`, `MAX_PENDING_SUBJECT_BYTES`
  `:113-116`); их сверяет Gateway перед повтором (`core/tool_gateway.py:166-171`).
- **От доверенного источника:** `principal_id` и `session_id` (серверная идентичность,
  `RunScope`), `state`/`version` (переходы с authority), `policy` (проекция и хэш,
  `RunPolicyState.__post_init__` `:234-238`), approvals (пишет серверный слой),
  `outcome` (структурные факты, `RunOutcomeState` докстринг `:786-793`: `ui_label` не хранится).
- **Цель прогона** хранится в `RunContinuationState.goal` (`shared/task_run.py:392`) как текст
  пользователя, не как текст модели.
- **История** не хранится целиком: `history_only` (`:434`) сообщает, что историю надо собрать
  заново из цели и ожидающей операции (`:383-386`).

## 4. Что Muse 1 и Muse 2 могут брать из RunState (предложение Execution)

Все поля ниже — только чтение. Владелец записи остаётся Execution/`TaskRunStore`;
Muse не пишет в RunState и не меняет `state`.

| Что нужно Muse | Источник | Владелец записи | Почему только чтение |
|---|---|---|---|
| Цель прогона | `RunContinuationState.goal` (`shared/task_run.py:392`) | `record_pause` | изменение цели после создания — изменение задачи, это не работа читателя |
| Идентичность | `RunScope` (`shared/task_run.py:25`), `TaskRun.task_run_id`, `attempt_id` (`:36-45`) | `admit` | идентичность выдаёт серверный слой; иначе Muse сможет назваться другим principal |
| Разрешения | `RunPolicyState.projection` и `sha256` (`:227-238`), `RunApprovalState` (`:724-729`) | `record_policy`, `record_approvals` | approvals выданы пользователем; Muse не вправе их расширять |
| Состояние бюджета | `RunContinuationState.max_tool_calls`, `max_model_tokens`, `tool_calls_used`, `model_usage` (`:397-407`), `deadline_seconds` (`:422`) | `record_pause`, `claim_pause` | бюджет уже списан движком; читатель не должен его тратить |
| История ходов | `RunTransition` (`:48-56`), `RunSubmission` (`:91-101`), `history_only` (`:434`) | `transition`, `submit_result` | история — доверенные переходы; Muse не восстанавливает её из своей памяти |
| Результат исполнения | `RunOutcomeState` (`:786-800`), `RunSubmission.content_digest` | `record_outcome`, `submit_result` | итог вычисляется из структурных фактов (`core/run_outcome`), а не из текста модели |
| Состояние прогона | `TaskRun.state` (`:42`), `RunOperatingState` (`:877-888`) | `transition`, recorder | чтение нужно для маршрутизации; запись — только Execution |

Минимальный seam, если это согласуют: одна функция чтения `run_state(scope, task_run_id)`
(уже есть: `core/task_run_storage.py:1443`) плюс узкая проекция «для Muse» из этих полей,
собранная на стороне Execution. Ничего не кэшировать у Muse: источник — store.

## 5. Чего Muse не должен получать

- Изменяемых ссылок на внутренние структуры: `CaptureBinding.store` (`shared/tool_capture.py:177-179`),
  `ToolCaptureStore`, `TaskRunStore`, `staging_pool`, объект `Agent`. Чтение идёт через проекцию.
- Полномочий: `approved_categories`, approval-контекст Gateway (`core/tool_gateway.py:126`),
  Desktop rules. Доступ ≠ разрешение.
- Данных, восстановленных из checkpoint или памяти Muse: `RunContinuationState` читается
  только из store и только в scope (`core/run_state_recovery.py:40-64`);
  `_durable_pause_of` отказывает при `claimed` (`core/auto_preset.py:377-379`).
- Полей, не привязанных к `Run` и principal: любые строки прогона вне `RunScope`
  (`core/task_run_storage.py:1501-1509`), тексты модели без пометки недоверия,
  аргументы инструментов сверх сохранённого subject.
- Остатков исполнения: `processes`, retained stage, container identity
  (`shared/task_run.py:756-761`; `core/workspace_python_execution.py:279-299`).

## 6. Открытые вопросы Техдиректору

1. Какие из полей §4 попадают в публичную проекцию для Muse 1 и Muse 2, а какие остаются
   внутренними (в частности `PausedCallFacts.request_json`, `processes`)?
2. Кто владелец записи для проекции: Execution выдаёт срез из store, или Muse получает
   доступ к `TaskRunStore` напрямую? Предложение Execution — только срез.
3. Нужна ли Muse 1 (Interaction) история переходов целиком (`RunTransition`) или достаточно
   последнего `RunOutcomeState` и статуса?
4. Нужен ли Muse 2 (Intelligence) доступ к `RunSubmission.content_digest` и как он должен
   отличать текст модели от доверенного свидетельства в своей отчётности?
5. Должна ли проекция иметь версию и срок жизни (снимок на ход против чтения на каждый вопрос)?
6. Разрешено ли Muse подписываться на изменения RunState, или только читать по запросу?

Пока решения нет, Execution не публикует проект и не меняет контракт RunState.
