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
| Ограничение размера | `shared/task_run.py:105-106` (`MAX_RUN_STATE_PAYLOAD_BYTES`, `MAX_RUN_STATE_REFS`), `_record_bounded` `:196-198` | запись RunState ≤ 64 КиБ, ≤ 256 ссылок |
| Битые записи | `shared/task_run.py:137-145` | `RunStateCorruptError`: отказ, а не «пустое состояние» |

## 2. Поля и кто их пишет

| Поле | Тип | Владелец записи | Кто читает сейчас |
|---|---|---|---|
| `RunScope` (`principal_id`, `session_id`) | `shared/task_run.py:25` | `TaskRunStore.admit` из серверного контекста (`ui_chat.py:948`) | `_owned_row` (`task_run_storage.py:1501`), восстановление паузы (`run_state_recovery.py:58`) |
| `TaskRun.state`, `version` | `shared/task_run.py:42-44` | `TaskRunStore.transition` с `TransitionAuthority` | `ui_chat.py`, recovery, acceptance |
| `RunPolicyState(projection, sha256)` | `shared/task_run.py:227-238` | `RunOperatingStateRecorder.record_policy` (`run_state_recorder.py:336-353`) | `core/run_state_recovery.py:75-82` (сверка хэша), `core/auto_preset.py:1383` |
| `PausedCallFacts` | `shared/task_run.py:257-276` | `record_pause` (`run_state_recorder.py:376+`) | `core/run_state_recovery.py:143-196` (subject, `request_json`) |
| `RunContinuationState` | `shared/task_run.py:376-434` | `record_pause`, `claim_pause` | `core/run_state_recovery.py:143-161`, `core/auto_preset.py:359-379` |
| `RunPostconditionRecord` | `shared/task_run.py:681-691` | `record_postconditions` (с фильтром `§9-N3`) | `core/run_state_recovery.py:123-133` |
| `RunApprovalState` | `shared/task_run.py:724-729` | `record_approvals` (`task_run_storage.py:1353`) | `core/run_state_recovery.py:191` (approved pause не возобновляется) |
| `RunProcessRef` | `shared/task_run.py:755-761` | `record_processes` (`task_run_storage.py:1361`) | **runtime-читателя нет:** только десериализация `core/task_run_storage.py:1488-1494`. Тип помечен как будущий реестр E04-T05 (`shared/task_run.py:755-757`) |
| `RunOutcomeState` | `shared/task_run.py:786-800` | `record_outcome` (`task_run_storage.py:1369-1376`) | **runtime-читателя нет:** запись валидируется `core/run_outcome.py:646` и собирается в `RunOperatingState`; потребителя проекции пока нет |
| `RunOperatingState` (чтение) | `shared/task_run.py:877-888` | — (сборочная структура) | `task_run_storage.run_state` |
| `RunSubmission` | `shared/task_run.py:91-101` | `TaskRunStore.submit_result` (`:647`) | acceptance `core/task_run_storage.py:796-812`, recovery evidence `:1148` |
| `RunTransition` (история) | `shared/task_run.py:48-56` | `transition` | `events` (`core/task_run_storage.py:1268`), recovery evidence `:1127-1150` |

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
- **История** не хранится целиком. Поддерживаемая continuation v2 не хранит переписку: её
  собирают заново из цели и ожидающей операции (`shared/task_run.py:383-386`). Признак
  `history_only` (`shared/task_run.py:432-434`) — другое: это запись старой схемы v1, которая
  читается только как история и никогда не возобновляется; `core/run_state_recovery.py:156-158`
  отказывает ей с `resume_version_unsupported`.

## 4. Что Muse 1 и Muse 2 могут брать из RunState (предложение Execution)

Все поля ниже — только чтение. Владелец записи остаётся Execution/`TaskRunStore`;
Muse не пишет в RunState и не меняет `state`.

| Что нужно Muse | Источник | Владелец записи | Почему только чтение |
|---|---|---|---|
| Цель прогона | `RunContinuationState.goal` (`shared/task_run.py:392`) | `record_pause` | изменение цели после создания — изменение задачи, это не работа читателя |
| Идентичность | `RunScope` (`shared/task_run.py:25`), `TaskRun.task_run_id`, `attempt_id` (`:36-45`) | `admit` | идентичность выдаёт серверный слой; иначе Muse сможет назваться другим principal |
| Разрешения | `RunPolicyState.projection` и `sha256` (`:227-238`), `RunApprovalState` (`:724-729`) | `record_policy`, `record_approvals` | сохранённый approval — исторический факт, а не разрешение на действие: право действовать проверяет Gateway в момент вызова. Muse не вправе их расширять |
| Состояние бюджета | `RunContinuationState.max_tool_calls`, `max_model_tokens`, `tool_calls_used`, `model_usage` (`:397-407`), `deadline_seconds` (`:422`) | `record_pause`, `claim_pause` | бюджет уже списан движком; читатель не должен его тратить |
| История ходов | `RunTransition` (`:48-56`), `RunSubmission` (`:91-101`) | `transition`, `submit_result` | история — доверенные переходы; Muse не восстанавливает её из своей памяти и не возобновляет старые записи v1 (`history_only`, `:432-434`) |
| Результат исполнения | `RunOutcomeState` (`:786-800`), `RunSubmission.content_digest` | `record_outcome`, `submit_result` | итог вычисляется из структурных фактов (`core/run_outcome.py:646`), а не из текста модели. Читателя проекции сейчас нет — seam придётся добавить |
| Состояние прогона | `TaskRun.state` (`:42`), `RunOperatingState` (`:877-888`) | `transition`, recorder | чтение нужно для маршрутизации; запись — только Execution |

**Проекция — один согласованный снимок, а не набор запросов.** `run_state()`
(`core/task_run_storage.py:1443-1498`) отдаёт шесть видов записей, но не `TaskRun.state`/`version`,
не переходы и не submission; сборка идёт по видам, и отдельные чтения `get()`/`events()`/
`get_submission()` не гарантируют, что статус и evidence относятся к одной ревизии. Поэтому
`run_state()` **нельзя считать готовым seam**.

Предложение Execution: seam — одна функция, которая отдаёт проекцию одним снимком из одной
транзакции store (все виды записей плюс переходы и submission) и либо отказывает, если части
снимка не согласованы, либо возвращает маркер свежести. Scope берётся только из доверенного
контекста (`RunScope` вызова, `core/task_run_storage.py:1501-1509`), не из аргументов Muse.
Ничего не кэшировать у Muse: источник — store. Такую функцию ещё нужно написать; в этом документе
только требование к ней, не готовая реализация.

**`TaskRun.version` — версия жизненного цикла, а не версия проекции.** Запись operating state
увеличивает версию своего вида, а не версию прогона (`core/task_run_storage.py:1378-1410`:
`MAX(version)` считается по `task_run_id` и `kind`, а `TaskRun.version` меняет только `transition`).
Поэтому два снимка могут иметь одинаковый `TaskRun.version` и разные данные. Маркер свежести
проекции — версии и `payload_sha256` тех записей `run_state_records`, которые вошли в снимок,
вместе с `TaskRun.version`/`state`; одного `TaskRun.version` недостаточно.

## 5. Чего Muse не должен получать

- Изменяемых ссылок на внутренние структуры: `CaptureBinding.store` (`shared/tool_capture.py:177-179`),
  `ToolCaptureStore`, `TaskRunStore`, `staging_pool`, объект `Agent`. Чтение идёт через проекцию.
- Полномочий: `approved_categories`, approval-контекст Gateway (`core/tool_gateway.py:123`),
  Desktop rules. Доступ ≠ разрешение.
- Данных, восстановленных из checkpoint или памяти Muse: `RunContinuationState` читается
  только из store и только в scope (`core/run_state_recovery.py:40-64`);
  `_durable_pause_of` отказывает при `claimed` (`core/auto_preset.py:377-379`).
- Полей, не привязанных к `Run` и principal: любые строки прогона вне `RunScope`
  (`core/task_run_storage.py:1501-1509`), тексты модели без пометки недоверия,
  аргументы инструментов сверх сохранённого subject.
- Остатков исполнения: `processes` (тип есть, runtime-потребителя нет,
  `shared/task_run.py:755-757`), retained stage и container identity
  (`core/workspace_python_execution.py:279-299`).

## 6. Открытые вопросы Техдиректору

1. Какие из полей §4 попадают в публичную проекцию для Muse 1 и Muse 2, а какие остаются
   внутренними (в частности `PausedCallFacts.request_json`, `processes`)?
2. Кто владелец записи для проекции: Execution собирает снимок из store, или Muse получает
   доступ к `TaskRunStore` напрямую? Предложение Execution — только снимок из Execution.
3. Нужна ли Muse 1 (Interaction) история переходов целиком (`RunTransition`) или достаточно
   последнего `RunOutcomeState` и статуса?
4. Нужен ли Muse 2 (Intelligence) доступ к `RunSubmission.content_digest` и как он должен
   отличать текст модели от доверенного свидетельства в своей отчётности?
5. Должна ли проекция иметь срок жизни (снимок на ход против чтения на каждый вопрос)?
   Предложение Execution: проекция несёт маркер свежести (версии и digest записей, вошедших в
   снимок, плюс `TaskRun.version`/`state`); срок жизни задаёт TD.
6. Нужен ли явный маркер свежести в публичной проекции и в каком виде: список `kind → version`
   с `payload_sha256`, один общий digest снимка, или и то и другое?
7. Нужен ли Muse доступ к `RunApprovalState` как к истории решений, если право действовать он
   всё равно не получает?
8. Разрешено ли Muse подписываться на изменения RunState, или только читать по запросу?

Пока решения нет, Execution не публикует проект и не меняет контракт RunState.
