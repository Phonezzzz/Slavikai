# Доставка результатов: seam-требование Interaction к Execution

**Baseline:** `4e120eee` (origin/main на момент среза)
**Двигатель / worktree:** Interaction / `Slavikai-delivery`, ветка `pr-interaction-result-delivery`
**Зависимости:** контракт K-7 (RunState/checkpoint) в `docs/team/ENGINES.md`;
опись существующего RunState — `docs/refinement/execution-runstate-seam.md`
(контракт принят в §6, реализация проекции остаётся за Execution).

## 1. Цель и фактическое состояние

Пользователь должен видеть финал Run ровно один раз в каждой открытой вкладке
и после переподключения, а устаревший progress не должен перекрывать финал.
До этого среза финал доставлялся только HTTP-снимком отправившей вкладке:
SSE `message.append` клиент отбрасывал, терминальные события терялись при
overflow очереди подписчика без resync, replay мог продублировать событие и
перезаписать свежий snapshot старым.

Этот срез закрывает Interaction-сторону контракта доставки (UIHub, SSE,
клиентский транспорт). Он **не** создаёт второй механизм возобновления Run и
не переписывает runtime Execution.

## 2. Что этот PR доказывает (Interaction-сторона)

- Must-deliver класс событий (`message.append`, `messages.removed`,
  `chat.stream.done`, `chat.stream.error`, `decision.packet` плюс control):
  при overflow вытесняются сначала delta, затем droppable progress и
  superseded snapshot'ы (`status`/`session.workflow`); терминальное событие
  не дропается молча и не вытесняется другим событием — при невозможности
  доставки подписчик помечается out-of-sync и получает `session.resync_required`.
- Delta может дропаться/коалесцироваться, но coalescing не мержит через
  терминальный барьер и несёт id новейшего события, поэтому replay не
  отдаёт вторую половину merged delta повторно.
- Append сообщения идемпотентен по `message_id`: повтор возвращает
  существующее сообщение, не создаёт дубль в памяти/SQLite и не публикует
  второе событие.
- Replay отдаётся раньше свежих snapshot status/workflow; событие, попавшее
  и в replay, и в живую очередь (гонка subscribe→replay), доставляется один
  раз (дедуп по event id на границе replay→live). `payload.lane` у
  `message.append` делает lane-фильтр корректным.
- `set_session_decision(None)` публикует `decision.packet` с явным
  `decision: null, cleared: true`; чужие вкладки снимают pending decision.
- Клиент применяет `message.append` с дедупом по `message_id` и
  `messages.removed` по id; delta закрытого stream (done/error) игнорируется
  (bounded множество закрытых `stream_id`); done/error применяются только к
  своему stream; resync перезагружает и сообщения, и workflow.

## 3. Seam-требование к Execution (ждёт реализации Execution)

Interaction нужен read-only доступ к терминальному состоянию Run, чтобы
replay финала строился из сохранённого состояния Run, а не только из
bounded event buffer UIHub (512 событий / 10 минут) и snapshot сообщений.

### 3.1 Стабильный delivery ID

- Источник — Execution (RunState), не UI и не модель.
- Состав: `task_run_id` + `attempt` (attempt_id) + outcome revision
  (монотонная ревизия терминального outcome внутри попытки).
- Свойства: стабилен при повторной публикации того же outcome; меняется при
  новом outcome/попытке; opaque для Interaction (не парсится, только
  сравнение на равенство и хранение как ключ дедупа); scoped по
  principal/session (чужой delivery ID не даёт доступа к чужому Run).

### 3.2 Read-only projection (K-7)

Одна функция/endpoint Execution, отдающая согласованный снимок одним
чтением (не набор независимых запросов), scope — только из доверенного
контекста principal/session, не из аргументов вызывающего. Поля, нужные
Interaction:

- wait/approval status: ожидает ли Run пользователя, какой approval pending
  (id, статус, срок), без полномочий действовать;
- outcome/disposition: терминальный исход и его disposition
  (completed/aborted/recovery_required и т.п.), delivery ID из §3.1;
- process status scoped refs: ссылки на процессы Run в его scope
  (identity/status), без управляющих ручек;
- bounded history/cursor: ограниченная история переходов с курсором для
  дочитывания, а не вся переписка;
- opaque revision: маркер свежести снимка (без выдачи внутренних версий и хешей,
  одного `TaskRun.version` недостаточно — см. опись RunState §4);
- чтение по запросу (pull): подписка на изменения RunState этим требованием
  не вводится; Interaction читает projection при reconnect/resync.

Projection — только чтение: Interaction не пишет в RunState, не меняет
`state`, не получает mutable ссылок на store и не получает полномочий
(approval в projection — исторический факт, не разрешение).

### 3.3 Acceptance seam

- Повторное подключение после терминального outcome воспроизводит финал из
  projection ровно один раз по delivery ID, даже если event buffer UIHub
  уже вытеснил события финала.
- Два снимка одного outcome несут одинаковый delivery ID; новый outcome —
  другой; stale snapshot распознаётся по opaque revision.
- Чтение в чужом principal/session scope отказывает явно, а не пустым
  результатом.
- Несогласованный/битый снимок — явный отказ, не «пустое состояние».

## 4. Что остаётся открытым после этого PR

- Delivery ID и read-only projection — Execution seam (§3), не реализованы
  здесь; end-to-end replay терминала из RunState не доказан.
- Семантический progress/wait/final поверх projection — после seam.

**Статус потребителя (2026-12-20).** Execution реализовал K-7 projection v1
(`core/run_state_projection.py`, `TaskRunStore.interaction_projection`), и
Interaction подключил первого серверного потребителя §3.2:
`GET /ui/api/sessions/{session_id}/runs/{run_id}/projection` (scope только из
доверенного principal и проверенной сессии пути; чужое/отсутствующее — один
typed 404 без oracle; bounded transitions курсором `after`/`limit`; opaque
revision; waiting/last_approval/outcome; процессы — честный `unknown`;
corrupt — typed 409 без эха). Контракт приватности (DOT P3 по #556):
ссылки в projection непрозрачны, путей и секретов нет, но `run.goal` —
свободный приватный пользовательский контент владельца сессии, а не
безопасная для логов метка: поле возвращается дословно только
проверенному владельцу, ответ `no-store`, goal не логируется и не
эхоится в отказах; будущий UI/Android обязан обращаться с ним как с
приватным контентом. Delivery ID §3.1 в projection нет: end-to-end
replay терминала из RunState по delivery ID и UI-отображение projection
остаются открытыми.

## 5. Проверено / не подтверждено

Проверено тестами этого PR: overflow/must-deliver, идемпотентный append,
replay/live дедуп и порядок replay→snapshot, coalescing-барьер, decision
clear, lane payload, клиентский дедуп append и подавление stale delta.
Не подтверждено: replay терминала из RunState (нет projection), поведение
при истечении event buffer без resync-чтения сообщений (клиентский resync
перезагружает сообщения, но delivery ID для дедупа финала из RunState нет).

## 6. Артефакты: identity/version/retention (Interaction-срез, claim v2)

До этого среза артефакт финала жил только в HTTP-ответе отправившей
вкладке: второй открытый таб не получал его до reload/resync, append не
был идемпотентен (дубль id в памяти/SQLite, download и клиент брали
первый — устаревший), version/digest не существовало, retention не был
ограничен, а export/import сессий артефакты терял молча.

Контракт (`server/artifact_records.py`, клиентское зеркало в
`ui/src/app/session-payload.ts`):

- Identity — стабильный `id`; `version` монотонна внутри id (hub
  присваивает следующую при новом контенте под тем же id и равной
  version, supplied higher version принимается); `content_digest` —
  sha256 доставляемого payload, всегда пересчитывается сервером,
  supplied digest не доверяется.
- Append идемпотентен по id+digest: повторная доставка того же финала
  возвращает сохранённую запись и не публикует второе событие; stale
  replay с меньшей version и другим контентом артефакт не откатывает.
  Persist-failure откатывает in-memory состояние, retry реально
  сохраняет и публикует.
- `artifact.append` и `artifacts.removed` — must-deliver SSE (тот же
  класс, что `message.append`): второй таб применяет финал ровно один
  раз по id+version+digest без reload; overflow вытесняет progress или
  уходит в resync, а не теряет финал молча. Клиент буферизует artifact
  события на границе snapshot-load тем же механизмом, что сообщения:
  stale snapshot не затирает живой финал, replay после snapshot
  идемпотентен.
- Retention: новейшие 100 артефактов на сессию; trim публикуется
  `artifacts.removed` с id, клиент удаляет их из списка. Это bound по
  количеству; размер контента одного артефакта ограничен производящим
  ответом/import payload, отдельного artifact cap нет.
- Одна нормализация на всех ingress: builder, hub append, SQLite
  restore, session export/import, клиентский snapshot parse/merge —
  уникальные id (highest version), whitelist полей, retention. Legacy
  записи без version/digest принимаются как version 1 с пересчитанным
  digest; записи без id/kind=output/content отбрасываются.

Не закрыто этим срезом: delivery ID и K-7 projection (§3, Execution
seam) и семантический progress/wait/final поверх projection.

Граница гарантии (DOT P2 на #377, закрыта tombstone-срезом):
вытесненный retention'ом id оставляет bounded tombstone (новейшие 500
id+version+digest на сессию; SQLite schema v3, export/import, legacy
payload без поля читается как «tombstone нет»). Повторная доставка
вытесненного артефакта той же/старой version подавляется: не
воскресает, живые не вытесняет, события нет. Новое содержимое того же
id — та же merge-семантика, что у живого артефакта (equal version +
другой digest принимается следующей version, higher version — как
есть) и снимает tombstone. За пределами tombstone-окна id забыт
честно: повторная доставка снова сохранится как новая. Клиентский
snapshot tombstone не несёт, parse/merge клиента не меняется. Idempotent replay `chat/send` не возвращает
сохранённый список артефактов: список и `display` освежаются из текущей
проекции hub, поэтому replay не стирает новый финал и не воскрешает
вытесненный; сам результат старого запроса (сообщения, decision, trace)
повторяется без изменений.
