# Доставка результатов: seam-требование Interaction к Execution

**Baseline:** `4e120eee` (origin/main на момент среза)
**Двигатель / worktree:** Interaction / `Slavikai-delivery`, ветка `pr-interaction-result-delivery`
**Зависимости:** контракт K-7 (RunState/checkpoint) в `docs/team/ENGINES.md`;
опись существующего RunState — `docs/refinement/execution-runstate-seam.md`
(предложение Execution, не согласованный интерфейс).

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

## 3. Seam-требование к Execution (ждёт реализации Execution/TD)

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
- opaque revision: маркер свежести снимка (версии/digest вошедших записей;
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
- Identity/version/retention системных артефактов — отдельный срез.
- Семантический progress/wait/final поверх projection — после seam.

## 5. Проверено / не подтверждено

Проверено тестами этого PR: overflow/must-deliver, идемпотентный append,
replay/live дедуп и порядок replay→snapshot, coalescing-барьер, decision
clear, lane payload, клиентский дедуп append и подавление stale delta.
Не подтверждено: replay терминала из RunState (нет projection), поведение
при истечении event buffer без resync-чтения сообщений (клиентский resync
перезагружает сообщения, но delivery ID для дедупа финала из RunState нет).
