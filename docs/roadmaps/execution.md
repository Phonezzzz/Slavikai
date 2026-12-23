# Roadmap — Execution Engine

**Владелец:** разработчик, назначенный на Execution Engine (решение Owner).
**Миссия и пути:** [`docs/team/ENGINES.md`](../team/ENGINES.md) §1.
Сверено с `2d66ec9c`. Датированные срезы показывают границы доказательства.

## Что уже работает

- Канонический контракт Run → AgentToolLoop → ToolGateway → executor → observation →
  postcondition → outcome (E01, merged).
- ToolGateway как единственная production-точка исполнения, approvals и workspace binding.
- Durable TaskRunStore, scoped admission/transition log, ограниченное продолжение после
  restart с CAS, persisted outcome.
- Canonical workspace FS (E04-T02, PR #234) и квалифицированный Python/узкий командный
  verifier через rootless backend.

## Что осталось

### E04-T03 — полный qualified process backend

**Факт.** Pre-launch срез влит (PR #266). Объявленный набор срезов S1–S6 закрыт не полностью:
S1–S4 и S6 подтверждены на merge SHA `c036a09`, S5 в main был открыт. Срез S5 (qualified
generic process backend) реализован в текущем PR ветки
`pr-execution-e04-t03-s5-rootless-podman`: `core/workspace_process_execution.py` +
`core/rootless_podman.py` (`QualifiedProcessProfile` с закрытым точным argv allowlist,
rel. cwd внутри stage, timeout/output bounds, один контейнер и уникальный `process_id` на
запуск, `ProcessHandle`/engine identity, реальный engine STOP с подтверждением, без shell и
без расширения verifier-профиля); claim `runtime.execution.workspace_process_execution` —
`partial`. Generic sandbox commands и все process consumers по-прежнему не квалифицированы:
durable registry/poll/log/stop API, квоты, reconciliation и run binding — E04-T05; публикация
staged результата и model-facing проводка — T05/T06; live E2E opt-in
(`SLAVIK_RUN_QUALIFIED_PROCESS_E2E=1`) и без подтверждённого прогона не заявляется. Обязательство
DOT по #413 (OS-level отказ и broker/STOP штатного host-bridge демона) — Interaction/E03-T11,
остаётся открытым и этим срезом не закрывается.

**Приёмка.** Каждый объявленный срез подтверждён на своём merge SHA; generic process path
квалифицирован либо явно исключён с записанным ограничением; отсутствие backend — явная
ошибка эффекта, а не молчаливый успех.

**Пакет.** `docs/refinement/E04-T03.md`.

### E04-T04 — tool qualification (health → model tool list)

**Факт.** Список модели теперь следует доказанному health backend'а, а не только флагам
реестра. Влито:

- PR #324 (`main` `6bc48334`): типизированный факт `available | unavailable | unknown`;
  публикует только `available`; `workspace_run` скрыт без доказанного backend'а
  (profile + живой staging helper); `workspace_terminal_run` не `model_exposed`; прямой
  вызов при неподтверждённом backend остаётся fail-closed; список переквалифицируется при
  resume, при известной runtime-потере и не сужает allowlist текущего batch; Chat resume
  идёт через Chat-каталог (`chat_exposed`).
- PR #325 (`main` `1e913e39`): active/retained stage principal'а (`RootlessStagePool.
  principal_blocked`, тот же критерий, что `prepare`) скрывает `workspace_run` при зелёном
  общем health; тесты по трём finding'ам DOT P2 (retained, две последовательные паузы,
  восстановленный batch).

Снимок списка определяет видимость и причину скрытия за один проход
(`bec52c37`). При resume используются причины своего batch (`f4fcc45d`).
Desktop перечитывает список после доказанной потери backend (`5cb9f3fc`).
Отказ из снимка сам по себе не доказывает новую потерю (`42e89d04`).

**Компонентная проверка публикации и отказа backend'а — не приёмка вызова.**
`tests/test_tool_qualification_integration.py` вызывает `RunCodeTool.handle` напрямую, не через
Gateway, и на одном управляемом backend'е показывает: успешный вызов → потеря health даёт
backend'у отказ до запуска, точный `reason_code` и `execution_started=False` → успешный вызов
после восстановления. Отдельно: один staging-факт делает недоступным и command-verifier.
Это компонентная проверка, а не dispatch зарегистрированного инструмента и не E2E на реальном
engine.

**E2E-приёмка на реальном engine — под флагом, по умолчанию не выполняется.**
`tests/test_tool_qualification_e2e.py` снимает ограничение компонентной проверки: зарегистрированный
`workspace_run` идёт через `ToolGateway` в реальный `ContainerComputerBackend` на rootless Podman,
исполняет временный скрипт, затем реально теряет staging helper (`RootlessStagePool.close`) и
получает отказ до запуска, затем исполняет снова на свежем пуле. Флаг
`SLAVIK_RUN_QUALIFIED_EXECUTION_E2E=1`, без него тест skip: поведение и покрытие обычного
`make check` не меняются. Что даёт флаг, когда среда появится: доказательство, что публикация
списка и dispatch читают один факт движка и что после реальной потери отказ приходит без запуска
процесса. Каждый прогон получает свой runtime state root (`tests/qualified_e2e_state.py`) и сам тянет
pinned digest'ы в свой store: квалифицированный профиль фиксирует `graphRoot`/`runRoot` на state
root, поэтому общий каталог означал бы общий store контейнеров и cleanup одного прогона мог
остановить чужой. Cleanup удаляет только контейнеры своего root'а (DOT finding на #329). Общий
каталог (`SLAVIK_VERIFIER_E2E_STATE`) держит только корни прогонов.

Непроверенным без квалифицированной среды остаётся сама приёмка: реальный helper,
реальный движок и реальный отказ в `prepare`.

**Остаток.** generic process backend зависит от квалификации E04-T03.

**Пакет.** `docs/refinement/E04-T04.md`.

### E04-T05 — long-running process registry

**Дополнительная приёмка (target).** После рестарта проверить ссылку на дерево и его поколение. Потеря связи сохраняет unconfirmed и слот.

**Факт.** В ветке `pr-execution-e04-t05-process-registry` — первый срез:
`core/workspace_process_registry.py` и `tests/test_workspace_process_registry.py`.
Есть отдельный durable SQLite-реестр с неизменяемым `process_id` на запуск,
binding'ом principal/run/workspace/revision, `argv_sha256` без сырого argv,
identity (PID/start ticks/cgroup, вторичный `container_id`), состояниями
`starting|running|exited|killed|timed_out|lost|unknown`, `poll`/`log` с byte
offsets/`retained_from`/EOF/bounded output, идемпотентным подтверждённым
`kill`, квотой (4 активных/32 записи/600 s) и fail-closed restart-семантикой:
`starting` без identity и identity mismatch/исчезнувший PID дают `lost`,
потеря связи — `unknown` со слотом, недоступный backend — typed отказ, никогда
не `running`; смена backend.name переводит `running` и `unknown` в `lost`
(`process_backend_mismatch`) с освобождением слота без вызова backend. Файл
SQLite открывается symlink-safe (`O_NOFOLLOW`, `0600`, проверка `0o077`) при
каждом открытии и повторном подключении к существующей базе; durable in-flight
маркер попытки в SQLite (`process_spawn_attempts` с lease/heartbeat) виден всем
экземплярам на той же базе и защищает активный `launch()` от ложного `lost`
при concurrent reconcile/poll; истечение аренды и прерывание spawn
(`KeyboardInterrupt`/`SystemExit`) переводят `starting` в `unknown` с занятым
слотом и сохранённым маркером, а не в `lost` по таймеру; вытесненная запись при
подтверждении identity сохраняется как `unknown` со слотом; `unknown`
разрешается через `reconcile(caller)`/повторный `kill()` только по
подтверждению backend (без identity слот после истечения аренды/прерывания
удерживается); `ProcessBackendUnavailable` из `backend.kill()` переводит запись
в `unknown` (`process_kill_backend_unavailable`) с сохранением `kill_requested`
и слота; `reconcile(caller)` ограничен парой `(principal_id, run_id)`; backend
вызовы не держат SQLite lock.

**Второй срез (ветка `pr-execution-e04-t05-process-tools`, база `1349d347`).**
`core/workspace_process_service.py` (`WorkspaceProcessService`,
`stop_workspace_processes`), `tools/workspace_process_tools.py`
(`workspace_poll`/`workspace_log`/`workspace_kill`), detached-режим
`workspace_run` (возврат стабильного `process_id` без PID/identity),
`TaskRunStore.record_process_reference` (`RunProcessRef` в durable `processes`
без дублирования authority реестра), bounded-бюджет `max_bytes≤2048` /
ответ ≤32768 байт, STOP-адаптер общего `UnifiedStop` (CONFIRMED только при
подтверждённом kill, иначе UNCONFIRMED с evidence) и trusted capture для всех
четырёх инструментов через `ToolRequest.capture`. Тесты:
`tests/test_workspace_process_tools.py`. Статус E04-T05 остаётся `partial`.

**Третий срез (ветка `pr-execution-e04-t05-registry-wiring`, база `755cdb10`).**
`create_app` создаёт один `WorkspaceProcessRegistry` в композиционном корне и
передаёт его с `run_stop_store` в scoped `Agent`; `RunStopCaller` получает
store и реестр через швы приложения и выполняет `stop_workspace_processes` в
рабочем потоке (дублирующий durable fence, только свои процессы пары
principal/run). Production backend по умолчанию — честно недоступный
`UnavailableWorkspaceProcessBackend`: реестр есть, в списке модели инструменты
скрыты как `UNAVAILABLE`, а прямой вызов handler'а даёт `process_unavailable`,
не `workspace_process_registry_unavailable`; статический Agent без реестра
сохраняет `workspace_process_registry_unavailable`. `covers` перечисляет
области исхода (`host_bridge_processes` и/или `workspace_processes`); полный
пустой census workspace-процессов не делает подтверждённый STOP
`unconfirmed`, неподтверждённая цель или нечитаемый census — остаются
`unconfirmed`. Тесты: `tests/test_workspace_process_tools.py`. Статус E04-T05
остаётся `partial`.

**Четвёртый срез (ветка `pr-execution-e04-t05-podman-backend`, база `9d48c22a`).**
`core/workspace_podman_process_backend.py` — реальный backend за швом
`WorkspaceProcessBackend` поверх квалифицированного rootless Podman из
E04-T03: spawn `python3 <script>` в контейнере `slavikai-workspace-<process_id>`
с тем же confinement и `k8s-file` `max-size` (ротация лога на engine),
identity container id/PID/start ticks/cgroup scope `libpod-<id>.scope`,
probe/kill с ownership- и identity-проверкой до сигнала (mismatch → `lost`,
fail-closed), идемпотентный подтверждённый kill (неподтверждённый остаётся
`unknown`), bounded spool логов после terminal, честный `census_complete` через
реестр. Backend присутствует в `core/` и по умолчанию неактивен: HTTP-композиция
(`server/http/app.py`) в этот PR не входит и остаётся на
`UnavailableWorkspaceProcessBackend`. Регистрацию backend в HTTP-композиции делает
Interaction (Muse 1) отдельным PR от свежего main. Тесты:
`tests/test_workspace_podman_process_backend.py` (unit с fake podman CLI +
opt-in live E2E `SLAVIK_RUN_WORKSPACE_PROCESS_E2E=1`). Live E2E выполнен на
rootless Podman 5.7.0: spawn → poll → log → kill → повторный kill → пустой
census. Статус E04-T05 остаётся `partial`.

**Пятый срез (ветка `pr-execution-e04-t05-s5`, база `37240b05`).**
`core/workspace_process_staging.py` — приватный durable ledger
`process_id ↔ slot/operation_root/container_id`; запись пишется до старта
контейнера и снимается только после подтверждённого удаления контейнера и
освобождения stage. `RootlessStagePool.prepare` исключает слоты,
удерживаемые ledger; `RootlessPodmanWorkspaceProcessBackend.reconcile_staging`/
`reap_orphans` восстанавливают связь по реестру (`maintenance_records`,
только доверенное обслуживание), container id и label/имени
`slavikai.process.id`, проверяют identity (PID/start ticks/cgroup): живой
контейнер `adopted` без освобождения слота и без повторного захвата,
недоказуемая identity — `unconfirmed` со удержанием слота (реестр `lost`/
`unknown`, не `running`), отсутствие записи реестра или чужой `backend` —
fail-closed `unconfirmed` без `stop`/`rm`; брошенный `slavikai-workspace-*`
(терминальная запись своего backend) удаляется только после подтверждённого
`rm` (`remove_process_container` проверяет отсутствие контейнера, ошибка
запроса существования — не «нет контейнера»), неподтверждённый `rm` слот
удерживает, stage освобождается по operation-каталогу из mount и только при
подтверждённом `release_reconciled`, недоступный Podman даёт `degraded=true`
без освобождения слотов. Тесты: `tests/test_workspace_podman_process_backend.py`
— 11 unit с fake podman CLI (живой рестарт-adoption, reaper и повторная
очистка, identity mismatch, unavailable, живой владелец без ledger/реестра,
чужой экземпляр backend, `release_reconciled` = False, ошибка exists, сбой
inspect без дубля, чужой backend, orphan без ledger) плюс opt-in live E2E
`test_live_rootless_podman_staging_reconcile_and_orphan_reap` (выполнен на
rootless Podman 5.7.0: adoption живого контейнера, удержание `slot-0`, `slot-1`
для другого principal, подтверждённый kill/reap).
Статус E04-T05 остаётся `partial`.

**Follow-up срез (ветка `pr-execution-e04-t05-leftovers`, база `59c845f6`).**
Закрыты остатки review #625 и #636 без изменения `server/http/app.py`:
`log_tail` считает прирост от удержанного bounded-хвоста и fingerprint
прошлого окна, поэтому повторный вызов без нового вывода идемпотентен
(`total_bytes`/`retained_from` не растут), а engine-ротация сверх удержанного
хвоста остаётся эвристикой; отсутствие пригодного снимка лога не считается
подтверждённым пустым окном и не двигает offsets/хвост; конкурентные
`poll`/`log`/spool сериализуют read-modify-write состояния и хвоста процесса
общим advisory flock; ошибка движка в `container exists` уже даёт
`unknown` (проверено тестом, без правки кода); `probe`/`kill` при
подтверждённом `container_missing` освобождают staging-слот штатным путём и
снимают ledger-запись, сохраняя исход `lost`; ledger делает fsync каталога,
сбой unlink и stale-запись снимаются в reconcile при подтверждённом
отсутствии контейнера и отсутствии allocation в pool
(`RootlessStagePool.has_allocation`), финальный `get` не бросает наружу;
добавлены unit-тесты на реальный `RootlessStagePool` (`excluded_slots`,
host→view в `release_reconciled`), повторный `log_tail`, stale ledger и
поведение при неизвестном исходе. Claim `runtime.execution.workspace_process_registry`
поднят до v10 (`partial`) и сужен до проверенного. Статус E04-T05 остаётся
`partial`.

**Остаток.** Полный рестарт процесса сервера с новым staging helper/pool:
`RootlessStagePool` по E04-T03 fail-closed отказывает в reuse при
сохранённых mounts, reconciliation самого pool не выполнен и live не
проверялся. Фонового таймера/daemon и timeout-reaper по расписанию нет
(`reconcile_staging`/`reap_orphans` вызывает доверенный вызывающий). HTTP-
регистрация backend и STOP-fence — зона Interaction (server/http/app.py,
ToolGateway не менялись). Полная приёмка E04-T05 не выполнена. Осознанно не
исправлены: spool-лог при недоступном движке, отсутствие нижней границы
`max_log_bytes`, `lost` по identity mismatch не удаляет контейнер без вызова
`reap_orphans`, оборванная последняя запись conmon при чтении во время записи
принимается как полная; эвристика `_appended_bytes`/`_log_growth` при
ротации, вытеснившей весь удержанный хвост, считает весь текущий window
приростом. P3 из отчёта независимого review не исправлены в этом PR и
остаются остатком: stage в состоянии `unknown` не освобождает слот;
часть тестов использует мягкий/записывающий fake pool вместо полного
отказного `RootlessStagePool`; `RootlessStagePool.has_allocation` не
различает чужой путь и отсутствие allocation; `_log_growth` при окне той же
длины, но с изменённым содержимым/ротацией опирается на line-overlap
эвристику; формулировка claim v10 остаётся описательной и не доказывает все
пути (статус `partial`). Backend в `core/`, в HTTP-композицию не подключён.

**Пакет.** `docs/refinement/E04-T05.md`.

### E04-T06 — real workspace E2E

**Дополнительная приёмка (target).** Index, download и tools читают одну ревизию. При смене корня нет публикации.

**Факт.** В программе есть, отдельного пакета нет. Проверяет реальный workspace-путь целиком,
а не только unit-механизмы.

### E05-T02 — effect binding за пределами принятого среза

**Факт.** PR #211 принят как частичный срез; остальной объём (привязка эффекта к
postcondition за пределами принятого случая) не закрыт. Отдельного пакета нет: объём
уточняется перед стартом по коду и claims.

### E05-T04 — durable run state после принятия T02/T03

**Дополнительная приёмка (target).** §9-P6, STOP, usage с cache и ссылки на журнал переживают рестарт. Проверить чтение v1 и отказ на повреждении.

**Факт.** Сохранение и чтение после рестарта без выполнения эффектов есть в main.
**K-7, чтение v1** ([контракт §6](../refinement/execution-runstate-seam.md#6-контракт-k-7)).
Execution вызывает `TaskRunStore.interaction_projection` или `intelligence_projection`
с доверенным `RunScope` и идентификатором Run. Потребитель получает только неизменяемый
результат. Каждое чтение в одной транзакции проверяет историю, последние записи
RunState, привязку и digest submission. Цель берётся из паузы v2, при отсутствии —
из принятой задачи. Приватный текст цели нельзя писать в лог. Ссылки на последние
256 операций и наблюдения привязаны к Run и попытке, усечение явно отмечено.
Перед зависимым действием снимок запрашивают заново. Сравнивают `run.revision`
в том же scope, включая случай неизменной версии жизненного цикла.

- Interaction видит текущее ожидание отдельно от последнего факта approval, итог,
  disposition и до 50 переходов. Для следующей страницы передать `next_cursor`
  как `after_version` и сверить ревизию. При её смене начать чтение заново.
  Статус по ссылке процесса остаётся `unknown` до появления фактов реестра.
- Intelligence видит ограничения и ревизию policy, бюджет и известный расход
  на момент паузы, последние сохранённые факты approval, типы условий, безопасные
  параметры и ссылки на точные критерии. Аргументы, содержимое, сырые хеши,
  полномочия и недоверенный отчёт производителя не передаются.

Проверки — `tests/test_run_state_projection.py`. Claim
`runtime.execution.run_state_projection` остаётся partial. Подключение потребителей,
checkpoint, полный usage с cache, фактическое состояние процессов и resume остаются
за пределами чтения v1.

**Приёмка §9.**

- §9-N3 — **закрыт** PR #308 (main `85726e34`): запись хранит безопасную проекцию
  (`criterion_sha256` + закреплённая `CANONICAL_CHECK_VERSION`), неканонический `argv` и
  ожидаемое содержимое файлов в запись не попадают, а неразбираемая запись даёт явный отказ
  до claim (`resume_postconditions_unavailable`), а не повторный эффект.
- §9-P6 — ссылки на процессы: E04-T05 должен поставлять `process_id`, но §9 требует хранения и
  чтения ссылок после рестарта; ссылка на E04-T05 этот критерий не снимает.

**Владелец остатка.** Execution. Остальные критерии §9 подтверждены на `71a91ede` по коду
и тестам (`tests/test_run_state_*.py`, `tests/test_task_run_storage.py`).

**Пакет.** `docs/refinement/E05-T04.md`.

### E05-T03 — проверка закрытия Desktop

**Факт.** Срез `pr-e05-t03-desktop-channel-not-applicable` влит (`main` `71a91ede`).
Подтверждённый finding DOT P2 (холодный `close` давал ложный `PASSED`) закрыт: tool сообщает
state-факт `already_closed`/`changed` и ставит `verified` только при реальном закрытии;
verifier не считает подтверждённый no-effect проверенным изменением, а канал из одних
no-effect вызовов возвращает «неприменимо» вместо `PASSED`. Остатка по этому finding нет.

**Приёмка.** «Уже закрыто» представлено как подтверждённое отсутствие эффекта, а не как
изменение; ложный `PASSED` невозможен; регрессионный тест на холодную сессию; тёплый `close`
остаётся изменяющей операцией с проверкой отмены до эффекта.

**Владение.** Семантика verifier — Execution. Файл инструмента — Interaction: правка
согласуется как seam, а не переписывается целиком.

**Пакет.** `docs/refinement/E05-T03.md`.

### E05-T05 — restart/resume: остаток
**Остаток K-7/K-9/K-13 по [Foundation](README.md#foundation-first), `dad235f1`.**
Сохранить ограниченную запись checkpoint контекста либо ссылку с привязкой
к Run, субъекту, ревизиям и версии. Проверить целостность и актуальность до
восстановления. Передать защищённые обязательства из состояния Run без
восстановления разрешений из текста. Проверить сбой до/после эффекта и до
подтверждения доставки, повторное подключение, STOP и отзыв. При неизвестном
результате сверить эффект до повтора. Сводка в UI не заменяет это состояние.

Сохранить подтверждённую разбивку usage маршрута через loop, Auto и resume.
В `ModelUsageSummary.with_reported` остаются три суммы, в записи continuation
шесть счётчиков без кэша. Контрольный вызов с input 1000, cache read 800 и
подтверждённым subset должен сохранять fresh 200 до и после восстановления.
Проверить также stream, неизвестную семантику, пропуск usage, смену маршрута,
повтор события и старые записи. Не менять существующий контроль общего расхода.


**Дополнительная приёмка (target).** Авария после отправки до записи ответа и две попытки resume дают один внешний эффект или блокировку до сверки.

**Факт.** Scoped restart slice влит (PR #272). Остаток — полный restart/resume по контракту
K-7: snapshot, продолжение вместо перезапуска, отсутствие повторов non-idempotent действий.
Критерий «crash → resume без дублей» merge среза не закрывает. Привязка `approve_once` к
точному subject и версии паузы — не T05, а T06 (см. ниже).

**Реализовано частично (E05-T05, DOT P2 §5.2).** `RunProcessRef` получил optional
`handle_id`/`generation` (старые 3-полевые payload совместимы; pair обязательна вместе,
generation ≥ 1). Schema `TaskRunStore` v11 добавляет отдельный `run_target_settlements`
(PK `(handle_id, generation)`) с действиями restore/terminate и разрешениями
restored/unconfirmed/terminated_confirmed, обязательным evidence для подтверждения
завершения и immutable/монотонными триггерами, а также append-only историю
`run_target_reconciliations`. Историческая запись `restored` сохраняется и доступна, но
не разрешает resume сама по себе: gate требует актуальный результат последней сверки
(`restored`) либо финальный `terminated_confirmed`. Авторитетный источник владельца цели —
только durable `processes`-запись RunState: handle восстанавливается лишь при точном
совпадении `(handle_id, generation)` с durable binding; broker-reported
principal/session/run игнорируются для ownership; конфликт с RunState и durable binding
без живого handle терминируются; malformed/duplicate/unknown поля и дубликат ключа дают
typed отказы. Reconciliation не пишет и не снимает STOP fence. `run_targets_reconciled`
требует финальный settlement на каждый durable ref с handle binding и отсутствие
unconfirmed для run; гейт встроен в claim pause и live/restart resume
(`resume_targets_unreconciled`). Тесты: `tests/test_run_state_restart_targets.py`.
**Остаток:** проводка worker/broker readiness (`unresolved_target_settlements()` уже
доступен, но worker до ready не гейтится) и реального broker-процесса/Interaction
остаётся вне среза; полный K-7 «crash → resume без дублей» для всех целей и внешних
эффектов не заявлен.

**Follow-up P2 (совместимость чтения continuation usage).** Историческая запись
`RunContinuationState.model_usage` с `total < prompt + completion` (провайдерский
usage до f4a03118, когда `parse_reported_usage` ещё не отбрасывал такой total)
читается без отказа continuation: `from_payload` консервативно поднимает total до
`prompt + completion`, типы/длина/неотрицательность проверяются строго, новые записи
и новый `LLMUsage` сохраняют инвариант `total >= prompt + completion`. Тесты:
`tests/test_run_state_usage_compat.py`.

**Пакет.** `docs/refinement/E05-T05.md`.

### E05-T06 — approval recovery: привязка решения к субъекту, версии и полномочиям

**Дополнительная приёмка (target).** При смене прав, binding или версии паузы старое approve_once не исполняется.

**Остаток приёмки.** Требуется привязка решения к точному субъекту (principal, run,
операция и hash аргументов), версии паузы и полномочиям, которые перепроверяются после
рестарта, включая срок и одноразовость consumption. Канон —
`docs/architecture/TASK_RUN_LIFECYCLE_CONTRACT.md` §19; объём —
`docs/refinement/E05-T06.md` §1.

**Открыто вне T06.** Неизвестный эффект и retention не входят в T06 и не являются его
приёмкой: сверка неизвестного эффекта и полный file effects accounting — остаток E05,
владелец Execution. Границы хранения см. в принятых решениях.

**Пакет.** `docs/refinement/E05-T06.md`.

**Реализовано частично (E05-T06).** В `TaskRunStore` schema v9 добавлена таблица
`run_approval_grants`: одна авторитетная строка на паузу, привязанная к
principal/session, run attempt, `call_id`, digest субъекта и аргументов, версии
continuation, policy hash и required categories, с `issued_at`/`expires_at`,
revocation и consumption. Writer паузы одной транзакцией пишет continuation, pending approval и grant;
если запись grant не проходит, возобновляемой паузы не остаётся. Live и restart
resume передают expectation из проверенной записи и атомарно погашают grant вместе
с claim и переходом `RECOVERY_REQUIRED → RUNNING`. Истёкший, отозванный, уже
погашенный или несовпавший grant даёт typed `ApprovalGrantRefusedError` до
эффекта; state/версия/история не меняются. Новая пауза отзывает прежние
невыполненные grants. TTL — 15 минут, отдельно от TTL decision packet.
Тесты: `tests/test_approval_grants.py` (истечение, повторное использование,
устаревшая версия паузы, рестарт между подтверждением и исполнением, подмена
субъекта/аргументов, revocation), `tests/ui_api/test_run_state_http_restart.py`.

**Follow-up P3 (cancel/reject/Agent.close).** Прямой `AutoPresetRunner.cancel`
идёт строгим путём: `revoke_approval_grant` в одной `BEGIN IMMEDIATE` транзакции
проверяет последнюю ревизию паузы и отзывает grant только для unclaimed паузы.
Cancel отзывает grant до записи rejected approval и terminal outcome, поэтому при
гонке claim/cancel либо отмена выигрывает и пишет своё завершение, либо claim
выигрывает и cancel возвращает `status=already_claimed` /
`error_code=resume_already_claimed`, удаляя локальный pause state и не меняя durable
approval/outcome. Ошибки `revoke_approval_grant` и `record_approvals` поднимают
`ApprovalRejectionRefused` (в HTTP reject — 409 `approval_rejection_failed`), не
проглатываются и не возвращают `cancelled` с активным grant; пауза остаётся для
повтора. Для уже claimed паузы grant погашен атомарно: `cancel` очищает устаревший
локальный state, не пишет durable `TERMINAL/CANCELLED`; завершение активного Run
остаётся за штатным STOP-путём. HTTP reject идёт тем же revoke-first порядком:
гонка с claim не пишет rejected-факт, а отказ возвращается как 409
`approval_rejection_failed` с `details.reason_code=resume_already_claimed`,
включая повтор после 409 и путь без загруженного Agent.
`Agent.close()` сохраняет pending approval и grant (`revoke_grant=False`) без
durable outcome для restart-resume; проверка закрывает сохранение, отсутствие
outcome и однократное consume после рестарта. Тесты: `tests/test_approval_grants.py`,
`tests/ui_api/test_run_state_http_restart.py`.

**Остаток target.** Decision/resume payload ещё не несёт ссылку на grant и
показанную версию паузы; Interaction должен передать их в resume, а не выводить
из последней записи. Поэтому выбор конкретного grant по `decision_id` и
end-to-end доказ «показано N — применено N» остаются за границей среза. Ask/Desktop
restart по-прежнему вне T06 (решение §12 п.6); неизвестный эффект и сверка
результата — остаток E05.

### E05-T07 — unified STOP

**Дополнительная приёмка (target).** STOP во время Auto, backoff и pending spawn закрывает все новые допуски. Доказательство завершения проверяется по каждому target.

**Реализовано частично.** В #362 отмена привязана к генерации и вызывает
`host.process.stop` для процессов моста. E06 доставляет факт в UI и различает
подтверждённую отмену плана и неизвестный исход. См. [границы STOP](../refinement/interaction-stop-ttl-seam.md).

**Срез 1 (#393, #397).** Семантика K-12 в Execution:
`TaskRunStore` v8 хранит durable STOP-запись по `(principal_id, run_id, target)`
с состоянием `unconfirmed|confirmed`, bounded evidence, зафиксированным при STOP
набором ожидаемых целей (`expected_targets`) и bounded per-run capacity на записи
целей (`RunStopCapacityError`, без вытеснения живого риска); запись переживает рестарт.
`core/run_state_stop.py` (`UnifiedStop`) даёт typed результат по каждому target:
census ожидаемых целей задаётся только явным `expected_targets` от авторитетного
состояния Run и никогда не выводится из присланных отчётов; без census STOP
всегда даёт `stopped: false` + `unconfirmed` независимо от отчётов, но всё равно
ставит необратимый dispatch-запрет. Без доказательства или при частичной записи
ожидаемых целей — `stopped: false` + `unconfirmed`; settlement = все цели
зафиксированного census подтверждены; повторный STOP идемпотентен для того же
census, а census, противоречащий зафиксированному, даёт типизированный
`RunStopCensusConflictError` (`run_stop_census_conflict`) и не возвращает прежний
успех. Подтверждённое доказательство не перезаписывается, чужой principal не
может остановить, подтвердить или прочитать чужой run.
`ToolGateway` проверяет fence до каждого вызова и retry для всех инструментов и
отказывает типизированно (`run_stop_fence_active`; scope-missing и
store-unavailable — fail-closed). Запрет dispatch необратим: он ставится при любом
STOP (включая `unconfirmed`) и сохраняется после settlement; settlement лишь
подтверждает завершение целей. Маркер fence записывается до записей целей, поэтому
переполнение ёмкости оставляет admission закрытым и после рестарта. Покрытие:
`tests/test_run_state_stop.py`.
Claim — `runtime.execution.unified_stop_fence` (partial).

**Срез 2 — типизированный итог STOP уровня Run.** `UnifiedStop.stop` и
`UnifiedStop.status` возвращают один `RunStopResult`. Поле `target_outcomes`
покрывает каждую ожидаемую цель, включая цели без записи. Только подтверждённая
запись с доказательством даёт `settled`, иначе исход цели — `unconfirmed`.
В `targets` остаются только реальные записи. Итог Run (`outcome`) — `settled`
только для непустого зафиксированного списка, если подтверждены **все** цели.
При неизвестном списке или неполном подтверждении — `unconfirmed`. До запроса
STOP итог отсутствует (`null`, `not_requested`). Повтор и чтение после рестарта
используют те же факты. Вычисление итога не записывает цели и не снимает запрет
dispatch. Проверки — `tests/test_run_state_stop.py`.

**Осталось target / wiring Interaction.** Серверный cancel и адаптеры целей
(host bridge process/desktop, browser) ещё не вызывают `UnifiedStop.stop` с
реальным evidence по каждому target, явным полным census из авторитетного
состояния Run и единым `run_id`
(`task_run_id` для admitted run). Для non-captured Desktop-пути Interaction
должен установить `agent._run_stop_store` (seam уже есть в `_build_tool_gateway`);
для Auto-пути хранилище и `task_run_id` берутся из `CaptureBinding`. До этого
wiring'а production-путь STOP не заявляет подтверждённый settlement по всем целям:
durable fence и ToolGateway-запрет работают только для подключённого
хранилища/скоупа. Автоматического стартового сканирования и re-probe по таймеру
нет (только чтение при dispatch и повторный STOP). Execution отвечает за семантику,
Interaction за подключение целей.

### E03-T10 — STOP/TTL и остаток приёмки (запись — Interaction)

**Факт.** PR #213 влит в `main` как `55b0d1b` (2026-12-10 21:20 UTC); приёмка не подтверждена.
Действующая запись о тикете, его приёмке, аудите и открытых блокерах — `interaction.md`,
E03-T10. Здесь только часть контракта, которая касается Execution.

**Контракт STOP/TTL.** `stopped: true` допускается только при доказанном завершении дерева. TTL не подтверждает завершение. Первоначальное наблюдение на `55b0d1b`, реализация, выбранное значение TTL и остаток среза S приведены в [Interaction](interaction.md), E03-T10. Execution отвечает за сквозную семантику E05-T07 и устойчивость после рестарта.

### Поддержание контракта E01

Outcome, disposition и verification-матрица уже в `main`. Изменение семантики RunOutcome —
только вместе с тестом и обновлением `docs/runtime_contract_claims.json`.

## Зависимости и порядок

Порядок — намеренный, не очередь. Разработчик выбирает следующий элемент сам.

1. E04-T03 S5 и доказательство квалификации T04 → T05 → сквозная проверка T06.
2. E05-T06 и T05 реализуют K-7 и решения §12 своих пакетов.
3. E05-T07 реализует оставшиеся гарантии K-12.

Seam'ы, которые нужны другим двигателям (заказчик формулирует, Execution реализует):

- точка вызова компакции в `core/tool_loop.py` — заказчик Intelligence;
  transform-seam `transform_generation_request` реализован (K-9): необязательный
  callback заменяет сообщения одного вызова адаптера, не меняя инструменты и
  каноническую историю loop; ошибка transform даёт fail-closed
  `generation_transform_failed`. Intelligence подключила свой pipeline в
  Slice 84–87. Связь с K-7 остаётся открытой
  ([контракт](../refinement/execution-context-transform-seam.md));
- формат RunState/checkpoint для compression — заказчик Intelligence;
- запрет новых tool calls после STOP — потребитель Interaction.

## Принятые решения и границы приёмки

Основание — [решение TD от 12 декабря 2026](https://slavikai-workspace.slack.com/archives/C0CNLHR1KD0/p1797079796707289), пункты 1–4.

- S5 использует существующий rootless Podman, доверенный профиль и allowlist,
  scoped WorkspaceBinding, актуальные policy/approval, ограниченные cwd, timeout
  и вывод. Один контейнер и уникальный process_id на запуск. Без host shell,
  shell=True, расширения verifier-профиля или writable live-mount. T03 проверяет
  lifecycle и identity. T05 реализует durable registry, poll/log/stop, квоты и сверку
  без второго демона. Для §9-P6 нужны реальные устойчивые ссылки на процессы.
- Только доверенный reconciler освобождает retained stage после проверки точной
  identity, завершения контейнера и операций по устойчивым свидетельствам.
  До сверки блокировать конфликтующее исполнение этого principal. TTL, warning,
  смерть helper и restart недостаточны. После сверки допустима квалификация нового
  поколения без повтора неизвестной операции. Освобождение не доказывает успех.
  Публикация требует settlement и проверки исходной ревизии.
- Хранить tool output семь дней после terminal, защищать active/resumable и
  recovery-pinned записи. Нельзя удалять evidence незавершённых операций.
  Отдельный scheduler не вводится. Полный учёт эффектов и проверка восстановления
  остаются критериями приёмки.

## Non-goals

Scheduler/proactive monitoring, distributed workers, PTY terminal, multi-node orchestration,
generic plugin framework — до завершения foundation.
