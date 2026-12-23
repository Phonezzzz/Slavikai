# Roadmap — Interaction Engine

**Владелец:** разработчик, назначенный на Interaction Engine (решение Owner).
**Миссия и пути:** [`docs/team/ENGINES.md`](../team/ENGINES.md) §2.
**Исторические срезы.** `c84c7741`, затем `8f656bc1` от 2026-12-11. Более поздние изменения указаны в соответствующих разделах. Для текущей проверки сверять origin/main.
Актуальные PR, checks и merge SHA — только в GitHub.

## Что уже работает

- Host Bridge: daemon, версия протокола, allowlisted capability, bounded FS и процессы,
  ADR-0013 (E03-T01–T09).
- BrowserService и lease владеют persistent Chromium profile; browser acceptance E02 принят.
- UI и HTTP-слой: единая точка входа `server/http/app.py`, WebSocket-шина, SQLite-хранилище
  сессий с устойчивой `seq`.
- Identity: Cloudflare Access JWT как основной путь, Bearer для `/v1`, opt-in local bypass.

## Что осталось

### E03-T10 — hybrid DesktopBackend (PR #213 влит, приёмка не подтверждена)

**Дополнительная приёмка (target).** Привязать отмену к поколению и показать attempted, unconfirmed и подтверждение дерева независимо от окончания генерации.

**Факт (2026-12-10).** PR #213 влит в `main` как `55b0d1b` (2026-12-10 21:20 UTC). Merge не равен
приёмке: приёмка не подтверждена. Числа прогона ниже указаны по аудиту
`docs/audit/E03-T10-acceptance-55b0d1b.md` на ветке `audit/e03-t10-55b0d1b`, коммит `c356d14`:
на `55b0d1b` проходят `ruff`, `mypy` strict (244 файла) и полный `pytest` (4539 passed /
35 skipped / 0 failed); эти проверки не доказывают семантику STOP, изоляцию кадра и
достижимость гарантий на фактической границе.

Закрыто на этом SHA: гонка STOP/shutdown, capability `host.process.stop`, аннотация STOP в
`daemon.py:848`, `health` при недоступном observe.

**Аудит.** Read-only аудит влитого SHA — `docs/audit/E03-T10-acceptance-55b0d1b.md` на ветке
`audit/e03-t10-55b0d1b`, коммит `c356d14`; ссылка в PR #213 — комментарий `7603013572`.
В `main` этого файла нет: он существует только на ветке аудита.

**Остаток.** Разложен на срезы с критериями приёмки (§5 аудита): O — observe; C1 —
upstream-first session-split и explicit close; C2 — fail-closed для недоступных гарантий;
S — STOP/TTL; R — гонки `cul_mcp`.

**Слито.** O — observe: PR #314, `main` `44a5d4d2` (claim `runtime.desktop.observe` +
negative controls). C2 — отказ visual-only `click_at` по умолчанию: PR #321, `main`
`b8be0b44` (без дерева парольный статус точки непроверяем — typed отказ
`password_status_unverified`; claim `runtime.desktop.control`). Scoped-авторизация
PD-002 не реализована: `allow_unverified_password_status` — boolean вызывающего, а не
grant; доверенного grant-seam нет, production-вызывающего у флага нет. R — гонки
`cul_mcp`: PR #312, `main` `8f656bc1` (generation-identity reader/stderr, a11y probe,
bool `window_id`). В слитом срезе S реализована часть STOP/TTL. См. «Срез S» и «Остаток S» ниже. Сохраняются блокеры C1 (upstream CUL session-split) и scoped-авторизация PD-002.

**Открытые блокеры.** Не объявлять сделанным:

- session-split в коде отсутствует (C1 — blocked, upstream CUL session-split);
- scoped-авторизация PD-002 отсутствует: visual-only `click_at` отказывает по умолчанию
  (C2, PR #321), но boolean вызывающего не является grant — при production-wiring флаг
  должен быть привязан к доверенному approval, а не устанавливаться моделью; Gate 2
  открыт;
- pixel isolation не доказана — Gate 3 открыт;
- A14 live не выполнен — Gate 4 открыт.

TTL для неподтверждённого kill и idle backend — решён TD 2026-12-12 (вариант B: 600 s
idle/re-probe retention — не доказательство смерти; без доказательства typed
unconfirmed, `stopped: false`; terminal fence и unresolved kill — durable, bounded
capacity с fail-closed). Семантика — Execution, wiring — Interaction (срез S).

**Срез S (STOP/TTL wiring), реализация `6998a6be` на базе `60ad202d`.** Неподтверждённый desktop
kill и его stopped-mark не прунятся по TTL: entry удерживается до подтверждённого
re-probe повторным STOP (DOT P1 2026-12-13 закрыт механизмом, не сроком), daemon не
отдаёт `desktop_stopped: true` без подтверждения, результат типизирован
`stopped: false` + `unconfirmed: true` (desktop, process `all_final`/`unconfirmed`,
daemon effect `desktop_unconfirmed`). Retained unconfirmed считаются в
`MAX_LIVE_BACKENDS`: admission fail-closed (`too_many_backends`), LRU/idle-reap
victim останавливается до admission, неподтверждённый victim держит слот, control
того же run отказывает typed `desktop_stop_unconfirmed`. Тот же класс закрыт в
`_mark_run_stopped`, unpublished-spawn, doctor/recovery transient и shutdown.
STOP при pending spawn того же run — unconfirmed до settlement (DOT P1 по #358). Process: non-final запись и mark переживают TTL (доказано тестом), typed
`unconfirmed` добавлен. Chat cancel идемпотентен после settlement (bounded
retention в registry). Claim — `runtime.desktop.stop_ttl` (partial).

**Остаток S.** Durable terminal fence/unresolved kill (включая unconfirmed после
рестарта daemon/server), typed settlement run-STOP и dispatch-fence ToolGateway —
Execution seam: [`docs/refinement/interaction-stop-ttl-seam.md`](../refinement/interaction-stop-ttl-seam.md).
Срез S хранит состояние в памяти. В #362 появился серверный вызов
`host.process.stop`, E06 доставляет процессный результат в UI и проверяет
завершение отмены плана (см. E06). Это не доказывает остановку локального
Desktop или browser. Идемпотентность повторной отмены в ветке decision
проверена и закрыта: повторный unnamed cancel при текущем rejected
tool-approval decision (`chat.tool_continue`) отвечает тот же
`cancelled: true` + `run_stop not_attempted/no_bound_run` без повторных
side effects, включая проигравшего гонку двух одновременных cancel.
Идемпотентный ответ ключуется на маркер завершённого cleanup на decision,
а не только на `rejected`: если cleanup не завершился (persist failure
после transition, reject через decision endpoint), повтор сначала
завершает cleanup и только потом подтверждает отмену;
resolved/expired decision по-прежнему 409. Граница — «decision всё ещё
текущий»: более новая генерация отвечается registry раньше (live или
retained settlement), а завершённый новый send заменяет decision, поэтому
ответ не приписывает отмену более новой генерации.

**Критерии приёмки.** Каждый срез O/C1/C2/S/R требуется проверить на соответствующем SHA. Семантика
STOP не зависит от наличия profiles; `desktop.health` доступен; регрессионные тесты на
механизмы, проверка поведения после TTL, CI и независимое review точного опубликованного SHA,
`make git-check`.

**Ограничение.** Live-прогоны Desktop-target — только со свежим согласием Owner. Гейты
распоряжения Owner 7490302299 (Gate 2 session-split и revalidation, Gate 3 политика публикации
кадра, PD-002, A14) остаются обязательными.

### E03-T11 — открытые обязательства Host Bridge

**Факт.** Пакет полон и синхронизирован с DEC-E03-T11-ARCH-001 Q1–Q5. Scoped diagnostics:
daemon-side default реализован срезом E03-T11 — `host.diag.process_list` по умолчанию
principal-scoped (envelope principal, все его run'ы; run-скоуп — через `run_id` из доверенного
контекста), глобальный реестр — только явный маркер доверенного контекста `scope="all"`, без
principal и без маркера — типизированный отказ `principal_required`; attribution не является
аутентификацией (ADR-0013 §4). Отклонение от формулировки acceptance пакета: недоверенный
контекст получает записи своего principal (все run'ы), а не только одной пары (principal, run).
Server-side adoption закрыт в объёме diagnostics-сводки: verified-owner
`GET /ui/api/diagnostics` читает principal-scoped `host.diag.process_list`
(envelope principal — вызывающий owner, без `scope="all"` и без run_id) и публикует
только счётчики (`host_bridge.host_processes`: total, truncated, per-state counts
закрытого набора состояний демона; malformed/transport/effects-disabled — unknown
с null-счётчиками, нет socket — not_configured; pid/process_id/run_id/cmdline/пути
и principal id наружу не выходят; member/Bearer/local bypass/unauth получают прежние
отказы без вызова bridge). Остальные `host.diag.*` приняты тем же
потребителем: `host_bridge.service` (process_available, uptime демона,
версии protocol/bridge, active/sub state и restarts юнита, когда демон
доказал, что юнит — его собственный инстанс; без pid/имени юнита),
`host_bridge.disk` (число roots, число читаемых, truncated и минимальная
доля свободного места только для полного списка; без root_id и байтов,
roots одного filesystem не суммируются) и `host_bridge.host` (cpu_count,
load average, память, uptime; без hostname и OS-идентификации). Три
вызова идут параллельно, каждая секция падает независимо в unknown с
null-значениями, явная деградация демона (unit/load/memory = null)
остаётся known, отсутствующий ключ — malformed; observability only,
status/checks не меняются. Осталось: разделение GUI
(определения в каноне нет — границы доступа определяет Owner), OS-level FS isolation самого демона
(Landlock/seccomp сейчас только на дочерних процессах), подтверждённый STOP на реальном target
(live). Полная E2E-приёмка Desktop-target — после T10. Offline-проверки по Q4 допустимы
параллельно. Срез socket-namespace qualification: socket directory, lock file, process run
base (`host-bridge-proc`) и bound socket квалифицируются до serving — pre-planted symlink,
non-regular lock и чужой UID отказываются typed `BridgeConfigError`, а не следуются (раньше
демон chmod'ил цель симлинка socket-dir в 0700 и служил из неё); режимы — через
квалифицированный fd, socket bind под umask 0177 без chmod по пути; `bridge.*` отвергают
неизвестные params typed `invalid_params`, как остальные capabilities. Claim
`runtime.host_bridge.daemon` v34, по-прежнему partial. Split boundary: Owner
2026-12-16 принял вариант 2 design-а границы FS-изоляции (§8 дефолты по
рекомендациям design-а); первый шаг §9.1 реализован — worker confinement
(Landlock-матрица roots/socket-dir/home-trash/proc-read без exec и session
surface, seccomp-запрет новых `connect`/`sendto`/`sendmsg` и path-based
metadata syscalls, self-probe, аудит одного потока,
fail-closed) как явный opt-in `SLAVIK_HOST_BRIDGE_CONFINEMENT=enforced`,
fd-walk предков root через `O_PATH`, закрытый broker-протокол §5.2 как
проверяемый контракт (enum capabilities, generation binding, live_handles
reconciliation) без broker-процесса. При включённом confinement
сконфигурированные process profiles/desktop отказываются typed на старте
(broker pending), default path не изменён, `bridge.capabilities` честно
отдаёт `confinement: enforced|disabled`. Второй шаг §9.2 реализован: broker отдельным user service по
закрытому протоколу §5.2 (CUL spawn+stdio relay, gdbus enum, process
spawn/systemctl/cgroup примитивы, generation-bound STOP идемпотентно,
handle bindings у broker-а, live_handles сверка при рестарте worker до
новой desktop/process работы); opt-in
`SLAVIK_HOST_BRIDGE_BROKER=enforced` рядом с confinement — confined +
profiles/desktop с broker служат, без broker прежний typed отказ,
дефолт не изменён, смерть broker typed при живом fs/diag. Broker без
OS FS-границы — исключение по §5.4. Откат резерва/публикации при сбое
`Thread.start()` классом: broker откатывает `inflight` под тем же lock и
закрывает соединение (барьер сверки `live_handles` не висит
`live_handles_busy` до рестарта broker, DOT P2 по #421), accept-циклы
broker и daemon закрывают принятое соединение и продолжают принимать, CUL
child без reader/stderr-потоков убивается и снимается с публикации (typed
`desktop_unavailable` при подтверждённом kill), broker-client reader,
process reaper и diag disk-probe публикуют
поток/флаг/запись реестра только после успешного старта (сбой probe — null
для root на этот вызов). Неподтверждённая очистка broker spawn не
маскируется обычным отказом классом (DOT P2 по #507): CUL relay-failure и
STOP-in-flight при неподтверждённом kill отдают typed
`desktop_stop_unconfirmed`, process STOP-in-flight при неподтверждённом
destroy — `process_stop_unconfirmed` (код зарегистрирован); worker в обоих
случаях проводит штатную сверку `live_handles`/`handle_stop`, удерживает
адресный handle/record до подтверждения и только подтверждённая сверка
понижает исход до обычного отказа spawn. Тот же класс на worker-стороне:
malformed handle (CUL и process) сверяется по binding/unit, а не
оставляется без адреса; `live_handles` несёт `inflight` (запросы того же
соединения, кроме самого snapshot), поэтому пустой snapshot рядом с
незавершённым запросом не считается доказательством отсутствия, а упавшая
сверка помечает backend: повторный STOP пере-сверяется и не отчитывается
confirmed над возможно живым деревом. Process-запись, чья первая adoption
binding упала, пере-adopt'ит handle+generation (unit + ownership binding,
чужая привязка не принимается) на повторном STOP/`_kill`/reaper/shutdown
в оставшемся бюджете и только затем уничтожается generation-bound; kill
по одному имени по-прежнему запрещён (DOT P2 по #509). Owner-live §9.3 первый прогон
2026-12-19 частично proven: enforced/connected старт, health, STOP
settlement, restart/`live_handles`, отказ вне матрицы доказаны;
targeted screenshot (window_id bound), spill под confinement,
indicator до эффекта визуально и password-role hard deny на живом
элементе — нет. Офлайн fix-pass: `MAX_WINDOW_ID=2**32-1` классом
по всем window_id поверхностям; spill через broker relay
`broker.cul_spill_read` (только записанный из CUL-ответов handle
basename, чтение pinned-fd/O_NOFOLLOW с identity объекта, FS-граница
worker не расширена, деградация честно
`truncated`); indicator сэмплинг 0.1 с + timing evidence
`indicator_first_observed_ms`/`indicator_observed_before_return`
(вид pill — upstream CUL, pre-effect gate seam); password hard
deny покрыт офлайн классом, метод live-повтора — одноразовое
Gtk.PasswordEntry окно без секрета (чеклист design §9.3). Повторный live
2026-12-19 вечером: targeted screenshot, spill relay и password
click/set_text deny proven; indicator before_return/визуально и
click_at password deny — нет (быстрый AT-SPI click ~6 мс раньше
сэмплера, pill CUL эмитит внутри вызова; node bounds у origin окна,
point->node неоднозначен, отказал portal mapping). Офлайн-исправления
классом: pre-dispatch indicator announce через upstream helper
(agent+tool закрытый набор, ожидание наблюдения + dwell, evidence
`indicator_announced_before_dispatch`) и fail-closed password
геометрия click_at + coordinate mapping валидация/typed
`coordinate_unmapped` до dispatch. Финальный owner-live §9.3
2026-12-20 ~02:08 EET на main `8609a085`, откат полный: indicator
proven (Owner видел окно/pill у экрана, подтвердил в чате;
`indicator_observed=true`, `announced_before_dispatch=true`,
`observed_before_return=true`, `first_observed_ms=-320/-306`),
semantic click эффект по счётчику 3→4→5→6, но verified flag не
получен (focused window changed after action) и не заявляется;
password `click_at` — `password_field` hard deny до dispatch
(ambiguous geometry A19), input не отправлялся. Confinement+broker
включены по умолчанию (unset = enforced), opt-out явный
`SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled` /
`SLAVIK_HOST_BRIDGE_BROKER=disabled`, недоступные Landlock/broker —
typed отказ старта (fail-closed §8), worker unit тянет broker unit
(`Wants=`/`After=`). Claim `runtime.host_bridge.daemon` v43,
по-прежнему partial: broker без OS FS-границы (§5.4), verified-flag
клика, GUI separation вне split design и T11 acceptance остаются
открытыми.

**Пакет.** `docs/refinement/E03-T11.md`. Design границы FS-изоляции демона (grant matrix, self-Landlock vs split, решение TD/Owner): `docs/refinement/e03-t11-daemon-fs-boundary-design.md`.

Срез 73 (bounded host-bridge retention): fs write sessions ограничены 32 конкурентными сессиями и 256 MiB суммарных staged bytes (reservation до растущего pwrite, typed `write_capacity_exceeded`, живые сессии не вытесняются и всегда могут commit/abort); positive-only checkout cache ограничен 4096 записями с eviction старейших (evicted просто перепроверяется, fail-closed семантика та же); settled closed broker connection states удаляются, а не удерживаются и сканируются каждым reconciliation barrier всю жизнь broker-а (inflight состояния живут до settle последнего запроса); stopped-run marks desktop/process ограничены 1024 marks на principal внутри TTL-окна без вытеснения живого STOP-запрета (K-12): при исчерпании ёмкости дальнейшие STOP unbound run-ов ставят principal-wide dispatch/spawn block на полный TTL, marks с live backend/pending spawn/retained unconfirmed kill или bound process record всегда записываются индивидуально, чужой principal не затрагивается; слот/reserve write-сессии удерживается до завершения abort/expiry discard. Claim `runtime.host_bridge.daemon` v44, по-прежнему partial. Честный остаток: workspace-класс среза 66 (заморожен, ждёт Owner), UI-срезы после merge #503, broker без OS FS-границы, T11 acceptance.

Срез 74 (host-bridge admission bounds): daemon ограничен 64 конкурентными соединениями плюс bounded priority-only reserve pool соединений (обычные запросы на reserve-соединениях — typed отказ и закрытие, STOP/liveness проходят; за резервом — закрытие до протокола) и 128 dispatch worker-потоками включая брошенные по deadline — слот удерживается до фактического выхода worker-а, отказ typed `bridge_capacity_exceeded`, соединение остаётся usable; broker ограничен 16 соединениями плюс priority-only reserve pool и 64 inflight request-потоками (typed `broker_capacity_exceeded` фрейм, соединение usable), broker-client pending ограничен 64 с отказом до отправки. Priority reserve внутри dispatch/inflight/pending caps: STOP-класс (process kill/stop, handle_stop, cgroup_kill, systemctl kill_scope) и liveness/reconciliation (ping/version/capabilities, hello, live_handles) остаются допустимыми при насыщении обычными запросами (K-12), живые соединения/запросы не вытесняются. Claim `runtime.host_bridge.daemon` v45, по-прежнему partial. Честный остаток: workspace-класс среза 66 (заморожен, ждёт Owner), UI-срезы после merge #503, broker без OS FS-границы, T11 acceptance.

Срез 75 (STOP overflow principal-scoped, DOT [FINDING] P2 по #626): overflow-блок stopped-run marks в desktop/process строго principal-scoped — глобального sentinel `None` больше нет (None — собственный unbound principal), переполнение одного principal никогда не отказывает чужому; individual marks ограничены 1024 на principal и 16384 суммарно, при исчерпании любого cap unbound marks principal-а сворачиваются в его principal-wide dispatch/spawn block с expiry не раньше каждой свёрнутой mark (bound marks всегда индивидуально, K-12 fail-closed сохранён), пока overflow жив новые unbound STOP только refresh-ят его; диагностика отказа различает `run_mark` и `principal_overflow` при прежнем коде `run_stopped`. Retention — суммарный бюджет marks плюс одна истекающая overflow-запись на distinct authenticated principal. Claim `runtime.host_bridge.daemon` v46, по-прежнему partial. Честный остаток: workspace-класс среза 66 (заморожен, ждёт Owner), UI-срезы после merge #503, broker без OS FS-границы, T11 acceptance.

### E06 — modes, policy и UI

**Дополнительная приёмка (target).** Повторно проверить права при dispatch сохранённого режима. Все операции выбранного Workspace используют K-4.

**Факт.** Interaction-сторона презентации и словаря реализована: контракт переходов
отдаёт производное представление режима как intent/target
(ask→discuss/chat, plan→plan/chat, act→execute_plan/chat, auto→agent/chat,
desktop→computer/computer), UI берёт среду из серверной презентации с fallback на
старом payload, пользовательские сообщения переходов и статус агента — человеческие
русские без архитектурных названий (тест-гард на токены). Runtime mode остаётся
авторитетом; диспатч по mode не тронут. Seam-требование к Execution —
`docs/refinement/interaction-e06-modes-seam.md`.

Живая согласованность пары mode/transitions: resync/state/status/runtime-init
восстанавливают пару одним снимком с раздельной свежестью частей; записанный
`auto.progress`, меняющий производный признак активности Auto (старт прогона, а не
только завершение/terminal), публикует `session.workflow` в том же шаге — уже
открытая вторая вкладка закрывает Desktop и выход из Auto при старте без
reload/resync; тики active→active workflow не публикуют (DOT P2 2026-12-13).

Честное отображение Run (клиентский срез E06): неизвестные mode и статусы
auto/plan/task/step показываются как «статус неизвестен», а не как выдуманные
ask/idle/draft/running; переходы и действия плана при неизвестном состоянии
закрыты (fail-closed), переходы для неизвестного текущего режима не выдумываются.
Присутствующее, но нечитаемое решение явно показано и блокирует composer, в
отличие от отсутствующего. Tool-activity видна до первого текстового дельта;
незавершённый tool на done/error/cancel/resync помечается «результат неизвестен»,
а не крутится вечно и не всплывает в следующем стриме. Chat cancel читает
payload: без явного подтверждения остановка честно не подтверждена, `sending`
не сбрасывается. Workers считаются только по известным active-статусам,
draft/approved план не показывается активной работой, рядом со статусом —
свежесть «обновлено HH:MM:SS» из `updated_at`.

Неподтверждённая остановка хост-процессов видна в UI: attempted settlement
`run_stop` из chat cancel записывается в workflow сессии (SSE
`session.workflow`, `/ui/api/state`, `/ui/api/status`, персистится в SQLite
аддитивной колонкой `run_stop_json`, старая БД без колонки читается как
отсутствие факта) и восстанавливается при resync и во второй вкладке;
decision-ветка cancel отдаёт typed `attempted: false` и прежний факт не
затирает; новая генерация факт сбрасывает и атомарно занимает слот факта,
поэтому запоздалый settlement предыдущей генерации (ответ моста после
старта новой) остаётся только в ответе её cancel и текущим фактом не
становится. UI классифицирует факт
fail-closed (absent/not_attempted/settled/unconfirmed/unknown): при
unconfirmed/unknown генерация считается остановленной, но статус прямо
говорит, что остановка процессов на компьютере не подтверждена. Scope
факта перечисляет области в `covers`: процессы Host Bridge
(`host_bridge_processes`) и/или workspace-процессы (`workspace_processes`);
локальные Desktop-процессы вне bridge по-прежнему не покрыты.
Факт несёт `stream_id` остановленной генерации, и локальное
предупреждение привязано к нему: наблюдение действительно следующего
стрима (в том числе plain Ask из другой вкладки, когда claim не
опубликовал workflow-сброс) снимает устаревшее предупреждение, а
поздние события остановленного и закрытых стримов — нет.

Plan-cancel settlement и active_generation закрыты серверно и в UI:
отмена плана утверждает `cancelled` только с доказательством —
runner сам опубликовал terminal после доставленного сигнала в
bounded wait 10 с, пауза `waiting_approval` снята отбрасыванием
checkpoint/decision под agent lock, либо исполнения не было
(draft/approved). Недоставленный сигнал (нет execution, выполняется
другая задача), timeout settlement и завершение execution без
terminal-публикации записывают typed факт `plan_cancel`
(attempted/settled/unconfirmed/plan_id/task_id/reason_code) в
workflow сессии (SSE `session.workflow`, `/ui/api/state`,
`/ui/api/status`, персистится в SQLite аддитивной колонкой
`plan_cancel_json`, старая БД без колонки читается как отсутствие
факта, импорт сессии факт сбрасывает); план/задача остаются
running, decision/checkpoint сохраняются, отмена доступна повторно.
Поздняя terminal-публикация факт settled-ит, новый план/задача его
сбрасывает, запоздалый settlement superseded плана/задачи текущим
фактом не становится. Гонка cancel-vs-execute: execute не держит
agent lock, поэтому settlement пересчитывает running по перечитанному
workflow, а settled-запись — hub CAS по identity (mode/plan
id/revision/status, task id/status, execution status); задача,
стартовавшая после snapshot отмены, даёт unconfirmed факт
`execution_started_during_cancel` с её task_id и повторную отмену с
сигналом, а смена identity без старта исполнения — 409
`plan_state_conflict` с актуальным workflow. Тот же CAS-принцип
закрывает соседние переходы по plan identity: draft, mode switch,
execute decision cleanup/confirmation и decision reject. UI классифицирует факт fail-closed и
показывает неподтверждённую остановку плана отдельным
предупреждением в PlanPanel, привязанным к plan/task id.
`/ui/api/state` и `/ui/api/status` отдают `active_generation`
({stream_id, cancelling} или null) из snapshot реестра генераций:
resync восстанавливает живую генерацию и привязывает host-stop
предупреждение/статус к её stream_id; UI парсит fail-closed
(absent ничего не утверждает, present unreadable — unknown).
Доступность STOP, блокировка composer/mode/plan-действий и guard
отмены читают один производный факт транспорта — генерация активна,
если идёт собственная отправка ИЛИ известен серверный/SSE-факт живой
генерации, — а не локальный флаг отправки: вкладка, только
восстановившая чужую генерацию, видит Stop и реально шлёт отмену;
серверный cancelling можно join/repeat (отмена идемпотентна),
локальный in-flight cancel дубликат блокирует; absent/unknown Stop
не выдумывают, свежий explicit null и terminal его снимают, закрытый
стрим не воскресает.

Initial/select/reconnect snapshot несёт ту же пару с первого кадра:
session GET/create (initial load, select/switch), SSE initial и live
`session.workflow`, state/status, ответы mode/plan/decision/runtime-init
и chat/project snapshot отдают `active_generation` рядом с `run_stop`,
прочитанные под одним lock, общим для UI hub и реестра генераций
(hub читает peek реестра внутри своей snapshot-секции), поэтому смена
поколения пару не расщепляет; reconnect subscribe+replay+initial
snapshot — одна locked-секция (replay раньше snapshot, live позже).
Каждый snapshot также несёт hub-monotonic `generation_snapshot_seq` и явный `generation_snapshot_epoch` экземпляра hub (seq сравнивается только внутри эпохи; новая эпоха принимается из авторитетного SSE/resync snapshot, старая retire-ится против запоздалых ответов, поэтому рестарт даже с ушедшими назад часами watermark не ломает),
назначенный под тем же lock: он упорядочивает HTTP- и SSE-снимки между
собой, поэтому устаревший initial/replay, доставленный после HTTP load,
не закрывает восстановленную генерацию и не снимает её STOP warning.
UI применяет пару на первом кадре (loaded conversation, initial
state, workflow event) под freshness capture и этим seq-watermark,
сначала active generation, cancelling монотонен на поколение; absent
ничего не утверждает, снимает только свежий explicit null. Экспорт сессии по-прежнему несёт
только `run_stop`: `active_generation` — живое состояние реестра и
не персистится. Claim `ui.mode_presentation` v10, по-прежнему partial.

Состояние bridge и браузера в среде «Этот компьютер» показано по
фактам: verified-owner-only `GET /ui/api/target-state` (граница
diagnostics; локальный bypass с ролью owner — не проверенная
identity и получает явный отказ до любого чтения, member/automation
— отказ и никакого факта) отдаёт read-only stop-registry read
демона (`DesktopHealthReader`, без doctor и spawn) и read-only
проекцию browser session/lease профиля вызывающего
(`core.browser_service`: реестр живых экземпляров, слияние по
principal, seam `docs/refinement/interaction-e06-browser-state-seam.md`),
оба с серверным `read_at`. Чтение проекции не создаёт сессию, не
берёт lease и не запускает браузер; чужая сессия неотличима от
отсутствующей, счётчик чужие principal не раскрывает,
absent/not_held утверждают только состояние этого процесса (flock
профиля чтением не пробуется). UI рендерит оба факта fail-closed
(malformed count не читается как значение, absent ничего не
утверждает, explicit null старого сервера и несогласованные пары
session/lease — unknown), со свежестью и stale-маркировкой;
формулировка bridge утверждает только отвеченный registry read и
счётчик неподтверждённых остановок рабочего стола (desktop-реестр;
host-процессы вне его и этой формулировкой не покрыты), готовность
desktop control/browser и capabilities не заявляются. Привязка
browser-сессии к Run — seam Execution.

Цель, действия, approval, процессы и финал показаны по существующим
фактам: Auto run strip в chat lane (цель, статус, шаг/активные
исполнители только по известным статусам, terminal и error, свежесть
`updated_at`; пустая цель stated явно), decision panel показывает risk
вариантов (нечитаемый — `unknown`, не выдуманный low), blocking и
свежесть, executing-решение остаётся видимым без кнопок, битые или
отсутствующие options — fail-closed с явным разрывом вместо молча
суженного выбора; выдуманные факты убраны (клиентский `pool_size`,
версия плана при нечитаемой ревизии — «Версия неизвестна» и
approve/execute fail-closed, завершённый tool-блок утверждает только
трассировку без доказательства активности). Лейблы статуса — русские.
Недостающие факты не изобретаются на клиенте: worker/process проекция
Auto (серверные `coders` всегда пусты), локальные Desktop-процессы вне
bridge scope и effects/verification/outcome — seam
`docs/refinement/interaction-e06-display-seam.md` (K-7 — Execution).

**Осталось.** Убрать runtime-разделение режимов после coverage parity,
`Plan` как workflow и approval artifact, `Auto` как policy/budget preset, `Desktop` как
ортогональный target — Execution seam. Полное отображение цели, действия,
approval, effects, verification, процессов, STOP и финала открыто
в объёме недостающих фактов seam-дока выше;
состояние bridge и браузера показано в объёме абзаца выше, не как
готовность control/browser.
По честному отображению Run остаются effects/verification/outcome (K-7) и
локальные Desktop-процессы вне bridge scope (их cleanup не входит в
`run_stop` settlement) — этот срез их не закрывает.

**Владение.** Владелец — Interaction. Удаление runtime-концептов Act/Auto затрагивает ядро:
исполнитель seam — Execution, контрактный ревьюер — Execution.

### Доставка результатов

**Дополнительная приёмка (target).** Переподключение к существующему Run с курсором, повтор события и потеря ответа STOP не создают новую работу или второй финал.

**Факт.** Interaction-сторона контракта доставки реализована: must-deliver класс
терминальных событий (`message.append`, `messages.removed`, `chat.stream.done/error`,
`decision.packet`) не теряется молча при overflow — вытесняется progress/snapshot либо
подписчик уходит в resync с перезагрузкой сообщений и workflow; append идемпотентен по
`message_id`; replay раньше свежих snapshot и без дублей на границе replay→live;
coalescing delta не мержит через терминальный барьер; клиент применяет
`message.append`/`messages.removed` с дедупом и подавляет progress закрытого stream;
clear decision публикуется явным cleared-пакетом. UIHub ведёт bounded event buffer
(512 событий / 10 минут); SQLite сохраняет snapshot и delta с устойчивой `seq`.
Seam-требование к Execution — `docs/refinement/interaction-result-delivery-seam.md`.

Идентичность попытки по `Idempotency-Key` точна классом: короткие ключи сохраняют
литеральную форму (UI UUID — та же in-memory и durable идентичность), ключ длиннее
128 символов представляется SHA-256 полного текста с domain separation вместо
обрезанного префикса, поэтому два разных ключа с общим 128-префиксом — две попытки,
а литеральный ключ в форме хэша не подделывает идентичность длинного; нормализация
одна на всех потребителей (ui chat send, plan execute, durable key `/v1` chat).
In-memory `IdempotencyStore` ограничен (4096 живых попыток): новая попытка сверх
ёмкости отклоняется typed `503 idempotency_capacity_exceeded` без вытеснения живой
записи (вытеснение повторно исполнило бы вытесненную попытку при retry), существующие
идентичности при полной ёмкости сохраняют replay/conflict/in-progress, истёкшие записи
освобождают слот, replay payload deep-copy на входе и выходе, обработчики fail-closed
на capacity и любом неизвестном состоянии `begin` вместо исполнения без exactly-once
записи. Run, принятый до точной идентичности под legacy-обрезанной идентичностью
длинного ключа, честен и через апгрейд: ui chat send и `/v1` chat дополнительно ищут
legacy durable identity и отказывают typed `409 idempotency_key_reused` вместо второго
run под новой идентичностью (caller-supplied durable key на decision resume уже является
сохранённой идентичностью и legacy-lookup не требует). Честный остаток: in-memory записи
по-прежнему не переживают рестарт сервера (90-секундное окно; durable идентичность —
отдельный ключ TaskRunStore), а legacy-отказ не возвращает результат pre-upgrade run,
только запрещает повторное исполнение.

**Осталось.** Read-only RunState projection по K-7 реализована Execution и
подключена серверно первым Interaction-потребителем:
`GET /ui/api/sessions/{session_id}/runs/{run_id}/projection` отдаёт
InteractionProjection владельцу сессии (scope только из доверенного principal
и проверенной сессии пути, чужое/отсутствующее — один typed 404 без oracle,
canonical `after`/`limit`, corrupt — typed 409 без эха, route классифицирован
read в E08 gate-классах и обслуживается в effects-disabled boot). Открыты:
стабильный delivery ID (`task_run_id`+attempt+outcome revision; в projection
его нет) — без него replay терминала по-прежнему строится из event buffer и
snapshot сообщений, а не из сохранённого состояния Run; UI-отображение
projection и семантический progress/wait/final поверх неё. Identity/version/retention системных артефактов закрыты Interaction-срезом: стабильный id + монотонная version + серверный content digest, идемпотентный append по id+digest, stale replay не откатывает артефакт, `artifact.append`/`artifacts.removed` — must-deliver SSE (второй таб применяет финал ровно один раз без reload, stale snapshot не затирает живой финал), retention — новейшие 100 на сессию с явным removed-событием; та же нормализация на builder/append/restore/export/import и клиентском parse/merge, legacy без version/digest принимается как version 1. Вытесненный id оставляет bounded tombstone (новейшие 500 id+version+digest на сессию, персистится в SQLite schema v3 и едет в export/import; legacy payload без поля читается): replay той же/старой version подавляется и не вытесняет живые, новое содержимое того же id принимается по той же merge-семантике, что и живой артефакт (equal version + другой digest — следующая version, higher version — как есть) и снимает tombstone; за пределами tombstone-окна id честно забыт. Клиентский snapshot tombstone не получает и parse/merge не меняется; idempotent replay `chat/send` освежает список артефактов из текущей проекции, а не возвращает сохранённый.

**Приёмка.** Повторное подключение не создаёт дубликат финального сообщения; устаревший
progress не перекрывает финал; терминальное состояние воспроизводимо из сохранённого
состояния. Первые два пункта доказаны тестами Interaction-среза; третий — после
Execution projection.

SSE replay/live граница — один контракт на обеих поверхностях (chat events и
terminal stream): подписка предшествует replay-срезу, событие из окна
subscribe→replay доставляется ровно один раз (replayed id подавляется на live
стороне; terminal раньше дублировал output), stale `Last-Event-ID` даёт явный
`resync_required` (`session.`/`terminal.`, reason `last_event_id_stale`), а не
молчаливый gap (terminal раньше флаг stale игнорировал); terminal-сигнал без
`id` — не позиция replay (менеджер знает только id буфера, выдуманный курсор
зациклил бы resync на reconnect, DOT P2 по #493): контракт клиента — закрыть
стрим, перечитать snapshot и переоткрыть без курсора, повторный stale-reconnect
без нового output получает тот же явный сигнал, disconnect на
prepare/replay отписывает подписчика на обеих поверхностях (раньше очередь
утекала), wire `id:` пишется только для cursor-safe id (CR/LF в id не инжектит
SSE-поля; событие уходит без id-строки, курсор клиента на нём не двигается),
terminal, удалённый между snapshot-проверкой и subscribe, — typed 404
`terminal_not_started`, не 500. Общий энкодер — `server/http/common/sse.py`,
тесты — `tests/test_sse_replay_boundary.py`. Claim `ui.result_delivery` v6
(серверный потребитель K-7 projection, тесты
`tests/ui_api/test_run_projection.py`), по-прежнему partial: UI-отображение
projection и delivery-ID replay из RunState открыты. Контракт
приватности projection (DOT P3 по #556): `run.goal` — свободный
приватный пользовательский контент владельца сессии, не log-safe
метка; ссылки непрозрачны, путей/секретов нет, goal возвращается
дословно только проверенному владельцу, ответ `no-store`, в логи и
отказы goal не попадает; поле не удалено и gate не добавлен. Переполнение bounded-очереди terminal-подписчика закрыто тем же
контрактом, что chat-поверхность: подписчик не выбрасывается молча
(handler раньше держал соединение keep-alive, пока output и
терминальный факт терялись), overflow ставит pending resync,
`terminal.resync_required` (reason `subscriber_overflow`, без id)
ставится в очередь вытеснением droppable `terminal.output` и
flush'ится следующим publish и handler'ом после drain;
`terminal.closed`/`exited` — must-deliver (output вытесняется
первым, gap от вытеснения всё равно должен resync), очередь из
одних терминальных фактов держит resync pending до drain,
удаление сессии flush'ит pending resync и force-доставляет closed
поверх полной очереди. Удаление сессии (явный delete, TTL/capacity
prune, import replace/merge-overwrite — одна точка drop) завершает
и терминальный стрим: финальный `terminal.closed` несёт
`reason=session_deleted`, handler пишет его и возвращает EOF вместо
orphan keep-alive, включая удаление в окне subscribe/replay
(очередь drain'ится до финального факта) и successor, уже
заменивший уроненную инкарнацию (successor живёт, старые
подписчики получают ровно один финальный факт); обычное
`terminal.closed`/`exited` без этого reason стрим не завершает.
Тесты — `tests/test_terminal_subscriber_overflow.py`,
`tests/test_terminal_sse_session_delete.py`, claim
`ui.result_delivery` v9, по-прежнему partial. Cursorless terminal
connect закрыт следующим срезом: подлинный connect без курсора
replay'ит весь bounded event buffer (output и exited/closed,
опубликованные до connect или между snapshot GET и subscribe,
доставляются, а не теряются за keep-alive; overlap replay/live
подавляется по id, как раньше), буфер с уже вытесненными событиями
после выжившего суффикса сигналит `terminal.resync_required`
reason `replay_truncated`, а не выдаёт суффикс за полную историю,
snapshot несёт `last_event_id` (null до первого события), поэтому
refetch переоткрывает стрим ровно после snapshot — без gap, дубля
output и resync-loop; ambiguous (дублированный) курсор остаётся
resync-only. Chat-поверхность проверена тем же аудитом: атомарные
subscribe+replay+initial snapshot, этого дефекта там нет. Тесты —
`tests/test_terminal_cursorless_replay.py`, claim
`ui.result_delivery` v10, по-прежнему partial. Successor-incarnation
семантика закрыта следующим срезом аудитом класса (delete+recreate,
TTL/capacity prune, import replace/merge-overwrite с тем же id):
terminal subscribe и replay-срез — одна lock-секция
(`subscribe_with_replay`, как chat `subscribe_with_initial_snapshot`),
очередь и replay принадлежат одной инкарнации терминала по
построению; раньше delete+successor между subscribe и срезом давал
replay буфера successor при live-очереди уроненной инкарнации
(output successor, затем финальный `session_deleted` и EOF, live
successor не доставлялся). Terminal unsubscribe/flush
identity-bound по очереди (successor с тем же id не поглощает чужие
операции), курсор предыдущей инкарнации на обеих поверхностях —
stale resync, а не валидная позиция successor (negative controls),
snapshot `last_event_id` инкарнационно привязан uuid. Chat import
merge-overwrite больше не переносит live-подписчиков в successor
молча: содержимое заменено целиком и replay-буфер сброшен, поэтому
carried-подписчикам force-доставляется `session.resync_required`
reason `session_replaced` (без id, не позиция replay, стрим не
завершает — EOF только `session_deleted`), включая полную очередь;
merge-import новой сессии никого не уведомляет. Тесты —
`tests/test_incarnation_cursor_semantics.py`, claim
`ui.result_delivery` v11, по-прежнему partial. Симметрия
unsubscribe/flush и id начальных событий закрыта следующим срезом
аудитом класса: chat unsubscribe/flush identity-bound по
queue-keyed реестру подписчиков (successor с тем же id чужие
операции не поглощает, negative controls), но initial
status/workflow snapshot и chat `session.resync_required` минтили
свежие uuid id вне replay buffer — reconnect с курсором на
snapshot-событии (нормальный EventSource `Last-Event-ID` сразу
после connect) читался stale и терял replay всего опубликованного
после snapshot, а resync-id читался stale повторно вместо
продолжения с последнего реального курсора; terminal финальный
`terminal.closed` reason `session_deleted` минтил тот же
fabricated id в отличие от chat-аналога. Теперь событие на обеих
SSE-поверхностях либо в replay buffer (id — позиция replay), либо
без id: initial snapshot несёт id хвоста buffer на момент
snapshot (пустой buffer — без id), reconnect replay-ит ровно то,
что следовало за snapshot, stale/ambiguous reconnect
восстанавливается за один шаг (resync без id, snapshot
переякоривает курсор на хвост), chat resync и terminal final
fact — без id. Тесты — `tests/test_snapshot_cursor_identity.py`,
claim `ui.result_delivery` v12, по-прежнему partial. Chat
cursorless connect закрыт следующим срезом симметрично terminal:
подлинный connect без курсора replay-ит весь bounded buffer (512
событий) в той же lock-секции, что подписка и initial
status/workflow snapshot, поэтому message-события, опубликованные
до connect или между REST snapshot fetch и subscribe,
доставляются, а не теряются до последующего resync refetch; уже
вытесненный префикс (size или TTL trim) после выжившего суффикса и
перед initial snapshot сигналится `session.resync_required`
reason `replay_truncated` (без id, тот же диалект, что terminal),
snapshot переякоривает курсор на хвост buffer, ambiguous
(дублированный) курсор остаётся resync-only,
successor-инкарнация replay-ит только свой buffer со свежим
фактом вытеснения. Тесты — `tests/test_chat_cursorless_replay.py`,
claim `ui.result_delivery` v13, по-прежнему partial. Честный
остаток: UI-потребителя terminal stream/`terminal.resync_required`,
reason `session_replaced` и chat reason `replay_truncated` ещё нет
(только серверный контракт, UI после интеграции #503;
существующий UI resync-обработчик refetch-ит snapshot на любой
`session.resync_required`); replay bounded буферами (terminal 256,
chat 512 событий), префикс за их пределами восстанавливается
только из snapshot (terminal output 64K trim, chat REST snapshot);
delivery-ID replay из RunState по-прежнему заблокирован
Execution projection.

### Identity и principal isolation

**Дополнительная приёмка (target).** Два principals, одинаковые имена файлов, разные области данных, отзыв delegation, отсутствие утечки в diagnostics и replay.

**Факт.** JWT и Bearer разведены; scoped Agent и lock на principal/session есть; persistent
Memory разделена по principal. Срез principal isolation закрыл класс «member/automation
поднимает себе host-привилегии или читает чужое»: import сессий санитизируется для всех,
включая owner (yolo → index, `yolo_armed` сброшен, `workspace_root` сброшен — root
выбирается заново через root/select, `trace_id` сообщений вырезан, desktop → ask,
approved/running план возвращается в draft без approvals, `active_task`/`auto_state`
сброшены; ответ import честно перечисляет санитизацию в `sanitized`); лимит сессий
prune'ится per-principal под общим бюджетом экземпляра: при исчерпании бюджета новая
сессия отклоняется явно, чужие не вытесняются, вместимость import проверяется до
replace; trace/tool-call логи штампуются principal'ом при записи
(`Tracer`/`ToolCallLogger` привязаны к `user_id` агента, штамп перезаписывает
caller meta, добавляется после sanitize и не отдаётся читателю, включая preview усечённых тяжёлых и legacy записей), поэтому automation trace diagnostics
(`/slavik/trace`, `/slavik/tool-calls`, `/slavik/feedback`) допускают владельца
трейса по attribution штампа `interaction_logged`, владельца сессии либо admin
Bearer — свой `/v1` трейс читается своим токеном без hub-сообщений; non-admin
читатель получает только события/tool calls со своим штампом (перемешанные чужие
и legacy без штампа вырезаются даже из session-owned группы, UI lane сохраняет
session ownership и получает ту же фильтрацию содержимого), чужой/legacy/конфликт
attribution неотличим от отсутствующего (404 `trace_not_found`); повышение
сессии до yolo, переход в desktop mode, старт локальной Ollama и STT — owner-only
(403 `owner_required`), member сохраняет sandbox/index и ask/plan/act/auto. Отказ по
чужой сессии унифицирован с отсутствующей (`404 session_not_found`) на
explicit-resource, resolve и automation путях: probing чужого session id не даёт
oracle существования; создание сессии по клиентскому id по-прежнему отличимо от
отказа (named automation sessions и UI continuity — семантика создания не менялась).
Глобальная конфигурация в settings (providers и наличие ключей, policy/yolo,
глобальные tools, memory/embeddings конфиг, default model, TTS endpoint) — только
owner (admin Bearer lane сохраняет видимость); member получает личные preferences,
embeddings status для не-owner редактирует сырой error и install_command, ошибка
каталога моделей для не-owner санитизирована (`GET /ui/api/models` и
`POST /ui/api/session-model`). Без managed workspace pool fallback sandbox root
теперь per-principal (owner — legacy `sandbox/project`, остальные —
`sandbox-principals/<hash>/project`, вне owner `sandbox/` tool area): member
sandbox-сессия не читает/не пишет/не browse'ит owner tree, не выбирает owner
root, обычный fs tool owner не читает/не пишет member файлы, persisted чужой
sandbox root в любую сторону заменяется собственным; automation без сессии
работает в root своего principal; project tool индексирует/ищет только root и
vectors DB вызывающего, fs tool ограничен sandbox-областью вызывающего.
Static-agent режим (`create_app(agent=...)`, production `run_server` его не
использует) привязан к owner principal: предсобранный Agent несёт
construction-time legacy roots/state (memory/vectors DB, fallback workspace,
fs/image sandbox roots, фиксированный user_id), поэтому borrow member/
automation principal'ом явно отклоняется (403 `owner_required`; на `/v1` — до
мутации session/model/Run state), а не
обслуживается из owner legacy roots; multi-principal обслуживание — только
scoped factory (`agent=None`) с per-principal storage/fallback. Session
file/artifact download и chat export привязаны к principal сессии: одно и то
же относительное имя скачивается из root своего principal, авторизация по
file list root не расширяет (имя, существующее только в чужом дереве, не
находится), persisted чужой root при download заменяется собственным в обе
стороны, чужие download/artifact пути отказывают как отсутствующая сессия,
export несёт только сессии вызывающего. Остальные metadata reads проверены
классом: списки сессий/folders — только свои; explicit-resource чтения
(output, recovery runs/evidence, paused-model) — чужое неотличимо от
отсутствующего; resolve-lane чтения (status/state, workspace
root/browse/tree/file/git status/diff, session security, terminal
get/stream, chat events) чужой session id отклоняют; desktop approvals,
ChatGPT plan status и model capabilities — owner-only; bridge effects
отклоняют чужой principal filter; memory items привязаны к subject
вызывающего. TTS/STT audio storage теперь per-principal: scoped Agent
привязывает audio tools к `<fallback_sandbox_root>/audio` (owner —
legacy `sandbox/audio`, member/automation —
`sandbox-principals/<hash>/audio` вне owner `sandbox/` tool area,
managed pool — `<managed root>/audio`): синтез пишет и transcription
читает по basename только внутри root вызывающего, одно и то же имя
держит контент своего principal, файл только в чужом root (или названный
чужим/traversal путём) неотличим от отсутствующего, symlinked audio
root и подсаженный symlink на имя файла fail-closed
(`O_NOFOLLOW` dir/file, `O_EXCL` create, fstat regular), а не редиректят
чтение/запись через principals. Owner-only HTTP TTS readback валидирует
путь против audio root агента-производителя (legacy `sandbox/audio` —
только static/direct owner construction) и читает тем же fd-based
audio opener, что и STT (`O_NOFOLLOW` на root и файл, лимит — по
фактически прочитанным байтам): symlinked root, включая подменённый
после проверки пути, отклоняется как отсутствующий файл, отдельной
pathname-проверки `is_symlink()` нет; HTTP STT остаётся owner-only и
без диска (multipart bytes). Отдельных audio list/delete/download endpoints нет: листинг/
чтение/запись audio — через fs tool в sandbox-области вызывающего,
session download/export привязаны к principal сессии.
Cross-site request forgery класс ambient-auth закрыт в одной точке
`auth_gate_middleware` (`server/http/common/auth.py`) до identity и до
публичных login/logout: мутации `/ui/api/*`, `/v1/*` и `/slavik/*`
требуют положительной same-origin аттест��ции (`Origin` точной
сериализации `scheme://authority` == `Host` — opaque `null`, path,
userinfo и comma-дубли не проходят; схема тоже проверяется: `https`
для любого authority, `http` только loopback, plaintext-origin на
публичном authority — другой origin и отказ, как в chatgpt-plan
проверке; plaintext LAN-hostname UI не документированный deployment и
его мутации отклоняются — или `Sec-Fetch-Site: same-origin`),
`Sec-Fetch-Site: cross-site|same-site` и чужой `Origin` отклоняются
typed `403 invalid_origin` до handler-а, чтения `/ui/api/*` (включая
effectful GET) — тот же отказ по чужой аттест��ции; раньше проверка
стояла только на chatgpt-plan actions и session-model plan-пути, а
остальные мутации принимали cross-site browser POST (form/no-cors fetch,
`text/plain` JSON парсится handler-ами без проверки content type), при
local bypass — вообще без credential. Отсутствие `Origin` не считается
доказательством не-browser клиента: исключение — только Bearer
`Authorization` header (чужая страница не может его прикрепить без CORS
preflight, который сервер не выдаёт; валидность токена решает auth-гейт
401), operator tooling на UI lane шлёт `Origin` как браузер; отказы
считаются `auth_denials_total{reason="invalid_origin"}`. Тестовый
TestClient симулирует браузерную аттест��цию fixture-ой в
`tests/conftest.py` (raw opt-out — для тестов самого guard-а). Честный остаток:
DNS-rebinding (чужое имя резолвится на этот сервер, оба заголовка
аттестуют same-origin) требует Host-allowlist политики — решение не
выдумывается. Respelled-написания пути (`/ui//api/...`, dot-сегменты,
`%2F`) handler-а не достигают: нормализующиеся в префикс ловятся
guard-ом, остальные дают router 404 до handler-а (framing/clickjacking
закрыт десятым срезом E08).
Folders bounded классом по образцу session cap: 200 на principal и 1000
на экземпляр, имя не длиннее 200 символов после strip (UI prompt без
maxlength, граница серверная и общая для всех путей создания; import
сессий folders не создаёт — только валидирует folder_id). Новая папка
сверх бюджета — typed refusal `503 folder_capacity_exceeded`, длинное
имя — `400 folder_name_too_long` с явным лимитом; duplicate
(case-insensitive, тот же principal) при достигнутом cap возвращает
существующую папку, чужие folders считаются только в total.
Restore over-cap ничего не удаляет и не вытесняет: list/assign
продолжают работать, новые создания отказывают. Создание папки сначала
сохраняет, затем публикует под тем же lock: сбой записи не оставляет
папку, занимающую бюджет и отвечающую duplicate lookup как существующая,
повтор — настоящее создание (DOT P2 по #489). Rename/delete папок —
`PATCH`/`DELETE /ui/api/folders/{folder_id}`, только свой principal:
чужая, отсутствующая и уже удалённая папка неотличимы (один typed
`404 folder_not_found`, повторный delete — тот же отказ, не oracle).
Rename держит инвариант create (одно имя без учёта регистра на
principal): коллизия с другой своей папкой — typed
`409 folder_name_conflict`, смена только регистра своего имени
разрешена, rename в точное текущее имя — no-op (включая legacy
over-long), пустое/слишком длинное имя — те же typed отказы, что
create; persist-before-publish под тем же lock. Delete сессии не
удаляет: `folder_id` сбрасывается в null атомарно с удалением папки
(одна транзакция storage, in-memory зеркалит), после рестарта
состояние то же, бюджет освобождается; сбой storage не публикует
ни rename, ни delete. Новые routes внутри всех закрытых gate-классов
(effects/query/body; accept/conditional/client-intent закрыты по
умолчанию), folder-мутации read-only hub отказывают fail-closed.
UI-потребление rename/delete — следующий срез. Конец инкарнации
сессии — одна точка drop классом: явный delete, TTL/capacity-prune и
import replace/merge-overwrite чистят все per-session in-memory
store в той же lock-секции, что роняет сессию (approve_session
категории и desktop rules, runtime model override с bounded
revision tombstone, terminal identity-bound cleanup, Agent, plan
checkpoints, generation-snapshot cache, decision-expiry task);
раньше prune/import чистили только Agent и plan checkpoints, и
пересозданная/импортированная сессия с тем же id наследовала
approvals (обход санитизации import) и model override предыдущей
инкарнации. SSE-подписчики уроненной сессии force-получают
`session.resync_required` (reason `session_deleted`, без id — не
replay-позиция) и chat-стрим закрывается вместо orphan keep-alive;
merge-overwrite chat-подписчиков сохраняет. Терминальный стрим
закрывается тем же классом: финальный `terminal.closed` с
`reason=session_deleted` и EOF (merge-overwrite завершает
терминальную инкарнацию, хотя chat-подписчиков сохраняет). Agent creation locks —
фиксированный stripe pool, model revisions ограничены при churn
сессий (ни одна запись lock не удаляется, гонки с waiter'ами нет;
run locks не вытесняются: они выдаются caller'ам, которые могут
await до acquire, и вытеснение гонялось бы с держателем ссылки).
Claim
`identity.principal_isolation` v29 (partial — остаток ниже
не закрыт), тесты двух principals — `tests/test_principal_isolation_gates.py`,
bounded folders — `tests/test_bounded_folders.py`,
rename/delete — `tests/test_folder_rename_delete.py`,
rollback резерва/публикации — `tests/test_reserve_rollback.py`,
audio — `tests/test_principal_audio_isolation.py`,
trace attribution — `tests/test_trace_principal_attribution.py`,
drop cleanup — `tests/test_session_drop_cleanup.py`. Explicit delete
не повторяет drop-очистку identity-less async операциями после drop:
раньше handler после `hub.delete_session` повторно делал
`clear_session_override`/`clear_session` и вне agent lock
`provider.release(scope)`, и successor-сессия, пересозданная с тем же
id в этом окне, теряла свой Agent (retired и closed), approvals и
model override от stale delete предшественника; теперь единственная
точка очистки — синхронный drop-callback, terminal delete до drop
identity-bound по captured state. Explicit delete привязан к
инкарнации классом: ownership-проверка захватывает identity
состояния сессии, terminal cleanup закрывает только захваченное
terminal-состояние, hub роняет сессию только если инкарнация всё
ещё текущая — successor, установленный import
replace/merge-overwrite или пересозданием в окне await terminal
cleanup (import agent lock не берёт), раньше удалялся stale
delete предшественника с ответом 200, а его terminal закрывался
identity-less delete; теперь typed отказ `409 session_replaced`
для своего successor и `404 session_not_found` для чужого или
отсутствующего (без oracle), successor сохраняет сессию, terminal
и decision-expiry task. Тесты — `tests/test_incarnation_delete.py`.
Тот же класс закрыт для мутаций title, folder assign и
delete-last-message: handler захватывает owned-инкарнацию до
await тела запроса, hub проверяет её атомарно под своим lock —
successor в окне раньше получал stale-мутацию (title мог
переименовать foreign-сессию, delete-last без If-Match удалял
последнюю пару successor); теперь typed отказ
`409 session_replaced` для своего successor и
`404 session_not_found` для чужого/отсутствующего, отказ ничего
у successor не мутирует, а messages в ответе delete-last —
snapshot из той же lock-секции, что удаление, не refetch по id.
Тесты — `tests/test_incarnation_mutations.py`.
Тот же класс закрыт для model/policy switch: handler
захватывает owned-инкарнацию до catalog/body await, проверка
principal+incarnation атомарна в точке мутации под hub lock
(runtime override коммитится синхронно в той же lock-секции,
agent qualification чистится только после commit) — successor
в окне раньше получал stale-модель и override (foreign-сессия
тоже, отсутствующий id пересоздавался legacy-сессией); теперь
typed отказ `409 session_replaced` для своего successor и
`404 session_not_found` для чужого/отсутствующего, отказ ничего
у successor не мутирует (модель, policy, override, существование),
policy-отказ не отдаёт workspace root successor в details, а
ответ policy switch не refetch-ит root по id после CAS. Тот же
atomic commit у runtime-override потребителя
`_sync_session_runtime_override` и first-model persistence
/v1 chat. Incarnation identity стабильна через security/workflow
commit той же инкарнации (replace-копия состояния её сохраняет),
новый id — только successor. Тесты —
`tests/test_incarnation_model_policy.py`.
Тот же класс закрыт для workflow-мутаций и status/state:
mode switch и plan draft захватывают owned-инкарнацию до
snapshot-чтений, hub проверяет principal+incarnation атомарно
с workflow-identity CAS под своим lock (свежий successor с
дефолтным ask раньше проходил identity-CAS и получал stale
режим, foreign-сессия тоже, отсутствующий id пересоздавался
legacy-сессией); desktop-exit cancel токена генерации
коммитится синхронно внутри той же hub-lock секции (shared
lock hub/registry), а не адресуется id до CAS; runtime init
привязывает каждый шаг сброса workflow/decision/status;
plan approve/edit привязывают exact-plan CAS к инкарнации
(импортированная идентичная копия плана stale-запросом не
утверждается и не редактируется); status/state не отдают
snapshot, смешанный через successor (foreign decision/model
раньше утекали в ответ). Отказы typed: `409 session_replaced`
своему successor, `404 session_not_found` чужому/отсутствующему
без oracle и без workflow successor в details, отказ ничего у
successor не мутирует. Тесты —
`tests/test_incarnation_workflow.py`. Тот же класс закрыт для
отмены run: chat cancel и plan cancel захватывают
owned-инкарнацию после resolve до await тела и snapshot-чтений,
сигнал отмены коммитится атомарно с проверкой
principal+incarnation под hub lock (chat registry делит этот
lock, plan registry signal синхронный), а каждая settlement-
запись (plan_cancel fact, workflow+decision CAS, transition
tool-approval decision, run_stop fact) привязана к инкарнации:
successor в этом окне получает typed отказ (409
session_replaced своему, 404 session_not_found
чужому/отсутствующему, без workflow successor в ответе) и
сохраняет генерацию, план, decision и workflow facts — раньше
stale plan cancel отменял approved план foreign successor, а
stale unnamed chat cancel останавливал генерацию под id.
Тесты — `tests/test_incarnation_run_cancel.py`. Тот же класс
закрыт для plan execute admission: handler захватывает
owned-инкарнацию после resolve до snapshot/body await, recheck
вокруг idempotency begin (отказ abort-ит только что созданную
запись и не отвечает replay/in-progress/conflict сигналом
предшественника), plan-mode публикация decision и act-старт
задачи проверяют principal+incarnation атомарно под hub lock,
cleanup snapshot-decision и запуск runner после commit старта
привязаны так же: successor в окне получает typed отказ (409
session_replaced своему, 404 session_not_found
чужому/отсутствующему, без workflow successor в ответе) и
сохраняет план, задачу и decision — раньше stale execute
запускал идентичный approved план foreign successor, а
plan-mode execute заменял его decision. Тесты —
`tests/test_incarnation_plan_execute.py`. Тот же класс
закрыт для decision-answer admission: handler захватывает
owned-инкарнацию сразу после ownership, каждая hub-мутация
пути ответа (transition decision
pending->executing/rejected/expired/resolved/restore,
workflow+decision CAS, plan edit и старт задачи, записи
workflow/workspace-root/message/publish, проекция
step-status) проверяет principal+incarnation атомарно под
hub lock, внешние эффекты и делегаты resume
(tool/git/clone/memory/computer-commit, гранты,
approval-continue/send-resume/session-end/запуск
plan-runner, stored-pause rejection и approval/auto
cancel, teardown-cancel брошенного запроса) перепроверяют
её при admission, а эффект, уже закоммиченный на захваченной
инкарнации, докладывается без successor-состояния в ответе и
без приглашения повторно ответить его копии: successor в
окне получает typed отказ (409 session_replaced своему, 404
session_not_found чужому/отсутствующему, без decision/
workflow successor в ответе) и сохраняет decision, план,
задачу и workflow — раньше stale plan-execute answer
запускал идентичный approved план foreign successor и
резолвил его decision. Тесты —
`tests/test_incarnation_decision_answer.py`. Тот же класс
закрыт для chat send admission: handler захватывает
owned-инкарнацию до await тела запроса (decision send-resume
делегат получает инкарнацию, захваченную при ownership decision,
successor внутри делегата после recheck тоже отказывается),
recheck вокруг idempotency begin (отказ abort-ит свою запись и
не отвечает replay/in-progress/conflict сигналом
предшественника), каждая hub-мутация/публикация пути send
(claim run_stop, status, workflow/auto, append user/assistant,
decision, output/files/artifacts/computer events,
stream/activity/canvas/auto-progress publish, generation
snapshot) проверяет principal+incarnation атомарно под hub lock,
регистрация генерации — атомарно под shared hub/registry lock,
внешние эффекты (end-session, root-gate decision, durable run
admission, agent respond) перепроверяют её при admission:
successor в окне получает typed отказ (409 session_replaced
своему, 404 session_not_found чужому/отсутствующему, без
successor-состояния в ответе), сохраняет сообщения, decision и
status, agent для него не запускается, absent id не
пересоздаётся, durable run, admitted на захваченной
инкарнации и отклонённый до dispatch, завершается aborted,
а не остаётся running — раньше stale send запускал agent и писал
user/assistant сообщения на foreign successor с идентичной
копией модели/workflow. Эффект, закоммиченный на захваченной
инкарнации, докладывается own successor без successor-состояния
и без приглашения дубля, foreign/absent на финальной записи —
404. Тесты — `tests/test_incarnation_chat_send.py`. Тот же класс
закрыт для project command admission: handler захватывает
owned-инкарнацию сразу после resolve, каждая hub-мутация/
публикация пути команды (model override sync, status,
append user/assistant, github approval decision, проекция
step-status, activity publish) проверяет
principal+incarnation атомарно под hub lock, snapshot-чтения
(model/workflow/messages и свежие security/root/workflow для
apply runtime состояния агента) sandwich-проверяются, а
внешние эффекты (agent respond, github clone) перепроверяют
её при admission: successor в окне получает typed отказ (409
session_replaced своему, 404 session_not_found
чужому/отсутствующему, без successor-состояния в ответе),
сохраняет сообщения, decision и status, agent и clone для
него не запускаются, absent id не пересоздаётся — раньше
stale project command запускал agent и писал user/assistant
сообщения на foreign successor с идентичной копией модели,
стирая его decision. Эффект, закоммиченный на захваченной
инкарнации (ответ agent, clone/index, approval decision),
докладывается own successor без successor-состояния и без
приглашения дубля команды, foreign/absent на финальной
записи — 404. Тесты —
`tests/test_incarnation_project_command.py`. Тот же класс
закрыт для approval-continue делегата: decision handler
передаёт делегату principal+incarnation, захваченные при
ownership, делегат sandwich-проверяет snapshot-чтения
(workflow/model/messages/root, agent lookup, resolver,
categories/security/desktop-rules), каждая hub-мутация/
публикация пути продолжения (claim run_stop, workflow/auto,
stream publish, append assistant, output, next decision,
generation snapshot) проверяет principal+incarnation
атомарно под hub lock, регистрация генерации — атомарно под
shared hub/registry lock, синхронные гранты (persistent и
once desktop rules) коммитятся внутри той же lock-секции, а
внешние эффекты (создание агента, session grant/rules,
apply runtime состояния из snapshot, сам resume
approval/user-auth) перепроверяют её при admission:
successor в окне получает typed отказ (409
session_replaced своему, 404 session_not_found
чужому/отсутствующему, без successor-состояния в ответе),
сохраняет сообщения, decision и output, resume для него не
запускается, absent id не пересоздаётся — раньше stale
continue запускал resume на own successor с идентичной
копией и писал ему assistant/output при pending копии
decision, foreign successor после in-lock проверок
продолжался и мутировался до финального 404, а absent
пересоздавался claim/append/output. Эффект, закоммиченный
на захваченной инкарнации, докладывается own successor без
successor-состояния и без приглашения дубля ответа,
foreign/absent на финальной записи — 404. Тесты —
`tests/test_incarnation_approval_continue.py`. Тот же класс
закрыт для /v1 chat completions admission с явной сессией:
handler захватывает owned-инкарнацию до delegation
preflight-чтений (сессия, созданная по client-supplied id,
привязывает инкарнацию, которую установило создание),
sandwich-перепроверяет principal+incarnation вокруг
snapshot-чтений approval categories, модели, session-model,
security и workspace root и перепроверяет её перед durable
run admission, конфигурацией агента и самим respond:
successor в окне получает typed отказ (409 session_replaced
своему, 404 session_not_found чужому/отсутствующему, без
successor-состояния и без idempotency-сигнала
предшественника в ответе), run для него не admits, agent не
запускается, security profile и workspace root foreign
successor не попадают в agent вызывающего, absent id не
пересоздаётся — раньше к инкарнации была привязана только
first-model persistence, и stale /v1 запрос dispatch-ился на
own successor с идентичной копией модели, admits его durable
run и отвечал 200 foreign successor на финальной записи.
Run, admitted на захваченной инкарнации и отклонённый до
dispatch, завершается aborted, а не остаётся RUNNING; ответ,
закоммиченный на захваченной инкарнации, докладывается own
successor без приглашения дубля запроса, foreign/absent на
финальной записи — 404 после settlement lifecycle admitted
run. Тесты — `tests/test_incarnation_v1_chat.py`. Тот же класс
закрыт для terminal handler-ов (create/get/input/resize/
close/stream): каждый захватывает owned-инкарнацию сразу
после resolve (сессия, созданная по client-supplied id,
привязывает инкарнацию, которую установило создание) и
sandwich-перепроверяет principal+incarnation после загрузки
security profile (до yolo-ответа), тела запроса, чтения
workspace root, terminal snapshot и подписки stream, а также
перед manager-эффектом: successor в окне получает typed
отказ (409 session_replaced своему, 404 session_not_found
чужому/отсутствующему, без successor terminal state, output,
root и profile в ответе), ничего successor не закрывает, не
подписывает и не отдаёт, stale-подписка освобождается,
absent id не пересоздаётся — раньше handler-ы действовали
только по session_id после resolve, и stale close закрывал
successor terminal, stale get/stream отдавали его output, а
yolo gate отвечал по профилю successor. Close,
закоммиченный на захваченной инкарнации, докладывается own
successor из predecessor snapshot без приглашения дубля,
foreign/absent на финальной записи — 404, successor snapshot
никогда не возвращается. Атомарность close/subscribe внутри
самого manager-вызова против successor terminal,
установленного в этом окне, не заявляется: создание terminal
остаётся за sandbox-fence, seam — владелец manager
(Execution). Тесты — `tests/test_incarnation_terminal.py`.
Тот же класс закрыт для model qualification
(capabilities/qualify): handler захватывает owned-инкарнацию
после ownership-check и sandwich-перепроверяет
principal+incarnation после тела запроса, config resolve,
создания агента, внутри scope lock до очистки прежней
квалификации, после повторного config resolve, перед
reconfigure/probe и после probe перед установкой квалификации
и ответом: successor в окне получает typed отказ (409
session_replaced своему, 404 session_not_found
чужому/отсутствующему, без successor model/state в ответе),
отказ не запускает provider probe и не устанавливает
квалификацию, absent id не пересоздаётся — раньше handler-ы
действовали только по session_id после ownership-check, и
stale qualify запускал probe по конфигу successor (идентичная
копия модели проходила config compare) и устанавливал
квалификацию на scope-агента, а capabilities отвечал по
конфигу successor. Тесты —
`tests/test_incarnation_qualification.py`. Тот же класс закрыт
для chat events stream subscribe: handler захватывает
owned-инкарнацию сразу после resolve (сессия, созданная по
client-supplied id, привязывает инкарнацию создания, foreign
successor в этом окне читается как absent), а hub проверяет
principal+incarnation атомарно под своим lock до admission и
регистрации подписчика, в той же lock-секции, что replay slice
и начальный status/workflow snapshot: successor в окне получает
typed отказ (409 session_replaced своему, 404
session_not_found чужому/отсутствующему, без successor replay,
snapshot и live events в ответе), отказ не регистрирует
подписчика и предшествует capacity-отказу (без oracle на
foreign successor), absent id не пересоздаётся — раньше handler
подписывался только по session_id после resolve, и successor,
установленный до subscribe, отдавал свой replay и live events
stale-подписчику, включая foreign successor предыдущему
владельцу. Уже подписанный stream сохраняет дизайн successor
семантики: merge-overwrite carry с session_replaced resync,
delete — session_deleted и закрытие. Тесты —
`tests/test_incarnation_events.py`. Тот же класс закрыт
для UI TTS speak: handler захватывает owned-инкарнацию
сразу после resolve (сессия, созданная по client-supplied
id, привязывает инкарнацию создания, foreign successor в
этом окне читается как absent) и sandwich-перепроверяет
principal+incarnation после resolve агента (до
model_not_found ответа по модели successor) и после чтения
approved categories, непосредственно перед синхронными
установкой session context и вызовом tts tool (между
финальной перепроверкой и эффектом нет await): successor
в окне получает typed отказ (409 session_replaced своему,
404 session_not_found чужому/отсутствующему, без oracle),
отказ не запускает tool и не ставит session context,
absent id не пересоздаётся, а successor после
закоммиченного вызова докладывается аудио вызывающего без
приглашения дубля provider spend — раньше handler был
единственным потребителем resolve без capture и действовал
только по session_id, и stale TTS исполнял tool и ставил
context для заменённой, чужой или удалённой сессии.
Тесты — `tests/test_incarnation_tts.py`. Тот же класс закрыт
для session reads/downloads (get/history/output/files,
file/artifact download, download-all, paused-model-request):
handler-ы захватывают owned-инкарнацию вместо голого
ownership-check, hub-чтения (snapshot/history/output/files/
artifacts/decision) проверяют principal+incarnation атомарно
под hub lock, а чтения workspace root в session get и file
download sandwich-перепроверяются до expiry-transition
decision и синхронного чтения байтов файла (между финальной
перепроверкой и байтами нет await): successor в окне получает
typed отказ (409 session_replaced своему, 404
session_not_found чужому/отсутствующему, без successor-данных,
root и decision в ответе), отказ не экспайрит successor
decision, absent id не пересоздаётся — раньше handler-ы читали
только по session_id после ownership-check, и successor,
установленный до чтения, отдавался stale-вызывающему, включая
foreign successor, утекавший предыдущему владельцу сессией,
историей, output, списком файлов, байтами из своего workspace
root и артефактами, а session get мог заэкспайрить его pending
decision. Тесты — `tests/test_incarnation_session_reads.py`.
Тот же класс закрыт для workspace мутаций (срез 66,
возобновлён по разрешению Owner 2026-12-22 после заморозки;
root-select, index, git stage/unstage/commit, file
put/create/rename/move/delete/patch и workspace/terminal run
через tool lane): handler захватывает owned-инкарнацию после
resolve до snapshot-чтений и body await, sandwich-перепроверяет
principal+incarnation вокруг workflow/model/security/root/
categories чтений и перед внешними эффектами (index, git, tool
dispatch), а hub-мутации (запись root, approval decisions,
plan-step projection) проверяют principal+incarnation атомарно
под hub lock: successor в окне получает typed отказ (409
session_replaced своему, 404 session_not_found
чужому/отсутствующему, без successor root/decision в ответе),
root/decision successor не перезаписываются, его root не
индексируется в vectors вызывающего и не становится целью
git/file/run эффекта, absent id не пересоздаётся — раньше stale
workspace запрос писал root и decision на successor,
индексировал и мутировал его дерево и отвечал его root_path.
Эффект, закоммиченный на захваченной инкарнации, докладывается
own successor из predecessor root snapshot без приглашения
дубля, foreign/absent на финальной записи — 404. Тесты —
`tests/test_incarnation_workspace.py`. Claim
`identity.principal_isolation` v40, по-прежнему partial.
Честный остаток класса: прочие id-адресованные мутации и чтения
вне перечисленных (title/folder/delete-last/delete/model/
policy/workflow/status-state/run-cancel/plan-execute/
decision-answer/chat-send/project-command/
approval-continue/v1-chat/terminal/qualification/events-stream/
tts-speak/session-reads/workspace-mutations) отдельным
аудитом — workspace reads (tree/file-get/git-diff/status/
browse/root-get), approve-session, desktop approval rules,
memory мутации; UI-срезы — после merge #503.

Хранилище личных настроек (`.run/preferences.db`, все principals в одном
SQLite-файле с личными system prompt) квалифицируется перед каждым
connect, а не только при конструкции: pre-planted symlink на файл,
родительский каталог или SQLite sidecar (`-journal`/`-wal`/`-shm`),
foreign owner, non-regular, hardlink, group/other-writable родитель и
подмена файла symlink-ом после конструкции отклоняются typed
`PreferencesStorageError` до чтения/записи/chmod по чужой цели; файл
затягивается в `0600` через fd (`O_NOFOLLOW`), отсутствующий родитель
создаётся `0700`, удалённый после конструкции файл молча не пересоздаётся
в defaults. Лимит размера базы (16 MiB) enforced на записи до commit:
запись, оставляющая базу сверх лимита, отклоняется с rollback без потери
прежних настроек любого principal, а чтение уже существующей валидной
базы сверх лимита не блокируется (DOT P2). Схема валидируется по форме (ровно таблица `preferences` с
каноническими колонками; чужая схема, planted trigger и не-SQLite файл —
отказ), сохранённая строка — только канонический документ, который пишет
`update()` (revision — bounded int, payload без дублей ключей и
non-finite, bounded размер; partial patch, reset-маркер и значения,
которые `patched()` нормализовал бы, — коррупция, не данные).
`principal_id` канонизируется (strip, без control-символов), пробельный
alias не создаёт отдельную строку. Честный остаток: SQLite открывает файл
по pathname, поэтому гонка подмены между квалификацией и connect не
закрыта (гарантия — от pre-planted записей, как pathname профиля браузера
для Chromium); предки выше родительского каталога не квалифицируются.
Claim `settings.principal_preferences` v3, тесты —
`tests/test_preferences_qualification.py`.

**Остаток.** Claim остаётся partial. Cap folders щедрый (200/1000),
legacy over-cap folders живут до rename/delete владельцем —
автоматического вытеснения/удаления нет; UI rename/delete ещё не
потребляет (серверный контракт готов). Существующие сессии member с уже
установленным yolo/desktop не мигрируются молча — решение Owner, если такие
существуют. Member с index-профилем
может выбрать root вне домашней директории: аудит 2026-12-14 показал, что это
семантика профиля по построению (index обязан быть вне home, home для index закрыт,
`workspace_paths.py`), а member сохраняет index намеренно; но комбинация
member+index как продуктовое решение в каноне не принята — нужен выбор Owner
(принять как есть / ограничить member-index managed pool / запретить index member),
поведение до решения не меняется; index даёт member workspace-write/git по любому
каталогу вне home, доступному процессу, кроме private runtime paths. Создание
сессии по клиентскому id отличимо от отказа (см. выше). `/healthz` публичен,
но version/build_sha больше не отдаёт (только owner diagnostics, см. E08).
Legacy trace/tool-call записи без штампа владельца не имеют: non-admin они
недоступны (session-owned legacy трейс отдаёт non-admin читателю пустое
содержимое), admin/local читает всё; static/direct owner Agent штампует
`local`, и это содержимое получает только owner-role UI читатель, scoped
factory штампует точный request principal. Параллельные чаты одного principal делят штамп: группировка trace по `user_input` может перемешивать его собственные события; merge файлов в сессию привязан к штампу производящего Agent instance и по одному временному окну не выполняется.
Audio-файлы, которые member/automation синтез успел записать в ранее
общий `sandbox/audio` до разделения, остаются в области owner и не
мигрируются. Direct/local конструкция audio tools без привязанного root
сохраняет legacy общий `sandbox/audio` (только owner-процесс;
static-agent режим остаётся owner-bound). Automation
lane — один principal на токен (api и admin — разные principal). Key
delegation (ADR-0007) закрыта на уровне application resolver: он получает
principal и purpose, owner principal использует свой ключ (env, сохранённый
или embedded в persisted model config), member/automation — только по явному
ограниченному grant (principal + provider + purpose + срок; revoked/expired
и чужой scope ничего не дают), без grant — явный отказ
`403 provider_key_delegation_required` до конструирования scoped Agent и
Run admission, без секрета и oracle наличия ключа в ошибке; catalog,
embeddings, STT и qualification гейтятся своим purpose. Долгоживущий Agent
держит не raw key, а bounded credential handle: chat brain и embeddings
index пере-резолвят и пере-гейтят ключ на каждый provider request, поэтому
expiry/revocation останавливает уже сконструированного агента на следующем
запросе (без env refill и egress после отзыва), а embeddings handle выдаётся
по principal каждого агента, а не broadcast'ится raw key при смене owner
settings. Отказ key gate внутри decision resume (memory save, tool
approval, computer commit, plan execute, agent resume) восстанавливает
decision в pending с явным delegation-кодом, а не оставляет её в executing. Grants по умолчанию не сконфигурированы: сама delegation authority
(storage, выдача/отзыв, подсчёт лимитов, audit) — решение Owner/TD, сейчас
это только injected seam. Route audit ADR-0007 по agent-internal tools
закрыт: TTS/STT/image/web-search/project embeddings (и индексация
github-import) больше не резолвят ключи сами — scoped Agent выдаёт каждому
tool bounded handle своего provider+purpose (openai/tts, openai/stt,
xai/image, serper|serpapi/web_search, openai/embeddings), tool использует
только handle (без env/saved/embedded refill) и пере-гейтит каждый provider
request (TTS — по chunk, web-search — по retry attempt, embeddings — по
запросу VectorIndex); без grant member/automation получает типизированный
отказ `provider_key_delegation_required` до egress, owner работает, включая
legacy-источники STT_API_KEY и config/web_search_api_key.txt (теперь их
читает resolver за гейтом, live). Direct/local конструкция без handle
сохраняет legacy self-resolution (только owner-процесс; static-agent режим
остаётся owner-bound).

**Приёмка.** Тест на двух principals: чтения, diagnostics и delegation одного недоступны
другому; отказ явный, а не пустой результат. Для закрытого класса — выполнено тестами
выше; остаток приёмку не закрывает.

### E08 — deployment, observability и UI-аудиты

**Дополнительная приёмка (target).** Проверить сохранность данных при clean и полное восстановление согласованной копии на пустом экземпляре с отключёнными эффектами. Project-local часть закрыта седьмым срезом, effects-disabled boot — восьмым ниже; полное восстановление внешних credentials/workspace roots остаётся внешним seam оператора.

**Факт.** Часть эксплуатации и UI-чистки принадлежит Interaction: deployment, наблюдаемость,
удаление legacy UI (пятый срез ниже, guard `make check-no-legacy-ui`), судьба shim `server/http_api.py`.
Удаление идёт к владельцу удаляемой подсистемы; «lane cleanup» чужого кода не существует.

**Первый срез.** Честная readiness в `/healthz`: HTTP 200 — liveness, пока процесс
обслуживает запросы (startup wait loops не ломаются); payload `status` — `ok` только
когда UI собран и изолированное workspace-исполнение доступно либо легитимно
`not_configured`, иначе `degraded` (нет UI, workspace unavailable, нераспознанный
startup-факт — `unknown`, а не молчаливый ok); `checks` отдаёт состояние компонентов; workspace-компонента — только стартовая квалификация (`workspace_execution.scope=startup` в payload), текущая готовность backend не заявляется и на публичный запрос не перепроверяется;
наружу — только стабильные коды (enum state, machine-code step/reason_code),
`Cache-Control: no-store`; version/build_sha в публичном payload отсутствуют
(отпечаток сборки — только owner diagnostics, hex-only `build_sha`), заголовок
`Server` нейтрален (`SlavikAI`, без версий Python/aiohttp) на ответах
приложения (ошибки HTTP-парсера aiohttp отвечает до маршрутизации, без hook —
там остаётся стандартный заголовок; гарантия на весь ingress — за reverse proxy).
Claim `deployment.health_readiness` (partial — остаток: shim);
метрики и log-контракт описаны ниже.

**Второй срез.** Аутентифицированная детальная диагностика `GET /ui/api/diagnostics`:
только owner с проверенной identity (Cloudflare Access или browser cookie; local bypass —
не проверенная identity и поверхность не открывает, Bearer automation lane не подходит,
member получает 403). Workspace-компонента перепроверяется на запрос (`scope=current`:
повторная квалификация профиля + `check_current` staging pool, single-flight и короткий
кэш) рядом со стартовым фактом, поэтому потеря backend после старта видна; отсутствующий/
упавший/таймаутнувший probe — `unknown`, не молчаливый ok. Наружу — только стабильные
коды, без путей, сообщений, principal id и email; здесь же живут `version` и
hex-only `build_sha` (публичный `/healthz` их не отдаёт); `Cache-Control: no-store`.

**Третий срез.** Структурированный log-контракт Interaction-поверхностей
(`server/observability.py`): JSON-lines, стабильные зарегистрированные
event-коды, allowlist структурированных полей (`component`, `state`,
`reason_code` — machine-коды; `run_id`/`session_id` — opaque корреляция
работы, не principal identity; `principal_id` в allowlist сознательно нет),
всё прочее из `extra=` дропается, исключения дают только `exc_type`.
Legacy free-text записи честно помечаются `event=legacy`, незарегистрированный
код — `event=unknown`; сообщение санитизируется от очевидных секретов,
email и абсолютных путей (страховочная граница для legacy, не гарантия).
Formatter ставится при старте сервера в одной точке; внешняя конфигурация
логирования не перебивается. Мигрированы auth-отказы, diagnostics probe,
startup-факты workspace/UI/env. Host read-поверхности
(`host_diag`, `host_processes`, `desktop_health`, `browser_state`) и
`run_stop` мигрированы тем же контрактом: статичные сообщения,
allowlist-поля, `exc_type` вместо traceback, текст исключения (socket
path, сообщение демона) не публикуется и не логируется. Код ошибки
демона с провода валидируется на клиентской границе моста
(`stable_bridge_error_code`) по закрытому реестру протокола
(`REGISTERED_BRIDGE_ERROR_CODES` в `host_bridge/protocol.py`, все
коды демона/broker/клиента; AST guard
`tests/test_bridge_error_registry.py` ловит новый код без
регистрации и stale-записи): незарегистрированный код — включая
формально корректный snake_case и код с завершающим переводом
строки — схлопывается в `bridge_error`, поэтому
diagnostics/target-state/run_stop payload, effect journal и лог
несут только зарегистрированный код, а не daemon-controlled текст.
`bridge_error` — unknown outcome: незарегистрированный исход STOP
не превращается в подтверждённый отказ ни в run_stop, ни в effect
journal (unclassified — unknown, не no_effect).
`log_event` валидирует значения полей на записи, не только имена:
внешний plain formatter не получит путь/email/free-text через
`extra=`. Остаток legacy закрыт классом по всему `server/`: все 45
прямых `logger.*`/`_log.*`/`.exception()` call sites вне host
read-поверхностей (app cleanup, ui_chat, agent_provider, decision,
session_end, workflow_runtime, ui_hub, ui_session_storage, project,
settings, slavik, workspace, ui_runtime) переведены на `log_event` —
статичные сообщения, allowlist-поля, `exc_type` вместо
traceback/текста исключения; текст cleanup/close-ошибок (free-text
строки провайдера), `principal_id`, категории approval, workspace
пути/tree_meta, trace/stream id в лог не попадают, session/run id
едут только opaque (`correlation_fields`, не-opaque дропается, а не
роняет error path), захваченные исключения задач дают только тип
(`log_event(exc=...)`). Счётчики (pending retirements) в allowlist
не заведены и в лог не едут. Guard
`tests/test_legacy_log_contract.py` (AST по всему `server/`):
прямые logger-вызовы, сырой `extra=`, нестатичные event/message у
`log_event`, `print`/stderr — запрещены, возврат класса ловится
тестом. Честный остаток: записи вне `server/` (core/llm/tools/
host_bridge и третьи библиотеки, включая aiohttp access) контрактом
не покрыты и по-прежнему честно `event=legacy`; их миграция —
владельцы тех подсистем, не Interaction-поверхность.
Legacy UI удалён пятым срезом ниже; shim остаётся открытым. В тот же срез закрыт DOT P2 2026-12-14 по diagnostics probe: single-flight задача создаётся до executor (ожидающие не занимают потоки), qualification/check timeout даёт unknown/probe_timeout, а не доказанную недоступность.

**Четвёртый срез.** Bounded metrics-контракт (`server/metrics.py`):
in-process счётчики поверх тех же стабильных кодов, что health,
diagnostics и log-контракт (auth-отказы по причине, исходы
diagnostics probe, наблюдения `/healthz` ok/degraded). Реестр
закрытый: каждое имя метрики и каждое значение лейбла
зарегистрировано заранее, кардинальность ограничена конструкцией,
principal/run/session в лейблах нет и быть не может;
незарегистрированное имя/лейбл/значение — ошибка call site.
Экспозиция `GET /ui/api/metrics` за той же границей, что
diagnostics (owner + проверенная identity; local bypass и Bearer
не открывают). Scope честно процессный: счётчики с нуля при старте,
reset на рестарте, персистентности и кросс-процессной агрегации
нет; не сработавшая серия отдаётся как `0`, а не опускается.
Legacy UI удалён пятым срезом ниже; судьба shim остаётся открытой. В тот же срез закрыт DOT P2 2026-12-14 по log-контракту: `log_event` обезличивает запись на месте (allowlisted `exc_type`, не raw `exc_info`), поэтому внешний handler с обычным formatter'ом traceback и текст исключения записать не может.

**Пятый срез.** Удаление legacy UI: import graph от `ui/src/main.tsx` доказал
недостижимость `ChatArea.tsx`, `ChatCanvas.tsx`, `Sidebar.tsx`,
`figma/ImageWithFallback.tsx` и `workspace-context.ts`; `dropdown-menu.tsx`
импортировался только мёртвым `Sidebar`. Этот класс удалён целиком вместе с
зависимостями `jszip` и `@radix-ui/react-dropdown-menu`, чьи единственные
потребители были внутри удалённого кода, и их Vite chunks. Недокументированный
alias `POST /ui/api/init`, дублировавший canonical `/ui/api/runtime/init` и не
используемый UI, удалён; `/slavik/*` automation API не является legacy UI и
сохранён. `make check-no-legacy-ui` теперь запрещает возврат удалённых путей и
alias, а не только каталоги `ui/src/legacy` и `ui_archive/legacy-ui`. Claim
`deployment.health_readiness` остаётся partial только из-за судьбы shim.

**Шестой срез.** Deployment boot fail-closed: local bypass
(`SLAVIK_ALLOW_UNAUTH_LOCAL=true`, owner identity без проверки) разрешён
только на доказуемо loopback bind (`127.0.0.0/8`, `::1`, `localhost`);
wildcard/LAN/hostname/пустой host — отказ до bind, hostname не резолвится.
Cloudflare-режим внешний bind не запрещает (явный opt-in оператора за
TLS-прокси/туннелем). Placeholder-значения из собственных доков (team
domain, AUD, owner email) boot отвергает вместо «здорового» сервера с
мёртвым browser login. Дефолты быстрого пути — loopback везде: `PROD_HOST`,
`deploy-example`, DEPLOYMENT/README/.env.example; systemd-пример пинит
host/port + `SLAVIK_ALLOW_UNAUTH_LOCAL=false` +
`SLAVIK_BROWSER_AUTH=cloudflare` и `UMask=0077`, причём без
`EnvironmentFile=` (systemd применяет его поверх `Environment=`
независимо от порядка — stray bypass/host/port в `.env` перекрыл бы
пины): приложение само грузит `<project-root>/.env` с `override=False`
до разрешения конфига, пины unit выигрывают, `.env` дополняет только
незаданные секреты; guard-тест закрепляет механизм, не только строки. `port` 1..65535, `max_request_bytes` > 0, bool не int, пустой
host запрещён на всех путях конструкции конфига. Smoke (`smoke_beta.py`)
проверяет негативы: Bearer → `/ui/api/settings` = 401, unauth →
diagnostics/metrics = 401, в `/healthz` нет version/build_sha; bypass-сервер
smoke не проходит, Bearer по plaintext HTTP на не-loopback не отправляется
и через env-прокси не ходит (smoke говорит с origin напрямую, не с
публичным доменом Access). Placeholder-issuer сравнивается по hostname
(:443/trailing dot/path не маскируют), классификация loopback совпадает с
фактическим bind (`[::1]`/пробелы — понятный boot-отказ, не краш bind).
Seam зафиксирован в доках честно: member-allowlist живёт в политике
Cloudflare Access (код проверить не может, ручная проверка входа
member/не-member — операторская), TLS/непубликация origin — прокси/туннель,
boot JWKS не пробует, `/healthz` готовность auth не заявляет. Claim
`deployment.health_readiness` остаётся partial: судьба shim (TD) и
дополнительная приёмка clean/backup-restore открыты до седьмого среза ниже.

**Седьмой срез.** Clean/backup-restore честность и безопасность данных:
`make clean` больше не удаляет `.run` и durable state — только кэши, build
output и ephemeral pid/log/CI, при живом сервере по pid-файлу отказывает до
удаления, `RUN_DIR` валидируется как прямой `.run`-потомок корня, source
cache sweep не заходит в data roots. Удаление runtime state вынесено в
`make clean-runtime-state CONFIRM=DELETE-RUNTIME-STATE` (только `.run`,
сервер остановлен); `ui-clean` не сносит pid/log живого сервера,
`clean-venv` принимает только прямой venv-потомок корня.
`make backup-state`/`make restore-state` (`scripts/state_backup.py`) дают
round-trip project-local durable state: `.run` без эфемериды, не-секретный
локальный config без embedded keys и security-posture файлов, memory-базы owner/principals без derived vectors, `sandbox`/
`sandbox-principals`, `skills/_candidates`; manifest с SHA-256, SQLite
snapshot через backup API, архив `0600` только вне checkout и без
перезаписи. Restore — только в пустой state: allowlist путей, проверка
hash до записи, staging и rollback, существующий файл не перезаписывается,
сервер/эффекты не запускаются, а boot отказывает при
незавершённом restore (marker/staging). Честный остаток: секреты (`.env`, provider
keys), security-posture config, derived vectors, browser/ChatGPT
credentials вне checkout, managed/index/yolo roots и logs в backup не
входят и восстанавливаются/перестраиваются оператором отдельно; архив
доверенный (restore откатывает approvals/STOP), hash — не подпись;
согласованность набора — остановленный сервер под flock-lease
task_runs.db, standalone-писатели вне lease; effects-disabled boot
закрыт восьмым срезом ниже. Claim
`deployment.health_readiness` остаётся partial: судьба shim (TD) и этот
внешний остаток полного восстановления открыты.

**Residual седьмого среза (DOT P2 2026-12-16).** Обычная очистка брала
только pid-проверку: systemd-сервер без pid-файла не виден, и
`make clean`/`ui-clean` могли удалить обслуживаемый `ui/dist` под живым
сервером, а `ui-dist-clean` был голым `rm -rf ui/dist` без guard вовсе.
Теперь все пути обычной очистки, удаляющие обслуживаемые артефакты
(`clean`, `ui-clean`, `ui-dist-clean`, `clean-venv`), держат тот же
`_state_lease`, что backup/restore/clean-runtime-state, на всё удаление:
exclusive `.state-operation.lock` (сервер держит его shared всю жизнь) +
flock `.run/task_runs.db`; занятый lock без pid-файла — отказ до любого
удаления, старт сервера посреди очистки невозможен. Изолированный тест:
shared lock без pid → отказ и файлы на месте для всех четырёх путей,
отдельно task-flock для `clean`; после освобождения lock та же очистка
проходит. `ui-build`/install-цели — не очистка, а замена артефактов на
месте (путь обновления), в этот контракт не входят. Claim остаётся
partial: судьба shim (TD) и внешний остаток полного восстановления.

**Восьмой срез.** Effects-disabled boot для проверки восстановленного
состояния: явный opt-in `SLAVIK_EFFECTS_DISABLED=true` (только литералы
`true`/`false`, иное значение — отказ boot до открытия store, не
молчаливый обычный старт). Одна классификационная граница
(`server/http/effects_gate.py`): каждый зарегистрированный route явно
read или effect, guard-тест route inventory ломается на
неклассифицированном новом route, matched-but-unclassified
отклоняется fail-closed; WebSocket routes нет, SSE — read. В режиме
read-поверхности служат восстановленное состояние (healthz,
diagnostics/metrics verified owner, state/status, сессии list/get,
export, settings, trace/tool-calls, bridge effects journal,
recovery read), а все мутации/эффекты — chat send/cancel, decision,
plan, settings/provider write и probe, session/folder
create/delete/import, workspace git/file write и run, terminal,
desktop approvals, memory write, TTS/STT, embeddings download,
ollama start, auth login/logout, automation `/v1` и `/slavik/*`, плюс
effectful GET (provider models egress, memory conflicts/pinned/items
с конструированием Agent/store, chatgpt-plan) — отклоняются до
handler'а typed `503 effects_disabled` без записи, egress и spawn.
Auth-гейт идёт первым: unauthenticated получает прежний 401,
member/local bypass/Bearer новых поверхностей не получают,
diagnostics/metrics остаются verified-owner. Startup в режиме не
выполняет recovery и отложенную работу: task-run recovery marking
пропускается (seam `open_task_run_server(mark_unfinished_for_recovery=
False)`, Execution-семантика переходов не меняется), UI hub read-only
(нет principal migration, session-end recovery rewrite, folder
reconcile, prune, авто-создания сессии read-поверхностями и
decision-expiry задач; persist из read-пути — fail-closed; read-пути
не пишут и соседними механизмами: desktop approvals legacy-mapping
не переписывает файл, истёкший pending decision не переводится в
expired при чтении, member workspace root не создаётся резолвером),
workspace
qualification/staging pool и bridge-клиенты (STOP/desktop health) не
запускаются, ChatGPT-plan не конструируется, destructive UI-storage
reset игнорируется. `/healthz` и diagnostics показывают стабильный
`effects.state=disabled|enabled` и `checks.effects`, статус в режиме
`degraded` (не готов к обычному трафику), workspace current и desktop
counter — `unknown` с `reason_code=effects_disabled` без probe/bridge
call; отказы считаются bounded метрикой по классу поверхности.
Честный остаток: локальные SQLite store открываются обычным boot-путём
(schema-ensure/migration и WAL — не recovery и не эффект, но запись в
файлы возможна при старой схеме), Cloudflare JWT verification может
ходить за JWKS (auth lane), внешние credentials/workspace roots
по-прежнему восстанавливает оператор. Claim
`deployment.health_readiness` v11 остаётся partial: судьба shim (TD)
и внешний остаток полного восстановления.


**Residual шестого среза (placeholder credentials).** Шестой срез отвергал
documentation placeholder-ы Cloudflare (team domain/AUD/owner email), но
`SLAVIK_API_TOKEN=replace-with-...` из README/DEPLOYMENT boot принимал:
в отличие от Cloudflare placeholder-ов, скопированный токен не ломает
login, а стартует здоровый сервер с публично известным Bearer-credential
automation lane; `SLAVIK_ADMIN_TOKEN` не проверялся вовсе. Теперь
`ensure_http_auth_boot_config` отвергает placeholder-маркеры
(`replace-`/`placeholder`/`change-me`/`your-...-token` и т.п., без учёта
регистра и разделителей) в обоих inbound токенах до bind и во всех
режимах, включая local bypass (bypass credential не нужен, но
placeholder в окружении остаётся известным credential для
automation/admin lanes); значение токена в отказ не эхоится. Это
marker-проверка, не судья энтропии: слабый не-placeholder токен —
выбор оператора. Guard-тест парсит README/DEPLOYMENT/.env.example и
требует отказа для каждого документированного значения, поэтому
переформулированный placeholder без известного маркера ловится тестом,
а не молча проходит. Provider API keys — outbound credential, их
placeholder даёт upstream 401, а не известный inbound доступ, и в этот
контракт не входит. Claim `deployment.health_readiness` v17 остаётся
partial: судьба shim (TD) и внешний остаток полного восстановления.

**Девятый срез.** Private API cache contract: каждый ответ
principal-scoped API-поверхностей (`/ui/api/*`, `/v1/*`, `/slavik/*`)
несёт `Cache-Control: no-store` из одной точки `on_response_prepare`
в `server/http/app.py`, включая ошибки роутера/middleware
(401/403/404 на API-пути): browser/shared cache за Cloudflare Access
не может сохранить payload дольше identity, которая его авторизовала.
Раньше директива стояла точечно по handler-ам (diagnostics, metrics,
settings read-views, recovery, memory management), а сессии, state,
settings, trace, bridge effects и workspace уходили без cache
directive вовсе. Явная слабая директива handler-а не выживает
(четырнадцатый срез ниже: SSE — `no-store, no-transform`, пары
`no-store`/`Vary` read-views не тронуты), не-API ответы (UI
index, статика, `/healthz` со своей директивой) не меняются; написания API-пути с повторными слешами
и dot-сегментами (`//ui/api/...`, `/ui//api/...`) классифицируются
как та же API-поверхность (роутер отвечает на них 404 до handler-а,
но error-ответ всё равно несёт `no-store`); ошибки HTTP-парсера до
маршрутизации —
тот же reverse-proxy seam, что и у заголовка `Server`. Claim
`deployment.health_readiness` v18 остаётся partial: судьба shim (TD)
и внешний остаток полного восстановления.

**Десятый срез.** Anti-framing и nosniff классом по всем ответам приложения:
UI — закрытая owner/member поверхность за ambient browser auth, iframe-потребителя
в продукте нет, поэтому каждая подготовленная приложением отдача (UI index,
статика `/ui/assets/`, API JSON, SSE, download, redirect, ошибки роутера и
middleware, включая unauth 401) несёт `X-Frame-Options: DENY`,
`Content-Security-Policy: frame-ancestors 'none'` и
`X-Content-Type-Options: nosniff` из одной точки `on_response_prepare` рядом с
нейтральным `Server` первого среза. Более слабое значение handler'а не выживает;
CSP handler'а сохраняет прочие директивы, форсится только `frame-ancestors`.
Полный CSP для UI (script-src и т.д.) этим срезом не вводится — отдельное
решение с проверкой inline-скриптов сборки. Честный остаток тот же, что у
`Server`: ошибки HTTP-парсера aiohttp отвечает до маршрутизации без hook,
гарантия на весь ingress — за reverse proxy; `Referrer-Policy`/HSTS не
заявляются (HSTS — за TLS-прокси). Claim `deployment.health_readiness` v19
остаётся partial: судьба shim (TD) и внешний остаток полного восстановления.

**Residual E08 (download filename contract).** UI уже предпочитал
`filename*=UTF-8''...` при именовании скачивания
(`extractFilenameFromDisposition`), но сервер его никогда не отдавал:
`_sanitize_download_filename` через `isalnum()` пропускал кириллицу
как есть в `Content-Disposition`, браузер/fetch читает байты заголовка
как latin-1 — сохранённое имя было mojibake; TTS readback
интерполировал basename инструмента в заголовок без санитизации
(кавычка/CRLF ломали заголовок). Теперь все значения
`Content-Disposition` в `server/` строит одна точка
`content_disposition()` (`server/http/common/responses.py`): чисто
ASCII-имя — прежняя форма `filename="..."` байт-в-байт, не-ASCII —
дополнительно RFC 6266 `filename*=UTF-8''` percent-encoding и ASCII
fallback с сохранённым расширением; кавычка/backslash/control/`;` и
path-разделители нейтрализуются в обеих формах (декодированное имя
UI использует как имя файла дословно), длина ограничена 200 байтами
UTF-8 с сохранением расширения. Сайты: session file/artifact/
download-all (включая статический `artifacts.zip`) и TTS inline;
AST guard `tests/test_download_filename_contract.py` запрещает
конструкцию `filename=` вне helper. Claim
`deployment.health_readiness` v20 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Одиннадцатый срез.** Канонические bounded integer query-параметры классом
(`server/http/common/query_params.py`): все целочисленные query-параметры
Interaction-поверхностей — effects `limit`/`cursor`, memory conflicts/pinned
`limit`, memory-management `limit`, workspace tree `max_depth` — парсятся
одним парсером вместо голого `int()`, который принимал `1_0`, `+5`,
пробелы и не-ASCII цифры, дубли параметра молча разрешал первым значением,
а effects `cursor` выше int64 уходил в SQLite `OverflowError` (500) вместо
typed 400. Теперь: не более одного вхождения, каноническое написание
(ASCII-цифры, без знака кроме `-` там, где диапазон допускает отрицательные,
без ведущих нулей и `-0`), явные границы каждого endpoint'а (cursor —
`0..2**63-1`), oversized-значения отклоняются без конверсии; существующие
контракты сохранены — defaults, clamp `max_depth` в `0..12`, пустое значение
как default только там, где endpoint уже так делал (memory conflicts/pinned,
workspace tree), коды ошибок прежние. AST guard запрещает возврат голого
`int()` по query-производным значениям в `server/http/`. Честный остаток:
целочисленные поля JSON-тел (например triage `limit`, где bool проходит
`isinstance(int)`) — отдельный класс, этим срезом не закрыт; нечисловые
query-параметры (bool/enum) своих канонических правил здесь не получили.
Claim `deployment.health_readiness` v21 остаётся partial: судьба shim (TD)
и внешний остаток полного восстановления.

**Двенадцатый срез.** Строгие JSON-тела (E08, класс HTTP-парсинга). Один общий парсер
(`server/http/common/json_body.py`) для handlers, не пересекающихся с
открытыми PR: auth login, chatgpt-plan authorize/disconnect, decision
respond, desktop approvals, embeddings download, project command,
model qualify, slavik feedback/approve-session, workflow mode и
runtime-init (11 сайтов, AST guard против возврата `request.json()` в
этих файлах). Тело — один JSON-объект в UTF-8 без BOM: дублирующиеся
ключи на любой глубине (включая `\u0061`-алиас) — отказ, а не
last-wins (`{"confirm": false, "confirm": true}` больше не
подтверждает); `NaN`/`Infinity`/`-Infinity` и переполняющиеся
экспоненты (`1e999`) — отказ, а не неконечный float; lone surrogates в
ключах и значениях — отказ до persistence, валидная surrogate-пара
принимается; вложенность ограничена 100 (скобки в строках не
считаются), сверхглубокое тело — typed 400, а не `RecursionError`;
не-объект на верхнем уровне — прежний typed отказ. Error codes
handlers сохранены (`invalid_json`, у qualification —
`confirmation_required`, у chatgpt-plan — `invalid_request_error`),
кроме двух зафиксированных изменений для валидного JSON-не-объекта:
auth login `401 unauthorized` → `400 invalid_json` и embeddings
download `confirm_required` → `invalid_json` (отказ остаётся отказом,
проверено на реальных маршрутах, DOT P3 по #496),
сообщение статично и тело/детали парсера не отражает; транспортный
413 (client max size) больше не маскируется под синтаксическую
ошибку. Честный остаток: handlers открытых PR
(chat/plan/sessions/settings/memory/workspace/terminal/ui_chat) пока
на `request.json()` и тот же класс для них не закрыт — миграция после
их merge, claim не заявляет весь HTTP-слой. Claim
`deployment.health_readiness` v22 остаётся partial: судьба shim (TD),
внешний остаток полного восстановления и остаток JSON-класса выше.

**Тринадцатый срез.** Приватная атомарная запись конфигов классом:
`config/api_keys.py` и (после #491) `config/model_store.py` писали
атомарно и `0600` каждый своим кодом с лишним chmod по pathname,
остальные писатели голым
`write_text` (режим от umask, truncate-in-place, следование symlink в
цели) — `.run/ui_settings.json` двумя писателями
(`server/http/common/ui_settings.py`, `config/ui_embeddings_settings.py`;
policy profile/`yolo_armed`, provider_instances),
`config/tools_config.py` (shell/safe_mode), `config/shell_config.py`
(allowed_commands/sandbox_root), `config/memory_config.py`. Теперь все
семь сайтов идут через одну границу `config/private_json.py`
(перенос Intelligence-файлов согласован владельцем Muse 2, комментарий
в PR #484):
сериализация до касания цели, temp в том же каталоге `0600` до записи
payload независимо от umask, fsync, `os.replace` — читатель видит
старый или новый файл, не обрезанный; symlink в цели заменяется сам, а
не следует по чужому пути; существующий широкий режим затягивается
новым inode при перезаписи, hardlink-alias сохраняет старое содержимое;
сбой сериализации/записи прежний файл не трогает и temp не оставляет.
AST-guard запрещает возврат `write_text`/`write_bytes` в `config/*.py` и
ui_settings. Гарантия — только файлы, которые код создаёт или
переписывает: уже существующий файл с широким режимом, который после
обновления не переписывался, сохраняет режим до следующего сохранения;
проверка режимов старых файлов — отдельная операторская, без чтения
секретов, load-путь молча ничего не chmod'ит. Честный остаток:
read-modify-write ui_settings blob не транзакция (lost update
конкурентных savers не закрыт), parent-каталог не квалифицируется,
durability записи каталога при потере питания не заявляется. Claim
`deployment.health_readiness` v23 остаётся partial: судьба shim (TD),
внешний остаток полного восстановления и остаток JSON-класса выше.

**Четырнадцатый срез.** Приватный SSE — `no-store` классом (DOT P2
по #467): девятый срез сохранял явную директиву handler-а, и оба
SSE-потока (chat events, terminal stream) уходили с
`no-cache, no-transform`, а `no-cache` хранение не запрещает —
claim «каждый приватный ответ несёт `no-store`» был шире
реализации. Теперь оба потока отдают `no-store, no-transform`, а
hook девятого среза на приватном API-пути нормализует любую
директиву handler-а к `no-store` (сохраняется только
`no-transform`): `public`/`private`/`max-age` и дублирующиеся
заголовки `Cache-Control` не выживают, `Vary` read-views и не-API
ответы не тронуты. Guard-тест запрещает возврат литерала
`no-cache` в `server/`. Фактическое кэширование промежуточными
кэшами не проверялось — гарантия на уровне заголовка ответа
приложения; ошибки HTTP-парсера до маршрутизации — тот же
reverse-proxy seam. Claim `deployment.health_readiness` v24
остаётся partial: судьба shim (TD), внешний остаток полного
восстановления и остаток JSON-класса выше.

**Пятнадцатый срез.** Строгие JSON-тела — остаток двенадцатого закрыт
классом целиком: оставшиеся 38 сайтов `request.json()` в девяти
handlers (chat, plan, sessions, settings, memory, memory_management,
workspace, terminal, ui_chat) плюс два чтения тела отмены через
`request.text()` + `json.loads` (plan `_read_expected_plan_cancel_ids`,
ui_chat `_read_expected_stream_id`, где дублирующийся expected id
last-wins связывал отмену с чужим значением) переведены на общий
`server/http/common/json_body.py`. Парсер расширен параметрически, а
не копиями: `allow_empty`/`allow_null` — opt-in легальные формы, которые
handlers уже принимали (terminal create с defaults, memory triage
preview, plan binding, workspace git, безымянная отмена без тела);
present-but-unreadable тело везде отказ, включая memory delete confirm
(`{"confirm": false, "confirm": true}` больше не подтверждает).
Error codes handlers сохранены (`invalid_json`,
`invalid_plan_precondition`, `invalid_request_error`,
`memory_payload_invalid`), отражённый текст парсера в message ушёл
(статичное сообщение, как в двенадцатом срезе). Два зафиксированных
изменения формы отказа: malformed/non-object тело workspace git —
typed 400 `invalid_json` вместо необработанного 500 / downstream
normalize-ошибки; не-UTF8 тело отмены — 400 вместо 500; present-but-
unreadable тело terminal create и memory triage preview — 400
`invalid_json` вместо молчаливых defaults (пустое/`null` по-прежнему
defaults; Antigravity P2 по #513); транспортный
413 больше не маскируется под defaults/400 и в толерантных handlers
(terminal create, memory triage, settings provider probe/create). Guard-тест
расширен со списка файлов на весь `server/` (AST: `request.json()` и
`request.text()` запрещены, скан привязан к корню репо, пустой скан —
fail). Вне класса честно: исходящие `response.json()` (ответы внешних
API) и парсинг собственных ответов/файлов (`json.loads` в decision,
ui_settings, preferences_store, JWT-сегмент request_identity) — не
тела запросов. Claim `deployment.health_readiness` v25 остаётся
partial: судьба shim (TD) и внешний остаток полного восстановления;
остатка JSON-класса больше нет.

**Шестнадцатый срез.** Числовые поля JSON-тел классом целиком — честный
остаток одиннадцатого среза закрыт. `bool` — подкласс `int`, поэтому JSON
`true` проходил каждый `isinstance(value, int)` как единица: terminal
rows/cols (create молча давал 1 вместо default, resize принимал), memory
triage `limit` и counts, CAS ревизии edited plan в decision (`true`
проходил при revision=1), index вставки шага plan-edit и sampling-числа
chat (`temperature: true`). Один helper
`server/http/common/json_numbers.py` (`is_json_int`/`is_json_number`,
`type is int`, bool числом не является); мигрированы все 24 сайта
`isinstance(..., int/float)` в `server/http/` — включая уже
bool-исключавшие (settings, request_identity JWT dates, model config
snapshot) и чтения persisted JSON-состояния (workflow plan/packet
revision, workspace exit_code), чтобы класс не жил двумя формами.
AST guard `tests/test_json_int_fields.py` запрещает голый
`isinstance(..., int/float)` в `server/http/` (пустой скан — fail).
Семантика отказов сохранена: где bool раньше давал 1, теперь срабатывает
прежний путь не-числа (default, typed отказ, append в конец плана).
Вне класса честно: `isinstance(int)` вне `server/http/` (artifact
records уже bool-исключает, preferences/ui_session_storage — persisted
состояние своих подсистем) и нечисловые query-параметры. Claim
`deployment.health_readiness` v26 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Семнадцатый срез.** Нечисловые query-параметры классом целиком — честный
остаток одиннадцатого среза закрыт. Bool-параметры (models
`summary`/`strict`/`discovery_only`/`skip_custom_probe`, workspace tree
`recursive`, effects `include_gaps`) принимали `yes`/`on`/`TRUE`/пробелы, а
мусор молча означал false; enum (`lane`, `format`) нормализовались
strip/lower, `format=tar` молча давал не-zip форму; дубли любого
query-параметра везде разрешались первым значением (`view=settings&view=x`
проходил, дублирующий `principal_id` сравнивался только по первому,
`session_id` привязывал первую сессию). Теперь каждое чтение query в
`server/http/` идёт через `server/http/common/query_params.py`: параметр
присутствует не более одного раза, bool — только `1`/`true`/`0`/`false`
(написания, которые UI и effects API уже шлют), enum (`lane`, `format`,
`view`, `outcome`) — только точные значения, остальное — typed 400
существующими кодами handler-ов (новые только `invalid_include_gaps`,
`invalid_principal_id`, `invalid_run_id`, `memory_page_cursor_invalid` по
аналогии с соседними); свободные значения (`path`, `provider`, `cursor`,
`after`, `run_id`) смысл сохраняют, отказывается только дублирование;
дублирующий `session_id` — неоднозначная привязка. Follow-up по DOT P2:
неоднозначность не схлопывается в «отсутствует» (отсутствие — команда
создать и сохранить новую сессию): дублирующий `session_id`, дублирующий заголовок
`X-Slavik-Session` и конфликт header/path/query, называющих разные сессии, — typed 400
`session_scope_mismatch` до `get_or_create_session`, записи сессии не
создаётся; совпадающие источники — одна привязка, отсутствующая привязка
по-прежнему создаёт ровно одну сессию. AST guard `tests/test_canonical_query_params.py`
запрещает прямое `.query.get` вне helper (пустой скан — fail). Вне класса
честно: неизвестные query-параметры endpoint-ов по-прежнему игнорируются
(неизвестный параметр не отказ), `provider` — открытый набор (custom
instances), его значение валидирует существующий normalize. Claim
`deployment.health_readiness` v28 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Восемнадцатый срез.** `Referrer-Policy: no-referrer` классом по всем
ответам приложения — остаток десятого среза закрыт в части, принадлежащей
приложению: ни один ответ заголовок не нёс, и браузер по умолчанию
(`strict-origin-when-cross-origin`) отдавал origin закрытой поверхности
внешним целям навигации из UI, хотя её URL могут нести session/path в
query. Теперь политика ставится из той же одной точки
`on_response_prepare`, что anti-framing/nosniff: UI index, статика, API
JSON, SSE, download, redirect и ошибки роутера/middleware, включая unauth
401; более слабое и дублирующееся значение handler-а не выживает
(присвоение заменяет все значения), guard-тест запрещает второй сайт
`Referrer-Policy` в `server/` вне hook. Серверных потребителей `Referer`
в `server/` нет, внешние ссылки UI уже `noreferrer`, поэтому same-origin
навигация ничего не теряет. HSTS честно по-прежнему не заявляется:
приложение TLS не терминирует, заголовок и гарантия на весь ingress — за
TLS/reverse proxy, как и ошибки HTTP-парсера до маршрутизации. Claim
`deployment.health_readiness` v29 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Девятнадцатый срез.** `Permissions-Policy` классом по всем ответам
приложения: ни один ответ политику не нёс, и browser capabilities на
закрытой owner/member поверхности не были ограничены документом — скрипт
в этом origin мог запрашивать camera/geolocation/payment/usb и т.п. Аудит
`ui/src` + `server/`: продукт использует только microphone (STT-диктовка,
audio-only `getUserMedia`) и clipboard-write, iframe-потребителя нет.
Теперь из той же одной точки `on_response_prepare`: `microphone=(self)`,
`clipboard-write=(self)`, а неиспользуемые device/sensor/payment
возможности (camera, geolocation, display-capture, payment, usb, serial,
bluetooth, hid, midi, magnetometer, gyroscope, accelerometer,
ambient-light-sensor, battery, idle-detection, local-fonts,
screen-wake-lock, xr-spatial-tracking) — пустой allowlist `=()`, то есть
запросить их из этого origin нельзя вовсе. Более слабое и дублирующееся
значение handler-а не выживает; guard-тест запрещает второй сайт
`Permissions-Policy` в `server/` вне hook. Fullscreen/autoplay/
picture-in-picture и publickey-credentials политикой не ограничиваются —
не device/sensor/payment класс этого среза, честно не заявляются. HSTS
по-прежнему за TLS-прокси. Claim `deployment.health_readiness` v30
остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.

**Двадцатый срез.** Остаток девятнадцатого среза закрыт:
fullscreen/autoplay/picture-in-picture и publickey-credentials теперь
ограничены той же политикой из той же одной точки. Аудит `ui/src`:
fullscreen, picture-in-picture и WebAuthn продукт не использует вовсе
(`requestFullscreen`/`pictureInPicture`/`publicKey` отсутствуют), поэтому
`fullscreen=()`, `picture-in-picture=()`,
`publickey-credentials-get=()` и `publickey-credentials-create=()` —
пустой allowlist. Autoplay продукт использует: TTS
(`use-tts-audio-player.ts`) играет через `new Audio().play()` после
async fetch, и `autoplay=()` сломал бы озвучку, поэтому
`autoplay=(self)` — та же форма, что microphone/clipboard-write, без
делегации iframe-потребителю (его нет). Более слабое и дублирующееся
значение handler-а по-прежнему не выживает, guard второго сайта уже
покрывает политику целиком. Честный остаток: прочие возможности
Permissions-Policy вне названных классов (например web-share,
encrypted-media) политикой не ограничены и не заявляются; HSTS
по-прежнему за TLS-прокси. Claim `deployment.health_readiness` v31
остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.

**Двадцать первый срез.** Остаток двадцатого среза закрыт в объёме
документированных возможностей `Permissions-Policy`: аудит `ui/src`
(включая ветку #503, только чтение) показал, что продукт не использует
clipboard-read (вставка пользователем через `clipboardData` события —
не Clipboard API), encrypted-media, web-share, gamepad,
speaker-selection, storage-access, identity-credentials-get,
otp-credentials, window-management, attribution-reporting,
browsing-topics, private-state-token-issuance/-redemption,
compute-pressure, captured-surface-control,
ch-ua-high-entropy-values, deferred-fetch/-minimal,
cross-origin-isolated, language-detector, language-model, translator,
summarizer, on-device-speech-recognition, unload и
web-app-installation — все получают пустой allowlist `=()` из той же
одной точки `on_response_prepare`; более слабое и дублирующееся
значение handler-а не выживает, guard второго сайта уже покрывает
политику целиком. Честно не ограничиваются: `aria-notify`
(канал объявлений для скринридеров, не powerful capability) и
`local-network`/`loopback-network`/`local-network-access` (продукт сам
может отдаваться с loopback, LAN или Tailscale, и ограничение
local/loopback-запросов могло бы сломать его собственный same-origin
API); будущие токены вне документированного реестра не заявляются.
HSTS по-прежнему за TLS-прокси. Claim
`deployment.health_readiness` v32 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Двадцать второй срез.** Cross-origin политики классом по всем ответам
приложения: ни один ответ не нёс `Cross-Origin-Opener-Policy` /
`Cross-Origin-Resource-Policy` — документ закрытой поверхности делил
browsing-context group с cross-origin opener-ом, а ответы, статика и
download могли встраиваться cross-origin no-cors потребителем. Аудит
`ui/src` (включая ветку #503, только чтение): единственный
`window.open` (авторизация ChatGPT-plan) сам ставит `tab.opener=null` и
уходит cross-origin без opener-коммуникации; iframe/embed/service-worker
потребителей нет, CORS не предлагается. Теперь из той же одной точки
`on_response_prepare`:
`Cross-Origin-Opener-Policy: same-origin` и
`Cross-Origin-Resource-Policy: same-origin`; более слабое и
дублирующееся значение handler-а не выживает, guard-тест запрещает
второй сайт обоих заголовков в `server/` вне hook.
`Cross-Origin-Embedder-Policy` честно не вводится: UI может рендерить
внешние подресурсы (markdown), `require-corp` — отдельное решение с
аудитом внешних загрузок. HSTS по-прежнему за TLS-прокси. Claim
`deployment.health_readiness` v33 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Двадцать третий срез.** CSP-директивы без fallback к `default-src`
классом по всем ответам приложения: CSP нёс только
`frame-ancestors 'none'`, а `base-uri`/`form-action` от
`default-src` не наследуются (и явного `object-src 'none'`, который
строго сильнее любого handler `default-src 'self'`, не было) —
внедрённый `<base>` мог бы
перенаправить относительные URL документа, `<object>`/`<embed>` —
загрузить плагинный/внешний контент, форма — отправить данные
закрытой поверхности cross-origin. Аудит `ui/src` (включая ветку
#503, только чтение): `<base>`/`<object>`/`<embed>`/`<iframe>`/
worker/service-worker/manifest нет; формы только AuthGate и
plan-panel, обе `onSubmit` с `preventDefault` и без `action`
(native submit ушёл бы на свой origin). Теперь та же одна точка
`on_response_prepare` форсит в каждом CSP-заголовке ответа
`frame-ancestors 'none'`, `base-uri 'none'`, `object-src 'none'` и
`form-action 'self'`; handler-директивы сохраняются, слабые значения
этих четырёх не выживают, мульти-CSP не теряется, guard запрещает
второй сайт `Content-Security-Policy` в `server/`. Полный CSP
(`script-src`/`img-src` и т.п.) и COEP честно не вводятся: UI может
рендерить внешние подресурсы markdown — отдельный аудит. HSTS
по-прежнему за TLS-прокси. Claim `deployment.health_readiness` v34
остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.

**Двадцать четвёртый срез.** Полный CSP ресурсных директив классом по
всем ответам приложения — аудит внешних подресурсов (честный остаток
#526/#528) проведён по `ui/src` на main и в ветке #503 (только
чтение). Находка аудита: `@monaco-editor/react` без `loader.config`,
поэтому `@monaco-editor/loader` по умолчанию грузит Monaco (скрипты,
стили, шрифт codicon, blob-воркеры) с `cdn.jsdelivr.net`, хотя в
зависимостях `monaco-editor` другой версии; остальное same-origin:
vite-бандл без inline-скриптов и eval, shiki oniguruma компилирует
встроенный wasm, fetch/EventSource только `/ui/api`, своих вебшрифтов
нет, TTS и превью вложений — `blob:`, markdown может рендерить
внешние картинки, inline style-атрибуты и стили Monaco требуют
`style-src 'unsafe-inline'`, iframe/manifest/worker/service-worker в
продукте нет. Теперь та же одна точка `on_response_prepare` форсит в
каждом CSP-заголовке ответа `default-src 'self'`, `script-src 'self'
'wasm-unsafe-eval' https://cdn.jsdelivr.net/npm/monaco-editor@0.55.1/`, `style-src 'self'
'unsafe-inline' https://cdn.jsdelivr.net/npm/monaco-editor@0.55.1/`, `img-src 'self' data:
blob: http: https:`, `font-src 'self' data:
https://cdn.jsdelivr.net/npm/monaco-editor@0.55.1/`, `connect-src 'self'`, `media-src 'self'
blob: data:`, `worker-src 'self' blob:`, `frame-src 'none'`,
`manifest-src 'none'` рядом с уже форсируемыми
`frame-ancestors`/`base-uri`/`object-src`/`form-action`; слабые
handler-значения не выживают, мульти-CSP не теряется, guard второго
сайта `Content-Security-Policy` в `server/` уже есть. COEP честно не
вводится: `require-corp` сломал бы CDN-Monaco и внешние
markdown-картинки без CORP, `credentialless` — отдельное решение.
Честный остаток: доверие к закреплённому пути пакета Monaco на
jsdelivr в script/style/font-src (весь публичный CDN-хост не
разрешён — это был бы обход script-src через любой другой пакет;
pin связан с версией Monaco по умолчанию у loader, её смена ломает
редактор закрыто до обновления пути) до локальной сборки Monaco
(следующий кандидат, UI-файлы #503 этим
срезом не трогаются), внешние markdown-картинки (`img-src http:
https:`), `style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki;
HSTS по-прежнему за TLS-прокси. Claim `deployment.health_readiness`
v35 остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.

**Двадцать пятый срез.** Локальная сборка Monaco вместо CDN —
честный остаток двадцать четвёртого среза закрыт. `@monaco-editor/react`
без `loader.config` грузил Monaco 0.55.1 (скрипты, стили, шрифт
codicon, воркеры) с публичного CDN по умолчанию `@monaco-editor/loader`,
хотя `monaco-editor` 0.58.0 уже был в зависимостях: работающий редактор
не был тем, что закрепляет lockfile, а CSP вынужден был доверять
pinned CDN-пути в script/style/font-src. Теперь
`ui/src/features/workspace/monaco-setup.ts` отдаёт loader-у локальный
`monaco-editor` через `loader.config({ monaco })` и регистрирует
`MonacoEnvironment` с vite `?worker`-воркерами (editor/json/css/html/
typescript по exports-карте пакета 0.58); редакторная панель импортирует
setup до монтирования `Editor`, а сама панель грузится lazy-чанком из
`workspace-ide`, поэтому Monaco (4,26 MB, gzip 1,10 MB) не утяжеляет
главный бандл (571 kB) и скачивается только при открытии workspace IDE.
CSP в той же одной точке `on_response_prepare` больше не называет ни
одного внешнего origin: `script-src 'self' 'wasm-unsafe-eval'`,
`style-src 'self' 'unsafe-inline'`, `font-src 'self' data:`; guard
`tests/test_monaco_local_bundle.py` запрещает CDN-хосты в `ui/src` и в
серверном CSP и требует локальную связку (пустой скан — fail), иначе
loader молча вернулся бы к CDN-дефолту. Сборка проверена локально:
typecheck чист, vite build — воркеры и codicon в dist same-origin,
UI-тесты 567/567 (jsdom-полифиллы `CSS.escape`/`matchMedia` в
test-setup: реальный Monaco теперь монтируется и в тестах). Честный
остаток: строка CDN-дефолта остаётся внутри бандла
`@monaco-editor/loader` как мёртвый дефолт — запрос к ней запрещён CSP
`script-src 'self'`, а guard не даёт связке исчезнуть; внешние
markdown-картинки (`img-src http: https:`), `style-src 'unsafe-inline'`,
`'wasm-unsafe-eval'` для shiki; COEP `credentialless` — отдельное
решение, HSTS за TLS-прокси; неизвестные query-параметры игнорируются.
Claim `deployment.health_readiness` v36 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.

**Двадцать шестой срез.** Неизвестные query-параметры классом по
API-поверхностям — честный остаток семнадцатого/двадцать пятого срезов
закрыт. Все параметры, которые API читает, уже каноничны (написания,
границы, дубли отказаны), но параметр, которого endpoint не знает,
молча игнорировался везде: опечатка `?summry=1`/`?limt=5` тихо меняла
смысл запроса, а `session_id` на endpoint-е без session-привязки молча
не привязывал ничего. Теперь контракт закрыт по прецеденту
`effects_gate`: реестр `server/http/query_gate.py` называет каждую
API-маршрутизацию (`/ui/api/`, `/v1/`, `/slavik/`; 110 маршрутов) с
точным набором имён параметров, которые читает её handler, включая
транзитивную привязку `session_id` через
`_resolve_ui_session_id_for_principal` (в том числе memory
delete preview/confirm, чей общий `_handle` парсит `limit`/`cursor`
для всех действий), а middleware в одной точке после auth и
effects-gate отказывает неизвестному имени typed 400
`unknown_query_parameter` до handler-а — до создания сессии и любого
side effect; имя параметра клиенту не эхоится, метрика считает только
класс поверхности. Inventory+AST guard
`tests/test_unknown_query_params.py` сверяет реестр с
зарегистрированными маршрутами и с фактическими чтениями handler-ов
(транзитивно, с разрешением реэкспортов shim `server.http_api`, пустой
скан — fail); совпавший API-маршрут вне реестра не допускает
ни одного параметра. Аудит UI на main и в ветке #503 (только чтение): клиент
шлёт только известные параметры. Честно вне класса: документ,
статика и `/healthz` — deep-link, tracking-параметры, возврат
Cloudflare Access и health-пробы не ломаются, UI `location.search` не
читает; несовпавшие пути сохраняют роутерные 404/405. Честный
остаток: внешние markdown-картинки (`img-src http: https:`),
`style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение, HSTS за TLS-прокси. Claim
`deployment.health_readiness` v37 остаётся partial: судьба shim (TD)
и внешний остаток полного восстановления.

**Двадцать седьмой срез.** Typed-отказы роутера (404/405) классом по
машинным поверхностям. Все handler-отказы API уже были typed JSON с
стабильным `error.code`, но два отказа, которые handler не производит,
— несовпавший путь и совпавший путь с неверным методом — отвечали
голым `text/plain` роутера aiohttp («404: Not Found» / «405: Method
Not Allowed») на `/ui/api/`, `/v1/`, `/slavik/` и `/healthz`: клиент,
парсящий `error.code` (UI, automation), ломался ровно на отказах «этого
endpoint-а нет / не этим методом», а `Allow` при 405 не был закреплён
никаким контрактом. Теперь одна точка
(`server/http/router_errors.py`, внешняя middleware) переводит
`HTTPNotFound`/`HTTPMethodNotAllowed` на машинных поверхностях в typed
JSON (`not_found` / `method_not_allowed`), `Allow` сохраняется дословно
и дублируется в `details.allow`, классификация — по нормализованному
пути (повторные слэши и dot-сегменты, то же правило, что у
cache-контракта, теперь одна общая функция), путь клиента не эхоится,
метрика `router_refusals_total` — только класс поверхности и причина.
Inventory-тест проходит OPTIONS по каждому зарегистрированному
API-маршруту (пустой скан — fail): typed 405, `Allow` называет все
зарегистрированные методы пути (литеральный путь, совпадающий с
соседним pattern-ресурсом, честно получает и его методы от роутера).
Precedence не меняется: unauth API по-прежнему 401 до роутера
(существование маршрутов не утекает), cross-site мутация — 403
`invalid_origin`, даже если метод тоже неверный; CORS не изобретается
— OPTIONS это typed 405 с `Allow`. Документ и статика честно вне
класса: браузерная поверхность, plain-отказ роутера остаётся; ошибки
HTTP-парсера до маршрутизации — тот же reverse-proxy seam. Честный
остаток: внешние markdown-картинки (`img-src http: https:`),
`style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение, HSTS за TLS-прокси. Claim
`deployment.health_readiness` v38 остаётся partial: судьба shim (TD)
и внешний остаток полного восстановления.

**Двадцать восьмой срез.** Content-Type контракт тел запросов классом.
Строгий JSON-парсер — одна точка, через которую проходят все
JSON-читатели `/ui/api/`, `/v1/` и `/slavik/`, — Content-Type вообще не
смотрел: валидный JSON-объект принимался под `text/plain`,
`application/x-www-form-urlencoded` (дефолт `curl -d`) и без заголовка,
хотя два handler-а (memory delete, ChatGPT-plan actions) уже требовали
`application/json` — и то через `request.content_type`, который
пропускает любой `charset` при UTF-8-only парсере, берёт первый из
дублей заголовка и первый из дублей параметра. Неизвестные заголовки
закрытым реестром не закрываются: браузер, Cloudflare и proxy шлют
произвольный набор, такой реестр сломал бы легитимных клиентов и
требовал бы отдельного решения. Теперь та же одна точка
(`server/http/common/json_body.py`) принимает присутствующее JSON-тело
только при ровно одном `Content-Type: application/json`, где из
параметров допустим только `charset=utf-8`: vendor `+json`, другой
charset, дубль заголовка/параметра, form/text-тип или отсутствие
заголовка — typed 415 `unsupported_media_type` до парсинга и любого
side effect, метрика `unsupported_media_type_denials_total` только по
классу поверхности, объявленный тип клиенту не эхоится. Отсутствующее/
пустое тело у `allow_empty` handler-ов по-прежнему не требует
заголовка (UI шлёт bodyless POST именно так), но присутствующее
значение (`null`, объект) под чужим типом отказывается и там.
Memory/ChatGPT-plan pre-check-и судят тем же предикатом и сохраняют
свои коды отказа; прямые вызывающие `read_json_object` сохраняют
доменный отказ на то же отклонение, как уже было для невалидного JSON.
Единственная multipart-поверхность (STT) на не-multipart объявленный
тип отвечает тем же typed 415 вместо generic 400 (после owner-гейта,
до проверки ключа провайдера; отсутствующий boundary остаётся
malformed multipart 400). AST guard: все чтения тел и суждения о
Content-Type — только в `json_body`, кроме единственного
`request.multipart()` STT, пустой скан — fail. Аудит UI на main и в
ветке #503 (только чтение): все JSON-тела шлются с
`application/json`. Честный остаток: тело на маршрутах, которые его
никогда не читают, по-прежнему игнорируется; `Content-Encoding`
обрабатывает транспорт aiohttp (gzip прозрачно распаковывается до
парсера) и этим контрактом не закрыт; внешние markdown-картинки
(`img-src http: https:`), `style-src 'unsafe-inline'`,
`'wasm-unsafe-eval'` для shiki; COEP `credentialless` — отдельное
решение, HSTS за TLS-прокси. Claim `deployment.health_readiness` v39
остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.


**Двадцать девятый срез.** Тело запроса на маршрутах, которые его
никогда не читают, классом — честный остаток двадцать восьмого
среза. Транзитивный AST-аудит handler-ов: из 111 API-маршрутов и
`/healthz` тело не читают 52 (43 GET, 5 POST — logout,
ollama/start, sessions create, workspace/index, terminal/close,
3 DELETE и healthz), и присутствующее тело там молча
игнорировалось: `POST /ui/api/sessions {"title": ...}` создавал
сессию без title, GET с телом-фильтром отвечал без фильтра,
DELETE с `{"force": true}` удалял без force — клиент был уверен,
что параметры применены. Гейт по методу невозможен: GET
`/ui/api/memory/items` и DELETE `/ui/api/workspace/file` тело
читают. Теперь закрытый реестр `server/http/body_gate.py` называет
все 52 маршрута, а middleware после auth, effects-disabled и
unknown-query гейтов (precedence 401/503/unknown-query сохранена)
отказывает объявленному framing-ом телу (`Content-Length` больше
нуля или любой `Transfer-Encoding`, включая пустой chunked) typed
400 `unexpected_body` до handler-а и любого side effect; тело для
решения не читается, метрика `unexpected_body_denials_total` только
по классу поверхности, содержимое клиенту не эхоится. Bodyless и
явный `Content-Length: 0` работают как раньше — UI на всех пяти
POST шлёт именно без тела (проверено по main, ветку #503 не
трогала), один тест-клиент с `json={}` на sessions create приведён
к тому же виду. Документ/статика честно вне класса, unmatched —
404/405 роутера. Guard: реестр равен фактическому множеству
нечитающих маршрутов по транзитивному AST (квалифицированные и
прямые чтения, re-export через shim; посторонний `.read()` маршрут
не освобождает), пустой скан — fail. Честный остаток:
`Content-Encoding` обрабатывает транспорт aiohttp (gzip прозрачно
распаковывается, размер ограничен `client_max_size`) и контрактом
не закрыт — отказ от gzip мог бы сломать легитимных
automation-клиентов, это отдельное решение; внешние
markdown-картинки (`img-src http: https:`), `style-src
'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение, HSTS за TLS-прокси. Claim
`deployment.health_readiness` v40 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.


**Тридцатый срез.** Accept-контракт ответов классом — кандидат из
остатка двадцать девятого среза. `Accept` не читался нигде в
`server/`: клиент, объявивший только `text/csv` или
`application/json;q=0`, молча получал JSON, а POST-мутация уже
выполнялась до того, как клиент узнавал, что ответ он не
принимает; SSE-маршруты отдавали `text/event-stream` клиенту,
просившему только JSON, TTS — `audio/*` просившему JSON. Теперь
успешные представления закрыты реестром `server/http/accept_gate.py`:
все 111 машинных маршрутов (`/ui/api/`, `/v1/`, `/slavik/` и
`/healthz`) отвечают `application/json;charset=utf-8`, кроме шести
особых — два SSE (`text/event-stream`), TTS (`audio/mp3`/`audio/wav`,
написание handler-а) и три download с типом по файлу. Строгий
RFC 9110 парсер: media ranges, `q`-веса, специфичность exact с
параметрами > exact > `type/*` > `*/*`, параметры до `q` обязаны
совпадать с представлением, после `q` — accept extensions и диапазон
не сужают; битый диапазон/`q`/противоречивый дубль — typed 400
`invalid_accept`, пустой `Accept` не принимает ничего — 406.
Middleware после auth/effects/unknown-query/unexpected-body
(precedence 401/503/400 сохранена): фиксированный тип, исключённый
`Accept`, — typed 406 `not_acceptable` до handler-а и side effect;
переменный download-тип судится по фактическому успешному ответу
(GET, side effect нет) и заменяется тем же 406; ошибки handler-а не
заменяются — typed error JSON единственный канал отказа, включая
сам 406. Отсутствующий `Accept`, `*/*`, `application/*` и браузерные
fetch/EventSource/download-значения работают как раньше; gated
ответы несут `Vary: Accept`, метрика `accept_denials_total` только
surface+reason, объявленное клиентом не эхоится. Документ/статика
вне класса, unmatched — 404/405. Guard: AST-скан всех конструкций
ответов в `server/` равен известным особым сайтам, пустой скан —
fail. Честный остаток: формат TTS внутри `audio/*` (`audio/wav`-only
клиент при mp3-запросе) судится по фактическому ответу после
синтеза — тело ради формата middleware не читает;
`Content-Encoding` обрабатывает транспорт aiohttp (gzip прозрачно
распаковывается, размер ограничен `client_max_size`) и контрактом
не закрыт — отказ от gzip мог бы сломать легитимных
automation-клиентов, это отдельное решение; внешние
markdown-картинки (`img-src http: https:`),
`style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение, HSTS за TLS-прокси. Claim
`deployment.health_readiness` v41 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.



**Тридцать первый срез.** Условные запросы (precondition headers)
классом — кандидат из остатка тридцатого среза. Из 111 машинных
маршрутов (`/ui/api/`, `/v1/`, `/slavik/`, `/healthz`) `If-Match`
читали только три CAS-маршрута (личные настройки, session security,
delete-last-message), а `If-None-Match`, `If-Modified-Since`,
`If-Unmodified-Since` и `If-Range` не читались нигде в `server/`:
`ETag` отдаёт один маршрут, `Last-Modified` — ни одного, ответы
`no-store`, валидатора для ревалидации нет. Объявленное предусловие
(`If-Match` на обычной мутации, `If-None-Match: *` на создании,
`If-Unmodified-Since` на записи) молча получало безусловное
выполнение; дубль `If-Match` на CAS-маршруте молча оставлял первое
значение, installation-ветка `POST /ui/api/settings` `If-Match`
игнорировала. Теперь закрытый реестр
`server/http/conditional_gate.py` называет три CAS-потребителя, а
middleware после auth/effects/unknown-query/unexpected-body/accept
(precedence 401/503/400/406 сохранена) отказывает typed 400
`unsupported_conditional_request` до handler-а и side effect любому
объявлению, которое никто не оценивает: четыре заголовка выше на
любом машинном маршруте, `If-Match` вне CAS-реестра, дубль
`If-Match` на CAS-маршруте; installation-ветка settings отказывает
`If-Match` в handler-е до мутации. Три CAS-маршрута сохраняют точную
прежнюю семантику и коды (428/400/409). Это строже RFC-правил
игнорирования для части комбинаций, сознательно: объявленное
условие, которое API не оценивает, — явный отказ, а не тихое
расхождение. `Range` сам по себе честно вне отказа: RFC 9110
разрешает серверу его игнорировать, download-resume получает полный
200 как раньше; `If-Range` отказывается, потому что обусловленный
им диапазон никогда не оценивается. Документ/статика вне класса
(FileResponse оценивает условия сам), unmatched — 404/405, метрика
`conditional_request_denials_total` только surface+reason,
объявленное не эхоится. Guard: AST-скан литералов условных и
validator-заголовков в `server/` равен известным сайтам (гейт, три
CAS-чтения, одна `ETag`-эмиссия), пустой скан — fail; реестр обязан
существовать в реальной таблице маршрутов. Честный остаток:
`Content-Encoding` обрабатывает транспорт aiohttp (gzip прозрачно
распаковывается, размер ограничен `client_max_size`) и контрактом
не закрыт — отказ от gzip отдельное решение; внешние
markdown-картинки (`img-src http: https:`),
`style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение, HSTS за TLS-прокси. Claim
`deployment.health_readiness` v42 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.

**Тридцать второй срез.** Объявленные намерения клиента
(`Prefer` / `Expect` / `only-if-cached`) классом — кандидат из
остатка тридцать первого среза. `Prefer`, `Expect` и запросный
`Cache-Control` не читались нигде в `server/` (`Cache-Control`
только эмитится `no-store`), `Preference-Applied` не отдавал ни
один маршрут: клиент, объявивший `Prefer: return=minimal`,
`wait=N`, `handling=strict` или `respond-async`, молча получал
синхронное полное выполнение и полную репрезентацию; `Expect` с
любым значением кроме `100-continue` транспорт aiohttp отказывал
до auth голым `text/plain` 417 с эхом объявленного значения;
`Cache-Control: only-if-cached` молча получал свежий ответ
origin-а, хотя кэша нет и RFC 9111 требует 504. Теперь закрытый
гейт `server/http/client_intent_gate.py` после conditional
(precedence 401/503/400/406 сохранена): любой `Prefer` на
машинном маршруте — typed 400 `unsupported_preference`, `Expect`
не ровно один `100-continue` — typed 417 `expectation_failed`,
`only-if-cached` — typed 504 `only_if_cached_unsatisfied`, всё до
handler-а и side effect, объявленное не эхоится, метрика
`client_intent_denials_total` только surface+reason. Отказ по
`Prefer` строже advisory-модели RFC 7240, сознательно, та же
позиция, что у conditional-среза. Суд `Expect` вынесен из
транспорта за гейты: `ClientIntentUrlDispatcher` регистрирует
машинные маршруты с deferring expect-handler-ом (ровно один
`100-continue` отвечает как раньше) и переоборачивает router
404/405 на машинных путях, чтобы pre-auth 417 не предвосхищал
typed отказ. Честно вне отказа: сам `100-continue`, остальные
директивы запросного `Cache-Control` (`no-cache`/`no-store`/
`max-age` уже удовлетворены — ответы свежие и `no-store`, fetch
cache modes не ломаются), `Accept-Language`/`Priority` (браузер
шлёт сам); документ/статика вне класса (транспортный 417 там
остаётся), unmatched — 404/405. Guard: AST-скан литералов
`prefer`/`expect`/`preference-applied`/`only-if-cached` в
`server/` равен сайтам гейта, пустой скан — fail. Честный
остаток: `Accept-Encoding`/`Content-Encoding` — отдельное решение
о сжатии, внешние markdown-картинки (`img-src http: https:`),
`style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение, HSTS за TLS-прокси. Claim
`deployment.health_readiness` v44 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.
**Тридцать третий срез.** Дубли singleton-заголовков запроса классом —
остаток класса дублей после query/Content-Type/If-Match/X-Slavik-Session.
Остальные singleton-заголовки, которые читает сервер, читались
`headers.get`/`cookies.get` first-wins: продублированный
`Authorization`/`Cf-Access-Jwt-Assertion`/UI auth cookie молча оставлял
первое значение (неоднозначный credential разрешался порядком заголовков,
который proxy или smuggled-запрос может переставить), дубль
`Origin`/`Sec-Fetch-Site` — первую аттест��цию, дубль `Idempotency-Key` —
первую идентичность попытки, дубль `Last-Event-ID` — первый курсор
replay. Теперь одна точка `server/http/common/singleton_headers.py`
(`single_header`/`single_cookie_value`): дубль — неоднозначность, даже
при совпадающих значениях. Credential-дубль не аутентифицирует ничего и
не даёт CSRF-exemption (401 прежним путём), аттест��ция-дубль ничего не
аттестует (403 `invalid_origin`; chatgpt-plan и memory-management
отказывают так же своими кодами), дубль `Idempotency-Key` — typed 400
`duplicate_idempotency_key` до любого side effect на ui chat, plan
execute и `/v1` chat (чтение вынесено в начало handler-ов, сессия при
отказе не создаётся), дубль `Last-Event-ID` не называет позицию replay
и уходит в существующий `resync_required` на обеих SSE-поверхностях
вместо replay с первого значения. Чтения `If-Match` CAS-сайтов и
multipart part `Content-Type` приведены к той же одно-значной форме
(conditional gate дубль и так отказывает до handler-а). List-заголовки
(`Accept`, `X-Forwarded-Proto`) сохраняют list-семантику; дубль `Host` (транспорт aiohttp его не отвергает,
`request.host` first-wins) — та же неоднозначная аттест��ция в CSRF
guard и chatgpt-plan; дубль `Content-Length` отвергает транспорт
aiohttp до маршрутизации — тот же reverse-proxy seam, что у ошибок
парсера. AST guard
`tests/test_singleton_header_contract.py` запрещает first-wins чтения
singleton-заголовков в `server/` (пустой скан — fail). Claim
`deployment.health_readiness` v43 остаётся partial: судьба shim (TD)
и внешний остаток полного восстановления.

**Тридцать четвёртый срез.** Контракт `Content-Encoding` тел запросов
классом — честный остаток срезов 28–31. Заголовок не читался нигде в
`server/`, а транспорт aiohttp распаковывает ровно одно написание —
один заголовок со значением точно `gzip` или `deflate`
(`client_max_size` — по распакованному телу). Всё остальное молча
расходилось с объявленным (замерено на закреплённом aiohttp): список
codings (`gzip, gzip`, `identity, gzip`), регистровый вариант
(`GZIP` транспорт пытается inflate-ить и падает при чтении тела),
хвостовой пробел, `x-gzip`, параметр (`gzip; foo=bar`,
`identity;q=0`), неизвестный coding (`foo`, `compress`) и пустое
значение доходили до handler-а сырыми, всё ещё закодированными
байтами — корректно закодированное тело падало вводящим в заблуждение
`invalid_json`, а plain-тело молча принималось под coding-ом, который
никогда не применялся; дубль заголовка распаковывался один раз
first-wins. Теперь одна точка `server/http/content_encoding_gate.py`
после conditional-гейта (precedence 401/503/400/406 сохранена):
на совпавшем машинном маршруте проходят только отсутствие заголовка
и ровно один заголовок со значением точно `gzip`/`deflate`/`identity`
(identity — объявленный pass-through, который транспорт и делает;
легитимные gzip/deflate automation-клиенты не ломаются), любое другое
объявление — typed 415 `unsupported_content_encoding` до handler-а и
любого side effect, объявленное не эхоится, метрика
`content_encoding_denials_total` только surface+reason; объявленное
тело перед отказом дренируется bounded (`client_max_size`, ошибки
decode игнорируются), иначе ответ поверх непрочитанного тела гоняется
с RST и клиент может потерять typed отказ целиком. Тело, объявленное
`gzip`/`deflate`, но не декодирующееся, — тот же класс при чтении:
транспортный `RequestPayloadError` (не `HTTPException`) в единственном
JSON-читателе становится typed 400 `content_decoding_failed`, а
единственный multipart-читатель (STT) сохраняет свой typed отказ;
413 по распакованному размеру пробрасывается как раньше. AST guard:
гейт — единственный сайт суждения `Content-Encoding` в `server/`,
читатели тела — известные два сайта (единственный JSON-читатель,
он же дренирует отказанное тело, и multipart-читатель STT),
пустой скан — fail. Честный
остаток: `br`/`zstd` до гейта не доходят — парсер aiohttp отказывает
им на headers-complete до auth своим голым 400 с именем coding-а, а
недекодирующееся тело в одном сегменте с заголовками может упасть
там же до dispatch (тот же parser seam, что дубль `Content-Length`;
whole-ingress гарантия — reverse proxy); что дошло до гейта или
читателя тела — всегда typed. Внешние markdown-картинки
(`img-src http: https:`), `style-src 'unsafe-inline'`,
`'wasm-unsafe-eval'` для shiki; COEP `credentialless` — отдельное
решение, HSTS за TLS-прокси. Claim `deployment.health_readiness`
v45 остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления. #545 (client-intent) сел первым с claim v44, этот
срез перебазирован поверх него с перенумерацией claim в v45.

**Тридцать пятый срез.** Валидатор версии download-представлений —
DOT P2 по Range-срезу (#554): диапазон выбирал байты текущего тела
без валидатора, поэтому файл, артефакт или набор архива,
изменившиеся между первым ответом и resume, склеивались в две
версии, а `If-Range` отказывался conditional-гейтом как
неоцениваемое условие. Теперь каждый ответ с представлением
(200/206/416 на трёх download-маршрутах) несёт сильный `ETag` —
domain-separated SHA-256 точных байтов из единственного
`download_response` (zip download-all байт-детерминирован, его
валидатор стабилен между генерациями; те же байты — тот же
валидатор на любом маршруте, изменившиеся — другой), и `If-Range`
оценивается против него только на этих маршрутах (реестр
`IF_RANGE_ROUTES` в conditional-гейте): совпадение сильного
валидатора чествует диапазон, устаревший/weak/HTTP-date
валидатор (`Last-Modified` загрузки не эмитят) отвечает полным
текущим представлением вместо склейки по RFC 9110 §13.1.5,
malformed/дубль `If-Range` — typed 400 `invalid_if_range` без эха,
оценивается и без `Range`; на остальных машинных маршрутах
`If-Range` остаётся typed refusal гейта — валидатора там не
эмитится. AST guard-ы держат суждение в одном helper-е и реестре
гейта, пустой скан — fail. Честный остаток: `Range`/`If-Range` на
JSON-маршрутах и TTS POST по-прежнему вне класса (стабильного
представления для resume нет), внешние markdown-картинки
(`img-src http: https:`), `style-src 'unsafe-inline'`,
`'wasm-unsafe-eval'` для shiki; COEP `credentialless` — отдельное
решение, HSTS за TLS-прокси. Claim `deployment.health_readiness`
v46 остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.


**Тридцать шестой срез.** HSTS за TLS-прокси, решение без preload —
честный остаток всех срезов заголовков безопасности. `Strict-Transport-Security`
не эмитился нигде в `server/`: браузер, дошедший до origin по HTTPS
через TLS-прокси, не получал запрета downgrade, и следующий визит
мог уйти по plain HTTP до редиректа прокси. Теперь та же одна точка
`on_response_prepare` (`_response_security_headers` в
`server/http/app.py`) эмитит ровно
`Strict-Transport-Security: max-age=31536000` и только когда запрос
эффективно https по одному общему предикату
`server/http/common/effective_https.py`
(`request_is_effectively_https`: TLS терминирует сам процесс либо
первый элемент списка `X-Forwarded-Proto` равен `https` с
толерантностью к регистру и пробелам — та же семантика, что раньше
решала `Secure`-флаг UI auth cookie в handler-е логина; cookie
переведена на общий helper, поведение не изменилось, дублирующейся
копии предиката не осталось). На plain HTTP без `XFP https`
заголовка нет — локальный dev себя не пинит (браузеры HSTS по
insecure transport всё равно игнорируют, поэтому и подделанный
`XFP https` на прямом plain-HTTP соединении браузер не запинит;
доверие к заголовку — то же, что уже было у secure cookie, процесс
в целевом deployment достижим только через прокси). Handler-значение
не выживает ни в одну сторону: на plain HTTP удаляется (`popall`),
на эффективно-https заменяется единственным контрактным значением,
дубли схлопываются. Покрытие классом тем же хуком: документ и
статика, машинные API (`/ui/api/`, `/v1/`), `/healthz`, редирект,
стрим и ошибки router/middleware (401/403/404/405) — проверено
матрицей ответов и матрицей `X-Forwarded-Proto` (список
`https, http` пинит, `http, https` нет — первый элемент решает,
дубль заголовка — first-wins прежней семантики, мусор и пустой
первый элемент не пинят). Сознательное решение без
`includeSubDomains` и без `preload`: поддомены хоста deployment вне
контроля продукта, пиннинг мог бы сломать чужие сервисы на них, а
включение в preload-список практически необратимо и является
решением deployment, а не дефолтом приложения; год `max-age` без
этих директив даёт защиту повторных визитов на сам origin и
откатывается истечением срока. AST guard-ы: литерал
`strict-transport-security` в `server/` только в точке эмиссии,
суждение `X-Forwarded-Proto` — только в общем helper-е (проза в
docstring-ах app.py/singleton_headers не считается), пустой скан —
fail. Честный остаток: ошибки парсера aiohttp до маршрутизации хук
не накрывает — whole-ingress гарантия по-прежнему за reverse proxy;
внешние markdown-картинки (`img-src http: https:`),
`style-src 'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; COEP
`credentialless` — отдельное решение. Claim
`deployment.health_readiness` v47 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.

**Тридцать седьмой срез.** COEP `credentialless` — отдельное решение
из остатка всех срезов заголовков безопасности, закрытое аудитом.
`Cross-Origin-Embedder-Policy` не эмитился нигде: `require-corp`
сломал бы внешние markdown-картинки без CORP, а `credentialless`
ждал своего решения. Аудит по фактическому UI: единственный
cross-origin класс подресурсов документа — внешние markdown-картинки
(`img-src http: https:`); script/style/font/connect/media/worker —
`'self'`/blob/data (Monaco локальный), `frame-src 'none'` — cross-origin
iframe не существует. Теперь та же одна точка `on_response_prepare`
эмитит ровно `Cross-Origin-Embedder-Policy: credentialless` на всех
классах ответов (документ/статика, машинные API, `/healthz`, редирект,
стрим, ошибки router/middleware), handler-значение и дубли
схлопываются в контрактное: внешние картинки грузятся без credentials
вместо блокировки, картинка, которой нужны cookie зрителя на её
origin, честно ломается, недоверенный markdown перестаёт получать
credentials. Классом закрыт и конфликт, который аудит нашёл рядом:
`Permissions-Policy: cross-origin-isolated=()` запрещал документу
вообще считаться cross-origin isolated, то есть COEP без его перевода
в `(self)` был бы incoherent; теперь с COOP `same-origin` документ
cross-origin isolated там, где браузер поддерживает значение
(Safari `credentialless` не реализует и игнорирует: изоляции нет,
поломки тоже). AST guard single-point распространён на COEP-литерал,
пустой скан — fail. Честный остаток: внешние markdown-картинки
(`img-src http: https:` — теперь без credentials), `style-src
'unsafe-inline'`, `'wasm-unsafe-eval'` для shiki; ошибки парсера
aiohttp до маршрутизации хук не накрывает — whole-ingress гарантия
по-прежнему за reverse proxy; DOT P3 по #556 (`run.goal` приватный
контент) закрыт отдельным микросрезом контракта приватности goal. Claim
`deployment.health_readiness` v48 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.

**Тридцать восьмой срез.** Убран `'wasm-unsafe-eval'` из CSP —
последний eval-подобный allowance документа. Аудит: единственный
потребитель wasm в UI — shiki на oniguruma-движке
(`ui/src/features/messages/shiki-cache.ts`, файл вне открытого #503);
`WebAssembly`/`.wasm` больше нигде в `ui/src` нет, Monaco локальный и
wasm не требует. Shiki переведён на JavaScript regex engine
(`createJavaScriptRegexEngine({ forgiving: true })` в обоих путях
создания highlighter-а): паттерны грамматик, невыразимые в JS-движке,
пропускаются вместо падения всей подсветки, plain-text fallback при
жёсткой ошибке сохранён. Все 12 разрешённых языков в обеих темах
доказаны тестом подсветки стилизованными span-ами (не fallback),
собранный бандл не содержит wasm-ассетов и oniguruma. Forced CSP теперь
`script-src 'self'` без eval/wasm allowance вообще; guard сканирует
`ui/src` на импорт wasm-движка, его factory и прямое использование
WebAssembly API и `server/` на литерал allowance (пустой скан — fail),
чтобы wasm не вернулся молча без переоткрытия CSP-решения. Честный
остаток: `style-src 'unsafe-inline'` (React style attributes, shiki
span styles, Monaco injected styles — split на
`style-src-elem`/`style-src-attr` выигрыша не даёт, пока Monaco инжектит
`<style>`-элементы), внешние markdown-картинки (`img-src http: https:`,
без credentials после COEP), ошибки парсера aiohttp до маршрутизации —
whole-ingress за reverse proxy; DOT P3 по #556 (`run.goal` приватный
контент) закрыт отдельным микросрезом контракта приватности goal. Claim
`deployment.health_readiness` v49 остаётся partial: судьба shim (TD) и
внешний остаток полного восстановления.

**Тридцать девятый срез.** Заголовок-контракт на parser-error
ответах aiohttp — названный остаток всех срезов заголовков
безопасности (1, 28–38). Malformed HTTP до маршрутизации
отвечался мимо `Application._handle`: `on_response_prepare` не
применялся, ответ нёс стандартный `Server` с версиями
Python/aiohttp и ни одного security-заголовка. Теперь приложение
служится через подклассы без monkeypatch:
`_SlavikApplication._make_handler` возвращает
`_SecurityHeadersServer` (protocol factory, зеркалит
`Server.__call__` с его failsafe), тот создаёт
`_SecurityHeadersRequestHandler`, чей `handle_error` после
построения ответа aiohttp применяет ту же одну точку контракта
`_apply_security_headers` (выделена из хука: Server без версий,
CSP/COOP/CORP/COEP/framing/Permissions-Policy/Referrer-Policy/
nosniff) плюс `Cache-Control: no-store` (у parser error нет
классифицированного пути, ответ-ошибка не хранится). Статус,
тело, force-close и лог — семантика aiohttp без изменений, debug
traceback не включается; `run_app`/`AppRunner`/`TCPSite` идут
через тот же `_make_handler`, shutdown — наследованный
`Server.shutdown`. Тем же override классом закрыты остальные
ответы мимо хука: unhandled-exception 500 и handler-timeout 504.
Честная граница HSTS: error request parser-ошибки строится без
распарсенных заголовков, поэтому за TLS-прокси forwarded scheme
там неизвестен и pin не выдумывается (прямой TLS пинит через
`request.secure`; 500/504 с распарсенным запросом пинят как
обычно). Доказано сырым сокетом против реального сервера на
ephemeral port: восемь классов parser-ошибок (bad method,
malformed request line/header, header без двоеточия, oversized
header, дубль `Content-Length`, `br` на headers-complete, bad
HTTP version) — статус 400 сохранён, версий Python/aiohttp в
ответе нет, заголовки равны контракту живого ответа приложения
(значения в тесте не дублируются); red на базе зафиксирован
(`Server: Python/3.12 aiohttp/3.13.3`, заголовков нет).
Guard-тест пинит seam aiohttp (сигнатура `handle_error`,
`_make_handler`, `Server.__call__`, проводка классов), чтобы
апгрейд, сдвинувший internals, падал тестом, а не молчаливым
leak-ом. Честный остаток: ошибки, которые reverse proxy
генерирует сам и которые не доходят до процесса, — его seam;
`style-src 'unsafe-inline'`, внешние markdown-картинки.
Claim `deployment.health_readiness` v50 остаётся partial:
судьба shim (TD) и внешний остаток полного восстановления.

**Сороковой срез.** Внешние markdown-картинки больше не
автозагружаются — названный остаток срезов заголовков безопасности
(28–39). Аудит: `markdown-renderer.tsx` не имел img-override,
react-markdown рендерил внешний `<img>` из недоверенного markdown
сообщения (модель/tool output) как есть: браузер зрителя сам
ходил на произвольный хост из markdown (tracking pixel — утечка
IP/UA/timing; `http:` в `img-src` дополнительно разрешал cleartext
запросы на LAN/loopback сервисы; same-origin относительный src —
ambient-auth GET, который зритель не выбирал), COEP
`credentialless` и `no-referrer` лишь ограничивали ущерб. Теперь
inline рендерятся только `data:image` и `blob:` (сети не касаются;
sanitize-схема и URL-transform пропущены ровно для них, компонент
перепроверяет источник — не-картинный `data:` не рендерится ни
картинкой, ни href), любой другой src становится placeholder-
ссылкой с видимым до клика хостом (`noopener noreferrer`, клик —
выбор зрителя). Forced CSP сужена второй стеной:
`img-src 'self' data: blob:`, guard-скан `server/` на возврат
сетевого allowance (пустой скан — fail). Cross-origin подресурсов
у документа не осталось вовсе (script/style/font/connect/media/
worker — self/blob/data, Monaco локальный, frame-src none),
поэтому COEP ужесточён с `credentialless` до `require-corp`:
будущий cross-origin embed без CORP/CORS падает закрыто. Sweep
того же класса: markdown-ссылки — только клик с noopener, raw HTML
не рендерится, document-viewer картинок/ссылок не строит,
thumbnail в artifacts-sidebar никем не передаётся (default пуст) и
теперь ещё и закрыт CSP, attachment/TTS — blob. Честный остаток:
серверный image proxy не делается (SSRF-поверхность, отдельное
проектирование), стилизация placeholder — `messages.css` в
открытом #503, `style-src 'unsafe-inline'` (split elem/attr
выигрыша не даёт: Monaco инжектит `<style>`-элементы, React/shiki
нужны style-атрибуты — проверено заново в этом срезе), ошибки
reverse proxy — его seam. Claim `deployment.health_readiness` v51
остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.

**Сорок первый срез.** Кэш-контракт документа и статики — класс,
который срез частного API-кэша (девятый) честно оставил вне себя:
документ (`/`, `/workspace`, `/ui/`, `/ui/workspace`) и
`/ui/assets/*` шли без `Cache-Control` вовсе, только с
`ETag`/`Last-Modified` файловых ответов aiohttp, то есть
heuristic-cacheable в обе неверные стороны. Документ называет
hashed-чанки одной сборки: heuristic-fresh документ до
передеплоя ссылается на файлы чанков, которых в новом `ui/dist`
уже нет, и UI ломается до истечения heuristic lifetime; теперь
документ хранится только с ревалидацией (`no-cache`, 304 дёшев;
stale невозможен только для документа, сохранённого по этой
политике, — первый переход с до-контрактной сборки ограничен
heuristic lifetime уже сохранённого документа, см. срез 42). Hashed-ассет (vite/rollup default
`assets/[name]-[hash].[ext]`, `ui/vite.config.ts` паттерн имён не
переопределяет — guard-тест) content-addressed именем, новая
сборка — новый URL: `private, max-age=31536000, immutable`
(`private`, потому что деплой identity-bound за Cloudflare
Access и shared cache не должен хранить ответы дольше identity,
которая их получила; браузерный кэш получает полную выгоду).
Не-hashed файл в `dist/assets` не content-addressed и только
ревалидируется. Ошибки и redirect этих поверхностей —
`no-store`: 404 — heuristic-cacheable статус, отсутствующий чанк
(или документ до сборки UI) не должен запиниваться мимо деплоя,
который его чинит; respelled-пути, 404-ящиеся в роутере,
классифицируются как поверхность, которую они пишут, тем же
правилом, что частный API-кэш. 304 несёт ту же директиву, что
200. Одна точка `on_response_prepare` рядом с частным API-кэшем;
guard литерала `no-cache` в `server/` уточнён до allowlist ровно
этого hook-а по файлу и имени функции, route-inventory guard
ломается на новой неклассифицированной browser-поверхности.
Честный остаток: серверный image proxy не делается (SSRF,
отдельное проектирование), стилизация placeholder —
`messages.css` в открытом #503, `style-src 'unsafe-inline'`
(split elem/attr выигрыша не даёт), ошибки reverse proxy — его
seam; сжатие статики не заявляется (identity-only контракт
Accept-Encoding для machine-поверхностей не менялся, документ и
статика вне того класса и по-прежнему отдаются identity).
Claim `deployment.health_readiness` v52 остаётся partial:
судьба shim (TD) и внешний остаток полного восстановления.

**Сорок второй срез.** Приёмка перехода WebUI после обновления
(задача GPT по поручению Owner 20.12, DOT P3 по #570): обычное
повторное открытие с заполненным кэшем старой сборки обязано
давать рабочий интерфейс без ручной очистки, а приватные
ответы не переиспользуются между сессиями. Аудит по свежему
main подтвердил классом: частный API (`/ui/api/`, `/v1/`,
`/slavik/`, включая diagnostics/metrics/target-state, SSE
`no-store, no-transform` и download 200/206) — `no-store`
одной точкой, `If-None-Match` на machine-поверхностях —
typed 400, а не 304-переиспользование; service worker в UI
нет; документ — статическая оболочка без principal-данных,
поэтому `no-cache` без `Vary` по сессии не переносит чужие
данные, а hashed-ассеты `private, immutable` — только код.
Воспроизводимая проверка — эмуляция браузерного кэша
(heuristic freshness, revalidation ETag/304) в
`tests/test_document_static_cache_contract.py`: документ,
сохранённый по контракту, при смене сборки ревалидируется в
новый документ и его чанк, повторное открытие той же сборки
— 304, удалённый чанк — 404 `no-store` без запинивания.
Первый переход отделён честно: документ, сохранённый до
#570 без `Cache-Control`, heuristic-fresh до истечения
lifetime (10% от возраста `Last-Modified`); если его чанк
вытеснен, а в новой сборке удалён, обычное открытие до
истечения lifetime сломано — ограничение перехода, не сбой
контракта; после истечения то же открытие ревалидируется в
новую сборку уже по `no-cache`. Формулировка «stale
невозможен» сужена до ответов с новой политикой в roadmap,
claim и тестах. Подтверждённый пробел класса ошибок закрыт:
ошибки `/healthz` (`//healthz` 404, `POST /healthz` 405,
`/healthz/` 404) шли без `Cache-Control` — heuristic-
cacheable статусы обходили правило «ошибки не хранятся»
из-за раннего return по каноническому пути; теперь ошибка
— `no-store` на любой поверхности, успех `/healthz` хранит
свою явную директиву. Download-представления получили
явный ассерт `no-store` на 200/206: сильный ETag — валидатор
`If-Range`, не лицензия на хранение приватных байтов.
Остаток честно вне среза: открытые старые вкладки и bfcache,
reverse-proxy/Cloudflare кэш как внешний seam, ETag документа
— `mtime_ns+size` aiohttp (передеплой с сохранённым mtime и
тем же размером дал бы 304 на другой документ; штатный
`make ui-build` mtime обновляет). Claim
`deployment.health_readiness` v53 остаётся partial: судьба
shim (TD) и внешний остаток полного восстановления.

**Сорок третий срез.** Ресурсные границы запросов классом —
кандидат аудита остатка E08 вне `ui/`. Размер тела уже был
ограничен (`client_max_size` из конфига, 1 MB по умолчанию), но
остальной класс жил на дефолтах транспорта: aiohttp допускает
32768 заголовков, а его аргумент `max_headers` инертен (замерено
на закреплённом aiohttp: 500 заголовков проходят), таймаута
завершения request head не было вовсе (keepalive-таймер стартует
только после ответа: частичные заголовки и тишина до первого
запроса держали соединение бессрочно), дедлайна чтения тела не
было (медленное тело держало handler в `json_body`/multipart STT
бессрочно). Теперь контракт явный и одной точкой на класс:
лимиты парсера форсятся в `_make_handler`, через который идут
все serving-пути (request line и каждое поле — закреплённые
8190 байт, число заголовков — 100; счётчик применяет сам
handler при постановке head в очередь, over-limit head отвечает
тем же parser-error путём 400/force-close с общим
security-header контрактом до роутинга и auth, значения не
эхоятся); request-head deadline 30 с взводится при открытии
соединения и после каждого keepalive-ответа без уже стоящего в
очереди полного pipelined head и снимается полным head, поэтому
долгие handler, SSE и pipelining не режутся, а idle keepalive
закрывается по тому же окну (клиент/туннель переподключаются —
обычное HTTP-поведение); body-read deadline 120 с в единственных
точках чтения тела (`json_body` read/drain и multipart STT одним
`timeout_at` на все await) — typed 408 `request_body_timeout`
через `json_object_or_error`/STT с force-close, прямые
потребители `read_json_object` получают свой typed отказ,
drain гейтов ограничен тем же дедлайном, остаток тела после 408
дожимает bounded lingering close транспорта. Отказы считаются
bounded метрикой `request_resource_denials_total{reason=
head_timeout|body_timeout}`, head timeout логируется
зарегистрированным событием без адреса/маршрута. AST guard:
новое место чтения тела вне двух bounded readers ломает тест.
Честный остаток: число заголовков судится при постановке
полного head в очередь, а не по мере парсинга (быстрый flood
заголовков внутри head deadline парсер буферизует до blank
line; за Cloudflare-туннелем это режет прокси, прямой origin —
loopback/LAN по конфигу), суммарного лимита байтов head сверх
line/field/count нет, handler после полного тела (генерация,
SSE) этим срезом не ограничивается сознательно. Claim
`deployment.health_readiness` v54 остаётся partial: судьба
shim (TD) и внешний остаток полного восстановления.

**Сорок четвёртый срез.** Агрегатные ресурсные границы
классом — продолжение среза 43 вне `ui/`. Per-request класс был
закрыт, агрегатный жил на дефолтах транспорта (измерено
raw-socket на реальном приложении до среза: 200 молчащих
соединений все приняты и удерживаются, 301 pipelined head на
одном соединении все поставлены в очередь и отвечены, head из
97 полей чуть ниже per-field bound — 767 KB суммарно — обслужен
200). Теперь контракт явный и теми же точками handler, что
per-request границы, поэтому все serving-пути наследуют его:
суммарный размер head — 65536 байт (легитимный head с
Cloudflare Access cookie и браузерным набором заголовков —
единицы KB, запас на порядок; over-limit head отвечает тем же
parser-error путём 400/force-close с общим security-header
контрактом до роутинга и auth, значения не эхоятся, включая
pipelined за валидным), глубина pipelined-очереди одного
соединения — 32 полных head (браузеры не пайплайнят, туннель
проксирует последовательно; очередь — запас для batch-тулинга,
не неограниченный буфер: первый head сверх bound получает тот
же parser-error 400, всё за ним дропается непрочитанным,
дальнейшие байты соединения не парсятся в новые head за уже
завершившей его ошибкой; sequential keepalive не пайплайнинг и
не режется), concurrent connections одного serving instance —
256 (закрытая owner/member группа: браузеры, их SSE и пул
туннеля помещаются с запасом; сверх bound соединение
закрывается до любого запроса без выдуманного ответа, как head
timeout, удерживаемые соединения не страдают, освобождение
слотов возвращает обслуживание — bound на concurrency, не
квота). Отказы считаются той же bounded метрикой
`request_resource_denials_total` с новыми reason
`head_count|head_bytes|pipeline_limit|connection_limit`
(head_count — заодно: count-отказ среза 43 метрики не имел),
connection limit логируется зарегистрированным событием
`server.connection_limit` без адреса. Честный остаток: размер
head судится по распарсенному представлению (UTF-8 re-encode:
для UTF-8 восстанавливает байты, для latin-1 завышает —
fail-closed) и при постановке полного head в очередь, а не по
мере парсинга (flood внутри head deadline парсер буферизует до
blank line — остаток среза 43 в этой части сохраняется);
произведение bound'ов (256 соединений × 32 head × 64 KB)
остаётся теоретическим потолком буферизации head, а не малым
числом; bound соединений — на serving instance, несколько
runner/site на одном приложении дали бы каждый свой bound
(штатный deployment — один); handler после полного тела
(генерация, SSE) и число SSE-подписчиков этим срезом не
ограничиваются сознательно. Claim
`deployment.health_readiness` v55 остаётся partial: судьба
shim (TD) и внешний остаток полного восстановления.

**Сорок пятый срез.** Границы числа SSE-подписчиков классом —
названный остаток среза 44, вне `ui/` (#503 не в main). Очередь
каждого подписчика была ограничена (256 событий), но число
подписчиков не ограничивалось нигде: `UIHub.subscribe`,
`subscribe_with_initial_snapshot` и `TerminalTool.subscribe`
принимали без лимита, поэтому одна сессия могла занять все 256
connection-слотов среза 44 и память очередей (256 подписчиков ×
256 событий), а остальные поверхности голодали; connection bound
этот класс не закрывает. Теперь оба hub-а применяют бюджеты по
образцу session/folder caps одной точкой admission под
существующим lock: per-session 32 (один chat stream на вкладку,
запас на reconnect overlap) и instance-wide 256 (память очередей
ограничена суммарно, включая подписчиков без HTTP). Отказ —
typed 503 `subscriber_capacity_exceeded` до prepare стрима на
обеих поверхностях (chat events и terminal stream), живые
подписчики не вытесняются и продолжают получать события,
unsubscribe/дисконнект освобождает слот (bound на concurrency,
не квота), missing session/terminal по-прежнему 404, а не
capacity. Отказы считаются той же bounded метрикой
`request_resource_denials_total` с новым reason
`subscriber_limit`. Честный остаток: handler после полного тела
(генерация) по-прежнему не ограничен сознательно; bound на hub
instance (штатно один на приложение). Claim
`deployment.health_readiness` v56 остаётся partial: судьба
shim (TD) и внешний остаток полного восстановления.

**Сорок шестой срез.** Bounded admission долгих handler-ов после
полного тела классом — честный остаток срезов 43–45, вне `ui/`
(#503 не в main). Аудит: concurrency bound для handler-ов не было
нигде (только session 200/principal, folder и SSE subscriber
caps), а генерация await-ится inline в `chat/send` и
`/v1/chat/completions` и держит соединение весь Run; так же
держат provider egress (TTS/STT, catalog/probe, qualify), tool/
subprocess runs (workspace run/terminal-run/index, tools/project,
git commit hooks) и download/export/import, читающие payload
целиком в память. Один principal с 200 сессиями мог занять до
200 из 256 connection-слотов среза 44 долгими handler-ами и
уморить остальные поверхности; connection bound этот класс не
закрывает. Теперь одна точка admission — middleware после auth и
всех gate-ов (401/403, router 404/405, effects-disabled 503 и
gate-400 сохраняют приоритет и коды), классификация маршрутов
явная и закрытая по образцу effects gate (long vs other,
route-inventory guard ломается на новом неклассифицированном
маршруте): per-principal 16 (закрытая owner/member группа:
браузер ~6 соединений на host, несколько вкладок параллельных
генераций плюс TTS/STT/probe с запасом) и instance-wide 64
(четверть 256 соединений; остальные 192 остаются SSE, дешёвым
reads, health и статике даже при исчерпанном бюджете). Отказ —
typed 503 `handler_capacity_exceeded` до handler-а, до
генерации/egress/subprocess/чтения файла; живые handler-ы не
вытесняются и не режутся по времени (bound на concurrency, не
deadline генерации, семантика Run/Execution не тронута), слот
освобождается в `finally` — завершение, исключение и
дисконнект-отмена. Безусловные owner-only long маршруты
сохраняют 403 `owner_required` до admission, как первый шаг их
handler-а. Cancel/STOP (`chat/cancel`, `plan/cancel`) сознательно
вне bound: отказ cancel при полном бюджете запирал бы сами
генерации. SSE не дублируется (срез 45). Отказы считаются той же
bounded метрикой `request_resource_denials_total` с новым reason
`handler_limit`. Честный остаток: handler-level отказы
(валидация, missing/foreign session) отвечают только при
admission — при исчерпанном бюджете первым отвечает capacity
503, ничего о ресурсе не раскрывая; слот download освобождается
при возврате in-memory payload из handler-а (сам transfer
ограничен connection cap, не этим бюджетом); фоновая работа,
стартующая из handler-а (embeddings download task, plan runner),
живёт дольше слота сознательно; bound на serving instance
(штатно один); diagnostics/target-state вне класса сознательно
(observability должна оставаться доступной, probe single-flight
с кэшем, owner-only). Claim `deployment.health_readiness` v57
остаётся partial: судьба shim (TD) и внешний остаток полного
восстановления.

**Сорок седьмой срез.** Bounded approval stores классом — продолжение
bounded-класса срезов 43–46 вне `ui/` (#503 не в main). Сессии, folders,
SSE-подписчики, долгие handler-ы, idempotency и model-revisions были
ограничены, а хранилища грантов — нет: `SessionApprovalStore` держал
`_approved` по произвольным scope (admin `approve-session` — pre-grant
без hub-сессии, drop-callback её никогда не чистит), список session
desktop rules на scope рос без лимита и дедупа, пустые записи
approve/revoke оставались; persistent `DesktopPolicyStore` принимал
правила без лимита и дедупа, description и строки scope без длины,
файл загружался `read_text` целиком без границы размера и числа
правил, каждая мутация переписывала файл O(n). Probe до фикса:
5000 approve-scope удержаны все, 2000 идентичных session rules на
одном scope, 600 идентичных persistent rules с description 5000 —
файл 3,28 MB, planted файл 20,25 MB / 2000 правил загружался целиком.
Теперь гранты — security state с явным отказом без вытеснения живых:
approval scopes — 4096 (hub-сессии ограничены 1000 суммарно, запас
на automation pre-grants), session desktop rules — 128 на scope и
4096 суммарно, точные дубли session-грантов дедуплицируются (once
остаются различными — single-use), пустые записи не удерживаются и
revoke до пустоты освобождает слот; persistent rules — 512 суммарно
и 256 на subject, точный дубль возвращает существующее правило,
legacy over-cap store читается/обновляется/удаляется, новые гранты
отказывают до удаления под cap (как folders); текст новых правил
ограничен (description 500, поля scope 4096, command 8192, actions
64), загрузка файла ограничена размером 16 MiB и числом правил 4096
fail-closed как invalid store, не частичная загрузка, а запись
(add/update) проверяет сериализованный размер до атомарной замены:
индивидуально валидные правила не могут записать файл сверх load
потолка и запереть store (Codex P2). Отказы typed:
`503 approval_capacity_exceeded` (approve-session) и
`503 desktop_approval_capacity_exceeded` (desktop CRUD), на
decision/continue/plan-resume путях грант-отказ не продолжает эффект
молча (typed not-started / continuation unavailable, checkpoint и
decision сохраняются; отказ до эффекта возвращает decision в
pending для повтора после освобождения ёмкости, Codex P2), невалидный по длине scope — typed
`invalid_desktop_approval_scope` вместо 500; отказы считаются той же
bounded метрикой `request_resource_denials_total` с новым reason
`approval_limit`. `SessionApprovalStore` вынесен в
`server/http/common/approval_store.py` (re-export из runtime_contract
сохранён), иначе workflow_runtime ловил цикл импортов. Честный
остаток: cap на serving instance / один файл store (штатно один),
legacy правила с длинным текстом живут до редактирования, run locks
agent provider по-прежнему одна запись на distinct scope за жизнь
процесса (сознательно, см. agent_provider), workspace-класс среза 66
заморожен. Claim `deployment.health_readiness` v58 остаётся partial:
судьба shim (TD) и внешний остаток полного восстановления.

**Сорок восьмой срез.** Bounded тела исходящих ответов классом —
продолжение bounded-класса срезов 43–47 вне `ui/` (#503 не в main).
Входящие границы были закрыты, а исходящие чтения Interaction
оставались на дефолте `requests`: тело полностью буферизовалось до
`.json()`, per-read timeout суммарный размер не ограничивает.
Probe до фикса: каталог моделей принял 60000 моделей (dedup O(n²) —
14,2 с CPU) и model id длиной 100000, JWKS-fetcher с 50000 ключей
целиком закэшировался verifier-ом, validate API-ключа скачивал тело,
которое никогда не читает. Custom provider `base_url`, local endpoint
и скомпрометированный upstream — недоверенный источник ответа.
Теперь одна точка `server/http/common/outbound_response.py`:
`stream=True` + чтение с потолком декодированных байтов и закрытием
ответа на всех сайтах класса — каталог моделей probe/fetch (4 MiB,
10000 моделей, id до 512 символов, линейный dedup; over-cap каталог
отказывает целиком в обоих режимах, огромный id пропускается в legacy
и отказывает в discovery), validate — stream и закрытие без чтения
тела, STT-ответ 4 MiB, его error body 64 KiB и сообщение наружу до
500 символов, JWKS — 256 KiB / 32 ключа / kid до 256 символов, дубль
kid отказывает, размер RSA modulus/exponent ограничен до кэша и
верификации. Отказы сохраняют существующие исходы поверхностей
(`models_unavailable`, `upstream_error`, JWT error), AST guard
запрещает возврат к неограниченному `response.json()` на этих
поверхностях. Честный остаток: исходящие чтения чужих двигателей
(provider chat/embeddings транспорты) — их собственные границы;
workspace-класс среза 66 заморожен. Claim
`deployment.health_readiness` v59 остаётся partial: судьба shim
(TD) и внешний остаток полного восстановления.

**Сорок девятый срез.** Квадратичные regex на длинном токене
классом + bounded log line — продолжение bounded-класса срезов
43–48 вне `ui/` (#503 не в main). Аудит regex-поверхностей
Interaction: остальные паттерны санитайзера логов (JWT, bearer,
secret assignment, пути) на adversarial-входах линейны, а
email-паттерн с неограниченными квантификаторами квадратичен на
длинном токене без `@` — legacy-запись с телом ошибки провайдера
или длинным opaque-токеном вешала logging-вызов (format 16k
символов = 243 мс, 100k не завершился за 30 с CPU), размер log
line ограничен не был. Тот же класс в `ui_artifacts`:
filename-regex по chat-тексту квадратичен на токене без точки
(16k = 217 мс на event loop). Теперь сообщение ограничено до
любого regex (`MAX_LOG_MESSAGE_CHARS` 2048, резка по границе
слова, одиночный огромный токен отбрасывается целиком, а не
эхоится частично, маркер `[truncated]`), email-паттерн несёт
ограниченные квантификаторы адреса/домена, logger/level в
formatter ограничены; filename-маркеры извлекаются линейным
token-scan с cap токена 512, семантика probable/normalize
сохранена (предложение с точкой, path в backticks, URL и
`app.py.backup` — прежние исходы). Честный остаток: regex чужих
двигателей — их границы; workspace-класс среза 66 заморожен.
Claim `deployment.health_readiness` v60 остаётся partial:
судьба shim (TD) и внешний остаток полного восстановления.

**Пятидесятый срез.** DNS rebinding в loopback local bypass закрыт
Host-allowlist-ом — записанный остаток CSRF-контракта. Bypass даёт
owner identity без credential и boot принимает его только на
loopback bind, но чужое имя, резолвящееся на этот сервер,
аттестовало same-origin в `Origin` и `Sec-Fetch-Site` одновременно:
probe на main — POST и GET `/ui/api/folders` с `Host: evil.example`
и same-origin attestation = 200 (папка создана, список отдан), GET
`/v1/models` чужим Host без attestation = 200. Теперь в этом режиме
на `/ui/api/*`, `/v1/*` и `/slavik/*` проходит только loopback
authority (`localhost`, 127.0.0.0/8, `::1` включая IPv4-mapped
написание, опциональный числовой порт); чужой, отсутствующий или
дублирующийся `Host` — typed 403 `invalid_host` до identity и
handler, счётчик `auth_denials_total{reason=invalid_host}`,
`X-Forwarded-Host` не консультируется, некананические написания
адреса (`127.1`, hex/octal), userinfo и percent-encoding не
квалифицируются, имена не резолвятся. Вне bypass allowlist нет:
публичный hostname Cloudflare-деплоя конфигу не известен, там
запрос привязывают Access JWT audience и host-only cookie;
документ/health поверхности отвечают под любой authority. Claim
`identity.principal_isolation` v38 остаётся partial. Честный
остаток: workspace-класс среза 66 и session-ingress срез 78/#638
заморожены и ждут Owner, UI-срезы после merge #503, судьба shim
(TD), внешний остаток полного восстановления.

**Пятьдесят первый срез.** Containment цели `github_import`
классом — вне `ui/` (#503 не в main). Цель клона строилась из
owner/repo сегментов URL без проверки dot-сегментов и длины, а
containment проверялся после `mkdir`: probe на main —
`github.com/../evil` давал relative_target `evil` (цель в корне
workspace principal, вне `github/`), repo `..git` после срезания
`.git` давал цель `.-1`, сегмент 300 символов — необработанный
`OSError` ENAMETOOLONG с уже созданными каталогами (decision-resume
путь `ValueError` даже не ловил), symlink `github/` наружу —
отказ, но каталог owner уже создан вне корня principal. Теперь
одна точка `resolve_github_target`: dot-сегменты и сегменты длиннее
100 символов отказывают typed до любого `mkdir`, существующие
`github/` и `github/<owner>` как symlink или не-каталог отказывают
без создания чего-либо, dangling symlink цели считается занятым
именем (`lexists`, суффикс дальше), decision-resume отвечает тем же
typed отказом вместо 500. Claim `identity.principal_isolation` v39
остаётся partial. Честный остаток: предок, заменённый между
проверкой и будущим реальным clone, не привязан fd (clone сейчас
sandbox stub); workspace-класс среза 66, session-ingress 78/#638,
lock-реестры 80/#642 и provider instances 81 заморожены и ждут
Owner, UI-срезы после merge #503, судьба shim (TD), внешний остаток
полного восстановления.

**Пятьдесят второй срез.** Bounded размеры session-ingress записей
классом — продолжение bounded-класса вне `ui/` (#503 не в main).
Retention артефактов была только счётной: запись с id/title по
100k символов и content+file_content по 5M принималась
канонизацией, 100 удержанных записей по 1M+1M давали 200M
символов в persisted snapshot, state payload, SSE и zip.
Import-путь обходил живые chat-лимиты attachments (8 / 80k /
160k, name 255, mime 128): импортированное сообщение принимало
1000 attachments суммарно 500M символов; import/restore history
не урезалась до `max_messages_per_session` до следующего append.
Теперь одна точка канонизации: caps полей artifact-записи и
tombstone id (oversize отказывает целиком, не truncate —
digest/file семантика), суммарный бюджет 8M символов артефактов
сессии с вытеснением старейших в tombstones тем же helper на
delivery hub и normalize state (eviction публикует
`artifacts.removed`), import attachments — те же лимиты, что
живой chat ingress, import/restore messages — retention newest
`max_messages_per_session`. Честный остаток: lock-реестры 80/#642 и provider instances
81 ещё в работе по разрешению Owner 2026-12-22; UI-срезы
после merge #503. Claim
`ui.result_delivery` v14 остаётся partial: end-to-end replay по
delivery ID из RunState и UI-потребители не доказаны.

**Пятьдесят третий срез.** Bounded lock-реестры классом — записанный
остаток bounded-класса вне `ui/` (#503 не в main). Run locks agent
provider регистрировались сильно на всю жизнь процесса (одна запись
на distinct principal/session scope: вытеснение гонялось бы с
вызывающим, который может await до acquire), per-profile browser
creation locks — так же (never removed, removal гонялся бы с
waiter-ами). Probe на main: `lock_for` по 10000 distinct scope и
`_creation_lock` по 10000 distinct profile с отбрасыванием ссылок
удержали по 10001 записи в обоих реестрах при session/profile
churn. Census класса: desktop `_run_tx_locks` уже refcounted с
удалением на нуле, agent creation locks — фиксированный stripe
pool; остались ровно эти два реестра. Теперь оба держат weak
values (`WeakValueDictionary`): holder и waiter неизбежно держат
strong reference через локальную переменную / frame `async with` и
`with`, через который acquire и release, поэтому запись живёт
ровно пока этот экземпляр lock ещё можно acquire, идентичность
переживает await до acquire, waiter разделяет экземпляр holder-а,
re-entrant browser creation остаётся на том же RLock; idle lock
без ссылок умирает вместе с записью, и следующий вызывающий
получает новый незалоченный lock. Реестры ограничены lock-ами, на
которые реально есть ссылки, а не всеми scope/profile за жизнь
процесса; lock, ссылку на который вызывающий держит вечно, живёт
вечно — это его ссылка, не реестр. Возобновлён с сохранённого
состояния по разрешению Owner 2026-12-22 (66/#646 и 78/#638 уже
смержены, запись честно перенумерована). Claim
`identity.principal_isolation` v40->v41 остаётся partial. Честный
остаток: provider instances срез 81 ещё в работе, UI-срезы после
merge #503, судьба shim (TD), внешний остаток полного
восстановления, broker без OS FS-границы, T11 acceptance не
заявляется.

**Пятьдесят четвёртый срез.** Bounded custom provider instances
классом — persisted остаток bounded-класса вне `ui/` (#503 не в
main). Census: реестры admission/idempotency/approval/
chat-cancellation/metrics/model-revisions уже bounded, trace и
tool логи ротируются писателями; папки, сессии и desktop rules
имеют cap, а custom provider instances — нет. Probe до фикса:
200 инстансов сохранено без отказа, затем запись с display_name
100000 символов и base_url 100021 символ сохранилась и читается
обратно (blob 226047 байт); каждый save переписывает весь
settings blob, список моделей перечитывает и парсит его на
каждый инстанс — рост квадратичен. Теперь cap 64 инстанса с
явным typed отказом `provider_capacity_exceeded` (503, счётчик
`request_resource_denials_total{reason=provider_limit}`) до
сетевого probe и на save при гонке, без eviction; display_name
до 200 и base_url до 2048 символов проверяются до probe на
create и probe, cap полей живёт и в `_save_provider_instance`,
чтобы ни один caller не сохранил сверхдлинную запись. Legacy
записи сверх cap остаются читаемыми и молча не удаляются —
отказываются только новые. Возобновлён с сохранённого состояния
по разрешению Owner 2026-12-22 (66/#646, 78/#638 и 80/#642 уже
смержены, запись честно перенумерована — 51/52/53 заняты срезами
82/78/80). Честный остаток: legacy blob сверх cap живёт до
ручной чистки; UI-срезы после merge #503, судьба shim (TD),
внешний остаток полного восстановления, broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`deployment.health_readiness` v60->v61 остаётся partial.

**Пятьдесят пятый срез.** Bounded session title классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main).
Census: folder name (200), provider display_name (200) и
artifact title (512) bounded, а session `title_override` — нет:
probe на main dad235f1 принял title длиной 1000000 символов,
он персистится и целиком возвращается в каждом list_sessions.
Теперь cap 200 символов (зеркало folder name) в
`UIHub.set_session_title` после incarnation-check и до мутации:
own oversize — typed `SessionTitleTooLongError`, handler 400
`session_title_too_long`, без truncate и без изменения прежнего
title; foreign/absent остаются неразличимыми 404 даже при
oversize (не oracle). Import title_override не переносит;
legacy oversize в хранилище остаётся читаемым, no-op rename в
то же значение проходит, новый oversize отказывается. Честный
остаток: legacy oversize живёт до ручного rename; UI-срезы
после merge #503, судьба shim (TD), внешний остаток полного
восстановления, broker без OS FS-границы, T11 acceptance не
заявляется. Claim `ui.result_delivery` v14->v15 остаётся
partial.

**Пятьдесят шестой срез.** Bounded session files классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main) и вне
замороженного среза 84 (session model id, ждёт решения Owner).
Census: messages (500), artifacts (100 + total budget), computer
events (200), folders/sessions bounded, а session `files` — нет:
probe на main ef1499f6 принял merge из 100000 путей и путь длиной
1000000 символов, список персистится в `files_json` и целиком
возвращается в get_session_files/get_session/export. Теперь
retention в `UIHub` тем же `_bounded_session_files` на всех
ingress (merge, import, restore): cap 1000 файлов и 1000000
суммарных символов, новейшие выигрывают, старейшие вытесняются,
отказа новому файлу нет (producer — внутреннее завершение чата,
отказ ломал бы ход, который файл создал); путь длиннее 4096
(PATH_MAX) не записывается, повторный merge известного пути
обновляет его в новейшие. Import files не переносит, но прямой
import/restore over-bound списка обрезается тем же retention.
Честный остаток: вытесненный файл больше не скачивается через
session files (как вытесненные messages/artifacts); UI-срезы
после merge #503, судьба shim (TD), broker без OS FS-границы,
T11 acceptance не заявляется. Claim `ui.result_delivery`
остаётся v15 partial: v16 не заявляется, она за замороженным
срезом 84.
**Пятьдесят восьмой срез.** Bounded session model id классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main).
Census: каталог моделей режет id на 512 (`MODEL_ID_MAX_CHARS`),
folder name/title/provider display_name bounded, а session
`model_id` — нет: probe на main ef1499f6 принял id длиной 1000000
символов, он персистится, целиком возвращается в payload сессии и
уходит в SSE-событие `session.model`; ручной ввод для custom
provider при недоступном каталоге catalog-проверку обходил.
Теперь cap 512 в `UIHub.set_session_model` после incarnation-check
и до мутации: own oversize — typed `SessionModelIdTooLongError`,
оба HTTP-входа (session picker и settings default model) — ранний
400 `model_id_too_long` до catalog fetch и эха в ошибках, без
truncate и без изменения прежней модели; foreign/absent остаются
неразличимыми даже при oversize (не oracle), legacy-путь oversize
сессию не создаёт. Import модель не переносит; legacy oversize в
хранилище остаётся читаемым, no-op re-set того же значения
проходит (runtime override sync), новый oversize отказывается.
Provider bounded по построению (known/custom-uuid/plan-regex).
Честный остаток: legacy oversize живёт до ручной смены модели;
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` v15->v16 остаётся partial.


**Пятьдесят седьмой срез.** Bounded session output классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main) и вне
среза 84 (session model id, PR #655, claim v16 за ним). Census:
messages (500), artifacts (100 + total budget, content 1M), files
(1000 + 1M суммарно), imported message content (1M) bounded, а
session `output_text` — нет: probe на main 59c845f6 принял финал
длиной 5000000 символов через set, прямой import и restore, он
персистится и целиком возвращается в get_session_output,
get_session и export. Теперь cap 1000000 символов (зеркало
artifact content и imported message content) одним
`_bounded_session_output` на всех ingress (set, import, restore):
oversize отказывается целиком без truncate (как artifact —
усечённый финал молча выдавал бы частичный ответ за доставленный;
полный финал остаётся в assistant message), прежний output при
этом очищается вместе с `output_updated_at`, а не остаётся stale,
исключения producer-у нет (внутреннее завершение чата после
append сообщения ход не ломает). Transfer-parse output не
переносит; прямой import и legacy restore over-bound очищаются
тем же bound. Честный остаток: финал длиннее cap не виден через
output endpoint/state (только в истории сообщений), live message
content по-прежнему без cap, UI-срезы после merge #503, судьба
shim (TD), broker без OS FS-границы, T11 acceptance не
заявляется. Claim `ui.result_delivery` остаётся v15 partial: v16
не заявляется, она за срезом 84.

**Пятьдесят девятый срез.** Bounded live message record классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main) и вне
среза 84 (session model id, смержен #655 в main 0f6d12f5 во время работы, ветка rebase-нута). Census:
imported message content (1M), id/parent (256), created_at (64) и
attachments (8/80k/160k, name 255, mime 128) bounded на
transfer-parse, user content на HTTP ingress — 120k, artifact и
session output content — 1M, а live append в `UIHub` — нет: probe
на main 86719ac8 принял user/assistant content 5000000, 20
attachments по 500000 и message_id/trace_id/created_at по 100000,
всё персистится и целиком возвращается в get_messages/export и
событии message.append. Теперь те же bounds классом в `UIHub`
(content 1000000 — зеркало imported/artifact/output, id/trace/
parent 256, created_at 64, attachments как chat ingress):
oversize отказывается целиком typed `MessageTooLargeError` без
truncate (усечённое сообщение молча выдавало бы частичный текст
за оригинал), проверка после incarnation-check и idempotent
lookup — foreign/absent остаются неразличимыми KeyError даже при
oversize, retry уже сохранённого legacy oversize возвращает
сохранённую копию, legacy unbound absent не создаёт пустую
сессию; прямой import и restore дропают oversize запись тем же
helper, как transfer-parse. Честный остаток: assistant-финал
длиннее cap не записывается в историю и ход завершается видимой
ошибкой отказа, а не молчаливой потерей (финал такой длины вне
output-бюджетов моделей; output/artifact тот же cap уже имели);
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` v16->v17 остаётся partial.

**Шестидесятый срез.** Bounded computer events классом —
in-memory остаток bounded-класса вне `ui/` (#503 не в main) и вне
среза 88 (live browser sessions, PR #659). Census: messages,
artifacts, session files/output/title/model, folders и sessions
bounded, а `computer_events` — только count cap 200: размер
события не ограничен, kind/tool/path/command/error — произвольные
строки, лишние ключи и вложенность хранились как есть, caller dict
— по ссылке; список целиком возвращается в каждом session
snapshot и chat-ответе, summary повторяет latest error. Probe на
main 7ef4b71b: одно событие с path/command/error по 5000000 и
вложенным blob дало snapshot JSON 75001103 байт; 200 событий с
command по 1000000 — 200000000 символов. Теперь нормализация на
единственном ingress `UIHub.append_computer_events` по точному
контракту producer и UI parse (kind/tool/ts/ok/path/command/
error/duration_ms; лишнее и неверные типы отбрасываются, дефолты
kind/tool/ts как в UI parse): caps kind/tool 128, path 4096
(зеркало session file path), command/error 8192; oversize
optional-поле не записывается целиком без truncate (частичная
команда или ошибка не выдаётся за оригинал), факт события
kind/tool/ok/ts сохраняется — producer внутренний, отказ не
валит ход (паттерн session files/output); копии на чтении
snapshot/get. Честный остаток: команда или ошибка длиннее cap не
видна в activity-ленте (сам эффект и его результат в истории и
RunState не теряются); UI-срезы после merge #503, судьба shim
(TD), broker без OS FS-границы, T11 acceptance не заявляется.
Claim `ui.result_delivery` v17->v18 остаётся partial.

**Шестьдесят первый срез.** Bounded settlement facts классом —
in-memory/persisted остаток bounded-класса вне `ui/` (#503 не в
main) и вне среза 88 (live browser sessions, PR #659). Census
dict-полей сессии: `folder_id` уже existence-checked на
assign/import/restore-reconcile; `decision_packet`,
`active_plan`, `active_task` и `auto_state` несут легитимно
большие approval/plan/task/auto payloads с семантиками других
контрактов и остаются отдельными срезами; `workspace_root` —
следующий кандидат. А typed settlement facts `run_stop` и
`plan_cancel` имеют точный маленький producer-контракт
(`RunStopOutcome.to_payload` + `stream_id`, plan-cancel fact,
fail-closed UI parse), но hub хранил любой dict как есть
shallow-copy: лишние ключи и вложенность, строки и коллекции
без bound, nested aliasing caller->stored; факты персистятся и
целиком едут в каждом workflow snapshot/SSE/resync/export, а
generation-signature сериализует `run_stop` на каждой сборке
snapshot. Probe на main baa8d354: факты с blob по 5000000 дали
workflow JSON 1085203869 байт, caller-мутация nested
`plan_cancel` переписала stored fact. Теперь нормализация на
существующих ingress `_normalize_run_stop`/`_normalize_plan_cancel`
(workflow write, `record_*`, workflow+decision, import,
restore) по точному producer-контракту: core booleans
attempted/settled/unconfirmed только exact bool и никогда не
изобретаются (present-but-unreadable факт читается unknown,
never settled; unconfirmed warning не теряется), id cap 256
(зеркало stop/message id; oversize plan/task id, который
producer длиной не ограничивает, представляется
domain-separated SHA-256 полного текста по паттерну
idempotency-key, иначе факт отвязался бы от исполнения и
следующая same-plan запись или restore сбросили бы
предупреждение — привязка остаётся точной, literal id в форме
хеша на raw producer-ingress перехешируется и чужую
идентичность не подделывает, а сохранённый факт явно помечает
хешированную идентичность (`plan_id_hashed`/`task_id_hashed`),
и только persisted-ingress restore/import по этой метке
сохраняет каноническую форму как есть, поэтому
record → persist → restore → повторный restore идемпотентен и
unconfirmed не теряется после перезапуска; UI-потребитель
`parsePlanCancel`/`PlanPanel` несёт hashed-метки и для
хешированной идентичности показывает warning fail-closed, пока
работа идёт, — сервер отдаёт факт только привязанным к текущему
исполнению, а буквальное сравнение с raw id скрыло бы warning
ровно для oversize id),
code cap 128, desktop только
stopped/unconfirmed, workspace-process block whitelist с
зеркалами Execution STOP (target 64, evidence 512, records
256, updated_at 64); oversize optional-поле или коллекция не
записывается целиком без truncate (частичный census не
выдаётся за полный), факт и предупреждение сохраняются —
producer внутренний; legacy bare-string `covers` принимается
как одноэлементный scope list; deep copy на чтении
snapshot/export. Честный остаток: oversize reason/evidence/
nested-деталь не видна в workflow (сам settlement и его
warning сохраняются; cancel-ответ producer-а не меняется);
decision/plan/task/auto dict-поля и `workspace_root` ещё без
bound; UI-срезы после merge #503, судьба shim (TD), broker
без OS FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` v19->v20 остаётся partial.

**Шестьдесят четвёртый срез.** Bounded session/folder timestamps
классом — persisted остаток bounded-класса вне `ui/` (#503 не в
main) и вне замороженных срезов 88/90/91/92. Census: messages,
artifacts, files, output, title, model, folders/sessions count и
computer events bounded, message и artifact `created_at` capped
64, а persisted timestamps сессии и папки — нет: probe на main
b787981a принял session `created_at`/`updated_at` по 1000025
символов через transfer-parse, `created_at` и `output_updated_at`
того же размера через прямой hub import и restore, folder
`created_at`/`updated_at` — через restore; всё персистится и
целиком возвращается в session/folder list и export. Теперь cap
64 (зеркало message/artifact `created_at`) одним helper на всех
ingress (transfer-parse с sanitization note, hub import, restore
сессий и папок): bounded stamp как есть, oversize валидный ISO
канонизируется в тот же instant bounded-строкой без truncate
(TTL prune и сортировка по `updated_at` сохраняют смысл), oversize
мусор — fallback по полю (`created_at` → bounded `updated_at`/now,
`updated_at` → epoch, как прежний parse мусора,
`output_updated_at` → None); импорт целиком не отказывается.
Честный остаток: oversize мусорный stamp теряет исходную строку
(временем она не была), UI-срезы после merge #503, судьба shim
(TD), broker без OS FS-границы, T11 acceptance не заявляется.
Claim `ui.result_delivery` остаётся v18 partial: v19 не
заявляется, она за замороженными срезами.

**Шестьдесят пятый срез.** Bounded session tools_state классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main) и вне
замороженных срезов 88/90/91/92 (их номера 61/62/63 и claim v19 не
дублируются; 64-й закрыт #665). Census: messages, artifacts,
files, output, title, model, folders/sessions count, computer
events и timestamps bounded, HTTP security POST и CAS whitelist-ят
семь известных ключей tools, transfer-parse фильтрует, а
hub-нормализация `tools_state` — нет: probe на main c3172224
принял через set, прямой import и restore 100002 записи с ключом
1000000 символов (JSON 2588914 байт), всё персистится в
`tools_state_json` и целиком возвращается в snapshot, export и
security read. Теперь cap 64 записи и 128 символов ключа
(зеркало computer-event tool; известных ключей семь, запас на
рост реестра без обучения хаба списку инструментов) одним
`bounded_tools_state` в storage-слое на всех ingress и egress:
hub set/CAS-merge/commit, import, restore, snapshot, export,
transfer-export, storage clone/split/encode/decode; oversize-ключ
не записывается без truncate, `safe_mode` по-прежнему вырезается
(policy владеет им), сверх entry-cap записи выживают по тирам
известные False → неизвестные False → известные True →
неизвестные True (Codex P2: 64 неизвестных False не вытесняют
`fs: False`) — выпадение известного ограничения молча включило
бы инструмент обратно, выпадение True-override лишь возвращает
default; whitelist CAS и тиры делят один `KNOWN_TOOLS_STATE_KEYS`.
Сравнение security-revision судит bounded-to-bounded: сохранение,
только сбрасывающее over-bound legacy записи, не требует новой
ревизии. Глобальный tools_state bounded по построению
(`ToolsConfig`). Честный остаток: неизвестные ключи внутри cap
по-прежнему хранятся инертно (effective state их игнорирует),
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` остаётся v18 partial: v19 не заявляется, она
за замороженными срезами.

**Шестьдесят шестой срез.** Bounded live browser sessions
process-wide классом — остаток bounded-класса вне `ui/` (#503 не в
main); возобновлён 2026-12-23 по разрешению Owner после заморозки,
ветка rebase-нута на актуальный main, запись честно
перенумерована — 60 занят срезом 89, 61/62/63 — срезами
90/91/92, 64 смержен (#665), 65 — срез 95 (#666, смержен). Census: desktop live
backends cap 16, long-handler admission 64, connections 256,
sessions 200 на принципала, а live browser sessions — нет: агент
scoped на principal/session и владеет своим `BrowserService`,
поэтому per-instance cap процесс не ограничил бы. Probe на main
0f6d12f5: 100 сервисов по одному профилю и один сервис на 100
профилей дали 100 живых сессий (каждая — Chromium backend) без
отказа. Теперь process-wide cap 16 (зеркало desktop
`MAX_LIVE_BACKENDS`) слот-резервацией до lease и создания backend:
отказ — typed `BrowserSessionCapacityError`, tool failure
`browser_capacity_exceeded` как `profile_busy`, без принципала,
профиля и счётчика чужих сессий; гонки создателей разных профилей
и сервисов резервация сериализует. Живые сессии не вытесняются и
продолжают работу, close освобождает слот и сам никогда не
отказывается (temporary close-session берёт unchecked слот),
упавшее создание слот возвращает, stranded lease неподтверждённого
close слот удерживает до конца процесса (Chromium возможно жив).
Честный остаток: брошенная без close сессия держит слот, пока жив
её сервис/агент (idle-eviction не вводится — закрытие браузера
пользователя по таймеру отдельное продуктовое решение);
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`runtime.browser.session_service` v15->v16 остаётся implemented.

**Срез 99.** Bounded+strict чтение ui_settings классом —
bounded-остаток вне `ui/` (#503 не в main) и вне срезов
88/91/92/96/97/98 (их нумерация и claim v20 не дублируются).
Census: все config-загрузчики (api_keys, model_store,
tools/shell/memory/http_server, ui_embeddings) читают свои файлы
bounded (`MAX_JSON_FILE_BYTES` 4MiB) + `loads_strict`, писатель
`write_private_json` ограничен тем же bound, а серверный
`_load_ui_settings_blob` был единственным читателем того же
`ui_settings.json` без bound и с plain `json.loads`; legacy
web-search key в том же модуле читался `read_text` без bound на
каждый resolve. Probe на main `fcf4d702`: значение в 50M символов
загрузилось целиком, duplicate `policy_profile` дал last-wins
strict→permissive, `NaN` принят. Теперь зеркало config-паттерна:
`read_bounded_text_file` (utf-8-sig) + `loads_strict` с duplicate
prefix; oversize/duplicate/non-finite деградирует в те же `{}`
defaults, что и битый файл, без truncate конфига; legacy key
bounded 64KiB, oversize/undecodable — fail-closed `None` без
truncate credential и без проброса `UnicodeDecodeError`. Честный
остаток: `core/desktop_policy.py` store читается после stat-bound
(TOCTOU-окно, чужой файл вне среза), UI-срезы после merge #503,
судьба shim (TD), broker без OS FS-границы, T11 acceptance не
заявляется. Claim `ui.result_delivery` остаётся v19 partial: v20
не заявляется, она за срезом 91.

**Шестьдесят второй срез.** Bounded workspace_root классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main) и вне
срезов 88 (live browser sessions, PR #659) и 90 (settlement
facts, PR #661); шестьдесят первый номер занят срезом 90, поэтому
этот срез — шестьдесят второй; 90 влит раньше (main fcf4d702),
claim честно перенумерован при rebase. Census:
messages, artifacts, session files/output/title/model, folders,
sessions и computer_events bounded, folder_id existence-checked,
transfer-import workspace_root очищает, а hub
`set_workspace_root`, прямой import и restore хранили любую
строку целиком. Probe на main f089c73e: корень из 5000001 символа
сохранился, snapshot JSON 5000906 байт, export возвращает
целиком; персистится и едет в каждом snapshot/export. Теперь cap
4096 (зеркало session file path/PATH_MAX — длиннее не именует
реальный каталог) на всех ingress: новый oversize отказывается
целиком typed `WorkspaceRootTooLongError` без truncate (усечённый
путь указывал бы на другой каталог), проверка после
incarnation-check и policy — foreign/absent неразличимы KeyError
даже при oversize, unbound absent сессию не создаёт, legacy
oversize читается и no-op re-set проходит, очистка None всегда
проходит; import/restore oversize сбрасывают в None
(fail-closed на principal fallback, паттерн bounded output);
HTTP select, candidate resolution и directory browse отказывают
oversize typed 400/ValueError без эха пути вместо 500
ENAMETOOLONG на resolve. Честный остаток: decision_packet,
active_plan, active_task и auto_state по-прежнему без cap
(легитимно большие payloads чужих семантик, отдельные срезы);
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` v19->v20 остаётся partial.

**Шестьдесят третий срез.** Bounded session id классом —
persisted остаток bounded-класса вне `ui/` (#503 не в main) и вне
срезов 88/90/91 (PR #659/#661/#662 влиты раньше; шестьдесят
первый и шестьдесят второй срезы заняты ими). Census: messages,
artifacts, files, output, title, model, folders, sessions-count и
computer_events bounded, `folder_id` existence-checked, а
client-supplied `session_id` — без cap: probe на main f089c73e
принял id длиной 1000000 через `get_or_create_session`, прямой
import и transfer-parse; id персистится ключом хранилища и целиком
эхоится в каждом session payload, списке, export и заголовке
ответа. Теперь cap 256 (зеркало message id; серверный id — uuid
hex 32) классом: создание в `get_or_create_session` после lookup
(own legacy oversize читается и возвращается, foreign остаётся
неразличимым missing без length-oracle, absent oversize сессию не
создаёт), legacy ghost-creation всех unbound write-путей hub тем
же helper, import отказывается целиком до capacity/replace
(существующие сессии не трогаются), transfer-parse oversize —
некорректная запись; отказ typed `SessionIdTooLongError` / HTTP
400 `session_id_too_long` без truncate (усечённый id указывал бы
на другую сессию) и без эха id. Честный остаток: legacy oversize
живёт до удаления сессии; decision_packet/active_plan/active_task/
auto_state несут легитимно большие payloads чужих контрактов;
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` v20->v21 остаётся partial.

**Шестьдесят седьмой срез.** Bounded trace/tool-call log reads
классом — остаток bounded-класса вне `ui/` (#503 не в main) и вне
срезов 88/90/91/92/99 (их номера 61/62/63/66 и срез 99 не
дублируются; 64-й — #665, 65-й — #666). Census: писатели
trace и tool_calls логов ротируются на 2000000 байт и режут
запись на 4096 байт, а единственный читатель
`server/http/common/trace_views.py` читал файл целиком без bound:
probe на main b2e09180 дал на 42MB trace-логе 200001 запись с
сообщением 5000000 символов, а 200000 tool calls — JSON-ответ
421MB; legacy/planted/нератируемый файл целиком уходил в память
и в HTTP-ответ на каждый trace/tool-calls запрос. Теперь один
bounded tail-read на обоих читателях: хвост 4MiB (вдвое больше
ротации писателя, легитимно ротируемый файл читается целиком;
частичная первая строка хвоста отбрасывается целиком), строка
свыше 64KiB пропускается без truncate в другую запись, caps
10000 записей trace и 10000 результатов tool calls сохраняют
новейшие; битый UTF-8 декодируется строго и строка целиком
уходит в gap, а не парсится с U+FFFD внутри валидного JSON
(DOT finding по #667). Пропущенная строка
(oversize/битая/не той формы) внутри trace-группы оставляет
gap-маркер: она могла быть `interaction_logged` с конфликтующим
или отсутствующим principal stamp, поэтому группа с gap не
имеет доказанного owner (fail-closed, как missing/conflicting
stamp; условие DOT 16:18), а маркер читателю не возвращается.
Trace, чьё начало выпало из хвоста, честно не находится — тот
же ответ, что уже даёт ротация; rotated backups читатель
по-прежнему не открывает, а усечённое окно tool calls полным
не заявляется. Честный остаток:
внутри хвоста ответ по-прежнему пропорционален cap-ам, а не
размеру одного trace; UI-срезы после merge #503, судьба shim
(TD), broker без OS FS-границы, T11 acceptance не заявляется.
Claim `ui.result_delivery` остаётся v21 partial (v21 закрыта
срезом 92): новая версия не заявляется, v21 не дублируется.

**Срез 100.** Mutation не перезаписывает существующий, но
нечитаемый `ui_settings.json` — закрытие DOT [FINDING] P2 по #668
и residual по #669. Чтение среза 99 деградирует strict-rejected
файл (duplicate, non-finite, oversize, corrupt, non-object) в те
же `{}` defaults, что и отсутствующий, а все read-modify-write
писатели того же файла (provider instances save/delete, policy,
runtime checks, legacy drop, embeddings writer) сохраняли весь
blob поверх — остальные настройки и custom providers терялись при
обычном сохранении одного поля. Probe на main `e04d57f5`:
duplicate-файл с policy и custom provider после policy-save и
после embeddings-save оставался только с записанным полем. Теперь
общий strict load-for-update (`load_ui_settings_for_update` в
`config/ui_embeddings_settings.py`): mutation строится только из
успешно прочитанного bounded+strict snapshot, существующий
нечитаемый или не-регулярный (FIFO/директория, не открывается)
файл — typed `UiSettingsUnreadableError` без записи и без
содержимого в сообщении, исходные bytes неизменны для ручного
восстановления; первый failed read отказывает, даже если повторный
уже успешен (guard только перед write этого не доказывал, DOT
residual). Финальный guard в обоих `_save_ui_settings_blob`
сохранён как дополнительный для generic blob save. Отсутствующий
и читаемый — прежнее поведение, чистый read остаётся
safe-defaults и не открывает не-регулярный файл в обоих модулях.
Sweep класса: остальные config-загрузчики (api_keys, model_store,
tools, shell, memory, http_server) на нечитаемом файле бросают уже
на чтении, silent-defaults был только ui_settings. Честный
остаток: автоматического recovery/quarantine нет — нечитаемый файл
чинится вручную, до этого сохранения настроек отказывают;
UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` остаётся v21 partial (v21 — срез 92, этот
срез версию не двигает и не дублирует).

**Шестьдесят восьмой срез (срез 97).** Bounded workspace
directory scans классом — остаток bounded-класса вне `ui/`
(#503 не в main) и вне среза 101 (security config reads чужого
координатора). Census: единственный Interaction index-reader
`server/http/common/workspace_index.py` читал кандидатов
stat+`read_text` без квалификации fd и без cap на скан, а
`browse_directories` при cap ответа 200 перечислял, сортировал
и резолвил всю директорию. Probe на main `b9a8759f`: FIFO с
разрешённым расширением блокировал index навсегда (нет возврата
за 8 с, handler индексирует синхронно), 20000 мелких файлов
проиндексированы и upsert-нуты целиком, файл со stat 10 при
фактических 5000000 байт upsert-нут 5000000 chars при cap
1000000, browse одной директории с 30000 файлов — 4.49 с.
Теперь index: собственный streaming descriptor-walk от pinned
root fd (os.walk материализовал список имён директории целиком),
caps 10000 индексируемых файлов / 64000000 суммарных байт /
100000 просмотренных записей, честный `truncated` в stats
(включая legit файл, отказавший только по остатку total-bytes
бюджета) и в UI (`index partial` вместо безусловного
`index complete`); каждый ребёнок открывается openat +
`O_NOFOLLOW` от pinned parent fd, квалификация на fd (regular
file, размер в cap) и bounded `pread` cap+1, поэтому FIFO и
symlink на FIFO пропускаются без блокировки, рост после fstat
ловится на прочитанных байтах, in-root symlink на regular file
по-прежнему индексируется (target нормализуется, containment
проверяется и открывается тем же descriptor-walk-ом от root),
escape, symlink chain и подмена leaf/родителя между listing и
open — нет (DOT P2 по #672 закрыт классом, probe leaf-swap до
фикса читал внешний файл). Browse: streaming
scandir, не-директории пропускаются без resolve, cap 10000
просмотренных записей, `truncated` только при реальном
обрезании (ровно cap директорий — не truncated). Тот же класс
в boot-проверке restore: детект staging-остатков сканирует
корень целиком, но сообщение называет первые 20 и счётчик.
Честный остаток: тот же stat+read_text класс в
`tools/project_tool.py` index — Execution, здесь не тронут,
нужен seam владельцу; index-handler по-прежнему синхронный
(ограничен caps, не вынесен в поток); symlink на файл через
symlinked промежуточные компоненты внутри root теперь
пропускается fail-closed (descriptor-walk не следует symlink-ам
компонентов); UI-срезы после merge #503, судьба shim (TD), broker без OS
FS-границы, T11 acceptance не заявляется. Claim
`ui.result_delivery` остаётся v21 partial (v21 — срез 92, этот
срез версию не двигает и не дублирует).

### Поддержание E02

Browser profile/lease — принятый контракт K-6. Регрессии в lease, профиле и secret boundary
исправляются здесь же. Secret boundary результатов: input/select success не несёт введённое/
выбранное значение, его длину или unsalted hash (только read-back `verified`); model-visible
URL — безопасное представление по умолчанию (`shared/sanitize.py`: scheme/host/port и
path с маскировкой секретов в сегментах — сегмент после sensitive-ключа
(`reset`/`magic`/`token`/`password-reset` и т.п., action-слова типа `confirm` между
ключом и значением сохраняются и контекст не снимают) и token-like сегмент по форме
(длинный hex, base64url высокой энтропии, JWT-подобный; percent-encoding и
`;jsessionid=`-параметры обходом не являются), обычные slug/даты/короткие id/имена
файлов и ресурсные UUID вне sensitive-контекста сохраняются; userinfo, все
query-значения и fragment убираются целиком, не по именам параметров; то же
представление в navigate output/url, tabs/title, snapshot включая `/url:` ссылок, read/find,
логах и http_client), текст browser-исключений маппится в стабильные коды
(`profile_busy` распознаваем), а log-sanitize заменяет sensitive/payload поля
(text/value/body/content/patch/base64/audio/bytes) redacted-маркером без preview/длины/hash.
Desktop path consumers закрыты тем же classify: `DesktopPathSecurity._classify` даёт deny
private runtime roots (profile/lease/ChatGPT-plan) для policy default и desktop tools,
ancestor — для mutation/recursive; held lease нельзя увести на новый inode, профиль нельзя
скопировать наружу. Input/select перепроверяют отмену непосредственно перед мутацией.
Partial-start cleanup: старт, упавший после создания context/browser, закрывает всё
созданное; ошибка самого cleanup оставляет close неподтверждённым (`_close_error`),
lease удерживается (stranded), а не отпускается при возможно живом orphan Chromium.
Parent directories: один top-down fd-walk от anchor до owner-каталога
(openat/mkdirat относительно parent fd, O_PATH|O_DIRECTORY|O_NOFOLLOW, fstat через
удерживаемый fd) квалифицирует каждый компонент, а lease-файл открывается и profile
leaf создаётся/валидируется относительно квалифицированного parent fd, который
возвращает walk: проверка и использование привязаны к одному inode каталога, parent
pathname между ними не переразрешается; profile-каталог по-прежнему передаётся
Chromium по pathname при запуске — привязка на границе потребителя не заявляется; предки выше dedicated root квалифицируются, но не
затягиваются (чужие и group/other-writable non-sticky — fail-closed отказ), созданный
walk-ом предок делается 0700, а компонент, planted в mkdir-гонке под sticky writable
предком, квалифицируется как pre-existing (foreign/writable/symlink — отказ, не
adoption); root и все dedicated-компоненты ниже затягиваются в 0700 с проверкой по fd.
Read/find `inner_text` идёт через ту же mask/verify/restore, что snapshot (strict на
страницах ручного входа, структурно чувствительные поля — иначе). Маскировка покрывает
contenteditable-корни (strict — все непустые, иначе — с password/OTP autocomplete;
маскируются текстовые узлы, оригиналы восстанавливаются). Mask/verify/restore идут
через `wait_for_function` вместо голого `evaluate` с одним общим бюджетом
driver timeout на все фреймы и фазы маскировки observation (restore cleanup —
отдельный ограниченный бюджет; само чтение — по request timeout; у
`JSHandle.json_value()` для уже вычисленного count собственного таймаута нет, поэтому
подтверждена граница ожиданий page JS, а не всего observation или освобождения
executor): зависший main thread запрещает observation, а не вешает executor на
masking evaluate; verify —
до и после чтения по актуальному набору фреймов; пустой список фреймов — отказ;
упавший или короткий restore (restored < masked по фрейму: поле/узлы
contenteditable заменены страницей во время чтения и оригинал в актуальном документе
не подтверждён) запрещает результат, а не оставляет маску в форме с потерянным
оригиналом. Strict-masking запрещает observation при closed shadow root в документе:
init-скрипт контекста оборачивает `attachShadow` до скриптов страницы
(WeakRef-реестр с запечатанным count-accessor — удалённые компоненты не
удерживаются), а declarative closed (`<template shadowrootmode>`, parser /
`setHTMLUnsafe` / `setHTML`), `attachShadow` другого realm после удаления
фрейма-источника и clone clonable closed root, невидимые реестру и
MutationObserver init-скрипта (parser съедает template до отчёта о вставке
host — проверено на реальном Chromium), считает CDP `DOM.getDocument`
(`pierce=True`, `shadowRootType == "closed"`; open и user-agent roots не
блокируют, iframe `contentDocument` проходится, инертный `templateContent` —
нет; удаление host убирает его из дерева). CDP идёт только после успешного
ограниченного JS verify по всем фреймам: уже зависшая страница запрещается
раньше и до CDP не доходит. У CDP-вызовов (создание сессии и
`DOM.getDocument`) в Playwright 1.62 нет driver timeout, поэтому каждый
ограничен остатком общего бюджета маскировки: watchdog-поток отменяет
задачу драйвера по истечении бюджета и освобождает единственный desktop
executor статическим отказом, включая main thread, заблокировавшийся между
JS verify и CDP; если driver loop для отмены не идентифицируется, CDP-вызов
запрещается до старта, а не запускается неограниченно. Поля внутри closed
root недостижимы, отсутствие секретов не подтвердить — observation
запрещена, а не молча пропущена.
Честный остаток (не закрыт, partial): generation target seam; отмена CDP —
проверенная на реальном Chromium отмена идентифицированной задачи драйвера
(с эскалацией на все задачи, созданные во время вызова, если qualname не
распознан), а не жёсткий дедлайн для driver loop, который вообще не может
обработать отмену; non-strict masking при closed roots observation
не запрещает (aria_snapshot/inner_text closed roots не пробивают — проверено
на Chromium); секрет в path-сегменте URL закрыт в объёме эвристики выше, честный
остаток — секрет, неотличимый от обычного slug или ресурсного UUID и не имеющий
sensitive-контекста, эвристикой не ловится; pre-existing предки выше dedicated roots квалифицируются, но не
затягиваются (не наши для chmod); приватными делаются только предки, созданные самим
walk-ом.
Claim `runtime.browser.session_service` v15.

## Зависимости и порядок

Порядок — намеренный, не очередь.

1. E03-T10 до расширения Desktop. Состояние O/C1/C2/S/R и PD-002 см. в E03-T10 выше, включая «Остаток S». Для C1 сначала требуется upstream session-split. Сохранить проверки изоляции кадра и живого A14. Частичный STOP/TTL не закрывает сквозную приёмку.
2. Доставка результатов — пользовательская ценность без зависимости от E03.
3. Identity/principal проверки — до допуска members.
4. E06 после coverage parity по режимам; E03-T11 — после T10 либо offline по Q4.
5. E08 — по владельцу удаляемой подсистемы.

Seam'ы, которые нужны другим двигателям:

- STOP wiring для browser и owner-host target — по контракту K-12 от Execution;
- стабильный delivery ID для replay — потребитель UI, источник — Execution (RunState).

### Проверки на границе с Intelligence и Execution

Сверка [Foundation](README.md#foundation-first) на `dad235f1`. Включить в проверку
существующих путей выбора модели, памяти и доставки результатов.

- Каталог доступных моделей брать с разрешённого API провайдера. Сохранить выбор
  DeepSeek, подписки ChatGPT, локальных моделей и универсальных совместимых
  подключений. При выводе старых интеграций показать, какие ссылки требуют
  повторного выбора. Не переносить секреты между адресами или субъектами.
- Сопоставить новый сеанс с повторным выбором той же модели, переключением и
  восстановлением. Проверить фактический бюджет, источник, резерв и режим
  преобразования перед генерацией. В `_build_model_config` пара provider/model
  сама по себе не восстанавливает эти поля. Не копировать старый бюджет на
  другую модель. Не раскрывать ключи и не расширять доступ members.
- Для K-8 проверить preview → подтверждение конкретной версии → повтор либо
  конфликт при изменении. Не выдавать просмотр, рейтинг или summary за запись.
- Для K-7/K-10 проверить разрыв после результата до ACK и повторный reconnect
  после сжатия. Сверить курсор, идентификатор доставки, незакрытые обязательства
  и отсутствие повторного эффекта с состоянием Execution.

## Открытые решения

| Вопрос | Владелец |
|---|---|
| Подтверждение categorized → canonical в HTTP/UI, см. [E07](intelligence.md) | Interaction, механизм Intelligence |
| Scoped-авторизация PD-002 (grant-seam для visual-only click) | Owner |
| Политика публикации кадра и capture scope | Owner (Gate 3) |
| Судьба `server/http_api.py` shim | Interaction (вход: E08) |
| Расширение состава членов закрытой группы | Owner, после principal-проверок |

## Non-goals

Site-specific browser connectors, automatic social posting, PTY terminal, Kubernetes,
multi-node orchestration — до завершения foundation.
