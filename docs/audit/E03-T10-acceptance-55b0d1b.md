# E03-T10 — аудит влитого `55b0d1b` и разложение остатка (для Muse)

**Аудируемый SHA:** `55b0d1bccbeb1cf179fb9d8ba6eadb92ca5e8843`
**Предыдущий `main`:** `53605455238f292a52e65dcb9d0ae242b5a1a495`
**PR:** #213 «E03-T10: hybrid DesktopBackend via pinned CUL v0.7.62» (закрыт/влит 2026-12-10 21:20 UTC)
**Режим:** read-only. Код, ветки, PR и дерево Owner не менялись. Работа выполнена в одноразовом клоне; он удалён после аудита.
**Распоряжение:** Owner comment `7490302299` в PR #213 (2026-12-07).

> Влитие ≠ приёмка. Отсутствие зелёного независимого PASS на `55b0d1b`, открытые STOP/TTL, session-split,
> публикация кадра и A14 ниже разобраны по коду на этом SHA.

---

## 0. Rules + Context Snapshot

Применённые канонические правила: `docs/SOURCE_OF_TRUTH.md`, `docs/architecture/ARCH_CANON.md`,
`docs/agent/DevRules.md`, `docs/workflow/dev_workflow.md`, `docs/agent/COMMAND_LANE_POLICY.md`,
`docs/agent/ROUTING_POLICY.md`, `docs/agent/STOP_RESPONSES.md`.

Жёсткие ограничения сессии: sandbox/safe-mode не ослабляются; `ToolGateway`/approval/verifier не обходятся;
один PR в единицу времени; `main` только fast-forward; live A14 не запускается; дерево Owner read-only;
никаких compatibility/migration/fallback «на всякий случай».

---

## 1. Что фактически проверено на `55b0d1b`

| Проверка | Результат |
| --- | --- |
| `ruff check .` | **PASS** — `All checks passed!` |
| `ruff format --check .` | **PASS** — `495 files already formatted` |
| `mypy .` (strict) | **PASS** — `Success: no issues found in 244 source files` |
| `pytest` — затронутые области: `test_host_bridge_desktop.py`, `test_host_bridge_cul_mcp.py`, `test_host_bridge_daemon.py`, `test_bridge_effect_recorder.py` | см. §1.1 |
| `make git-check` | **неприменимо** в детач-клоне: `Detached HEAD: switch to a PR branch` (ожидаемо; гейт требует PR-ветку с upstream) |

**Вывод:** зелёные `ruff`/`mypy` подтверждают только статические инварианты. Они не доказывают ни семантику STOP,
ни изоляцию кадра, ни достижимость гарантий на фактической execution boundary.

### 1.1 Pytest

**Затронутые области** (`test_host_bridge_desktop.py`, `test_host_bridge_cul_mcp.py`,
`test_host_bridge_daemon.py`, `test_bridge_effect_recorder.py`): **640 passed, 17 skipped, exit 0**
(`--no-cov`, 8:44).

**Полный `pytest`** (`-q --no-cov`): **4539 passed, 35 skipped, 0 failed, exit 0** (13:44).
Зелёный прогон не считается доказательством корректности — тесты покрывают заявленные механизмы, но не
опровергают открытые пункты ниже (TTL-vacuous STOP, session-split, pixel isolation, A14).

---

## 2. Диф `5360545..55b0d1b`

17 файлов, **+25695 / −58**. Основное:
- новые `host_bridge/desktop.py` (6164 стр.) и `host_bridge/cul_mcp.py` (2217 стр.) — гибридный DesktopBackend (AT-SPI + visual);
- изменены `host_bridge/daemon.py`, `host_bridge/process.py`, `host_bridge/effect.py`, `host_bridge/protocol.py`, `host_bridge/client.py`;
- `core/bridge_effect_recorder.py` (+367/−…);
- `docs/runtime_contract_claims.json`, ADR-0013;
- тесты: `test_host_bridge_desktop.py` (+12315), `test_host_bridge_cul_mcp.py` (+2146), `test_host_bridge_daemon.py`, `test_bridge_effect_recorder.py`.

Существенно: логика STOP/TTL и жизненного цикла backend на `55b0d1b` находится **в `host_bridge/process.py` и `host_bridge/desktop.py`**, а не в `desktop.py:2149/2428`, как в исходных Greptile-ссылок (номера строк сдвинулись).

---

## 3. Девять review threads: статус на `55b0d1b`

**Сверка состояния GitHub:** на момент аудита GraphQL `reviewThreads` даёт **1 unresolved из 50**
(`host_bridge/desktop.py:5016`, Codex P1 «click_at без проверяемого password-статуса»; 49 помечены resolved).
Запись PR и комментарии координатора фиксируют **девять содержательных findings на момент влития**.
Ниже — все девять, восстановленные из фактических review-комментариев и проверенные по коду на `55b0d1b`.
`resolved` на GitHub не считается доказательством исправления.

| # | Источник | Finding | Код на `55b0d1b` | Статус |
| --- | --- | --- | --- | --- |
| 1 | Greptile P1 | STOP/shutdown race: `stop_run` выкидывает backend и отвечает успехом, пока CUL жив; `shutdown()` его теряет | `desktop.py:1749` (`_stopping_backends`), `2094–2175` (join), `2216+` (`shutdown` ждёт и re-probe) | **ИСПРАВЛЕНО** |
| 2 | Greptile P2 / Buffy | `host.process.stop` отсутствует в capabilities без profiles, хотя desktop-ветка его обслуживает | `daemon.py:880–892` (`keep.add(CAPABILITY_PROCESS_STOP)`) | **ИСПРАВЛЕНО** |
| 3 | Greptile P2 / Buffy #1 | Неподтверждённый kill: после истечения `STOPPED_RUN_MARK_TTL_S` запись и `_stopping_backends` удаляются; повторный STOP отвечает `stopped: true` при возможно живом CUL | `desktop.py:2399–2428` (`_prune_stopped_marks_locked` явно `pop`-ает entry); `daemon.py:794–808` (no-profiles → готовый `stopped: true`); `843–861` (profiles, `None` → `stopped = not stop_failed == True`) | **ОТКРЫТО** |
| 4 | Gemini/Buffy #2 | `_a11y_bus_address_for`: `_a11y_bus_address_tried = True` до `subprocess.run`, без lock → второй параллельный вызов получает `None` и ложный `password_role_unverified` | `cul_mcp.py:1967–1969` — флаг ставится до пробы, блокировки нет | **ОТКРЫТО** (латентно; см. §3.1) |
| 5 | Gemini/Buffy #3 | `_read_lines`: старый reader после respawn кладёт `None`/строки в **новую** `self._lines` → новый `_call` видит EOF, убивает новый процесс | `cul_mcp.py:938–984` (`self._lines.put(...)` без проверки `proc is self._proc`); `spawn` пересоздаёт `self._lines` в `:629` | **ОТКРЫТО** |
| 6 | Gemini/Buffy #4 | `_drain_stderr`: старый поток обновляет `_stderr_tail` нового процесса | `cul_mcp.py:986–1018` — пишет в общий `self._stderr_tail` без identity-проверки | **ОТКРЫТО** |
| 7 | Gemini/Buffy #5 | `isinstance(True, int)` → `window_id=True` даёт subject `window:True` | `bridge_effect_recorder.py:650–651` (`_subjects_for_effect`: `if isinstance(window_id, int)` — bool не исключён). Guard есть только в `_window_audit:664` и health-проекции `:803` | **ОТКРЫТО** |
| 8 | Gemini/Buffy (daemon :848) | Ветка `has_profiles` при `stop_run() is None` не аннотировала `desktop`/`desktop_stopped`, в отличие от no-profiles | `daemon.py:790–861`: `else: stopped = not stop_failed; result["desktop"]...` — аннотация в обеих ветках | **ИСПРАВЛЕНО** |
| 9 | Gemini/Buffy (health :980) | `host.desktop.health` попадал под observe-гейт и отвечал `desktop_unavailable` | `daemon.py` capabilities/`health` exemption + `bridge_effect_recorder.py:778` (`capability == "host.desktop.health"` проекция) | **ИСПРАВЛЕНО** |

**Дополнительно (Codex P1, единственный unresolved на GitHub):** `click_at` без проверяемого password-статуса.
На `55b0d1b` `desktop.py:5016–5030`: password-проверка выполняется только внутри `if pre_state.get("has_tree"):`.
При visual-only (нет дерева) клик отправляется без password-проверки. Комментарий `:2878`/`:5017` прямо
фиксирует это как «F1/PD-002 boundary». **Открыто по решению Owner (PD-002), не дефект реализации.**

### 3.1 Два Greptile findings детально

**(A) Гонка STOP/shutdown — ИСПРАВЛЕНО.**
`stop_run()` (`desktop.py:2094`) сначала `pop`-ает backend, затем создаёт `_StoppingBackend` в
`_stopping_backends` под `self._lock`. Повторный STOP (`backend is None`) находит entry и **ждёт**
`stopping.done` вне lock (`:2155`), затем re-probe. `shutdown()` (`:2216`) собирает `_stopping_backends`,
закрывает сервис и ждёт каждый `done` с timeout, при unconfirmed — re-probe (`:2280–2300`).
`stopped: true` отдаётся только при `stopping.stopped` (результат подтверждённого `backend.stop()`).
Гонка «потерять живой CUL» закрыта.

**(B) `host.process.stop` capability — ИСПРАВЛЕНО.**
`daemon.py:880–892`: при `not has_profiles() and desktop_service is not None` в список добавляется
`CAPABILITY_PROCESS_STOP`; остальные `PROCESS_CAPABILITIES` скрываются. Клиент видит STOP, который
desktop-ветка реально обслуживает.

---

## 4. Четыре предметные области: факт из кода на `55b0d1b`

### 4.1 STOP / TTL

**Реализовано:**
- `stop_run` ставит stopped-mark безусловно и отдаёт `stopped: true` только при подтверждённой смерти дерева
  (`desktop.py:2094–2175`; `cul_mcp._kill_tree` → `_tree_confirmed_dead` = leader reaped AND group dead, `cul_mcp.py:888–899`).
- Единый критерий первого и повторного STOP (`_tree_confirmed_dead`), fail-closed `_group_alive` (`cul_mcp.py:910–936`).
- In-flight STOP joined повторным STOP и `shutdown()`; `shutdown()` ждёт и re-probe.
- `daemon._process_stop` аннотирует `desktop_stopped` в обеих ветках (`daemon.py:790–861`).

**Не реализовано / открыто:**
- **TTL неподтверждённого kill.** `_prune_stopped_marks_locked` (`desktop.py:2399–2428`) по истечении
  `STOPPED_RUN_MARK_TTL_S` (600 с) удаляет mark **и** `_stopping_backends.pop(run_key)`. Комментарий
  `:2421–2428` прямо признаёт: «Past this point a repeat STOP answers the vacuous stopped … a still-live tree
  is an orphan». После этого `stop_run` → `None`, а `daemon` отдаёт заранее подготовленный `stopped: true`
  (`no-profiles:794–808`) или `stopped = True` (`profiles:843–861`). То есть застрявший в D-state CUL может
  пережить TTL, и следующий STOP ложно подтвердит остановку.
- Это **не** достижимая гарантия «STOP = дерево мертво» на фактической границе: свойство держится только
  в пределах 600 с и только при доступной записи. Fail-closed нет — есть ложный `stopped: true`.

### 4.2 Session-split

**Факт:** в `55b0d1b` session-split **отсутствует**.
- `grep` по `host_bridge/cul_mcp.py` и `host_bridge/desktop.py` не находит `session_split`/`close_session`/
  explicit session close; backend оперирует одним CUL-процессом на `(principal_id, run_id)`.
- Упоминание только как обязательство: `docs/roadmaps/interaction.md:51` («Gate 2 session-split и revalidation»).
- Внешний CUL-клон (commit `c2817e2`) содержит R1–R5 правки, но **upstream PR не опубликован, fork не согласован**
  (PR body). Значит на исполняемой границе `55b0d1b` upstream-first session-split недостижим.

**Не реализовано:** upstream-first session-split с explicit close; post-grant revalidation цели/геометрии
до dispatch; корректное закрытие сессии на всех исходах. Обязательное свойство у фактической boundary
**не достижимо** без upstream-изменения CUL. Следствие по распоряжению Owner: control-маршрут, которому нужна
эта гарантия, должен быть **fail-closed**, а не ложный PASS.

### 4.3 Публикация кадра

**Реализовано:**
- Единый критерий `_windowed_frame_refusal` (`desktop.py:892–960`) применяется к **трём** поверхностям:
  `screenshot()` (windowed), post-click frame в `click_at`, observe-frame (`_read_app_state`, `:3897–4080`).
- Отказ при нечитаемых списках окон, отсутствии/сдвиге target, любом пересечении (нет stacking order → fail-closed).
- `_store_screenshot` валидирует метаданные до записи; вытеснение по TTL/32 удаляет файл (`desktop.py:3780–3795`).
- Observe-кадр `bounds_two_sided=frozenset()` → не кликабелен (`click_at` откажет `stale_screenshot`).

**Не реализовано / открыто:**
- Абсолютная pixel isolation **не доказана**: критерий — отсутствие *пересечения окон*, а не доказательство,
  что в crop нет чужих пикселей. CUL `get_app_state` делает full-screen portal capture + `crop_png` (dumb crop),
  пересекающиеся пиксели попадают в crop by construction. `05b0d1b` лишь отказывает при видимом пересечении.
- Gate 3 остаётся OPEN: нужна verifiable acceptance на точном HEAD с учётом реальных ограничений источника.
- Full-desktop capture — отдельно разрешённый scope, не закрыт.

### 4.4 A14

**Факт:** тест реализован — `tests/test_host_bridge_desktop.py:7504` `test_host_a14_electron_click_owner_only`
(и visual-only клики: `:2007`, `:8238`, `:10805`). **Живой owner-live прогон не выполнялся** (по распоряжению —
только с Owner непосредственно перед запуском). Изменение позиции каретки/документа как независимый эффект
не подтверждено. A14/ Gate 4 — **OPEN**.

### 4.5 C1 / read-audit

**Факт:**
- `EFFECT_KINDS` (`host_bridge/effect.py:45–63`) содержит только мутирующие capability; **наблюдений/чтений нет**.
- Значит `BridgeClient.call`/`BridgeEffectRecorder` не публикуют effect для `observe` → read-audit клиента отсутствует.
- Доказана только **daemon-часть**: `daemon._process_stop` эмитит `process.stop` (`daemon.py:761`);
  health-наблюдения проецируются в журнал (`bridge_effect_recorder.py:778–812`).
- Production wiring C1 относится к T11. На `55b0d1b` C1 — **OPEN** (принята только daemon-часть).

---

## 5. Разложение остатка на срезы (для Muse; это не реализация)

Каждый срез — отдельный PR от актуального `origin/main`, один проверяемый критерий приёмки,
mechanism-tests (а не только итоговый эффект). Общие контракты согласуются до зависимого кода.

### Срез O — `observe`: приёмка observe целиком
**Цель:** подтвердить observe как read-only поверхность без публикации кадра при недостаточном evidence.

**Файлы/строки:** `host_bridge/desktop.py` (`observe` `:3165–3216`, `_read_app_state` `:3897–4080`,
`_app_state_public` `:4095`, `_windowed_frame_refusal` `:892–960`); `host_bridge/daemon.py`
(observe/health gating `:_desktop_availability`, capabilities); `docs/runtime_contract_claims.json` (claim observe).

**Инварианты:**
- observe возвращает дерево/metadata; кадр публикуется только при подтверждении shared-критерия на обеих сторонах.
- При недостатке evidence кадр **не публикуется** и абсолютная pixel isolation **не утверждается**.
- observe никогда не даёт control-эффекта; observe-кадр не кликабелен.

**Failure paths:** нечитаемый список окон, target отсутствует/сдвинулся, пересечение, нет target window →
кадр withheld, tree возвращается; ошибка не превращается в `stopped`/успех.

**Acceptance:** тест на «observe с overlap → файла нет, path отсутствует, tree есть»; тест «observe-кадр не кликабелен»;
тест «при not ready observe скрыт, health отвечает с blocker»; negative control на unfixed коде.

**Закрывает:** observe-срез распоряжения. **Остаётся:** Gate 3 (pixel isolation), full-desktop.

### Срез C1 — `control`: upstream-first session-split + explicit close
**Цель:** ввести сессию CUL с explicit close и revalidation до ввода.

**Файлы/строки:** `host_bridge/cul_mcp.py` (`spawn` `:589`, lifecycle/`_call`, `_kill_tree`);
`host_bridge/desktop.py` (`_dispatch_control` `:2863`, `click_at` `:4856`, `set_text`, `type_text_focused`,
`press_key`); upstream CUL (внешний pinned v0.7.62) — session open/close API.

**Инварианты:**
- session-split выполняется **upstream-first**; explicit close на всех исходах (успех/ошибка/отмена/STOP).
- После согласия/гранта — **revalidation цели и геометрии до dispatch**.
- Обязательный indicator проверяется до первого эффекта (где CUL это позволяет; иначе — см. C2).

**Failure paths:** CUL не даёт session-split/close → control-маршрут **fail-closed** типизированным отказом,
не ложный PASS. Ошибка/неизвестный исход — не `no_effect`.

**Acceptance:** mechanism-tests на split→close на всех путях; revalidation до dispatch (сдвиг геометрии → отказ);
negative control; интеграционный тест на реальной boundary (или доказанный typed refusal, если гарантии нет).

**Закрывает:** Gate 2 (session-split + revalidation). **Остаётся:** подтверждение на реальном target/A14.

### Срез C2 — `control`: fail-closed для недоступных гарантий
**Цель:** привести control-маршрут в соответствие с «нет гарантии → отказ».

**Файлы/строки:** `host_bridge/desktop.py` (`click_at` `:5016` password-ветка; `_check_indicator` `:4284–4410`,
`_run_with_indicator_sampling` `:4409`); `host_bridge/cul_mcp.py` (`_enrich_password_roles` `:2068`).

**Инварианты:**
- Pre-effect indicator для AT-SPI ops на pinned CUL **недостижим** (server emits event inside call). Либо
  control-ops, требующие pre-effect pill, fail-closed, либо явный scoped контракт с раскрытым residual.
- Visual-only `click_at` при непроверяемом password-статусе: по PD-002 допустим, но только как **явно
  разрешённый scope** с hard-deny известных password/elevation targets; иначе fail-closed.

**Failure paths:** indicator недоступен/чужой агент/malformed → отказ; password-статус неизвестен и scope не разрешён → отказ.

**Acceptance:** negative tests на indicator mismatch/malformed; тест «visual-only click при отсутствии PD-002-scope → typed refusal»;
тест «разрешённый visual-only click сохраняет fresh screenshot + target/geometry binding».

**Закрывает:** fail-closed часть Gate 2/PD-002. **Остаётся:** PD-002 как продуктовое решение (если scope не разрешён).

### Срез S — `STOP/TTL`: неподтверждённый kill не становится ложным `stopped: true`
**Цель:** закрыть открытый Greptile/Buffy #1.

**Файлы/строки:** `host_bridge/desktop.py:2399–2428` (`_prune_stopped_marks_locked` — не удалять
неподтверждённый `_stopping_backends` вместе с TTL-mark); `host_bridge/daemon.py:790–861`
(`_process_stop` — `stopped: true` только по подтверждению; при истёкшей записи и возможно живом дереве — typed отказ).

**Инварианты:** после истечения TTL неподтверждённое состояние **не** превращается в `stopped: true`;
`stopped: true` — только подтверждённая смерть; иначе типизированный `stopped: false`/отказ.
TTL-выбор — решение TD (issue #225 comment `7500761541`); не менять сам TTL без решения.

**Failure paths:** D-state процесс пережил SIGTERM+SIGKILL → запись сохранена → повторный STOP даёт `stopped: false`/отказ,
не ложный успех. Ошибка `killpg` — fail-closed (alive).

**Acceptance:** тест «after TTL, unconfirmed tree still alive → repeat STOP ≠ stopped:true»; тест «confirmed → prune»;
negative control на unfixed коде.

**Закрывает:** Greptile/Buffy #1, gate #2 (semantic STOP). **Остаётся:** TTL policy как отдельное решение TD.

### Срез R — `cul_mcp` races/audit (открытые Gemini findings)
**Цель:** закрыть #4, #5, #6, #7.
- `_a11y_bus_address_for` (`cul_mcp.py:1967`): проверять/выставлять флаг под `_state_lock`, ставить после завершения пробы.
- `_read_lines`/`_drain_stderr` (`cul_mcp.py:938`, `:986`): локальная ссылка на `proc`/очередь + проверка `proc is self._proc` перед записью/EOF.
- `_subjects_for_effect` (`bridge_effect_recorder.py:650`): `isinstance(window_id, int) and not isinstance(window_id, bool)`.

**Acceptance:** respawn-race тесты (старый reader/stderr не пишет в новый backend); bool→не subject; negative control.
**Закрывает:** #4–#7. **Остаётся:** ничего архитектурного (локальные правки).

---

## 6. Что закрыто / открыто на `55b0d1b`

**Закрыто (подтверждено кодом):**
- STOP/shutdown race (Greptile A): in-flight STOP joined; `shutdown()` ждёт.
- `host.process.stop` capability без profiles (Greptile B).
- Единый критерий подтверждённой смерти STOP (`_tree_confirmed_dead`).
- `daemon :848` аннотация STOP в обеих ветках.
- `health` отвечает при недоступном observe.
- Единый критерий отказа кадра на трёх поверхностях (как *refusal*, не как pixel isolation).
- A14-тест реализован (не прогнан live).

**Открыто:**
- STOP/TTL: неподтверждённый kill → vacuous `stopped: true` после 600 с (Buffy/Greptile #1).
- Session-split + revalidation: в коде отсутствует; upstream не опубликован → control fail-closed обязателен.
- Публикация кадра: Gate 3 — pixel isolation не доказана; full-desktop вне scope.
- A14 / Gate 4: live-прогон не выполнен.
- C1/read-audit: клиентский путь отсутствует; принята только daemon-часть; wiring в T11.
- Gemini/Buffy #2–#5 (`cul_mcp` races, bool `window_id`) — не исправлены.
- Codex P1 `click_at` password (F1/PD-002) — открыт по решению Owner.

---

## 7. Блокеры

1. **Ложный `stopped: true` после TTL** при возможно живом CUL — security-critical, требует среза S.
2. **Session-split отсутствует на исполняемой границе** — control-маршрут должен быть fail-closed до upstream-фикса (C1).
3. **Абсолютная pixel isolation не доказана** — нельзя утверждать; Gate 3 требует verifiable acceptance (O/§4.3).
4. **A14 live не выполнен** — Gate 4 открыт.
5. **Гонки `cul_mcp`** (a11y/reader/stderr) и bool `window_id` — открыты, локальные (R).

Ни один пункт не закрывается повторным общим fix-pass #213; каждый — отдельный проверяемый срез.
