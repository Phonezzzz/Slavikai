# Roadmap — Execution Engine

**Владелец:** разработчик, назначенный на Execution Engine (решение Owner).
**Миссия и пути:** [`docs/team/ENGINES.md`](../team/ENGINES.md) §1.
**Состояние факта:** снимок 2026-12-10, baseline `main` `9a660316` (после fast-forward merge PR #288).
Актуальные PR, checks и merge SHA — только в GitHub; roadmap не дублирует статус.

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
S1–S4 и S6 подтверждены на merge SHA `c036a09`, S5 открыт. Generic sandbox commands и все
process consumers не квалифицированы; узкий verifier без backend выдаёт отказ.

**Приёмка.** Каждый объявленный срез подтверждён на своём merge SHA; generic process path
квалифицирован либо явно исключён с записанным ограничением; отсутствие backend — явная
ошибка эффекта, а не молчаливый успех.

**Пакет.** `docs/refinement/E04-T03.md`.

### E04-T04 — tool qualification (health → model tool list)

**Факт.** Пакет полон, состояние `needs_refinement` по прежней модели из-за зависимости от
T03. Реальный объём: состояние `health`/`is_available` и его влияние на список инструментов,
доступных модели.

**Пакет.** `docs/refinement/E04-T04.md`.

### E04-T05 — long-running process registry

**Факт.** Пакет полон. Нужны стабильные ID, poll/log/kill, персистенция, quota.

**Пакет.** `docs/refinement/E04-T05.md`.

### E04-T06 — real workspace E2E

**Факт.** В программе есть, отдельного пакета нет. Проверяет реальный workspace-путь целиком,
а не только unit-механизмы.

### E05-T02 — effect binding за пределами принятого среза

**Факт.** PR #211 принят как частичный срез; остальной объём (привязка эффекта к
postcondition за пределами принятого случая) не закрыт. Отдельного пакета нет: объём
уточняется перед стартом по коду и claims.

### E05-T04 — durable run state после принятия T02/T03

**Факт.** Persist/read код в `main`; в очереди запись была переведена в `ready` снятием
claim. Остаток согласуется с точным контрактом RunState (K-7), а не с прежним описанием
тикета. Принятый срез — сохранение и чтение записи после рестарта без выполнения эффектов;
merge среза не закрывает тикет.

**Открыто, не объявлять сделанным.** Пакет §9, независимая проверка на `71a91ede`
(запись очереди r67, `E05-T04`):

- §9-N3 — в RunState попадает raw `argv`: `postcondition_record()` сохраняет
  `params.to_json()` (`core/postconditions.py:769-782`), `CustomCommandParams.to_json()`
  (`:532`) отдаёт полный `argv`; production-путь `core/auto_preset.py:641-643` →
  `core/run_state_recorder.py:349-356`. Нужна безопасная проекция либо независимое
  доказательство чтения после рестарта без запрещённых данных; при отсутствии — явный
  отказ без повторного эффекта.
- §9-P6 — ссылки на процессы: E04-T05 поставляет `process_id`, но §9 требует хранения и
  чтения ссылок после рестарта; ссылка на E04-T05 этот критерий не снимает.

**Владелец остатка.** Execution. Остальные критерии §9 подтверждены на `71a91ede` по коду
и тестам (`tests/test_run_state_*.py`, `tests/test_task_run_storage.py`).

**Пакет.** `docs/refinement/E05-T04.md`.

### E05-T03 — остаток verification/recovery

**Факт.** Срез `pr-e05-t03-desktop-channel-not-applicable` влит (`main` `71a91ede`). Открыт
подтверждённый finding DOT P2: на холодной сессии `tools/desktop_browser_tool.py:395-411`
возвращает `verified: true`, хотя закрывать нечего, а `core/mwv/verifier_runtime.py:153-159`
принимает флаг как доказательство эффекта — один вызов даёт `PASSED`.

**Приёмка.** «Уже закрыто» представлено как подтверждённое отсутствие эффекта, а не как
изменение; ложный `PASSED` невозможен; регрессионный тест на холодную сессию; тёплый `close`
остаётся изменяющей операцией с проверкой отмены до эффекта.

**Владение.** Семантика verifier — Execution. Файл инструмента — Interaction: правка
согласуется как seam, а не переписывается целиком.

**Пакет.** `docs/refinement/E05-T03.md`.

### E05-T05 — restart/resume: остаток

**Факт.** Scoped restart slice влит (PR #272). Остаток — полный restart/resume по контракту
K-7: snapshot, продолжение вместо перезапуска, отсутствие повторов non-idempotent действий.
Критерий «crash → resume без дублей» merge среза не закрывает. Привязка `approve_once` к
точному subject и версии паузы — не T05, а T06 (см. ниже).

**Пакет.** `docs/refinement/E05-T05.md`.

### E05-T06 — approval recovery: привязка решения к субъекту, версии и полномочиям

**Факт.** Не реализовано. Тикет — привязка решения к точному субъекту (principal, run,
операция и hash аргументов), версии паузы и полномочиям, которые перепроверяются после
рестарта, включая срок и одноразовость consumption. Канон —
`docs/architecture/TASK_RUN_LIFECYCLE_CONTRACT.md` §19; объём —
`docs/refinement/E05-T06.md` §1.

**Открыто вне T06.** Неизвестный эффект и retention не входят в T06 и не являются его
приёмкой: сверка неизвестного эффекта и полный file effects accounting — остаток E05,
владелец Execution; retention и хранение effect ledger — решение TD (см. «Открытые
решения»).

**Пакет.** `docs/refinement/E05-T06.md`.

### E05-T07 — unified STOP

**Факт.** Не реализован. Нужен K-12: семантика STOP и ownership binding `(principal_id, run_id)`
плюс wiring по target'ам. Semantics — Execution, wiring browser/host — Interaction.

### E03-T10 — STOP/TTL и остаток приёмки (запись — Interaction)

**Факт.** PR #213 влит в `main` как `55b0d1b` (2026-12-10 21:20 UTC); приёмка не подтверждена.
Действующая запись о тикете, его приёмке, аудите и открытых блокерах — `interaction.md`,
E03-T10. Здесь только часть контракта, которая касается Execution.

**Контракт STOP/TTL.** `stopped: true` означает только подтверждённую смерть дерева. На
`55b0d1b` после истечения TTL повторный STOP отдаёт `stopped: true` при возможно живом CUL
(`host_bridge/desktop.py:2399–2428`) — security-critical; это срез S (§5 аудита
`docs/audit/E03-T10-acceptance-55b0d1b.md`, ветка `audit/e03-t10-55b0d1b`, коммит `c356d14`).
Значение TTL не выбрано: `7500761541` в issue #225 — запрос к TD, а не решение.

**Остаток.** Срезы O/C1/C2/S/R и открытые блокеры — `interaction.md`, E03-T10.

### Поддержание контракта E01

Outcome, disposition и verification-матрица уже в `main`. Изменение семантики RunOutcome —
только вместе с тестом и обновлением `docs/runtime_contract_claims.json`.

## Зависимости и порядок

Порядок — намеренный, не очередь. Разработчик выбирает следующий элемент сам.

1. E05-T03 остаток — маленький, подтверждённый finding; закрывает открытый дефект.
2. E04-T03 остаток S5 → E04-T04 → E04-T05.
3. E05-T06 и E05-T05 — на общем формате K-7; формализовать формат до расширения recovery.
4. E05-T07 после K-12.
5. E04-T06 — когда workspace-путь стабилен по E04-T03/T05.

Seam'ы, которые нужны другим двигателям (заказчик формулирует, Execution реализует):

- точка вызова компакции в `core/tool_loop.py` — заказчик Intelligence;
- формат RunState/checkpoint для compression — заказчик Intelligence;
- запрет новых tool calls после STOP — потребитель Interaction.

## Открытые решения

| Вопрос | Владелец |
|---|---|
| Квалификация generic process backend: объём и границы | TD вместе с владельцем двигателя |
| TTL-политика для неподтверждённого kill (из E03-T10, `host_bridge/desktop.py:231,299`) | TD (запрос 7500761541) |
| Retention и хранение effect ledger | TD; security-границы — Owner |

## Non-goals

Scheduler/proactive monitoring, distributed workers, PTY terminal, multi-node orchestration,
generic plugin framework — до завершения foundation.
