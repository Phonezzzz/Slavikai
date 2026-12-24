# Seam: STOP/TTL — Interaction wiring -> Execution semantics

**Контракт:** K-12 (Unified STOP). **Решение:** TD 2026-12-12, вариант B
(600 s — idle/re-probe retention, не доказательство смерти).
**Срез:** S, ветка `pr-interaction-stop-ttl-wiring`, база `60ad202d`.

## Что Interaction закрыл (wiring, in-memory)

- Desktop: неподтверждённый kill и stopped-mark удерживаются past TTL до
  подтверждённого re-probe повторным STOP; expiry/eviction/reap не дают
  `stopped: true` и не разрешают spawn остановленного run; результат typed
  `stopped: false` + `unconfirmed: true`; retained unconfirmed считаются в
  `MAX_LIVE_BACKENDS` (bounded capacity, fail-closed admission вместо
  вытеснения живого риска); scope `(principal_id, run_id)`.
- Process: non-final запись и mark переживают TTL; typed `unconfirmed`
  рядом с `all_final`.
- Daemon: `desktop_stopped`/`desktop_unconfirmed`/`unconfirmed` в результате
  и effect обеих веток `host.process.stop`; vacuous `stopped: true` по expiry
  недостижим (None только при отсутствии live backend и retained entry).
- Chat cancel: идемпотентен после settlement (bounded retention).

## Остаток внутри Interaction (назван прямо, review 6318485458)

- **Retained-запись неподтверждённого kill не имеет пути очистки, кроме
  подтверждённого re-probe и рестарта daemon.** Если дерево никогда не
  подтвердит смерть (например, процесс в uninterruptible sleep или
  re-probe вечно бросает), запись и её слот `MAX_LIVE_BACKENDS` удерживаются
  бессрочно: TTL её не снимает (вариант B), eviction её не вытесняет
  (fail-closed), фонового re-probe по таймеру нет — re-probe происходит
  только по повторному STOP того же run, при shutdown и, для transient
  doctor/recovery/pre-spawn записей, под давлением cap при admission.
  Достаточно много таких записей исчерпывают cap и блокируют новые spawn
  до рестарта. Это осознанная цена fail-closed retention в in-memory
  срезе; durable fence с bounded capacity и политикой исчерпания —
  пункт 1 ниже (Execution).

## Состояние интеграции и оставшиеся гарантии

1. **Durable terminal fence + unresolved kill.** In-memory retention среза S
   не переживает рестарт daemon/server: после рестарта неподтверждённый kill
   снова unknown, а не unconfirmed. Нужна durable запись
   `(principal_id, run_id, target, state=unconfirmed|confirmed, evidence)`
   (кандидат-хранилище — `TaskRunStore`/`run_state_*`, форма — Execution),
   восстанавливаемая при старте: unconfirmed после рестарта остаётся
   unconfirmed, запрет нового dispatch сохраняется, re-probe возможен.
   Bounded capacity и fail-closed при переполнении — часть контракта.
2. **Typed settlement run-STOP.** Единый результат STOP уровня Run:
   `settled | unconfirmed` с per-target исходами (process/desktop/browser),
   идемпотентный повторный STOP, outcome только из подтверждённого
   settlement, не из TTL/таймаута/отсутствия записи.
3. **Dispatch-fence ToolGateway.** Запрет нового dispatch после STOP до
   cancel target на уровне ToolGateway (все инструменты, не только
   desktop/process), scoped `(principal_id, run_id)`; Interaction target
   adapters уже отказывают по своим mark/entry, но общего fence нет.
4. **Server-side вызывающий `host.process.stop`** и проброс
   `desktop_stopped`/`unconfirmed` в UI (K-10) — закрыто: вызывающий
   добавлен в #362 (typed `run_stop` в ответе chat cancel, scope
   `host_bridge_processes`), UI-часть закрыта срезом E06
   «UI-отображение unconfirmed-stop»: attempted settlement записывается в
   workflow сессии (SSE/resync/вторая вкладка, персистится), UI показывает
   unconfirmed/unknown как отдельное предупреждение, а не как stopped.
   Локальные Desktop-процессы вне bridge scope в этот факт не входят.
5. **Plan cancel.** E06 (`dfa5f102`) различает подтверждённое завершение
   и unconfirmed, связывает отмену с показанным планом и задачей. Повторная
   отмена в decision-ветке chat cancel проверена и закрыта: повторный
   unnamed cancel при текущем rejected tool-approval decision
   (`chat.tool_continue`) идемпотентно отвечает `cancelled: true` +
   `run_stop not_attempted/no_bound_run` без повторных side effects
   (включая auto drain и проигравшего гонку transition). Ответ ключуется
   на маркер завершённого cleanup, а не только на `rejected` (transition
   не откатывается при persist failure): незавершённый cleanup повтор
   сначала завершает, затем подтверждает; resolved/expired
   — 409, named mismatch в decision-ветку не попадает. Граница — пока
   rejected decision текущий: новая генерация отвечается registry раньше,
   завершённый новый send decision заменяет.

## Acceptance для закрытия seam

- Рестарт daemon/server при unconfirmed kill: повторный STOP отвечает
  unconfirmed (не stopped), новый dispatch того же run отказывает typed.
- Повторный STOP идемпотентен на уровне Run; чужой principal не
  останавливает и не подтверждает чужой run.
- Capacity durable fence bounded, переполнение — fail-closed отказ, не
  вытеснение живого риска.
- UI показывает unconfirmed как отдельное состояние, не как stopped
  (закрыто срезом E06 для bridge-scope settlement; см. п. 4).
