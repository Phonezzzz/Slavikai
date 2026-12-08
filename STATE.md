# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 53
**Очередь сверена:** 2026-12-08 · buffy

### Активная работа (2)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E04-T03 | in_review | #266 | зарезервирован | Slavikai-workspace | — |
| E05-T04 | in_progress | — | зарезервирован | Slavikai-verification | — |

### Следующие (1)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты

### Блокеры (1)
- **E03-T10** — HEAD 732c238: CI x2 SUCCESS. Независимая проверка Buffy на этом SHA (не по тексту reviewer-а) подтвердила два high-finding в host_bridge/daemon.py: :820-850 — при stop_run() is None ветка has_profiles не пишет ни result.desktop, ни effect.desktop_stopped, тогда как ветка без profiles в той же ситуации отдаёт desktop.stopped=true (поведение STOP зависит от наличия profiles); :980 — host.desktop.health не входит в DESKTOP_CONTROL_CAPABILITIES и попадает в elif not observe_available, получая desktop_unavailable, что противоречит собственному комментарию :960-966 (health — диагностика блокера и должен оставаться usable). Greptile :793/:2428 = выбор TTL для неподтверждённого kill: STOPPED_RUN_MARK_TTL_S=600 (host_bridge/desktop.py:231) и BACKEND_IDLE_TTL_S=600 (:299); TD-запрос 7500761541 (варианты A/B/C), в fix-pass не входит. Гейт: Новый HEAD Muse по :848-семантике и :980 с регрессионными тестами на механизм, затем CI x2 и один независимый review на точном опубликованном SHA, make git-check, fast-forward. До merge также решение TD по TTL (7500761541) и закрытие :793/:2428 выбранным вариантом. Гейты распоряжения Owner 7490302299 остаются обязательными: Gate 2 (session-split, post-grant revalidation, indicator до первого эффекта, закрытие сессии на всех исходах, fail-closed), Gate 3 (единая политика публикации кадра, доказанный capture scope), PD-002, A14 — live только после свежего согласия Owner. Снять: Muse закрывает :848-семантику и :980; TD выбирает вариант TTL, после чего Muse закрывает :793/:2428 тем же механизмом; затем review на зелёном HEAD и интеграция (интегратор — Muse или Buffy). Решает: muse.

### Ожидают пакета или решения (5)
- **GOV-QUEUE-01** — Узкая governance maintenance задача по DEC-GOV-QUEUE-01-001 Q1. Доведено и влито: Q3/Q4/worktrees — PR #247 MERGED (main 5d6c3ac0): validated edit/add/worktrees со штатным CAS, whitelist Q3, add в needs_refinement Q4, owner-order worktrees с маркером [QUEUE-WORKTREES]; Q5 — PR #248 MERGED (main e5085252): исторический обход rev5→6 зафиксирован в docs/team/QUEUE.md §13 как факт (оба перехода blocked→done и in_review→needs_refinement недопустимы таблицей и сейчас), без легализации. Q7 reconcile-merge контракт относит к отдельному плану и требует минимальных нужных операций, поэтому в этом тикете не реализуется — см. blocker. Pause/claim/close guards и ALLOWED_TRANSITIONS не расширялись.
  - Блокер: Q7 reconcile-merge по DEC-GOV-QUEUE-01-001 выполняется отдельным планом: нужен trusted GitHub MERGED/base main, точный merge SHA, ancestor текущего main, объявленный scope против доставленного с проверяемым durable evidence. Сейчас нет ни застрявшего тикета, которому нужен reconcile, ни утверждённого плана на него; контракт требует сначала минимальные реально нужные операции
  - Гейт: утверждённый TD план reconcile-merge с проверкой ancestor и durable evidence
  - Снять: TD публикует план reconcile (условия, evidence-формат, проверка validator/check); затем отдельный implementation-PR добавляет операцию со своим тестом, не расширяя обычную таблицу переходов
  - Решает: td
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E03-T11** — Пакет полон и синхронизирован с DEC-E03-T11-ARCH-001 Q1-Q5 (влит PR #237 MERGED, main 290c90d; шапка приведена к режиму ACTIVE в PR #242 MERGED 38378dd); A14/PD-002 решены Owner. depends_on пуст намеренно: DEC Q4 фиксирует T10 как порядок, а не ребро очереди, и разрешает refinement и независимые offline-проверки параллельно. READY не выставлен: старт упирается в отсутствие свободного разрешённого worktree стрима A — Slavikai-rebuild занят E03-T10 (#213), а DEC Q4 запрещает занимать его под T11; подробности в blocker. Полная acceptance T11 (E2E Desktop-target) — после T10.
  - Блокер: Узкое место — не кодовая зависимость, а слот worktree: Slavikai-rebuild (стрим A) занят E03-T10 (#213, blocked на пяти review-находках), Slavikai-mergestorm-212-fix остаётся approved:false, а DEC-E03-T11-ARCH-001 Q4 прямо запрещает занимать worktree T10 под T11
  - Гейт: освобождение Slavikai-rebuild после merge #213 либо решение Owner о новом разрешённом worktree стрима A
  - Снять: после освобождения дерева — claim, реализация открытых обязательств T11 и полная acceptance после T10 (E2E Desktop-target); offline-проверки по ARCH-001 Q4 допустимы параллельно
  - Решает: owner
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).

Всего тикетов: 11 · ready: 1 · in_progress: 1 · in_review: 1 · blocked: 1 · needs_refinement: 4 · paused: 1 · done: 2
