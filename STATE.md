# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 32
**Очередь сверена:** 2026-12-08 · buffy

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E04-T02 | in_review | #234 | зарезервирован | Slavikai-workspace | — |

### Следующие (2)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты
2. **E05-T04** — Verification/recovery: T04–T06 после принятия T02/T03

### Блокеры (1)
- **E03-T10** — HEAD 732c238: CI quality x2 SUCCESS на этом SHA, но независимого review на нём не было до 00:19Z. Gemini на 732c238 дал два новых high-finding в host_bridge/daemon.py: (1) :848 ветка has_profiles(): при stop_run() is None блок пропускается, поэтому в ответе нет поля desktop и не выставлен effect.desktop_stopped — расходится с веткой без профилей, где «нечего останавливать» = stopped: True; (2) :980 host.desktop.health попадает в elif not observe_available и отказывает desktop_unavailable, хотя health — диагностика блокеров. Открыты с ae7f1d7 и не закрыты кодом: Greptile :793 (STOP может заявить unconfirmed kill после истечения 600-секундной отметки) и :2428 (P2, истёкшие записи остаются в _stopping_backends). Код-гейты распоряжения Owner 7490302299 (Gate 2 / Gate 3 / PD-002 / A14) в записи отсутствовали — восстановлены. Гейт: новый HEAD, закрывающий :848 и :980 в коде с регрессионными тестами и два открытых Greptile-треда (:793, :2428), затем CI x2 и один независимый review на точном опубликованном SHA, make git-check, fast-forward. Дополнительно обязательны гейты распоряжения Owner 7490302299, которые зелёный CI не заменяет: Gate 2 — upstream-first session-split + explicit close, post-grant revalidation цели и геометрии до dispatch, обязательный indicator до первого эффекта, корректное закрытие сессии на всех исходах, fail-closed если backend не даёт гарантию; Gate 3 — единая политика всех трёх поверхностей публикации кадра, capture scope доказан на фактическом источнике, без evidence кадр не публикуется, полный desktop-capture только в отдельно разрешённом scope; PD-002 — hybrid visual/semantic scope в рамках принятого Owner риска, password/elevation hard-deny и запрет ввода текста в visual-only сохраняются. A14 live — только после свежего согласия Owner непосредственно перед прогоном. Снять: Muse закрывает :848, :980 и два Greptile-треда в существующем fix-pass без нового общего RCA, публикует зелёный HEAD и подтверждает гейты Gate 2/Gate 3/PD-002 evidence; Buffy проверяет целостность, организует независимый review на точном SHA и интегрирует без нового разрешения Owner. Решает: muse.

### Ожидают пакета или решения (6)
- **GOV-QUEUE-01** — Узкая governance maintenance задача по DEC-GOV-QUEUE-01-001 Q1. Доведено и влито: Q3/Q4/worktrees — PR #247 MERGED (main 5d6c3ac0): validated edit/add/worktrees со штатным CAS, whitelist Q3, add в needs_refinement Q4, owner-order worktrees с маркером [QUEUE-WORKTREES]; Q5 — PR #248 MERGED (main e5085252): исторический обход rev5→6 зафиксирован в docs/team/QUEUE.md §13 как факт (оба перехода blocked→done и in_review→needs_refinement недопустимы таблицей и сейчас), без легализации. Q7 reconcile-merge контракт относит к отдельному плану и требует минимальных нужных операций, поэтому в этом тикете не реализуется — см. blocker. Pause/claim/close guards и ALLOWED_TRANSITIONS не расширялись.
  - Блокер: Q7 reconcile-merge по DEC-GOV-QUEUE-01-001 выполняется отдельным планом: нужен trusted GitHub MERGED/base main, точный merge SHA, ancestor текущего main, объявленный scope против доставленного с проверяемым durable evidence. Сейчас нет ни застрявшего тикета, которому нужен reconcile, ни утверждённого плана на него; контракт требует сначала минимальные реально нужные операции
  - Гейт: утверждённый TD план reconcile-merge с проверкой ancestor и durable evidence
  - Снять: TD публикует план reconcile (условия, evidence-формат, проверка validator/check); затем отдельный implementation-PR добавляет операцию со своим тестом, не расширяя обычную таблицу переходов
  - Решает: td
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E04-T03** — Пакет полон (PR #222, main a3640d1; решения TD применены, PR #236 MERGED 2b7d538). Срез S1-S6 в PR #234 (HEAD d052057, CI x2 success): security escape rename/delete закрыт в a541b454 (pinned fds, 14 тестов, negative control на 34bf4f7), обход overwrite=false через симлинк закрыт в d052057 (guard после readlink, 2 теста, проверено запуском). Открыты 8 тредов, из них содержательны четыре пункта blocker. READY не выставлен (DEC-E04-T03-DEP-001/DEP-002); ready требует операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
  - Блокер: HEAD d052057: CI x2 success, независимый review на этом SHA есть (Gemini 21:42); exclusive-обход закрыт и проверен запуском (FileExistsError, цель не создана), тред :368 снят. Остаются открытыми по коду: P1 _normalize_rel_parts снимает '..' до разрешения ссылок (read и write расходятся на a/link/../note.txt); поиск без лимита по каталогам — MAX_TREE_DIRS=800 объявлен, но SearchFilesTool его не использует, files_searched считает только разрешённые файлы (:1798/:1807/:1831/:1860, security-тег, chat-exposed read без approval); запись требует чтения родителя (:301); описание §12.14 не учитывает resolve() в DeleteFileTool
  - Гейт: новый HEAD, закрывающий пункты 1-4 в коде (+регрессионные тесты), CI x2 и один независимый review на нём; затем make git-check и fast-forward merge
  - Снять: Muse закрывает четыре пункта; после merge прогнать S1-S6 на merge-SHA, затем снять blocker и ready операцией edit (GOV-QUEUE-01 §12 Q3)
  - Решает: muse
- **E03-T11** — Пакет полон и синхронизирован с DEC-E03-T11-ARCH-001 Q1-Q5 (влит PR #237 MERGED, main 290c90d; шапка приведена к режиму ACTIVE в PR #242 MERGED 38378dd); A14/PD-002 решены Owner. depends_on пуст намеренно: DEC Q4 фиксирует T10 как порядок, а не ребро очереди, и разрешает refinement и независимые offline-проверки параллельно. READY не выставлен: старт упирается в отсутствие свободного разрешённого worktree стрима A — Slavikai-rebuild занят E03-T10 (#213), а DEC Q4 запрещает занимать его под T11; подробности в blocker. Полная acceptance T11 (E2E Desktop-target) — после T10.
  - Блокер: Узкое место — не кодовая зависимость, а слот worktree: Slavikai-rebuild (стрим A) занят E03-T10 (#213, blocked на пяти review-находках), Slavikai-mergestorm-212-fix остаётся approved:false, а DEC-E03-T11-ARCH-001 Q4 прямо запрещает занимать worktree T10 под T11
  - Гейт: освобождение Slavikai-rebuild после merge #213 либо решение Owner о новом разрешённом worktree стрима A
  - Снять: после освобождения дерева — claim, реализация открытых обязательств T11 и полная acceptance после T10 (E2E Desktop-target); offline-проверки по ARCH-001 Q4 допустимы параллельно
  - Решает: owner
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).

Всего тикетов: 11 · ready: 2 · in_review: 1 · blocked: 1 · needs_refinement: 5 · paused: 1 · done: 1
