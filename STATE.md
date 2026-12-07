# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 28
**Очередь сверена:** 2026-12-08 · buffy

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E04-T02 | in_review | #234 | зарезервирован | Slavikai-workspace | — |

### Следующие (2)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты
2. **E05-T04** — Verification/recovery: T04–T06 после принятия T02/T03

### Блокеры (1)
- **E03-T10** — HEAD ae7f1d7: mypy-коллизия queue закрыта (scripts/team/__init__.py), CI x2 success, но два независимых review дали 5 новых блокирующих находок: неподтверждённый kill в проекции STOP после истечения stopped-run mark (security), гонка _a11y_bus_address_tried (critical, cul_mcp.py:1959), две гонки respawn в _read_lines/_drain_stderr (cul_mcp.py:933/968) и bool window_id (bridge_effect_recorder.py:651). P1-тред STOP закрыт кодом, но не подтверждён review. Greptile исчерпал review-кредиты организации (его комментарий в PR), поэтому независимый review на новом HEAD — Gemini или Codex по правилу равноправия (#230). Гейт: новый HEAD Muse с закрытыми пятью находками + CI x2 + независимый review на нём. Снять: Muse исправляет гонки cul_mcp, неподтверждённый kill в _process_stop и bool window_id, затем review на зелёном HEAD; live A14 — по договорённости с Owner непосредственно перед прогоном. Решает: muse.

### Ожидают пакета или решения (6)
- **GOV-QUEUE-01** — Узкая governance maintenance задача по DEC-GOV-QUEUE-01-001 Q1 (нового epic/ROADMAP scope нет). Сделано и влито PR #247 (main 5d6c3ac0): validated edit/add/worktrees со штатным CAS, whitelist Q3, add в needs_refinement Q4, owner-order worktrees с маркером [QUEUE-WORKTREES]. Остаток: Q7 reconcile-merge отдельным планом (доверенный GitHub MERGED/base main, точный merge SHA, ancestor текущего main, объявленный scope против доставленного) и Q5 — зафиксировать исторический обход rev5→6 в docs/team/QUEUE.md как факт, не легализуя его. Pause/claim/close guards и таблица переходов не расширяются.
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
