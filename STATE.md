# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 24
**Очередь сверена:** 2026-12-07 · buffy

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E04-T02 | in_review | #234 | зарезервирован | Slavikai-workspace | — |

### Следующие (1)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты

### Блокеры (1)
- **E03-T10** — HEAD ae7f1d7: mypy-коллизия queue закрыта (scripts/team/__init__.py), CI x2 success, но два независимых review дали 5 новых блокирующих находок: неподтверждённый kill в проекции STOP после истечения stopped-run mark (security), гонка _a11y_bus_address_tried (critical, cul_mcp.py:1959), две гонки respawn в _read_lines/_drain_stderr (cul_mcp.py:933/968) и bool window_id (bridge_effect_recorder.py:651). P1-тред STOP закрыт кодом, но не подтверждён review. Greptile исчерпал review-кредиты организации (его комментарий в PR), поэтому независимый review на новом HEAD — Gemini или Codex по правилу равноправия (#230). Гейт: новый HEAD Muse с закрытыми пятью находками + CI x2 + независимый review на нём. Снять: Muse исправляет гонки cul_mcp, неподтверждённый kill в _process_stop и bool window_id, затем review на зелёном HEAD; live A14 — по договорённости с Owner непосредственно перед прогоном. Решает: muse.

### Ожидают пакета или решения (6)
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E04-T03** — Пакет полон (PR #222, main a3640d1; решения TD применены, PR #236 MERGED 2b7d538). Срез S1-S6 есть в коде PR #234 (HEAD a8ee3a9, CI x2 success), но не влит и не принят: security escape rename/delete закрыт в a541b454 (pinned fds, 14 тестов, negative control на 34bf4f7); обход overwrite=false через симлинк в _open_write_final не закрыт (воспроизведено), открыты треды P1 read/write, права на родителя, лимиты workspace_search и формулировка §12.14. READY не выставлен (DEC-E04-T03-DEP-001/DEP-002); ready требует операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
  - Блокер: HEAD a8ee3a9: CI x2 success, но независимого review на этом SHA нет (последний — Gemini на 1741079), 8 unresolved-тредов; обход overwrite=false через симлинк не закрыт — воспроизведено на коде: open_for_write(create=True, exclusive=True) по in-root ссылке на отсутствующую цель открывается и создаёт файл, _open_write_final не проверяет exclusive после readlink. Greptile исчерпал review-кредиты организации (его комментарий в PR), поэтому независимый review на новом HEAD — Gemini или Codex по правилу равноправия (#230)
  - Гейт: новый HEAD с exclusive-отказом после readlink и регрессионным тестом, закрытыми остальными тредами, CI x2 и одним независимым review на этом HEAD
  - Снять: Muse: guard после readlink — при exclusive любой элемент по исходному пути (включая симлинк, в том числе с отсутствующей целью) даёт FileExistsError; регрессионный тест (FileExistsError и цель не создана) и остальные треды; после merge #234 прогнать S1-S6 на merge-SHA, затем снять blocker и ready операцией edit (GOV-QUEUE-01 §12 Q3)
  - Решает: muse
- **E03-T11** — Пакет синхронизирован с DEC-E03-T11-ARCH-001 (все Q1-Q5 закрыты) и влит: PR #237 MERGED, main 290c90d; шапка приведена к текущему режиму (PR #242 MERGED 38378dd); A14/PD-002 решены Owner. READY не выставлен: полная acceptance T11 идёт после T10, а Slavikai-rebuild занят T10; offline-проверки по ARCH-001 Q4 допустимы параллельно. ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E05-T04** — Пакет полон и синхронизирован с DEC-E05-T04-DEP-001 (ребро E05-T03 снято, rev 20 f1bfd38) и DEC-E05-T04-ARCH-001 Q1-Q4 (PR #242 MERGED 38378dd): один durable authority в TaskRunStore, версионированный bounded continuation record без pickle/секретов, retention по storage contract без нового GC, policy hash по canonical JSON RunPolicy с fail-closed mismatch. READY не выставлен: конкретный scope сверяется при старте по пакету; ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse). Зависимости сверены по пакету §8: depends_on пуст по DEC-E05-T04-DEP-001, E05-T01 DONE, потребители — E05-T05/T06/T07; порядок ROADMAP шага 4 (T09; E05-T04; E04-T03; E07-T02) не ставит T04 после T03. Заголовок тикета «T04–T06 после принятия T02/T03» этому решению противоречит и устарел, поэтому READY не выставляется: сначала заголовок приводится в соответствие штатной операцией edit (GOV-QUEUE-01 §12 Q3, владелец Muse), затем ready.
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).

Всего тикетов: 10 · ready: 1 · in_review: 1 · blocked: 1 · needs_refinement: 5 · paused: 1 · done: 1
