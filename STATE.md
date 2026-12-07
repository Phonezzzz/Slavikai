# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 22
**Commit очереди:** `c08187a252d1754c6ede8d60d505158d3baab73f`
**Очередь сверена:** 2026-12-07 · buffy

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E04-T02 | in_review | #234 | зарезервирован | Slavikai-workspace | — |

### Следующие (1)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты

### Блокеры (1)
- **E03-T10** — HEAD 015499ed: CI красный по подтверждённой причине — stdlib import queue в host_bridge/cul_mcp.py резолвится в scripts/team/queue.py (нет __init__), mypy даёт 4 ошибки; оба P2 Greptile закрыты кодом (_StoppingBackend, host.process.stop), P1-тред STOP-гонки ждёт review на зелёном HEAD. Гейт: зелёный CI x2 на точном HEAD после фикса mypy-коллизии + независимый review на нём. Снять: исправить mypy-коллизию queue (выбор TD: explicit_package_bases/mypy_path или scripts/__init__.py), новый HEAD, CI x2, review PASS; live A14 — по договорённости с Owner непосредственно перед прогоном. Решает: muse.

### Ожидают пакета или решения (6)
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E04-T03** — Пакет полон (PR #222, main a3640d1; решения TD применены, PR #236 MERGED 2b7d538). Срез S1-S6 присутствует в коде PR #234 (HEAD 1741079, CI x2 success) и покрыт tests/test_canonical_workspace.py, но не влит и не принят: security escape через rename/delete закрыт в a541b454 закреплёнными дескрипторами (14 тестов, negative control на 34bf4f7); остаются открытыми P1 read/write на 'link/../', права на родителя при записи, лимиты обхода workspace_search, формулировка §12.14 и high-находка независимого review (exclusive не проверяется после резолва симлинка, tools/workspace_tools.py:320). READY не выставлен: непринятый срез не удовлетворяет DEC-E04-T03-DEP-001/DEP-002; снятие blocker и ready требуют штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
  - Блокер: Срез S1-S6 не подтверждён на main: он есть только в PR #234 (HEAD 1741079, CI x2 success), PR не влит. Review на 1741079 оставил 7 незакрытых тредов и high-находку: exclusive не проверяется после os.readlink в _open_write_final, из-за чего overwrite=false обходится через симлинк
  - Гейт: merge PR #234 с закрытыми P1/P2 и high-находкой + независимый review на точном HEAD
  - Снять: Muse закрывает exclusive-фикс, P1 read/write, права на родителя, лимиты поиска и формулировку §12.14; после merge #234 прогнать S1-S6 на merge-SHA и опубликовать evidence; снятие blocker и ready — только операцией edit (GOV-QUEUE-01 §12 Q3)
  - Решает: muse
- **E03-T11** — Пакет синхронизирован с DEC-E03-T11-ARCH-001 (все Q1-Q5 закрыты) и влит: PR #237 MERGED, main 290c90d; шапка приведена к текущему режиму (PR #242 MERGED 38378dd); A14/PD-002 решены Owner. READY не выставлен: полная acceptance T11 идёт после T10, а Slavikai-rebuild занят T10; offline-проверки по ARCH-001 Q4 допустимы параллельно. ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E05-T04** — Пакет полон и синхронизирован с DEC-E05-T04-DEP-001 (ребро E05-T03 снято, rev 20 f1bfd38) и DEC-E05-T04-ARCH-001 Q1-Q4 (PR #242 MERGED 38378dd): один durable authority в TaskRunStore, версионированный bounded continuation record без pickle/секретов, retention по storage contract без нового GC, policy hash по canonical JSON RunPolicy с fail-closed mismatch. READY не выставлен: конкретный scope сверяется при старте по пакету; ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement. Перевод в ready требует штатной операции edit (GOV-QUEUE-01 §12 Q3, владелец Muse).

Всего тикетов: 10 · ready: 1 · in_review: 1 · blocked: 1 · needs_refinement: 5 · paused: 1 · done: 1
