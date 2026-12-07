# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 21
**Commit очереди:** `f1bfd382e8104b41df8e47c37f9fe8f557b38c63`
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
- **E04-T03** — Пакет полон (PR #222, main a3640d1; решения TD применены, PR #236 MERGED 2b7d538). Срез S1-S6 присутствует в коде PR #234 (HEAD 1741079) и покрыт tests/test_canonical_workspace.py, но не влит и не принят: открыты P1 (read/write на 'link/../'), P2+security (escape через rename/delete), P2 (лишние права на запись) и P2 (лимиты обхода workspace_search). READY не выставлен: непринятый срез не удовлетворяет DEC-E04-T03-DEP-001/DEP-002.
  - Блокер: Срез S1-S6 не подтверждён на main: он есть только в PR #234 (актуальный HEAD 1741079), PR не влит. Независимый review 34bf4f7 дал новые замечания: P2+security 'Rename/delete can still escape the root' (rename/move/delete не идут через pinned-обход) — прямо противоречит S5/S6; P2 'Запись требует лишних прав' (open_for_write открывает родителя через self.open, PermissionError при проходе+записи без чтения); P2 на лимиты обхода workspace_search остаётся открытым, несмотря на truncated_reasons; P1-тред (_normalize_rel_parts, read/write на 'link/../') открыт. Проверено чтением кода на 8f4a97e и 34bf4f7: S1 core/managed_workspace.py:224-231; S2 WorkspaceAccess.bind() :638-651, тесты tests/test_canonical_workspace.py:257,291; S3 revision на mutation :239-256, тесты :305,319,340; S4 typed отказ без binding tools/workspace_tools.py:1159+, тесты :115,125,134,180; S5 containment-тесты :405,421,438, но escape через rename/delete не закрыт; S6 публикация со сверкой principal core/managed_workspace.py:449-520, тест :340. Тесты на SHA PR не запускались (ветка/дерево Muse)
  - Гейт: merge PR #234 с закрытыми P1/P2 (включая security-finding rename/delete) и независимым review на точном HEAD
  - Снять: после merge #234 прогнать S1-S6 на merge-SHA в main (tests/test_canonical_workspace.py + регрессии на rename/delete escape, на link/../ и на лимиты поиска), опубликовать результат в note и снять blocker
  - Решает: muse
- **E03-T11** — Пакет синхронизирован с DEC-E03-T11-ARCH-001 (все Q1-Q5 закрыты) и влит: PR #237 MERGED, main 290c90d; A14/PD-002 помечены решёнными Owner. READY не выставлен: полная acceptance T11 идёт после T10, а Slavikai-rebuild занят T10; offline-проверки по DEC-E03-T11-ARCH-001 Q4 допустимы параллельно без занятия этого worktree.
- **E05-T04** — Полный пакет опубликован (PR #227, main 8a94616; решения TD внесены PR #236 MERGED 2b7d538). Ребро depends_on: [E05-T03] снято по DEC-E05-T04-DEP-001: durable-срезу нужен устойчивый структурированный RunOutcome и решение D1, а не полная реализация T03. Других избыточных зависимостей нет (E05-T01 DONE, E04-T05 — потребитель handle). READY не выставлен: конкретный scope сверяется при старте по пакету.
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement.
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement.

Всего тикетов: 10 · ready: 1 · in_review: 1 · blocked: 1 · needs_refinement: 5 · paused: 1 · done: 1
