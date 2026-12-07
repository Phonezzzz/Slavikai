# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 19
**Очередь сверена:** 2026-12-07 · buffy

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E04-T02 | in_review | #234 | зарезервирован | Slavikai-workspace | — |

### Следующие (1)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты

### Блокеры (1)
- **E03-T10** — Нет чистого независимого review на текущем HEAD b0be1f8; открыты контрактные и live-гейты (A14/PD-002). Гейт: независимый review текущего HEAD + контрактное evidence. Снять: review на точном HEAD и закрытие конкретных гейтов; зелёный CI их не заменяет. Решает: owner.

### Ожидают пакета или решения (6)
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E04-T03** — Пакет полон (PR #222, main a3640d1; решения TD применены, PR #236 MERGED 2b7d538). Срез S1-S6 присутствует в коде PR #234 (HEAD 8f4a97e) и покрыт tests/test_canonical_workspace.py, но не влит и не принят: P1 (расхождение read/write на 'link/../', tools/workspace_tools.py:257-275) и два P2 (лимиты workspace_search) открыты. READY не выставлен: непринятый срез не удовлетворяет DEC-E04-T03-DEP-001/DEP-002.
  - Блокер: Срез S1-S6 не подтверждён на main: он есть только в PR #234 (HEAD 8f4a97e), PR не влит и держится P1 + 2 P2 независимого review. Проверено чтением кода на 8f4a97e: S1 — core/managed_workspace.py:224-231 (bind выдаёт workspace_id/revision); S2 — WorkspaceAccess.bind() :638-651, тесты tests/test_canonical_workspace.py:257,291; S3 — revision меняется на каждом mutation (:239-256), тесты :305,319,340; S4 — typed отказ без binding, tools/workspace_tools.py:1159+, тесты :115,125,134,180; S5 — containment, тесты :405,421,438 (escape отвергается), но P1 даёт расхождение read/write на 'link/../' — S5 требует доведения после фикса; S6 — публикация со сверкой principal, core/managed_workspace.py:449-520, тест :340. Запуск тестов на SHA PR не выполнялся (ветка/дерево Muse), evidence ограничено чтением кода
  - Гейт: merge PR #234 с закрытым P1 и независимым review на точном HEAD
  - Снять: после merge #234 прогнать S1-S6 на merge-SHA в main (tests/test_canonical_workspace.py + P1-регрессии), опубликовать результат в note и снять blocker
  - Решает: muse
- **E03-T11** — Пакет синхронизирован с DEC-E03-T11-ARCH-001 (все Q1-Q5 закрыты) и влит: PR #237 MERGED, main 290c90d; A14/PD-002 помечены решёнными Owner. READY не выставлен: полная acceptance T11 идёт после T10, а Slavikai-rebuild занят T10; offline-проверки по DEC-E03-T11-ARCH-001 Q4 допустимы параллельно без занятия этого worktree.
- **E05-T04** — Полный пакет опубликован (PR #227, main 8a94616; решения TD внесены PR #236 MERGED 2b7d538). Ребро depends_on: [E05-T03] снято по DEC-E05-T04-DEP-001: durable-срезу нужен устойчивый структурированный RunOutcome и решение D1, а не полная реализация T03. Других избыточных зависимостей нет (E05-T01 DONE, E04-T05 — потребитель handle). READY не выставлен: конкретный scope сверяется при старте по пакету.
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement.
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement.

Всего тикетов: 10 · ready: 1 · in_review: 1 · blocked: 1 · needs_refinement: 5 · paused: 1 · done: 1
