# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 12
**Очередь сверена:** 2026-12-07 · buffy

### Активная работа (0)
Нет тикетов с claim и PR.

### Следующие (2)
1. **E05-T03** — Verification/recovery slices: T-A (#215) и T-D (#217) merged, D1 и остальные срезы не закрыты
2. **E04-T02** — Workspace Executor: T02 после архитектурного выбора rootless Podman

### Блокеры (1)
- **E03-T10** — Нет чистого независимого review на текущем HEAD b0be1f8; открыты контрактные и live-гейты (A14/PD-002). Гейт: независимый review текущего HEAD + контрактное evidence. Снять: review на точном HEAD и закрытие конкретных гейтов; зелёный CI их не заменяет. Решает: owner.

### Ожидают пакета или решения (6)
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E04-T03** — Пакет опубликован (PR #222, main a3640d1; baseline 4ffd7f6). Verifier-срез DONE: PR #164, main 7affb3f.
  - Блокер: Пакет опубликован, но implementation упирается в решение TD по механизму identity процесса и в отсутствие worktree потока E
  - Гейт: решение TD по Q2 пакета и создание Slavikai-workspace
  - Снять: decision_id по identity (container_id+engine generation | host PID+start ticks+cgroup) и worktree в git worktree list
  - Решает: td
- **E03-T11** — Пакет опубликован (PR #227, main 8a94616): аудит T11, acceptance, зависимости и границы. READY не выставляется: T11 идёт шагом 7 после E03-T10, а PR #213 остаётся blocked (review-гейт с двумя P2 Greptile + A14/PD-002).
- **E05-T04** — Полный пакет опубликован (PR #227, main 8a94616): durable RunState, restart recovery, admission idempotency, поздняя evidence и тесты. Остаётся depends_on E05-T03 (needs_refinement).
- **E04-T04** — Полный пакет опубликован (PR #223, main 23f2eae): состояния health, is_available, открытые вопросы, acceptance и тесты восстановлены. depends_on E04-T03 остаётся needs_refinement.
- **E04-T05** — Полный пакет опубликован (PR #223, main 23f2eae): контракт poll/log/kill, стабильный ID, персистенция, правило «исчезнувший процесс не живой», acceptance и тесты; решения TD Q2-Q7 зафиксированы в §12.1. depends_on E04-T03/E04-T04 остаются needs_refinement.

Всего тикетов: 10 · ready: 2 · blocked: 1 · needs_refinement: 5 · paused: 1 · done: 1
