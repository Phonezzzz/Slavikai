# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 3
**Очередь сверена:** 2026-12-06 · owner

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E05-T03 | in_review | #217 | зарезервирован | Slavikai-verification | Нет чистого независимого review на HEAD 8450942; тикет целиком NOT READY (D1 unchanged). |

### Следующие (0)
Нет `ready` тикетов.

### Блокеры (2)
- **E03-T10** — Нет чистого независимого review на текущем HEAD b0be1f8; открыты контрактные и live-гейты (A14/PD-002). Гейт: независимый review текущего HEAD + контрактное evidence. Снять: review на точном HEAD и закрытие конкретных гейтов; зелёный CI их не заменяет. Решает: owner.
- **MERGESTORM-212** — Дерево Slavikai-mergestorm-212-fix не входит в закрытый список worktrees; база отстала от origin/main, review текущего HEAD нет. Гейт: решение Owner по worktree; после него — JIT rebase и review нового HEAD. Снять: Owner узаконивает дерево или переносит #214 в стрим A; затем claim, rebase, проверки и review. Решает: owner.

### Ожидают пакета или решения (4)
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E03-T11** — Пакет отсутствует; статус claim runtime.host_bridge.daemon остаётся partial.
- **E04-T02** — Prerequisite E04-T01 выполнен (архитектурный выбор Owner 2026-12-03) и потому не входит в depends_on: очередь хранит только тикеты. T03 покрыт лишь verifier-срезом #164.
  - Блокер: Открытый вопрос Q1 о каноническом backend ждёт Technical Director
  - Гейт: решение Technical Director
  - Снять: записанное решение TD по Q1 и полный пакет T02
  - Решает: td
- **E05-T04** — Статические срезы не доказывают crash/restart; пакет не готов.

Всего тикетов: 7 · in_review: 1 · blocked: 2 · needs_refinement: 3 · paused: 1
