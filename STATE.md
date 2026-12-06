# SlavikAI — проекция очереди

Авторитетное состояние: ветка `governance/queue` (`docs/team/queue.yaml`).
Факты о PR, checks и merge берутся из GitHub, а не из этого файла.

**Режим:** ACTIVE · ревизия 5
**Очередь сверена:** 2026-12-06 · buffy

### Активная работа (1)
| Тикет | Статус | PR | Claim | Worktree | Что мешает |
|---|---|---|---|---|---|
| E05-T03 | in_review | #217 | зарезервирован | Slavikai-verification | Нет чистого независимого review на HEAD 8450942; тикет целиком NOT READY (D1 unchanged). |

### Следующие (0)
Нет `ready` тикетов.

### Блокеры (2)
- **E03-T10** — Нет чистого независимого review на текущем HEAD b0be1f8; открыты контрактные и live-гейты (A14/PD-002). Гейт: независимый review текущего HEAD + контрактное evidence. Снять: review на точном HEAD и закрытие конкретных гейтов; зелёный CI их не заменяет. Решает: owner.
- **MERGESTORM-212** — Дерево Slavikai-mergestorm-212-fix не входит в закрытый список worktrees; база отстала от origin/main, review текущего HEAD нет. Гейт: решение Owner по worktree; после него — JIT rebase и review нового HEAD. Снять: Owner узаконивает дерево или переносит #214 в стрим A; затем claim, rebase, проверки и review. Решает: owner.

### Ожидают пакета или решения (7)
- **E05-T02** — Принят как срез; остальной scope требует пакета и проверки зависимостей.
- **E04-T03** — Пакет в docs/refinement/E04-T03.md (baseline 4ffd7f6; код на 32fcaca не менялся). Verifier-срез DONE: PR #164, main 7affb3f.
  - Блокер: Пакет опубликован, но implementation упирается в решение TD по механизму identity процесса и в отсутствие worktree потока E
  - Гейт: решение TD по Q2 пакета и создание Slavikai-workspace
  - Снять: decision_id по identity (container_id+engine generation | host PID+start ticks+cgroup) и worktree в git worktree list
  - Решает: td
- **E03-T11** — Пакет отсутствует; статус claim runtime.host_bridge.daemon остаётся partial.
- **E04-T02** — Пакет опубликован частично (docs/refinement/E04-T02.md): маршрут workspace_write и открытые вопросы восстановлены, разделы 2-6 отсутствуют. READY невозможен до восстановления полного пакета и решения TD по Q1.
  - Блокер: Открытый вопрос Q1 о каноническом backend ждёт Technical Director
  - Гейт: решение Technical Director
  - Снять: записанное решение TD по Q1 и полный пакет T02
  - Решает: td
- **E05-T04** — Статические срезы не доказывают crash/restart; пакет не готов.
- **E04-T04** — Пакет в docs/refinement/E04-T04.md помечен как НЕПОЛНЫЙ: исходный чат refinement завершился без итогового текста (утрачены авторские таблица состояний, раздел is_available, открытые вопросы). Восстановлены только touchpoints и инварианты, перепроверенные по коду на 32fcaca. READY невозможен: нужен полный пакет и решение TD по кэшу health, частичной доступности и владельцу скрытия tool.
- **E04-T05** — Пакет в docs/refinement/E04-T05.md помечен как НЕПОЛНЫЙ: исходный чат refinement завершился без итогового текста (утрачены контракт poll/log/kill, стабильный ID, персистенция, правило 'исчезнувший процесс не живой', acceptance и тесты). Восстановлены только проверенные touchpoints, включая host_bridge registry как источник ограничений. READY невозможен до полного пакета и решений TD по identity и месту хранения реестра.

Всего тикетов: 10 · in_review: 1 · blocked: 2 · needs_refinement: 6 · paused: 1
