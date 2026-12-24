# SlavikAI — состояние разработки

**Это указатель, а не источник.** Объём и порядок работ живут в трёх roadmap по двигателям.
Факты о коде (PR, checks, reviews, merge SHA) живут только в GitHub и здесь не дублируются.

- Действующая модель и назначения — [docs/team/TRANSITION.md](docs/team/TRANSITION.md). Здесь не дублируется.
- Модель команды и полномочия — [docs/team/TEAM.md](docs/team/TEAM.md).
- Три двигателя, владение путями и контракты — [docs/team/ENGINES.md](docs/team/ENGINES.md).
- Roadmap двигателей — [docs/roadmaps/](docs/roadmaps/README.md):
  [execution](docs/roadmaps/execution.md), [interaction](docs/roadmaps/interaction.md),
  [intelligence](docs/roadmaps/intelligence.md).
- Процесс и гейты — [docs/workflow/dev_workflow.md](docs/workflow/dev_workflow.md).

## Как читать

- Состояние работ читается из GitHub: открытые PR, их HEAD, checks и review, merge SHA.
- Что осталось и от чего это зависит — в roadmap владельца двигателя.
- Пауза и resume — решение Owner; под паузой новые старты не начинаются.
- Перед действием проверяются `origin/main`, HEAD открытых PR и `git worktree list`.
  Указатель не заменяет сверку.

## История

Действующая модель, назначения и границы перехода — [TRANSITION §1](docs/team/TRANSITION.md). Исторические материалы прежней модели сохранены в
[docs/history/governance-2026-12-10/](docs/history/governance-2026-12-10/README.md).
Прежний `STATE.md` (снимок до перехода на единую очередь, включая записи по PR #151–#219) —
[docs/history/STATE-2026-12-05.md](docs/history/STATE-2026-12-05.md).
