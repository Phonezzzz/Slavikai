# Governance 2026-12-10 — исторические документы

Эти файлы описывают прежнюю модель разработки SlavikAI: единую очередь тикетов на ветке
`governance/queue`, диспетчера очереди, захват тикета (claim) перед реализацией, назначение
интегратора на каждый PR, централизованный refinement и пошаговый rollout.

Модель выведена из действия решением Owner 2026-12-10 (MISSION «Атомарная реорганизация
разработки SlavikAI»). Файлы сохранены как evidence: они объясняют, почему и как работала
прежняя модель, и содержат историю её операций. Действующими правилами они не являются.

Что действует вместо них:

- `docs/team/TEAM.md` — роли, полномочия, порядок решений.
- `docs/team/ENGINES.md` — три двигателя, владение путями, межкомпонентные контракты.
- `docs/workflow/dev_workflow.md` — процесс и гейты интеграции.
- `docs/roadmaps/` — объём и порядок работ по двигателям.
- `docs/team/prompts/` — постоянные инструкции участников.

## Состав

| Файл | Что это |
|---|---|
| `QUEUE.md` | контракт единой очереди: схема, CAS, claim, close, пауза |
| `rollout.md` | фазы включения прежней модели и откат |
| `schedules.md` | расписания, пробуждение участников, пороги простоев |
| `goals.md` | постоянные Goals участников прежней модели |
| `pause-audit.md` | сверка артефактов под паузой 2026-12-06 |
| `GOV-QUEUE-01.md` | технический пакет по валидированным операциям очереди; задача стала неактуальной вместе с очередью |
| `how-to-work-with-muse.md` | рабочее соглашение Muse в прежней модели |
| `prompts/buffy.md` | прежняя инструкция PM/BA с очередью и резервным review |
| `prompts/muse.md` | прежняя инструкция Lead Software Engineer |

Ссылки внутри этих файлов указывают на структуру репозитория до 2026-12-10: `docs/team/QUEUE.md`,
`docs/team/queue.yaml` на ветке `governance/queue`, `slavikai-how-to-work-with-muse.md`,
`docs/refinement/GOV-QUEUE-01.md`. Для текущей структуры используйте документы из списка выше.

Ветка `governance/queue` не удалена и не изменена этой поставкой. Она остаётся read-only
историческим снимком состояния работ до перехода. Незавершённый объём перенесён в roadmap
двигателей.

Исторический roadmap программы перестройки с эпиками и ticket specs:
`docs/roadmaps/archive/PROGRAM-2026-12-10.md`.

## Состояние на момент перехода (2026-12-10)

Зафиксировано при сверке перед переходом, чтобы незавершённая работа не потерялась.

- `origin/main` = `71a91ede93245451939a0da11d3588cbe8554c26`.
- Ветка `governance/queue` = `2d55f3892ff51a7bd5fe92f2a93e5ffb4d4bc5ef`, `revision: 67`,
  `mode: active`. Ветка не изменена этой поставкой и остаётся read-only.
- Активная резервация в очереди одна: `E04-T03` (claim, worktree `Slavikai-workspace`,
  ветка `pr-e04-t03-prelaunch-typed`, PR #266 влит как pre-launch срез). Остальные записи
  без claim.
- Открытые PR, не относящиеся к зависимостям: #213 `E03-T10: hybrid DesktopBackend`
  (head `1d4afef8`, base `main`, состояние DIRTY) — работа продолжается в Interaction Engine;
  #252 и #254 — governance-цепочка про привязку распоряжения Owner к очереди, которая этой
  поставкой выводится из действия.
- Деревья с незавершённой работой сохраняются и остаются за теми, кто её продолжает:
  `Slavikai-rebuild` (`pr-e03-t10-hybrid-desktop-backend`), `Slavikai-verification`
  (`pr-e05-t05-restart-resume`), `Slavikai-workspace` (`pr-e04-t03-prelaunch-typed`),
  `Slavikai-integration` и рабочие деревья Freebuff с активными PR-ветками.
- Объём и приёмка, ранее жившие только в очереди, перенесены в roadmap двигателей:
  `docs/roadmaps/execution.md` (E04-T03/T04/T05/T06, E05-T02/T03/T05/T06/T07),
  `docs/roadmaps/interaction.md` (E03-T10/T11, E06, доставка, identity, E08),
  `docs/roadmaps/intelligence.md` (E07, compression, модели, skills).
