# Roadmap SlavikAI — объём и порядок

Этот документ — указатель. Объём и порядок работ живут в трёх roadmap по двигателям:

- [`docs/roadmaps/execution.md`](docs/roadmaps/execution.md) — Execution Engine: ядро Run,
  ToolGateway, Workspace, Verification, Recovery, Approvals, STOP, Mission, Judge,
  orchestration.
- [`docs/roadmaps/interaction.md`](docs/roadmaps/interaction.md) — Interaction Engine: Host
  Bridge, Desktop, Browser, UI, HTTP, identity, доставка результатов, deployment.
- [`docs/roadmaps/intelligence.md`](docs/roadmaps/intelligence.md) — Intelligence Engine:
  Memory, Context, Compression, Caching, LLM providers, model capabilities, retrieval, prompt
  assembly.

Организация и полномочия — [`docs/team/TEAM.md`](docs/team/TEAM.md). Владение путями и
межкомпонентные контракты — [`docs/team/ENGINES.md`](docs/team/ENGINES.md). Процесс и гейты —
[`docs/workflow/dev_workflow.md`](docs/workflow/dev_workflow.md).

## Продуктовая цель

SlavikAI — один агент с независимыми параметрами Run, а не набор конкурирующих режимов.
Минимальный production contract:

`User/Task → Run → AgentToolLoop → ToolGateway → qualified Executor → Observation → Postcondition → Outcome`

Где `Run` имеет четыре ортогональные оси:

`intent = answer | plan | execute`

`target = workspace | browser:<profile> | owner_host | connector:<id>`

`policy = immutable snapshot разрешений/effects`

`budget = time | tool calls | model tokens | files | bytes | processes`

`Ask`, `Plan`, `Act`, `Auto`, `Desktop` не означают пять разных execution engines. `Plan` —
workflow и approval artifact. `Auto` — policy/budget preset. `Desktop` — execution target и
trust boundary. `Act` — execute-run с approved plan.

Целевой deployment — небольшая закрытая группа за Cloudflare Access. Browser principal
выводится только из проверенного Access JWT; sessions, runtime state, Memory, vectors и
approvals обязаны быть principal-scoped.

## Как читается объём

- Прогресс — реализованные и принятые возможности продукта. Число PR и коммитов показателем не
  является.
- Статус работ не дублируется в документах: факт — PR и merge SHA в GitHub. Roadmap содержит
  только то, чего нельзя вывести из GitHub: что осталось, от чего зависит, что мешает.
- Зависимости между двигателями не создают очередь. Разработчик не ждёт чужой работы, если его
  часть проверяема отдельно.
- Порядок внутри roadmap — намеренный, а не обязательный: владелец двигателя сам выбирает
  следующий элемент.

## Что сохранено

- Прежняя программа перестройки (эпики E00–E08, детальные ticket specs, критерии приёмки) —
  [`docs/roadmaps/archive/PROGRAM-2026-12-10.md`](docs/roadmaps/archive/PROGRAM-2026-12-10.md).
  Это исторический объём и evidence, а не действующий план.
- Технические пакеты `docs/refinement/*.md` — с принятыми решениями, touchpoints и acceptance
  criteria. Ссылки внутри них на очередь описывают состояние на момент написания.
- Governance прежней модели — `docs/history/governance-2026-12-10/`.

## Чего здесь нет

Второго списка зависимостей, очереди тикетов, назначения исполнителей и интеграторов,
централизованного refinement, отчётности об операциях. См. `docs/team/TEAM.md` §15.
