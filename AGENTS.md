# AGENTS — точка входа

Процесс разработки — `docs/WORKFLOW.md`. Финиш — 8 сценариев
`docs/USABLE.md`. Работаем по конкретному заданию Owner. Нет задания — не начинай
новую работу. Страницы в `docs/roadmaps/` помогают проверить пробелы,
но не назначают задачи. Распоряжения Owner — `docs/team/orders.md` и
`docs/team/orders.jsonl`, проверить при старте и смене базы (`make
orders`). Состав команды и роли — `docs/team/TRANSITION.md` §1,
карта компонентов и контракты K-1…K-13 — `docs/team/ENGINES.md`.

Перед работой: установи SHA актуального `origin/main`, читай документы
из одного проверенного Git-объекта (`git show <sha>:<path>`), если
локальная копия расходится. Дерево Owner `/home/ki/Project/Slavikai`
read-only; работай в своём именованном worktree, чужие деревья и ветки
не переключай. Уровень гейтов задаёт поверхность изменения
(`docs/WORKFLOW.md`); governance-батч — тяжёлый уровень.

## Canonical rules

Действующие правила и инварианты:

- `docs/WORKFLOW.md` — процесс, гейты по риску, батчи, merge.
- `docs/USABLE.md` — сценарии финиша и затронутые компоненты.
- `docs/SOURCE_OF_TRUTH.md` — иерархия источников и binding runtime
  decisions.
- `docs/architecture/ARCH_CANON.md` — обязательные runtime-инварианты.
- `docs/agent/DevRules.md` — техника, sandbox и safe-mode инварианты.
- `docs/agent/COMMAND_LANE_POLICY.md` — границы командного режима.
- `docs/agent/ROUTING_POLICY.md` — действующая маршрутизация запросов.
- `docs/agent/STOP_RESPONSES.md` — единый формат остановки.
- `docs/team/ENGINES.md` — двигатели, границы компонентов, K-1…K-13.
- `docs/team/TRANSITION.md` — роли и область полномочий.

Архив, не действует (пути сохранены для ссылок и валидатора; правила
оттуда не применять): `docs/workflow/dev_workflow.md`,
`docs/team/TEAM.md`, `docs/runtime_contract_claims.json` (заморожен как
архив доказательств, статусы не ведутся). Полный архив —
`docs/history/2026-12-slice-factory/`, манифест замены там же.

## Security-ядро

Не ослабляется сменой процесса: Cloudflare Access JWT и principal из
проверенного email, browser identity и Bearer — разные lanes;
principal-scoped state; fail-closed вместо молчаливого успеха; unknown
исход — `unconfirmed`; STOP блокирует dispatch до подтверждения, TTL не
доказывает остановку; ToolGateway — единственная точка исполнения;
Host Bridge allowlist без произвольного shell (ADR-0013); curated
memory только с явным подтверждением записи; сохранённый approval не
является новым полномочием. Детали — `docs/WORKFLOW.md` и инварианты
выше.
