# Манифест замены канона 2026-12-24

Один docs-батч по решению Owner (ORD-003). Порядок после merge:
сначала этот батч, затем #663 и #503 по новым правилам (поправка DOT).

| Старый файл | Действие |
|---|---|
| `AGENTS.md` | заменён коротким входом на новый канон; прежний — в архиве |
| `docs/WORKFLOW.md` | новый: процесс, гейты по риску, батчи |
| `docs/USABLE.md` | новый: 8 сценариев финиша с владельцами |
| `docs/roadmaps/ROADMAP-template.md` | новый: шаблон страницы двигателя |
| `docs/roadmaps/interaction.md` | журнал в архив, вместо него страница Interaction |
| `docs/roadmaps/execution.md` | журнал в архив, вместо него страница Execution (Buffy) |
| `docs/roadmaps/intelligence.md` | журнал в архив, вместо него страница Intelligence (Muse 2) |
| `docs/roadmaps/intelligence-memory-inventory.md` | архив |
| `docs/roadmaps/README.md` | заменён указателем на USABLE и три страницы |
| `docs/roadmaps/archive/` | остаётся архивом |
| `docs/team/TEAM.md` | архив; на старом пути заглушка-указатель |
| `docs/team/ENGINES.md` | остаётся: пути и K-1…K-13; процессные ссылки и K-11 заменены |
| `docs/team/TRANSITION.md` | остаётся как есть |
| `docs/team/orders.md`, `orders.jsonl` | механизм остаётся; ORD-001 отозван, добавлены ORD-002/ORD-003 |
| `docs/team/prompts/developer.md` | архив; на старом пути заглушка-указатель |
| `docs/team/prompts/dot.md` | заменён: аудит вех и security-ядра |
| `docs/team/prompts/chatgpt.md` | остаётся |
| `docs/workflow/dev_workflow.md` | архив; на старом пути заглушка-указатель |
| `docs/workflow/integration.md` | заменён сериализацией merge без условий фабрики |
| `docs/workflow/CONTRIBUTING.md` | заменён ссылкой на WORKFLOW, техника сохранена |
| `docs/workflow/TEST_TAXONOMY.md` | остаётся словарём тестовых слоёв |
| `docs/SOURCE_OF_TRUTH.md` | иерархия заменена; binding runtime decisions сохранены; прежний целиком в архиве |
| `docs/agent/DevRules.md` | техника и security остаются; процессные разделы заменены ссылкой на WORKFLOW |
| `docs/refinement/*` | пакеты в архив; на старом пути указатель и заглушки для ссылок из claims |
| `docs/runtime_contract_claims.json` | заморожен как архив доказательств на месте, не обновляется |
| `ROADMAP.md`, `STATE.md` | архив; на старых путях заглушки-указатели |
| `docs/README.md`, `docs/team/README.md`, `docs/workflow/README.md` | заменены указателями на новый канон |
| ADR, `ARCH_CANON.md`, `Architecture.md`, security-политики | не тронуты |

## Отложено отдельным батчем (код, не документы)

Этот батч — только документы. Следующее требует отдельного тяжёлого
батча и здесь не изменено, чтобы не чинить молча:

- `scripts/check_source_of_truth.py` — валидатор всё ещё требует
  активные пути claims и список canonical docs; убрать только проверку
  устаревшей статусной отчётности, сохранив механические runtime-проверки
  (DOT). До этого заглушки на старых путях держат проверку зелёной.
- `Makefile` гейты и `.github/workflows/check.yml` — CI всё ещё гоняет
  полный `make check` на каждый PR, что противоречит лёгкому уровню.
- `scripts/team/integrate.py` — очередь автора ORD-001; распоряжение
  отозвано, скрипт не должен использоваться как обязательный маршрут.
- `scripts/team/orders.py` — proof `queue` и preflight-семантика ORD-001.
