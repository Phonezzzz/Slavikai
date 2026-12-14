# Три инженерных двигателя

Действующая модель и назначения — [TRANSITION §1](TRANSITION.md). Роли — [TEAM](TEAM.md). Процесс — [dev_workflow](../workflow/dev_workflow.md).

Разработка SlavikAI разделена на три области ответственности. Каждая область имеет одного
владельца, собственный roadmap и собственное рабочее дерево. Разработчик ведёт свою область
end-to-end: refinement, декомпозиция, исследования, реализация, тесты, делегирование
субагентам, review/fix и интеграция своей работы.

## 1. Execution Engine

**Миссия.** Run выполняется один раз, предсказуемо и доказуемо: намерение, target, политика и
бюджет заданы до старта, каждый эффект проходит одну точку контроля, результат проверяется по
состоянию, а не по утверждению инструмента.

**Отвечает за.** Ядро Run и его контракты: tool loop, ToolGateway, postconditions, RunSpec и
RunOutcome, durable RunState и recovery, workspace executor и его бэкенды, process registry,
tool qualification, approvals, семантика STOP, Mission/Judge, orchestration.

| Пути | Примечание |
|---|---|
| `core/agent.py`, `core/tool_loop.py`, `core/agent_tools.py`, `core/tool_gateway.py` | композиционный корень и единственный execution loop |
| `core/run_contract.py`, `core/run_outcome.py`, `core/task_run_storage.py`, `core/run_state_*.py` | контракт Run и durable состояние |
| `core/postconditions.py`, `core/postcondition_binding.py`, `core/mwv/*` | проверка эффекта и verifier |
| `core/managed_workspace.py`, `core/rootless_podman.py`, `core/rootless_staging.py`, `core/workspace_python_execution.py` | workspace и бэкенды |
| `core/approval_policy.py`, `core/auto_preset.py`, `core/plan_execute.py`, `core/plan_compiler.py`, `core/agent_routing.py` | политика, план, presets |
| `tools/tool_registry.py`, `tools/workspace_tools.py`, `tools/filesystem_tool.py`, `tools/shell_tool.py`, `tools/terminal_tool.py`, `tools/project_tool.py`, `tools/postcondition_readers.py`, `tools/tool_descriptors.py` | каталог инструментов и их реализации |
| `shared/*` | фундамент: Execution — владелец, остальные двигатели только читают |

**Roadmap.** [`docs/roadmaps/execution.md`](../roadmaps/execution.md).

## 2. Interaction Engine

**Миссия.** Пользователь и внешний мир получают честное состояние работы: что выполняется, где,
с какими правами, что уже произошло и чем это подтверждено. Доступ к owner host, браузеру и
интерфейсу ограничен объявленными capability.

**Отвечает за.** Host Bridge и его протокол, desktop target, browser sessions и profiles, UI,
HTTP-слой и UI-handlers, modes/policy в интерфейсе, identity и principal-контекст запроса,
доставку результатов, deployment и наблюдаемость.

| Пути | Примечание |
|---|---|
| `host_bridge/*` | daemon, протокол AF_UNIX/NDJSON, allowlisted capability (ADR-0013) |
| `core/desktop_runtime.py`, `core/desktop_policy.py`, `core/desktop_security.py` | desktop target и его политика |
| `core/browser_service.py`, `core/browser_lease.py`, `tools/desktop_browser_tool.py`, `tools/desktop_*_tool.py` | браузер как ресурс и desktop-инструменты |
| `server/http/app.py`, `server/http/handlers/*`, `server/http_api.py`, `server/ui_hub.py`, `server/principal_storage.py`, `server/agent_provider.py` | HTTP, handlers, доставка событий, identity |
| `ui/src/*`, `deploy/*` | интерфейс и эксплуатация |

**Roadmap.** [`docs/roadmaps/interaction.md`](../roadmaps/interaction.md).

## 3. Intelligence Engine

**Миссия.** Модель получает ровно тот контекст, который нужен для текущего шага, в пределах
бюджета и полномочий, а долговременные знания сохраняются с провенансом и подтверждением.

**Отвечает за.** Memory и её хранилища, extraction/rating/promotion, context assembly и
compression, caching и pinning, LLM providers и brain-интерфейс, model capabilities и usage,
retrieval, prompt assembly, skills.

| Пути | Примечание |
|---|---|
| `memory/*` | canonical atoms, categorized, companion, vectors, retrieval, summarizer |
| `core/agent_memory.py` | слот памяти в runtime; изменения согласуются с Execution |
| `llm/*`, `config/model_store.py`, `config/system_prompts.py`, `config/api_keys.py` | провайдеры, brain-интерфейс, каталог моделей |
| `skills/`, `skills/_generated/`, `skills/_schema/` | определения навыков и манифест |

**Roadmap.** [`docs/roadmaps/intelligence.md`](../roadmaps/intelligence.md).

## 4. Границы и совместная работа

Архитектурной независимости «по каталогам» в этом коде нет: ядро Run затрагивает большинство
вертикальных задач. Поэтому действуют три правила.

1. **Один владелец пути.** Таблица выше задаёт владельца. Другой двигатель меняет чужой файл
   только как заказчик через владельца: он формулирует нужный seam и приёмку, реализует
   владелец. Владелец не отказывает в seam без причины и не переписывает чужую область.
2. **Один владелец задачи.** У каждой задачи один двигатель-владелец — тот, чья семантика
   меняется. Второй двигатель выступает контрактным ревьюером своей части.
3. **Семантика не дублируется.** Execution владеет семантикой исполнения, approvals и
   переходов Run. Interaction реализует адаптеры и интерфейс против этой семантики.
   Intelligence работает с контекстом и моделями в рамках выданных полномочий и не принимает
   решения о допустимости эффекта.

Типичные пересечения и владелец:

| Пересечение | Владелец | Второй участник |
|---|---|---|
| `server/http/handlers/ui_chat.py`, `recovery.py` (RunState в HTTP) | Interaction | Execution — семантика RunState |
| `core/agent_memory.py` (слот памяти в композиции агента) | Intelligence | Execution — композиция `core/agent.py` |
| Точка вызова компакции в `core/tool_loop.py` | Execution | Intelligence — заказчик seam |
| STOP: семантика и ownership binding | Execution | Interaction — wiring по browser/host target |
| `config/api_keys.py` | Intelligence | затронутые владельцы согласуют контракт напрямую. Изменения границ безопасности решает Owner |
| Общие артефакты и правила | по [dev_workflow](../workflow/dev_workflow.md#governance-изменения) | владельцы соответствующего механизма |

## 5. Межкомпонентные контракты

Владелец начинает работу с определённой частью контракта и проверяет её отдельно. Независимая реализация не требует ожидания других двигателей.

| # | Контракт | Владелец |
|---|---|---|
| K-1 | Kernel ownership: ядро Run и `shared/task_run.py` меняет только Execution | Execution |
| K-2 | RunSpec immutable; ToolGateway — единственная точка исполнения; обходы запрещены. **Target** — перед эффектом проверить актуальные identity, policy, approval, binding и STOP | Execution |
| K-3 | Postcondition проверяет состояние, а не ответ инструмента; неподтверждённый эффект — `UNVERIFIED`. **Target** — неизвестный исход удерживать до сверки без повторной отправки | Execution |
| K-4 | Canonical workspace backend; без binding — fail-closed, а не молчаливый успех. **Target** — UI и tools используют один ManagedWorkspace и WorkspaceAccess.bind(), включая index/download | Execution |
| K-5 | Bridge protocol: AF_UNIX, `SO_PEERCRED`, allowlist capability, без произвольного shell. **Target** — передавать подтверждение по каждому target, TTL не доказывает остановку | Interaction |
| K-6 | Browser profile и lease: persistent профиль, один writer lease, граница секретов. **Target** — lease изолирован по субъекту и поколению, после restore не переносится | Interaction |
| K-7 | RunState/checkpoint: сериализуемый версионированный snapshot; resume — продолжение, не перезапуск. **Target** — хранить курсор, process refs, ссылки на эффекты, STOP и полный usage, восстанавливать только после сверки | Execution (RunState), Intelligence (checkpoint), Interaction (чтение) |
| K-8 | Memory split: история Run отдельно от curated memory; vector index — rebuildable derived. **Target** — backup канонических данных по principal в одной согласованной версии с K-7, после restore перестроить производные | Intelligence |
| K-9 | Compression: preserved set, версионированный формат, стабильность префикса, учёт cache read. **Target** — фиксировать источник лимита, резерв ответа и семантику cache, unknown не равен нулю | Intelligence (эпик), Execution (seam'ы) |
| K-10 | UI contract: цель, intent, target, действие, approval, effects, verification, STOP, финал. **Target** — server identity, session ownership, reconnect по курсору, честные статусы отмены и неопределённости | Interaction |
| K-11 | Integration contract: одна ветка → один PR → review точного HEAD → fast-forward, один PR за раз | все разработчики |
| K-12 | Unified STOP: новые tool calls после STOP запрещены; ownership binding `(principal_id, run_id)`. **Target** — до ACK закрыть допуск новых эффектов и retry, подтверждать settlement отдельно от запроса отмены | Execution (семантика), Interaction (wiring) |
| K-13 | Model catalog и brain-интерфейс: сигнатуры согласуют владельцы затронутых контрактов. **Target** — Делегирование ADR-0007 на каждую попытку, deadline, cancel, классификация отправки и полный reported usage | Intelligence / Execution |

Контракт меняется тем двигателем, который им владеет, вместе с тестом механизма. Изменение,
затрагивающее чужую семантику, согласуют напрямую владельцы затронутых контрактов. Дополнительного approval нет.

### Принятые границы контрактов

Основание — [решение TD от 12 декабря 2026](https://slavikai-workspace.slack.com/archives/C0CNLHR1KD0/p1797079796707289). Ниже зафиксирован контракт. Покрытие и остаток приёмки
приведены в [roadmap двигателей](../roadmaps/README.md).

- **K-7.** Только Execution пишет RunState и решает resume. Intelligence формирует
  версионированный checkpoint, Execution сохраняет ограниченную запись или ссылку
  и связывает её с Run. [Состав проекций и свежесть](../refinement/execution-runstate-seam.md#6-контракт-k-7).
- **K-8.** Перенос в curated memory требует явного подтверждения конкретной записи.
  Предварительная политика класса, рейтинг и сжатие такого права не дают.
- **K-9 и K-13.** Execution предоставляет преобразование до генерации, Intelligence —
  чистый pipeline с сохранением защищённых фактов и пар вызов/результат. Наблюдатель
  #346 видит вход адаптера. По нему нельзя установить точное тело сетевого запроса.
  Лимит входа берётся из проверенной capability или конфигурации конкретного маршрута.
  Резерв ответа задаётся отдельно в токенах. Пересчёт по предполагаемому отношению
  символов к токенам запрещён. Пока безопасный бюджет неизвестен, допустимы только
  наблюдение и явный unknown без гарантии допуска.
- **K-12.** Идемпотентный STOP сначала блокирует новые dispatch и retry для
  `(principal_id, run_id)`, затем останавливает отслеживаемые цели. Успех требует
  подтверждения по каждой цели. Вариант B сохраняет 600 с для idle/re-probe.
  Истечение TTL, вытеснение и рестарт не доказывают завершение и не разрешают spawn.
  Без доказательств возвращать `stopped: false`, `unconfirmed`. Запрет запуска и
  незавершённый kill должны переживать рестарт. При исчерпании ёмкости отказать
  в допуске, сохранив записи риска.

## 6. Общее, что не принадлежит двигателю

Правила для общих файлов — [dev_workflow](../workflow/dev_workflow.md#governance-изменения). Статус и доказательства — [SOURCE_OF_TRUTH](../SOURCE_OF_TRUTH.md).
