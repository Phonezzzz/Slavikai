# Каталог возможностей SlavikAI

**Reference only.** Исследован текущий `origin/main` `7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70`; первоначальный аудит `735bc579` перенесён после проверки изменившихся контрактов и целевых тестов. Runtime подключает этот каталог выборочно (llm/capability_catalog.py): на запрос отбираются 1–3 целых документа в явном char-бюджете, устаревшие по source fingerprints исключаются; вся документация в запрос не загружается. Не является разрешением на действие или заменой [канона](../SOURCE_OF_TRUTH.md), [архитектурных контрактов](../architecture/ARCH_CANON.md) и действующих [DevRules](DevRules.md). Не читать всё подряд: выбрать 1–3 нужных инструкции, затем дополнительные зависимости по задаче. Машиночитаемые ID, зависимости, связи инструментов и HTTP-методов — [inventory.json](inventory.json). Метод проверки и границы доказательства — [отчёт](../agent-audit/INVENTORY_REPORT.md).

## Как выбрать способ

1. Определи намерение пользователя (наблюдение, изменение, внешний эффект), текущий principal, сессию, режим и цель исполнения; не расширяй scope. Для простого объяснения не вызывай tools без необходимости.
2. Открой [tool-gateway](capabilities/tool-gateway.md), если способ или доступность неясны. **Постоянные знания ≠ live tool snapshot.** Исторически зарегистрированный инструмент может быть выключен, скрыт от модели, неподходящим режиму/target, ограниченным правами или недоступным при probe. Не выдумывай tool, не подменяй недоступность переключением среды.
3. Выбери тематический документ по задаче; проверяй его `related_tools` как навигацию, не как выдачу полномочий. Для изменения прочитай [approvals](capabilities/approvals.md); для выполнения с проверкой [run-workflow](capabilities/run-workflow.md); для неизвестного исхода/STOP [run-stop-recovery](capabilities/run-stop-recovery.md). Если отдельная UI/API функция не является model tool, объясни доступный операторский маршрут, не имитируй HTTP credentials.
4. Подтверди **результат**, а не факт вызова: актуальный объект/revision, фактическое содержимое, receipt/exit/stdout или независимый readback/верификатор. Если результат неизвестен, остановись, согласуй новые полномочия только когда они действительно нужны; не повторяй внешнее действие вслепую.

## Быстрые маршруты для свежего контекста

| Задача | Первое чтение | Затем при необходимости |
|---|---|---|
| «Изучи GitHub-репозиторий» | [github-public-research](capabilities/github-public-research.md) | [web-search-http](capabilities/web-search-http.md), [desktop-browser](capabilities/desktop-browser.md), [workspace-files](capabilities/workspace-files.md) для уже выбранной локальной копии; [github-import](capabilities/github-import.md) документирует отказ clone, не является заменой чтению |
| «Выполни команду и останови, если зависла» | [workspace-terminal](capabilities/workspace-terminal.md), [run-stop-recovery](capabilities/run-stop-recovery.md) | [workspace-python-processes](capabilities/workspace-python-processes.md), [desktop-system-processes](capabilities/desktop-system-processes.md), [host-bridge-runtime](capabilities/host-bridge-runtime.md); Ask/Plan не стартуют команду, legacy shell/PTy fenced |
| «Вспомни факт после перезапуска» | [memory-retrieval](capabilities/memory-retrieval.md) | [memory-save](capabilities/memory-save.md), [memory-management](capabilities/memory-management.md), [memory-embeddings](capabilities/memory-embeddings.md); поиск canonical atom и lexical fallback, не новый model write |
| «Пропала сеть при согласовании» | [run-stop-recovery](capabilities/run-stop-recovery.md), [chat-delivery](capabilities/chat-delivery.md) | [session-history](capabilities/session-history.md), [android-client](capabilities/android-client.md); точный исходный Run/key для durable ui.chat.send, отдельно потеря ACK decision/ручной команды: текущая decision/stream/target и readback; Ask live ≠ Auto durable, не повторять POST без доказательства |
| «Сделай отчёт/файл и отдай его» | [document-generation](capabilities/document-generation.md), [artifact-delivery](capabilities/artifact-delivery.md) | [workspace-files](capabilities/workspace-files.md), [chat-attachments](capabilities/chat-attachments.md); не обещай формат/парсинг без фактических байтов |
| «Почему модель не видит функцию?» | [tool-gateway](capabilities/tool-gateway.md), [model-routes](capabilities/model-routes.md) | [model-qualification](capabilities/model-qualification.md), [user-settings](capabilities/user-settings.md), [skills-runtime](capabilities/skills-runtime.md) |

## Тематические инструкции

### Режимы, разрешения, контроль запуска

- [approvals](capabilities/approvals.md) — Use exact pending decisions and scoped grants; distinguish hard deny, safe mode and manual authorization.
- [host-bridge-runtime](capabilities/host-bridge-runtime.md) — Separate internal daemon/broker methods from model tools, actual diagnostics/STOP consumers and qualified execution.
- [run-observability](capabilities/run-observability.md) — Observe correlated activity, tool outcomes and external effect evidence; recover UI state without guessing.
- [run-stop-recovery](capabilities/run-stop-recovery.md) — Stop an identified run, reconcile its durable state, and resume only a verified paused operation.
- [run-workflow](capabilities/run-workflow.md) — Inspect workflow state, draft/approve/edit/execute a structured plan, and distinguish verified completion from textual responses.
- [tool-gateway](capabilities/tool-gateway.md) — Distinguish registration, publication and authorized execution; choose the correct run mode and target.

### Workspace, файлы, Git и выполнение

- [connected-executor](capabilities/connected-executor.md) — Pinned connected computer, live capabilities, approved calls, exact receipt recovery; no backend fallback.

- [github-import](capabilities/github-import.md) — Recognize GitHub import requests and the current disabled clone path; choose permitted read-only research instead.
- [sandbox-files](capabilities/sandbox-files.md) — List/read/write UTF-8 data within the caller’s general sandbox, distinct from selected project files.
- [sandbox-shell](capabilities/sandbox-shell.md) — Recognize the registered legacy shell as validation-only, not a working subprocess executor.
- [workspace-files](capabilities/workspace-files.md) — Read and edit the selected, principal-owned project without executing code.
- [workspace-git](capabilities/workspace-git.md) — Observe local status/diff and perform exact approved stage/unstage/commit in a qualified managed workspace.
- [workspace-project-index](capabilities/workspace-project-index.md) — Index supported local project files and search semantic vectors, separately from literal source reads.
- [workspace-python-processes](capabilities/workspace-python-processes.md) — Run scoped Python scripts synchronously or in a durable detached process only with verified isolated execution.
- [workspace-terminal](capabilities/workspace-terminal.md) — Select bounded managed diagnostics, approved owner managed argv execution, or Desktop host action; legacy PTY is disabled.

### Интернет, внешние сервисы и Desktop

- [desktop-approvals](capabilities/desktop-approvals.md) — Manage scoped Desktop approval rules through Owner Settings; hard-deny, approval, effect verification and access are independent.
- [desktop-browser](capabilities/desktop-browser.md) — Playwright browser on the Desktop target with owner-profile lease, semantic navigation, sensitive-field masking, and explicit effect-aware approvals and readback.
- [desktop-files](capabilities/desktop-files.md) — Search, read, create, transfer, trash and extract actual host files using typed Desktop tools, not sandbox paths.
- [desktop-services-packages](capabilities/desktop-services-packages.md) — Typed systemd and APT operations with structured status and verified state after mutations.
- [desktop-session-gui](capabilities/desktop-session-gui.md) — Discover desktop capabilities and use the least invasive session or GUI operation; prefer typed tools and semantic browser over visual interaction.
- [desktop-system-processes](capabilities/desktop-system-processes.md) — Inspect host resources, manage processes with PID identity, or run a bounded real-host argv only when typed tools cannot do it.
- [github-public-research](capabilities/github-public-research.md) — Read and cite public repository content through actual web or Desktop browser observations, without clone/import/execute or hypothetical GitHub connector.
- [integrations-connectors](capabilities/integrations-connectors.md) — Distinguish specific implemented provider adapters and browser workflow from absent generic connector/tool APIs.
- [web-search-http](capabilities/web-search-http.md) — The registered web tool performs search through Serper/SerpAPI or fetches a supplied HTTP(S) URL; internal HttpClient is not a general model HTTP tool.

### Модели, контекст, память и skills

- [chatgpt-plan](capabilities/chatgpt-plan.md) — Изолированное подключение подписочного route для проверенного браузерного Owner.
- [context-assembly](capabilities/context-assembly.md) — Сборка контекста и сохранение обязательных элементов длинной задачи с явным бюджетом.
- [memory-embeddings](capabilities/memory-embeddings.md) — Status локальной модели, согласованная загрузка, проверяемый reindex canonical atoms.
- [memory-management](capabilities/memory-management.md) — Просмотр, pin/conflict/triage, точное редактирование и подтверждённое удаление principal-scoped atoms.
- [memory-retrieval](capabilities/memory-retrieval.md) — Долговечные canonical atoms, lexical ranking и ограниченная semantic retrieval независимо от текущей истории.
- [memory-save](capabilities/memory-save.md) — Preview claims, явное decision confirmation и сохранение согласованной canonical версии.
- [model-qualification](capabilities/model-qualification.md) — Явная Owner-проверка протокола sync/stream на точном маршруте до допуска native tools.
- [model-routes](capabilities/model-routes.md) — Выбор точной модели и экземпляра провайдера; опции сессии, фактические возможности и ошибки маршрута.
- [skills-runtime](capabilities/skills-runtime.md) — Детерминированное сопоставление активного manifest и per-run injection в Auto; черновики не активны.

### Вложения, изображения, речь и выдача результата

- [artifact-delivery](capabilities/artifact-delivery.md) — Distinguish persisted response artifacts from session-listed workspace files and actual downloadable bytes.
- [chat-attachments](capabilities/chat-attachments.md) — Chat composer sends bounded string attachment records; binaries are not full document uploads.
- [document-generation](capabilities/document-generation.md) — Generate plain text or named text artifacts; rich Office/PDF document generation is not a first-class tool.
- [image-generation](capabilities/image-generation.md) — Request image generation via configured xAI API and return first response image as base64 or URL.
- [image-metadata](capabilities/image-metadata.md) — Read dimensions, mode and format from image bytes; not semantic vision.
- [speech-io](capabilities/speech-io.md) — Request-scoped OpenAI TTS/STT, with microphone dictation and per-message playback; not realtime voice chat.

### Клиенты, API и эксплуатация

- [android-client](capabilities/android-client.md) — Read the Android candidate capabilities and server integration requirements; distinguish implemented native adapters from release, real Access and physical device acceptance.
- [browser-auth](capabilities/browser-auth.md) — Choose the correct identity lane: verified Cloudflare Access browser, legacy token cookie, or Bearer automation. Never interchange the credentials or principals.
- [chat-delivery](capabilities/chat-delivery.md) — Send a scoped chat request, distinguish pending decision/stream from accepted history and reconcile unknown delivery without duplicate execution.
- [chat-organization](capabilities/chat-organization.md) — Organize chats within the current principal, and transfer chat history through explicit JSON export/import with sanitized privileges.
- [client-surfaces](capabilities/client-surfaces.md) — Select the browser chat view, workspace IDE and Desktop execution mode without confusing the visual shell with host execution authority.
- [public-api](capabilities/public-api.md) — Public proxy model slavik for automation clients; distinct from interactive UI chat and provider catalogs.
- [server-operations](capabilities/server-operations.md) — Identify HTTP process entry points, deployment pins, health versus current readiness, and backup/recovery boundaries.
- [session-history](capabilities/session-history.md) — Create, select and read principal-scoped history; distinguish the legacy browser replace flow from atomic ordinary Ask regeneration.
- [user-settings](capabilities/user-settings.md) — Read and update principal preferences with CAS; separate Owner installation settings and privileged security configuration.

## Источники и обновление

- [Фактические пробелы и ограничения](../agent-audit/FUNCTIONAL_GAPS.md), [существующая архитектура](../agent-audit/EXISTING_ARCHITECTURE.md), [рекомендации следующего этапа](../agent-audit/INTEGRATION_RECOMMENDATIONS.md).
- `python docs/agent-audit/verify_inventory.py` — read-only сверка текущего дерева с сохранённым инвентарём. Новое имя, маршрут или изменившийся fingerprint означает пересмотреть затронутую страницу, а не менять полномочия. 18 active manifest entries проверяются отдельно от runtime tool availability; не редактировать generated manifest ради каталога.
- Документы описывают источники/контракты и отдельно отмечают синтетические тесты. Реальная текущая доступность, credential/provider health, physical device, workspace qualification и Owner-live USABLE не следуют из этих документов.
