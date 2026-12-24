# AGENTS — обязательная точка входа

Репозиторий работает по принципу rules-first/policies-first.
Любой агент обязан прочитать и применить правила из этого файла до начала работы.

## Initialization protocol (обязательно)

При проверке текущих правил сначала установите SHA удалённого main и сопоставьте его с origin/main и HEAD. При расхождении читайте AGENTS и перечисленные документы из одного проверенного Git-объекта командой `git show <sha>:<path>`. Файлы чужого дерева и локальный main не обновляйте для чтения. Для конкретного PR отдельно проверьте его HEAD и изменения правил относительно базы. Без связи пометьте последний доступный SHA как непроверенный на актуальность.

Перед любыми действиями агент обязан:

1. Прочитать все документы из раздела **Canonical rules**.
2. Определить релевантные контекстные документы и прочитать их.
   Перед архитектурным решением, изменением приёмки или повторным исследованием
   TD и разработчик сверяют [Foundation First](docs/roadmaps/README.md#foundation-first)
   по теме и указывают результат в Rules + Context Snapshot.
3. Сформировать **Rules + Context Snapshot** и применять его к проверенному SHA. При смене базы перечитать изменившиеся правила и обновить snapshot.

Работу над задачей начинать только после этого.

## Canonical rules (must read)

- `docs/SOURCE_OF_TRUTH.md` — иерархия контрактов и статусы current/target/legacy.
- `docs/architecture/ARCH_CANON.md` — обязательные runtime-инварианты.
- `docs/agent/DevRules.md` — глобальные инварианты проекта.
- `docs/workflow/dev_workflow.md` — git-процесс и гейты интеграции.
- `docs/agent/COMMAND_LANE_POLICY.md` — границы командного режима.
- `docs/agent/ROUTING_POLICY.md` — действующая маршрутизация запросов.
- `docs/agent/STOP_RESPONSES.md` — единый формат остановки.
- [Распоряжения Owner](docs/team/orders.md) и `docs/team/orders.jsonl` — проверить при старте, возобновлении и смене базы. На свежей версии выполните `make orders`.
- `docs/team/TEAM.md` — роли, полномочия и порядок решений.
- `docs/team/ENGINES.md` — три инженерных двигателя, владение путями и контракты.
- `docs/team/TRANSITION.md` §1 — действующая модель и назначения.
- `docs/runtime_contract_claims.json` — статус и доказательства по механизму.

## Contextual references (читать по релевантности)

- `docs/architecture/Architecture.md`
- `docs/workflow/CONTRIBUTING.md`
- `docs/agent/MWV_FLOW.md`
- `docs/roadmaps/README.md` — карта трёх roadmap и правило владения объёмом.
- `docs/refinement/README.md` — форма технического пакета.

## Rules + Context Snapshot (формат)

- Какие канонические правила применяются в текущей задаче.
- Какие контекстные документы прочитаны и почему они релевантны.
- Какие ограничения являются жёсткими (sandbox, safe-mode, routing, git-flow, approvals).

## Product deployment: closed owner/member group

- Целевой deployment — небольшая закрытая группа за Cloudflare Access email OTP.
- Один настроенный owner имеет административные полномочия; остальные допущенные
  пользователи являются members.
- Browser principal выводится только из криптографически проверенного Cloudflare Access JWT;
  подтверждённый нормализованный email является `principal_id`.
- Browser identity и Bearer auth для `/v1` automation — разные auth lanes.
- Sessions, runtime state, Memory, vectors и approvals обязаны быть principal-scoped.
- Область подтверждённых гарантий и ограничения указаны в `docs/runtime_contract_claims.json` (identity.principal_isolation) и разделе Identity в `docs/roadmaps/interaction.md`. Авторизация browser не доказывает изоляцию всех ресурсов.
- Не добавлять compatibility/migration layers «на всякий случай». Миграция существующих
  локальных данных к owner допустима только как явно спроектированная часть security PR.

## Три независимых двигателя

Разработка разделена на три области ответственности. Полное описание, владение путями и
межкомпонентные контракты — `docs/team/ENGINES.md`.

| Двигатель | Отвечает за |
|---|---|
| **Execution Engine** | ядро Run, ToolGateway, Workspace, Verification, Recovery, Approvals, STOP, Mission, Judge, orchestration |
| **Interaction Engine** | Host Bridge, Desktop, Browser, UI, HTTP, identity, доставка результатов, deployment |
| **Intelligence Engine** | Memory, Context, Compression, Caching, LLM providers, model capabilities, retrieval, prompt assembly |

Семантика исполнения, approvals и переходов Run принадлежит Execution Engine. Interaction
реализует target adapters и пользовательский интерфейс. Intelligence отвечает за контекст и
взаимодействие с моделями в рамках авторизованных полномочий. Конкретное назначение
разработчиков по двигателям зафиксировано в `docs/team/TRANSITION.md` §1.

## Команда и полномочия

| Роль | Что решает | Чего не делает |
|---|---|---|
| Owner | продукт, стратегические приоритеты, ресурсы, границы безопасности, полномочия, пауза/resume, назначение разработчиков по двигателям | оперативная диспетчеризация |
| Technical Director (ChatGPT) | По запросу Owner через существующий плагин консультирует по архитектуре, даёт независимую техническую оценку и помогает решать сложные инженерные вопросы | Не участвует в обязательных согласованиях и рабочих переходах |
| Developer (Buffy, Muse 1, Muse 2) | вся работа своего двигателя end-to-end: refinement, декомпозиция, исследования, реализация, тесты, делегирование субагентам, review/fix и интеграция своей работы | объём и приоритеты чужого двигателя, ослабление gates, self-review как независимое |
| Independent Auditor (DOT) | независимый контроль существенных отклонений: расхождение док/факт, повторные классы дефектов, регрессии после merge, аудит работы разработчиков | повседневное управление, приоритеты, merge, вторая система координации |

- Один факт — один владелец. GitHub — факты о коде (ветки, PR, checks, reviews, merge SHA).
  Объём, порядок и остаток работ каждого двигателя — его roadmap в `docs/roadmaps/`.
  `STATE.md` — короткий указатель, а не источник.
- Событие — повод сверить состояние и выполнить разрешённое действие, а не запросить
  разрешение. Обязательных ACK нет. Отчёт не является завершением работы: после отчёта
  разработчик делает следующий разрешённый шаг либо записывает проверяемый блокер.
- Ни один рабочий переход не зависит от доступности координатора. Разработчик сам ведёт
  свой объём от постановки до принятой возможности продукта.
- Прогресс измеряется реализованными и принятыми возможностями продукта, а не числом PR,
  коммитов и операций над списками задач.

## Non-negotiable rules

- **Именованные Git worktrees.** Исходное дерево владельца `/home/ki/Project/Slavikai`
  (обычно `main`) read-only для всех агентов: не переключать в нём ветки и не менять файлы.
  Каждый разработчик работает в своём именованном дереве и не переключает ветки в чужом.
  Действующие деревья и их активные ветки сохраняются: дерево, в котором живёт незавершённая
  работа, остаётся за тем, кто её продолжает. Пути и порядок наследования —
  `docs/workflow/dev_workflow.md`.
- Постоянная схема — основное дерево Owner и одно постоянное дерево на каждого
  из трёх разработчиков. Для следующего PR использовать своё свободное чистое
  дерево с новой веткой от свежего `origin/main`. Новая ветка не требует нового
  каталога. Дополнительное дерево временно, например для независимой проверки
  или пока прежняя работа требует сохранения состояния.
- После подтверждения интеграции автор освобождает временное дерево через
  `git worktree remove` без force из другого дерева. Сначала проверить SHA в
  `origin/main`, статус, игнорируемые и неотслеживаемые данные, процессы,
  ссылки на общие окружения и незавершённую работу. Если данные уникальны
  или дерево используется, сохранить его и указать причину. Перенос в
  `completed` не снимает регистрацию Git. Ветки и историю сохранять.
- Все деревья принадлежат одному Git-репозиторию, имеют общую историю и отдельные
  HEAD/index/working files. Это не независимые копии и не backup: исходный baseline
  закреплён Git SHA.
- **Один активный элемент работы на worktree.** Два worktree никогда не работают на одной
  PR-ветке. Это защита общего ресурса (HEAD, index, working files), а не процедура допуска.
- Работа никогда не ведётся напрямую в `main`.
- Каждая задача выполняется в отдельной PR-ветке.
- На новой чистой PR-ветке до изменений: `make preflight`.
- Перед завершением: полный `make check`. В [локальной очереди](docs/workflow/integration.md)
  до commit и после rebase выполняются целевые тесты и `make candidate-check`, полный
  `make check` обязателен внутри `make git-check` на опубликованном HEAD.
  Этот порядок заменяет ранние полные прогоны только для очереди, в том числе в кратких
  памятках. Автор вправе поручить своей команде `--land` штатный FF проверенного SHA
  из собственного дерева. Блокировки других клонов добровольны, Git по-прежнему
  отклоняет non-FF. При PAUSE остановить очередь до следующей изменяющей операции.
- После commit и push открыть PR. До merge обязательны успешный CI, независимое review
  точного опубликованного HEAD и прочие требования GitHub и проекта. Порядок проверки
  reviewers и замечаний — `docs/workflow/dev_workflow.md`.
- После commit и push перед merge: `make git-check`.
- `main` сохраняет линейную историю: **только fast-forward**, без merge-коммитов. Разработчик
  после всех gates выполняет явный `git push origin <pr-branch>:refs/heads/main` из своего
  worktree; Git отклоняет non-fast-forward, и это окончательная защита от одновременного
  merge. Перед push обязательно `make git-check`, актуальный fetch и проверка `origin/main`
  как предка PR HEAD. При запрете push защитой ветки — STOP и вопрос владельцу, без обхода.
  Force-push в `main` запрещён всегда. `--force-with-lease` с проверкой ожидаемого remote SHA
  допустим только для своей PR-ветки, в которой автор прекратил работу, и никогда — для
  ветки, в которой работает другой разработчик.
- В `main` вливается ровно один PR за раз, только fast-forward, только после зелёного CI и
  чистого независимого review именно того SHA, который вливается. Перед merge PR
  синхронизируется с актуальным `origin/main`; при изменении HEAD проверки и review
  повторяются для нового HEAD. Остальные открытые PR при этом не трогаются.
- **Независимые reviewer'ы равноправны: Codex Review, Gemini Code Assist, Greptile, Antigravity и DeepSeek Review.**
  Любой из них самостоятельно закрывает проектный гейт независимого review; иерархии
  «основной + резерв» нет. Достаточно одного полного PASS на точном опубликованном HEAD и
  актуальной базе при закрытых прежних блокирующих findings. Отдельный read-only Freebuff
  Agent остаётся допустимым резервом по
  [порядку review](docs/workflow/dev_workflow.md#ci-и-review). Self-review (включая review
  PR с фактическим участием того же агента или общей рабочей сессии в разработке проверяемых
  изменений), консультативные diff-only отчёты (включая их ретроактивное признание),
  неполный или неисполненный review, ошибка, отсутствие результата и устаревший SHA — не PASS.
  Независимость определяется фактическим участием в разработке проверяемых изменений, а не
  названием платформы или модели (решение Owner 2026-12-19: допускается отдельный чистый
  изолированный read-only Claude Agent внутри Antigravity, включая review PR #505, без
  наследования рабочего контекста автора PR). Не запускать несколько reviewer'ов и повторные
  платные review без нового основания.
- **Runtime isolation: worktree — это не изоляция runtime.**
  - Git branches, working directories и runtime sockets — отдельные: `XDG_RUNTIME_DIR` свой на
    worktree, socket dir демона `$XDG_RUNTIME_DIR/slavikai/` — свой на worktree.
  - Systemd scopes — общий user manager на весь UID; изоляция — только через уникальные имена
    unit (`slavikai-bridge-<uuid>.scope`) и orphan sweep строго в своём namespace (T06, PR #203).
  - Test databases — отдельные: `TaskRunStore`/`PreferencesStore` изолированы в `tmp_path`
    (conftest), `.run/task_runs.db` в тестах — только в tmp.
  - Runtime ports — без пересечения: все тестовые HTTP-серверы биндятся на порт 0.
  - Build caches — отдельные: `.pytest_cache`, `.coverage`, `__pycache__`, `.ruff_cache`,
    `.mypy_cache` живут внутри каждого worktree.
  - Python venv — общий `/home/ki/Project/Slavikai/venv` (override `VENV_DIR=... PYTHON=...`)
    только при отсутствии изменений requirements. `make check` его только читает.
    `pip install` / `make venv` в двух worktrees одновременно запрещён; перед первой
    параллельной проверкой venv один раз приводится в порядок последовательно.
  - Тестовые ресурсы — `tmp_path`/`tmp_path_factory` на каждый запуск; исключение:
    opt-in verifier E2E (`SLAVIK_RUN_QUALIFIED_VERIFIER_E2E=1`) использует фиксированный
    `~/.cache/slavikai-qualified-verifier-e2e` — при запуске задавать `SLAVIK_VERIFIER_E2E_STATE`
    свой на worktree.
- **Branch protection на `main` отсутствует** (проверено 2026-12-07: `GET /repos/.../branches/main/protection`
  → 404, rulesets пусто). Это известный риск: линейность истории и запрет force-push держатся
  процессом и evidence, а не платформой. Включение защиты — отдельное решение Owner.
- GitHub auto-merge и встроенную merge queue GitHub не включать.
- Ветки завершённых работ пока сохраняются; удаление только по отдельному решению владельца.
- **PAUSE** объявляет только Owner. Новые старты прекращаются, начатые операции доводятся до
  безопасной точки, gates и аудит сохраняются. **RESUME** — отдельное распоряжение Owner;
  после него сверяются `origin/main`, открытые PR, состояние worktree и объём roadmap.
- DOT следит за существенными отклонениями и проверяет evidence независимо, включая работу
  разработчиков; аудит не является merge gate.
- Внутри двигателя решает его разработчик. Межкомпонентные изменения согласуют напрямую владельцы затронутых контрактов. Отсутствие TD не блокирует разработку и интеграцию. Owner
  сохраняет продукт, фундаментальную архитектуру, изменения security boundaries/gates,
  новые полномочия и интерактивные owner-live прогоны.
- Разработчик начинает следующий элемент своего объёма без ожидания Owner, TD, DOT или ACK,
  когда для него есть рабочее дерево и нет блокера. Режим `paused` имеет приоритет.

## Принципы разработки

- Сохранять продуктовую цель, проверенное поведение и инварианты. Предпочитать
  связную замену, когда её преимущества подтверждены. Инженерные критерии —
  в [DevRules.md](docs/agent/DevRules.md#принятие-инженерных-решений).
- Владелец задаёт архитектурный замысел и утверждает значимые изменения. Обсуждение
  идеи, принятие решения и поручение на реализацию — отдельные шаги.
- Сначала устойчивость и проверка реальных пользовательских сценариев. Объём и намеренный
  порядок — три roadmap в `docs/roadmaps/`; межкомпонентные контракты — `docs/team/ENGINES.md`.
  [Исторический roadmap](docs/architecture/roadmap/master-roadmap.md) и архивная программа
  `docs/roadmaps/archive/PROGRAM-2026-12-10.md` не переписывают решения владельца.
- Незавершённую работу и уникальную историю сохранять. Правила для локальных
  данных разработки — в [dev_workflow.md](docs/workflow/dev_workflow.md#данные-локальной-разработки).

## Anti-pseudo audit перед implementation

Перед implementation каждого PR worker обязан выполнить mini non-mutating audit не только по файлам/entrypoints, но и по признакам pseudo-runtime / pseudo-agent behavior.

Проверить изменяемый контур на:

- regex/prose extraction вместо explicit structured input / ToolRequest / ToolSpec;
- classifier/router, который принимает runtime decision вместо основного runtime/tool loop;
- fallback path, который обходит основной runtime;
- adapter/compatibility/migration layer без явного разрешения;
- tests, которые проверяют только итоговый эффект, но не проверяют механизм;
- direct file/db/tool action в Python вместо ToolGateway / explicit tool call;
- lane/type discriminator, который протекает как domain model;
- legacy entrypoint, который остаётся reachable после нового path;
- duplicate runtime path, где новый path есть, но старый всё ещё используется production-кодом.

Правило:

- если найденный pseudo-path входит в scope текущего PR — удалить/исправить его в рамках PR;
- если исправление требует архитектурного решения вне scope — остановиться и вернуть BLOCKED report;
- не добавлять adapters/fallbacks/compatibility/migrations “чтобы тесты прошли” без явного разрешения.

## Язык (обязательно)

- Все ответы, планы, объяснения и комментарии — на русском.
- Английский допускается только в коде, командах, логах, именах файлов и точных цитатах ошибок/документации.
- Размышления оформлять как: **Краткий план (RU)** + **Проверки/риски (RU)**.

## Workflow (кратко)

1. Прочитать `docs/team/ENGINES.md`, свой `docs/roadmaps/<engine>.md` и применимые
   контракты; сверить `origin/main`, открытые PR и `git worktree list`.
2. `git switch -c pr-<name> origin/main` в своём worktree; `make preflight`.
3. Реализация + targeted tests на механизм и failure paths; anti-pseudo audit; `make check`.
4. `git push -u origin HEAD`; открыть PR. Проверить обязательный CI и независимое review
   точного HEAD; исправить подтверждённые замечания, после push повторить применимые проверки
   и review.
5. Перед merge: fetch; при движении `origin/main` — rebase, `make check`, push и review нового
   HEAD. `make git-check`.
6. Fast-forward push PR-ветки в `main` из своего worktree. Non-FF, branch protection или
   блокер — STOP без обходов.
7. Подтвердить точный SHA и статус merged по `docs/workflow/dev_workflow.md` § «Правила выполнения PR», затем продолжать работу. Отдельный PR ради статуса не нужен.

## Code Review Rules

Правила одинаково применяются ко всем независимым reviewer'ам: Codex Review, Gemini Code Assist, Greptile, Antigravity, DeepSeek Review и резервному Freebuff Agent. Reviewer проводит независимую оценку PR; review не даёт разрешения менять код, создавать commits или выполнять merge.

- Проверяй PR относительно его фактической base branch, учитывая затронутые reachable execution paths, а не только изменённые строки.
- Сопоставляй реализацию с применимыми canonical contracts, `docs/runtime_contract_claims.json` и существующими runtime-механизмами. PR description и успешный CI сами по себе не доказывают архитектурную корректность.
- Ищи конкретные регрессии correctness и security в изменяемом контуре: authorization, principal/session isolation, approvals, sandbox, state ownership, concurrency, persistence, budgets, errors и unknown outcomes — только где релевантно.
- Проверяй отсутствие обходов typed interfaces, `ToolGateway`, policy enforcement и verifier, а также новых duplicate/legacy execution paths и silent fallbacks.
- Проверяй, покрывают ли тесты реально изменённый механизм и значимые failure paths, а не только ожидаемый итоговый эффект.
- Отличай дефекты, внесённые этим PR, от существующих проблем. Не выдавай unrelated legacy debt за blocker этого PR; существенные обнаруженные риски вне scope отмечай отдельно.
- Для каждого actionable finding указывай файл и строку, воспроизводимое условие или конкретный путь отказа, ожидаемое и фактическое поведение, затронутый контракт и серьёзность. Не выдвигай гипотезу как подтверждённый дефект.
- Не требуй рефакторинга, форматирования или дополнительных abstractions без доказанного влияния на корректность. Если замечаний нет, сообщи об этом, указав границы выполненной проверки.
