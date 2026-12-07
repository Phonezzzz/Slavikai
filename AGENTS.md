# AGENTS — обязательная точка входа

Репозиторий работает по принципу rules-first/policies-first.
Любой агент обязан прочитать и применить правила из этого файла до начала работы.

## Initialization protocol (обязательно)

Перед любыми действиями агент обязан:

1. Прочитать все документы из раздела **Canonical rules**.
2. Определить релевантные контекстные документы и прочитать их.
3. Сформировать **Rules + Context Snapshot** и считать его жёсткими ограничениями на всю сессию.

Работу над задачей начинать только после этого.

## Canonical rules (must read)

- `docs/SOURCE_OF_TRUTH.md` — иерархия контрактов и статусы current/target/legacy.
- `docs/architecture/ARCH_CANON.md` — обязательные runtime-инварианты.
- `docs/agent/DevRules.md` — глобальные инварианты проекта.
- `docs/workflow/dev_workflow.md` — git-процесс (режим A).
- `docs/agent/COMMAND_LANE_POLICY.md` — границы командного режима.
- `docs/agent/ROUTING_POLICY.md` — маршрутизация chat/mwv.
- `docs/agent/STOP_RESPONSES.md` — единый формат остановки.
- `docs/team/TEAM.md` — организационная модель, роли и полномочия.
- `docs/team/QUEUE.md` — единая очередь, владение состоянием и claim.

## Contextual references (читать по релевантности)

- `docs/architecture/Architecture.md`
- `docs/agent/COMMAND_LANE_POLICY.md`
- `docs/workflow/CONTRIBUTING.md`
- `docs/agent/MWV_FLOW.md`

## Rules + Context Snapshot (формат)

- Какие канонические правила применяются в текущей задаче.
- Какие контекстные документы прочитаны и почему они релевантны.
- Какие ограничения являются жёсткими (sandbox, safe-mode, MWV, git-flow, approvals).

## Product deployment: closed owner/member group

- Целевой deployment — небольшая закрытая группа за Cloudflare Access email OTP.
- Один настроенный owner имеет административные полномочия; остальные допущенные
  пользователи являются members.
- Browser principal выводится только из криптографически проверенного Cloudflare Access JWT;
  подтверждённый нормализованный email является `principal_id`.
- Browser identity и Bearer auth для `/v1` automation — разные auth lanes.
- Sessions, runtime state, Memory, vectors и approvals обязаны быть principal-scoped.
- Текущая реализация этого контракта неполна. Статус определяется только через
  `docs/runtime_contract_claims.json`; нельзя считать legacy token-cookie auth достаточной
  multi-user isolation.
- Не добавлять compatibility/migration layers «на всякий случай». Миграция существующих
  локальных данных к owner допустима только как явно спроектированная часть security PR.

## Команда и полномочия

Полная модель, порядок решений и критерии старта — [docs/team/TEAM.md](docs/team/TEAM.md).
Кратко и обязательно:

| Роль | Что решает | Чего не делает |
|---|---|---|
| Owner | продукт, стратегические приоритеты, ресурсы, границы безопасности, полномочия, пауза/resume | оперативная диспетчеризация |
| Technical Director (ChatGPT) | техническое и архитектурное направление, стандарты качества, развилки в пределах мандата | ведение очереди, implementation |
| PM/BA (Buffy) | единая очередь `docs/team/queue.yaml`, оперативные приоритеты в пределах ROADMAP, пакеты и AC, координация Muse и DOT, организационные блокеры, актуальность состояния, резервный Freebuff Review, интеграция PR после всех gates (решение Owner 2026-12-07) | код и контракты, архитектура, присвоение DONE как решения |
| Lead Software Engineer (Muse) | реализация в утверждённых контрактах, код и тесты, техническая приёмка пакета, исправление findings, интеграция и merge после gates, самостоятельное продолжение | очередь и приоритеты, ослабление gates, self-review как независимое |
| Independent Auditor (DOT) | независимая проверка результата, простои, блокеры, расхождения, повторные классы дефектов, аудит работы Buffy | очередь, приоритеты, merge, вторая система координации |

- Один факт — один владелец. GitHub — факты о коде; `docs/team/queue.yaml` на ветке `governance/queue` —
  очередь, зависимости, назначения, блокеры и режим; `STATE.md` — проекция; `ROADMAP.md` —
  объём и намеренный порядок; исполняемые зависимости и порядок старта — только в очереди.
  Ручное дублирование статуса запрещено.
- Событие — повод сверить состояние и выполнить разрешённое действие, а не запросить
  разрешение. Обязательных ACK нет.
- Очередь и приоритеты ведёт Buffy; реализацию — Muse; независимый аудит — DOT.
  Интеграцию (fast-forward merge после обязательных gates) выполняет Muse или Buffy;
  один PR в единицу времени интегрирует один участник.
  Ни один рабочий переход не зависит от доступности координатора.
- **Claim до реализации.** Старт тикета — `python scripts/team/queue.py claim`; команда одним
  CAS-обновлением ветки `governance/queue` резервирует тикет и worktree. Push идёт без force:
  второй претендент или пауза получают отказ, состояние перечитывается. Реализация до
  успешной резервации недопустима. Merge не закрывает тикет отдельным PR: интегратор,
  выполнивший merge, сверяет `merged` и SHA в GitHub и выполняет
  `queue.py close --by <интегратор>` (`docs/team/QUEUE.md` §8).

## Non-negotiable rules

- **Именованные Git worktrees (решение владельца 2026-11-25, переход от двух
  деревьев к dependency-driven parallel development):**
  - `/home/ki/Project/Slavikai` — исходное дерево владельца, обычно `main`;
    Muse не переключает в нём ветки и не меняет файлы (read-only).
  - `/home/ki/Project/Slavikai-rebuild` — стрим A (Host Bridge), служебная ветка
    `muse/slavikai-rebuild`.
  - `/home/ki/Project/Slavikai-foundation` — стрим C (Foundation), служебная ветка
    `muse/slavikai-foundation`.
  - `/home/ki/Project/Slavikai-verification` — стрим D (Verification & Recovery),
    служебная ветка `muse/slavikai-verification`.
  - `/home/ki/Project/Slavikai-integration` — интеграция (стрим I), служебная ветка
    `buffy/integration`; создано решением Owner 2026-12-07 для Buffy: JIT rebase
    переданных PR-веток и fast-forward push. Продуктовый код здесь не меняется,
    активные ветки Muse не трогаются.
  - `/home/ki/Project/Slavikai-workspace` — стрим E (Workspace Executor),
    создаётся после refinement E04-T02; решение E04-T01 принято 2026-12-03.
- Все деревья принадлежат одному Git-репозиторию, имеют общую историю и
  отдельные HEAD/index/working files. Это не независимые копии и не backup:
  исходный baseline закреплён Git SHA.
- **Один активный implementation-тикет на worktree.** Два worktree никогда не
  работают на одной PR-ветке и не получают пересекающийся scope без согласования
  через очередь (`docs/team/queue.yaml`). Служебные ветки `muse/slavikai-*` — не PR-ветки; каждая PR-ветка
  создаётся от актуального `origin/main` в своём worktree.
- Новое дерево — только решением владельца (новый стрим), список выше — закрытый.
- Параллельные read-only subagents допустимы, но изменения исходного дерева
  владельца и рабочих деревьев Muse не смешиваются.
- Работа никогда не ведётся напрямую в `main`.
- Каждая задача выполняется в отдельной PR-ветке.
- На новой чистой PR-ветке до изменений: `make preflight`.
- Перед завершением: `make check`.
- После commit и push открыть PR. До merge обязательны успешный CI, независимое review текущего опубликованного HEAD и прочие требования GitHub и проекта. Порядок
  проверки Qodo, других reviewers и замечаний описан в `docs/workflow/dev_workflow.md`.
- После commit и push перед merge: `make git-check`.
- `main` сохраняет линейную историю: **только fast-forward**, без merge-коммитов. В исходном дереве допустим старый маршрут `git merge --ff-only` → `git push origin main`; **Muse и Buffy исходное дерево не трогают** и после всех gates выполняют явный `git push origin <pr-branch>:refs/heads/main` из своего разрешённого worktree (Git отклоняет non-fast-forward). Перед push обязательно `make git-check`, актуальный fetch, проверка `origin/main` как предка PR HEAD; при запрете push защитой ветки — STOP и вопрос владельцу, без обхода. Force-push в `main` запрещён всегда. `--force-with-lease` с проверкой ожидаемого remote SHA допустим только для PR-ветки, переданной на интеграцию (автор прекратил в ней работу, дерево чисто, передача зафиксирована в PR), и никогда — для активной ветки Muse.
- После подтверждённого merge Muse возвращается в служебную ветку `muse/slavikai-*` именно своего worktree и fast-forward синхронизирует её с `origin/main`, не переключая рабочее дерево на `main`.
- **Merge queue — централизованная, с just-in-time rebase (решение 2026-11-25).
  Массового rebase всех открытых PR после каждого merge НЕТ.**
  - Очередь, порядок и приоритеты ведёт Buffy в `docs/team/queue.yaml` и проекции
    `STATE.md`. Muse ведёт реализацию; штатный merge выполняет Muse или Buffy как
    единственный интегратор выбранного PR. DOT проверяет
    независимо готовность, evidence и простои; второй очереди у него нет, и он не
    является обязательным подтверждающим для каждого перехода.
  - В `main` вливается ровно один PR за раз, только fast-forward, только после
    зелёного CI и чистого независимого review именно того SHA, который
    вливается (инвариант из правила выше — без изменений).
  - Перед merge выбранного PR интегратор делает его just-in-time rebase на
    актуальный `origin/main` → `make check` → независимое re-review нового HEAD.
    Остальные открытые PR НЕ трогаются при каждом merge: они обновляются
    только при реальной зависимости, конфликте либо перед их собственной
    интеграцией.
  - Порядок merge — по актуальным зависимостям ROADMAP и очереди `queue.yaml`; порядок merge не является новой искусственной
    последовательностью всего roadmap. Hard dependencies, semantic dependencies
    и временные конфликты файлов различаются: временный конфликт не блокирует
    чужой стрим, а решается в merge queue.
  - Общие contracts между E03, E04 и E05 согласовываются до реализации
    зависимых компонентов (refinement-контракт до имплементации).
  - Refinement-конвейер идёт на несколько тикетов вперёд независимо от
    implementation (read-only работа, worktree не требует); пакеты готовит Buffy
    в `docs/refinement/<TICKET>.md`.
- **Runtime isolation: worktree — это не изоляция runtime (проверено пробой
  2026-11-25).**
  - Git branches — отдельные; working directories — отдельные; runtime sockets —
    отдельные (`XDG_RUNTIME_DIR` свой на worktree, socket dir демона
    `$XDG_RUNTIME_DIR/slavikai/` — свой на worktree).
  - Systemd scopes — общий user manager на весь UID; изоляция — только через
    уникальные имена unit (`slavikai-bridge-<uuid>.scope`) и orphan sweep строго
    в своём namespace (T06, PR #203).
  - Test databases — отдельные: `TaskRunStore`/`PreferencesStore` изолированы
    в `tmp_path` (conftest), `.run/task_runs.db` в тестах — только в tmp.
  - Runtime ports — без пересечения: все тестовые HTTP-серверы биндятся на
    порт 0 (эфемерный); фиксированных портов в тестах нет.
  - Build caches — отдельные: `.pytest_cache`, `.coverage`, `__pycache__`,
    `.ruff_cache`, `.mypy_cache` живут внутри каждого worktree.
  - Python venv — общий `/home/ki/Project/Slavikai/venv` (override
    `VENV_DIR=... PYTHON=.../bin/python`) только при отсутствии изменений
    requirements. `make check` его только читает. `pip install` / `make venv`
    в двух worktrees одновременно запрещён; перед первой параллельной проверкой
    venv один раз приводится в порядок последовательно.
  - Тестовые ресурсы — `tmp_path`/`tmp_path_factory` на каждый запуск; исключение:
    opt-in verifier E2E (`SLAVIK_RUN_QUALIFIED_VERIFIER_E2E=1`) использует
    фиксированный `~/.cache/slavikai-qualified-verifier-e2e` — при запуске
    задавать `SLAVIK_VERIFIER_E2E_STATE` свой на worktree.
  - `main` обновляется только через единую очередь интеграции (Muse или Buffy), см. выше.
  - **Чеклист перед первым параллельным `make check`:**
    1. Один последовательный `make venv` с override на общий venv (или сверка +
       `touch` маркеров `.installed` / `.installed-dev`) — иначе первый `make check`
       в новом worktree начнёт `pip install` в общий venv.
    2. `npm ci` в `ui/` каждого нового worktree.
    3. Отдельный `XDG_RUNTIME_DIR` на worktree для любого запуска демона/тестов
       (в т.ч. live-тестов).
    4. Конкурентные live bridge-тесты — только после мержа фикса P1 4687943835
       (T06) + namespaced probe scope: оба в PR #203 (main `658a638`, 2026-11-25).
    5. Opt-in verifier E2E — только с `SLAVIK_VERIFIER_E2E_STATE` свой на worktree.
- Независимые reviewer'ы равноправны: Codex Review, Gemini Code Assist и Greptile
  (решение Owner 2026-12-07, PR #230 comment 7470689254). Любой из них самостоятельно
  закрывает проектный гейт независимого review; иерархии «основной + резерв» нет и
  доказывать исчерпание квоты Codex не требуется. Достаточно одного полного PASS на
  точном опубликованном HEAD и актуальной базе при закрытых прежних блокирующих findings.
  Отдельный read-only Freebuff Agent остаётся допустимым резервом по
  [порядку review](docs/workflow/dev_workflow.md#ci-и-review).
  Self-review, неполный или неисполненный review, ошибка, отсутствие результата и
  устаревший SHA — не PASS. Не запускать несколько reviewer'ов без нового основания.
  Открытые решения архитектуры не закрываются переносом работы в другой поток.
- Ветки завершённых тикетов Muse пока сохраняются; удаление только по отдельному решению владельца. GitHub auto-merge и встроенную merge queue GitHub не включать.
- **Branch protection на `main` отсутствует** (проверено 2026-12-07: `GET /repos/.../branches/main/protection` → 404, rulesets пусто). Это известный риск: линейность истории и запрет force-push держатся процессом и evidence, а не платформой. Включение защиты — отдельное решение Owner; разработку оно не блокирует.
- Штатный merge уже разрешён Owner, если на точном актуальном HEAD пройдены
  все обязательные gates, включая CI, независимое review и `make git-check`,
  и нет блокеров. Новое разрешение или рутинное уведомление не требуется.
  Owner разрешил Buffy самостоятельно выполнять этот merge (решение 2026-12-07,
  issue #225 comment 7470134962); Muse сохраняет право интеграции.
- Buffy ведёт единую очередь и оперативные приоритеты в пределах ROADMAP, готовит
  пакеты и критерии приёмки, устраняет организационные блокеры, обеспечивает
  актуальность `queue.yaml`/`STATE.md`, выбирает независимого reviewer'а по scope и
  квоте (Codex/Gemini/Greptile, резерв — Freebuff) и выполняет интеграцию PR после
  всех gates. Код и контракты
  Buffy не меняет, архитектуру не решает, DONE как решение не присваивает:
  DONE — факт merge с evidence, который фиксирует выполнивший merge.
- DOT следит за непрерывностью и проверяет evidence независимо, включая работу Buffy;
  аудит не является merge gate.
- ChatGPT (Technical Director) решает технические развилки в рамках мандата; Owner
  сохраняет продукт, фундаментальную архитектуру, изменения security
  boundaries/gates, новые права и интерактивные owner-live прогоны.
- В рамках утверждённого плана Muse начинает следующий тикет со статусом `ready`
  без ожидания Owner, Buffy, DOT или ACK, когда свободен подходящий разрешённый
  worktree. Режим `paused` в `queue.yaml` имеет приоритет; снять его вправе только Owner.
- Детальный порядок и безопасное обращение с существующими worktrees:
  `docs/workflow/dev_workflow.md`.

## Принципы разработки

- Сохранять продуктовую цель, проверенное поведение и инварианты. Предпочитать
  связную замену, когда её преимущества подтверждены. Инженерные критерии —
  в [DevRules.md](docs/agent/DevRules.md#принятие-инженерных-решений).
- Владелец задаёт архитектурный замысел и утверждает значимые изменения. Обсуждение
  идеи, принятие решения и поручение на реализацию — отдельные шаги.
- Сначала устойчивость и проверка реальных пользовательских сценариев. Для согласованной перестройки актуальный source of truth — [ROADMAP.md](ROADMAP.md) (объём) и [queue.yaml](https://github.com/Phonezzzz/Slavikai/blob/governance/queue/docs/team/queue.yaml) с проекцией [STATE.md](STATE.md) (очередь и режим); [исторический roadmap](docs/architecture/roadmap/master-roadmap.md) не должен переписывать решения владельца.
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

1. Прочитать `ROADMAP.md`, `docs/team/queue.yaml`, `STATE.md` и соглашение; взять
тикет со статусом `ready` в порядке приоритета (Buffy подтверждает порядок, Muse —
техническую приемлемость). Использовать только разрешённый worktree своего стрима
(см. список выше), проверить `git worktree list`, fetch актуального `origin/main`.
Исходное `/home/ki/Project/Slavikai` остаётся деревом владельца. Незавершённый PR
продолжать в его рабочей ветке и его worktree.
2. `git switch -c pr-<id>-<name> origin/main`; `make preflight`.
3. **Claim до кода** по `docs/team/QUEUE.md` §5: `queue.py claim` одним CAS-обновлением
   ветки `governance/queue` резервирует тикет и worktree. Отказ (non-fast-forward, пауза,
   занятый слот) — работа не начинается, состояние перечитывается.
4. Реализация + targeted tests; `make check`; `git push -u origin HEAD`; открыть PR.
5. Проверить обязательный CI, независимое review текущего HEAD и остальные
   требования по `docs/workflow/dev_workflow.md`. Исправить подтверждённые замечания,
   после push повторить применимые проверки и review.
6. Перед merge: fetch; если `origin/main` продвинулся — JIT rebase PR-ветки
   (интегратор; `--force-with-lease` с проверкой ожидаемого remote SHA), повторить
   `make check`, push и необходимые review/checks.
7. `make git-check`.
8. После всех gates выполнить обычный ручной fast-forward по `dev_workflow.md`.
   Если remote HEAD изменился или защита ветки не позволяет merge, остановить
   интеграцию этого PR без обходов.
9. Подтвердить точный remote SHA и статус PR `merged`, выполнить `queue.py close --by <интегратор>`
   с проверкой GitHub; очередь закрывает принятый объём без отдельного close PR.
   Синхронизировать служебную ветку именно своего worktree, не удалять PR-ветку.
   После снятия паузы сразу брать следующий `ready` в свободном worktree; при блокере
   продолжать независимую работу.

## Code Review Rules

Правила одинаково применяются ко всем независимым reviewer'ам: Codex Review, Gemini Code Assist, Greptile и резервному Freebuff Agent. Reviewer проводит независимую оценку PR; review не даёт разрешения менять код, создавать commits или выполнять merge.

- Проверяй PR относительно его фактической base branch, учитывая затронутые reachable execution paths, а не только изменённые строки.
- Сопоставляй реализацию с применимыми canonical contracts, `docs/runtime_contract_claims.json` и существующими runtime-механизмами. PR description и успешный CI сами по себе не доказывают архитектурную корректность.
- Ищи конкретные регрессии correctness и security в изменяемом контуре: authorization, principal/session isolation, approvals, sandbox, state ownership, concurrency, persistence, budgets, errors и unknown outcomes — только где релевантно.
- Проверяй отсутствие обходов typed interfaces, `ToolGateway`, policy enforcement и verifier, а также новых duplicate/legacy execution paths и silent fallbacks.
- Проверяй, покрывают ли тесты реально изменённый механизм и значимые failure paths, а не только ожидаемый итоговый эффект.
- Отличай дефекты, внесённые этим PR, от существующих проблем. Не выдавай unrelated legacy debt за blocker этого PR; существенные обнаруженные риски вне scope отмечай отдельно.
- Для каждого actionable finding указывай файл и строку, воспроизводимое условие или конкретный путь отказа, ожидаемое и фактическое поведение, затронутый контракт и серьёзность. Не выдвигай гипотезу как подтверждённый дефект.
- Не требуй рефакторинга, форматирования или дополнительных abstractions без доказанного влияния на корректность. Если замечаний нет, сообщи об этом, указав границы выполненной проверки.
