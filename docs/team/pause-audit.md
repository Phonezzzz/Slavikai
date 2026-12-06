# Сверка промптов, Goals и расписаний под паузой

> **Исторический артефакт (2026-12-06).** Отражает состояние до решения Owner 2026-12-07
> (#225 comment 7470134962), которым Buffy получила интеграцию PR. Действующие правила —
> `AGENTS.md`, `docs/team/TEAM.md`, `docs/workflow/dev_workflow.md`, `docs/team/prompts/buffy.md`.

Read-only сверка артефактов с моделью «очередь в отдельной ветке / claim CAS / close без
close PR». Выполнена под объявленной паузой: запись очереди в этом состоянии отклоняется
(`queue.py`), чтение и проверка доступны. Сам resume не выполнялся.

Воспроизведение:

```bash
python scripts/team/queue_audit.py        # вердикты по артефактам, exit 0 при согласии
python scripts/team/queue_stand.py --base <#219> --head <#220>
```

## 1. Вердикты

| Артефакт | Механизм очереди | Роль Buffy | Расхождения |
|---|---|---|---|
| `docs/team/prompts/buffy.md` | согласован | согласован | роль PM/BA и CAS-запись очереди подтверждены Owner 2026-12-06 |
| `docs/team/goals.md` | согласован | согласован | цель задаёт направление и не выдаёт полномочий; полномочия — в prompt и `TEAM.md` |
| `docs/team/schedules.md` | согласован | согласован | формулировка `revision +1` исправлена; добавлено поведение под паузой |

Механизм очереди:

- `prompts/buffy.md` ссылается на ветку `governance/queue`, CAS-commit поверх прочитанного
  commit и `queue.py show`; close PR не упоминается.
- `goals.md` требует CAS-claim и закрытие «по факту GitHub»; `claim-ref` и close PR
  отсутствуют.
- `schedules.md` после правки: событие `[BUFFY]` даёт CAS-правку в `governance/queue`,
  §4 фиксирует, что под паузой `claim`/`review`/`release`/`close` отклоняются, а
  `show`/`check` и эта сверка работают.

## 2. Решение Owner о роли Buffy

Вопрос «read-only Ticket Refinement Specialist или PM/BA с записью очереди» был открыт в
предыдущей редакции этого файла. Owner закрыл его 2026-12-06:

- целевая роль Buffy — PM/BA с правом обновления оперативной очереди через согласованный
  CAS-механизм; прежние read-only ограничения заменяются при утверждении и активации
  модели;
- резервный независимый Freebuff Review при исчерпании квоты Codex подтверждён, включая
  PR #219; обязательный чистый review актуального HEAD и остальные gates не отменяются;
- подготовка и интеграция governance PR #219 и #220 разрешены после прохождения всех
  обязательных gates; основная разработка остаётся на паузе.

Записанные следствия в репозитории:

- `AGENTS.md` (раздел «Команда и полномочия») — Buffy ведёт очередь, код/контракты/merge
  не её полномочия;
- `docs/team/TEAM.md` §2–§4 — та же роль, единственный источник очереди, CAS-claim;
- `docs/team/prompts/buffy.md` — «Полномочия»/«Запреты» уже соответствуют решению, правки
  роли не требуются;
- `docs/team/goals.md` — заголовок «Buffy — PM / BA» соответствует решению.

Границы, которые решение не меняет: код и контракты Buffy не меняет, merge не выполняет,
DONE не присваивает, собственную работу независимо не аудирует. Повторное открытие
вопроса о роли требует нового решения Owner.

## 3. Текст распоряжения Owner на resume

Публикуется Owner в GitHub (issue/comment), author должен совпадать с owner репозитория,
тело содержит маркер `[QUEUE-RESUME]`. Это отдельное распоряжение после сверки; в рамках
этой работы resume не выполнялся.

```text
[QUEUE-RESUME] Очередь SlavikAI возобновляется в mode: active после сверки промптов,
Goals и расписаний под паузой.

Подтверждаю:
- queue.yaml остаётся только на ветке governance/queue; зависимости — один список depends_on;
- claim/review/release/close идут только CAS-записью поверх прочитанного commit,
  под паузой запись отклоняется; close PR не создаётся;
- сверка артефактов зафиксирована в docs/team/pause-audit.md;
- роль Buffy: PM/BA с записью очереди через CAS (решение Owner 2026-12-06);
  prompt, Goals, TEAM и AGENTS согласованы;
- гейты implementation PR не менялись.

Разрешаю снять паузу командой:
python scripts/team/queue.py mode --resume --order <URL этого распоряжения>
```

Пока отдельного распоряжения с маркером `[QUEUE-RESUME]` нет, режим остаётся `paused`:
эта сверка не является resume и не меняет `queue.yaml`.

## 4. Организационная сверка #225 и handoff для DOT (2026-12-06)

Раздел ведёт Buffy в пределах роли PM/BA: сверка фактов, пакеты, подготовленный набор изменений
очереди. Он **не** является resume, не меняет `queue.yaml`, не присваивает `done` и не заменяет
независимый аудит DOT.

### 4.1 Runtime-readback (фактические значения)

| Что | Значение | Как получено |
|---|---|---|
| `origin/main` | `fcae4b0fb1c3de7eaff2c4c5ed90043e161f1e87` («style: ruff format test_team_queue.py») | `git fetch --prune` + `git rev-parse`/`git ls-remote` |
| Очередь | `b59827f669a3c2a6fd1aaf2e6919c880b668ee42`, revision 7, `mode: paused`, reason «Governance/runtime synchronization audit», `mode_order` = issue #225 | `git show origin/governance/queue:docs/team/queue.yaml`, `queue.py show` |
| Активная работа / ready | 0 claim, 0 `ready`, 1 блокер (E03-T10) | `queue.py show` |
| Открытые PR | #213 (E03-T10, blocked), #222, #223, #224, dependabot #168–#179 | `gh pr list` |
| CI docs-PR | `quality` SUCCESS на всех трёх | `gh pr view --json statusCheckRollup` |
| Независимое review | отсутствует (`reviewDecision` пуст) | `gh pr view` |
| Worktrees | 14 деревьев, включая `Slavikai-workspace` (поток E) и `Slavikai-rebuild` (поток A) | `git worktree list` |
| `docs/audit/` | каталога нет: отчёта DOT по #225 не существует | `git ls-tree origin/main docs/audit` |

Инструкции загружены из актуального `origin/main` (рабочее дерево было ровно на `fcae4b0`, чистое):
`AGENTS.md`, `docs/team/prompts/buffy.md`, `docs/team/TEAM.md`, `docs/team/QUEUE.md`,
`docs/team/queue.yaml` (ветка `governance/queue`), `ROADMAP.md`, `docs/team/rollout.md`,
`docs/team/pause-audit.md`.

### 4.2 Что опубликовано в этом ходе

| PR | HEAD | Содержание |
|---|---|---|
| #222 | `2404e9969272ed977abf5ad211947d5cc7b65c89` | полный E04-T02 (разделы 1–14, контрактный срез S1–S6), E04-T03 с записанными решениями, исправленная таблица фаз `rollout.md` |
| #223 | `b182075a7921ee00a8cee48e0f01b305c7c874b7` | E04-T04 и E04-T05: раздел «Решения TD, применимые к тикету» и честный перечень нерешённых вопросов |
| #224 | `530f1a344fbca16e46b5c50778193048b4fbf356` | GOV-QUEUE-01: снята легализация rev 5→6 задним числом, обновлены факты и якоря строк |
| ветка `buffy/refinement-e03-t11-e05-t04` | см. GitHub | новые пакеты E03-T11 и E05-T04, этот раздел |

В #222 `docs/team/*` приведены к версии `main`: их прежнее содержимое уже влито через #219/#220, и
без этого PR не мог быть влит без add/add-конфликтов. Уникальное содержимое (пакеты E04) сохранено.

### 4.3 Зафиксированные решения TD

| ID | Решение | Где записано |
|---|---|---|
| `DEC-E04-T02-Q1-001` | canonical backend — managed workspace; `WorkspaceBinding` доверенный; единый файловый backend; fail-closed без binding | E04-T02 §8, E04-T03 §8, E04-T04/T05 §12.1 |
| `DEC-E04-T03-Q2-001` | `process_id` уникален на запуск; один контейнер на запуск; PID/start ticks/cgroup — дополнительные доказательства identity | E04-T03 §12 Q2, E04-T04/T05 §12.1 |
| `DEC-E05-T03-D1-001` | неподтверждённый эффект — `UNVERIFIED`; `BLOCKED` только при реальной необходимости внешнего действия | E05-T04 §8, без изменения статуса E05-T03 |

Решения записаны со ссылкой на источник (распоряжение Owner на аудит #225). Вопросы, по которым
решения нет (кэш health, `enabled` vs гейт, место реестра, контракт `poll`/`log`, retention RunState,
механизм OS-level FS-изоляции), оставлены открытыми — выдавать рекомендацию за решение нельзя.

### 4.4 Результаты штатного валидатора (фактические)

```text
$ python scripts/team/queue.py check --root <repo>                  # queue: OK (b59827f…)  EXIT=0
$ python scripts/team/queue.py check --root <repo> --since-previous # queue: OK (b59827f…)  EXIT=0
$ python scripts/team/queue.py check --root <repo> --previous f202967
ERROR: revision: ожидалось 6 …, получено 7; ticket MERGESTORM-212: переход blocked -> done недопустим;
       ticket E05-T03: переход in_review -> needs_refinement недопустим                     EXIT=1
$ git merge-base origin/main origin/governance/queue                                     EXIT=1 (orphan)
```

Отсюда два вывода, которые обязаны попасть в аудит DOT:

1. `make queue-check` на текущем head **зелёный**; утверждение прежнего GOV-пакета о красном
   `queue-check` было верным только для пары 5 → 6 и исправлено.
2. Опубликованная ревизия 5 → 6 не проходит проверку переходов и остаётся таковой: это факт с
   записанной причиной обхода, а не то, что нужно «починить» расширением таблицы.

### 4.5 Подготовленный набор изменений очереди (НЕ применён)

Ни одна строка ниже не записана: под `mode: paused` `queue.py` отклоняет запись, а статусы, claims и
`mode` в этом ходе не меняются. Набор — вход для первой штатной CAS-записи после `[QUEUE-RESUME]`.

| # | Тикет | Изменение | Основание |
|---|---|---|---|
| 1 | E04-T02 | `blocker: null`; `note` → «пакет полон (S1–S6), Q1 решён `DEC-E04-T02-Q1-001`; старт упирается только в worktree`» | решение TD записано, пакет полон |
| 2 | E04-T03 | `blocker` сузить до worktree (убрать «решение TD по Q2»); `depends_on: [E04-T02]` | `DEC-E04-T03-Q2-001`; T03 зависит от среза T02 |
| 3 | E04-T04 | `note` → «пакет полон; открыты Q1, Q4–Q8 (решения TD нет)» | PR #223 |
| 4 | E04-T05 | `note` → «пакет полон; identity решена; открыты Q2–Q6» | PR #223 |
| 5 | E03-T11 | `refinement: docs/refinement/E03-T11.md`; `depends_on: [E03-T10]`; `blocker` = «E03-T10 blocked + worktree Slavikai-rebuild занят» | новый пакет, `ROADMAP.md` шаг 7 |
| 6 | E05-T04 | `refinement: docs/refinement/E05-T04.md`; `depends_on: []` (вместо жёсткой связи с E05-T03) | `ROADMAP.md` шаг 4; D1 не блокирует хранение |
| 7 | E05-T03 | `blocker.reason` сузить: D1 = `UNVERIFIED` (решение записано), остаются нереализованные срезы | `DEC-E05-T03-D1-001` |
| 8 | все | `updated_by: buffy`, новый `updated_at`, `revision: 7 → 8` | CAS-правило `QUEUE.md` §6 |

`ready` в наборе нет ни у одного тикета: у E04-тикетов отсутствует свободный worktree потока E в
`git worktree list`, у E03-T11 открыт `depends_on`, у E05-T04 остаются открытые вопросы TD.
Присвоение `ready` — отдельное решение после `[QUEUE-RESUME]`, когда условия выполнены.

### 4.6 Оставшиеся блокеры и условия resume

| Блокер | Владелец | Проверяемое условие снятия |
|---|---|---|
| DOT не опубликовал независимый отчёт по #225 | DOT | docs-only PR в `docs/audit/<date>-<slug>.md`, сверяющий claim/close/mode и эти факты |
| Независимого review нет ни на одном docs-PR | Codex Review / Freebuff Review | review точного HEAD каждого PR; зелёный CI его не заменяет |
| E03-T10 `blocked` (PR #213) | owner | независимый review на HEAD `b0be1f8` + закрытие A14/PD-002 |
| E04-тикеты ждут worktree потока E | owner | `Slavikai-workspace` появляется в `git worktree list` |
| Режим `paused` | owner | распоряжение с маркером `[QUEUE-RESUME]` (issue/comment), затем `queue.py mode --resume --order <url>` |

**Условия resume, сформулированные проверяемо:** (1) отчёт DOT опубликован и не содержит открытых
findings по claim/close/mode; (2) на точном HEAD каждого docs-PR есть независимое review; (3) после
этого — распоряжение Owner с `[QUEUE-RESUME]`, CAS-переход `revision 7 → 8` в `mode: active`.
До выполнения всех трёх новые implementation-старты запрещены.

### 4.7 Что не проверено

Runtime продуктового кода не запускался: ни сервер, ни тесты, ни podman, ни host bridge; все выводы
пакетов — статические, по коду на `fcae4b0`. `make check` локально не запускался (изменения только
docs; CI запускает его на PR). Полнота `docs/audit/` подтверждена только отсутствием каталога в
`origin/main`. Независимость выводов DOT не подменяется этим разделом.
