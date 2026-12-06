# GOV-QUEUE-01 — переходы очереди, которые `queue.py` не может записать штатно

**Baseline:** `fcae4b0fb1c3de7eaff2c4c5ed90043e161f1e87` (`origin/main`, `git fetch` 2026-12-06).
**Сверка с прежним baseline:** `4b6dff0` → `fcae4b0` меняет `scripts/team/queue.py` (`5ed9a46`:
`DEFAULT_RESUME_REQUIRES`, +3 строки), `tests/test_team_queue.py` и `tests/test_run_outcome.py`.
Номера строк ниже перепроверены на `fcae4b0`.
Ветка `governance/queue` (`b59827f`, ревизия 7, `mode: paused`) — **orphan**: `git merge-base
origin/main origin/governance/queue` возвращает exit 1, общей истории нет; в дереве ровно два файла
(`docs/team/queue.yaml`, `STATE.md`).
**Поток / worktree:** не назначен; запись очереди — только на `governance/queue` через `queue.py`.
**Зависимости:** нет.
**Утверждённый reconcile-merge.** История ветки очереди приводится в связь с `main` отдельным
reconcile-merge, а не переписыванием опубликованных ревизий. Переход ревизии 5 → 6 (`blocked -> done`,
`in_review -> needs_refinement`) задним числом **не легализуется**: он остаётся фактом опубликованной
истории с записанной причиной обхода. Источник — распоряжение Owner на аудит #225 (2026-12-06);
механизм уточняется до реализации (§12 Q7).
**Статус пакета:** `needs_refinement` — открытые вопросы §12 (Q1–Q3, Q7). Статус тикета в этом ходе не
меняется: `mode: paused` (#225). Идентификатор `GOV-QUEUE-01` остаётся предложением — в `queue.yaml`
такого тикета нет.

## 1. Цель и фактическое состояние

Нужно, чтобы штатная команда `queue.py` могла записать те переходы статуса, которые реально
происходят в проекте, без ручного CAS поверх ветки.

Фактически два таких перехода уже были записаны ручным CAS (ревизия 5 → 6):

- `MERGESTORM-212`: `blocked -> done`;
- `E05-T03`: `in_review -> needs_refinement`.

Проверка: `git diff f202967 befccda -- docs/team/queue.yaml` меняет ровно `revision: 5 -> 6`
(`queue.yaml:2`) и два блока статуса (`queue.yaml:66,70` и `queue.yaml:89,93`). Commit — `befccda`,
сообщение фиксирует и сам обход.

`scripts/team/queue.py:54-62` — таблица `ALLOWED_TRANSITIONS`:

```python
"in_review": frozenset({"done", "in_progress", "blocked"}),
"blocked": frozenset({"ready", "in_progress", "needs_refinement", "paused"}),
```

`blocked -> done` и `in_review -> needs_refinement` в ней отсутствуют. Валидатор
`validate_transitions` проверяет переход именно по этой таблице
(`scripts/team/queue.py:452-457`, проверка на `:454`).

Текущее следствие перепроверено запуском 2026-12-06 на `fcae4b0` с `origin/governance/queue` =
`b59827f` (ревизия 7):

```text
$ python scripts/team/queue.py check --root <repo>
queue: OK (b59827f669a3c2a6fd1aaf2e6919c880b668ee42)          EXIT=0
$ python scripts/team/queue.py check --root <repo> --since-previous
queue: OK (b59827f669a3c2a6fd1aaf2e6919c880b668ee42)          EXIT=0
$ python scripts/team/queue.py check --root <repo> --previous f202967
ERROR: revision: ожидалось 6 (предыдущая + 1), получено 7; ...
       ticket MERGESTORM-212: переход blocked -> done недопустим;
       ticket E05-T03: переход in_review -> needs_refinement недопустим      EXIT=1
```

Отсюда три проверяемых факта, и прежняя редакция пакета утверждала неверно:

1. `make queue-check` (`Makefile:223-228`, тот же вызов с `--since-previous`) на текущем head
   **зелёный**: сравнивается только последняя пара (ревизии 6 → 7, смена `mode`, ребро разрешено), а
   исторический обход в проверку не попадает.
2. Опубликованная пара 5 → 6 по-прежнему **не проходит** проверку переходов, но воспроизводится только
   явной ссылкой на `f202967`; вместе с ней всплывает ошибка ревизии, потому что head уже 7.
3. Утверждение «`make queue-check` красный на текущем `main`» **ложно** и из пакета убрано. Реальный
   риск другой: первый же штатный `close`/`release`, которому нужно запрещённое ребро, снова упрётся
   в отказ — уже вперёд, а не задним числом.

## 2. Проверенные touchpoints

Все пути — от корня repo. Номера строк сняты по `origin/main` = `fcae4b0`; авторитетные якоря:

`ALLOWED_TRANSITIONS:57-65`, `validate:272`, `validate_transitions:406`, проверка перехода `:459`,
`claim_plan:768`, `release_plan:857`, `review_plan:905`, `parse_scope:948`, `close_plan:955`,
`set_mode_plan:1098`, `DEFAULT_RESUME_REQUIRES:53`, `cas_write:644`, `make queue-check` `Makefile:223-228`.
Строки в таблице ниже, указанные по `4b6dff0`, смещены на +3 ниже `:50`; ориентируйтесь на якоря.

| Файл и строки | Что там |
|---|---|
| `scripts/team/queue.py:39-47` | `STATUSES` — закрытый список статусов |
| `scripts/team/queue.py:48` | `ACTIVE = ("in_progress", "in_review")` |
| `scripts/team/queue.py:54-62` | `ALLOWED_TRANSITIONS` — единственная таблица переходов |
| `scripts/team/queue.py:57` | строка `in_review -> {done, in_progress, blocked}` |
| `scripts/team/queue.py:59` | строка `blocked -> {ready, in_progress, needs_refinement, paused}` |
| `scripts/team/queue.py:269-379` | `validate` — инварианты статусов и полей |
| `scripts/team/queue.py:327-333` | `blocked` требует `blocker`, не держит `claim` |
| `scripts/team/queue.py:334-335` | `needs_refinement` требует `note` или `blocker` |
| `scripts/team/queue.py:336-351` | `ready` требует `refinement` и файл пакета, без `blocker`/`claim` |
| `scripts/team/queue.py:352-363` | `done` требует `pr`, `merged_sha`, `evidence`, пустой `claim` |
| `scripts/team/queue.py:364-378` | `in_progress`/`in_review` требуют `worktree`, `branch`, `claim`; `in_review` — ещё и `pr` |
| `scripts/team/queue.py:403-465` | `validate_transitions` |
| `scripts/team/queue.py:440-441` | тикеты нельзя удалять |
| `scripts/team/queue.py:452-457` | проверка перехода по `ALLOWED_TRANSITIONS` |
| `scripts/team/queue.py:458-462` | вход в ACTIVE требует `claim` |
| `scripts/team/queue.py:463-464` | `done` требует `merged_sha` |
| `scripts/team/queue.py:555-562` | `state_document` — проекция `STATE.md` |
| `scripts/team/queue.py:641-671` | `cas_write` — commit-tree поверх прочитанного commit + push без force |
| `scripts/team/queue.py:673-700` | `dump_queue` — стабильная сериализация `queue.yaml` |
| `scripts/team/queue.py:759-762` | `_require_active` — под паузой любая запись отклоняется |
| `scripts/team/queue.py:765-852` | `claim_plan`; ограничение `:785` — только из `ready` |
| `scripts/team/queue.py:854-900` | `release_plan`; `:864` — только `ready/paused/needs_refinement` |
| `scripts/team/queue.py:902-943` | `review_plan`; `:916` — только из `in_progress` |
| `scripts/team/queue.py:945-950` | `parse_scope` — маркер `queue-scope` в теле PR |
| `scripts/team/queue.py:952-1010` | `close_plan`; `:968` — только из `in_review` |
| `scripts/team/queue.py:1170` | `choices=(...)` — `show, check, claim, review, release, close, mode, init` |
| `scripts/team/queue.py:1226-1237` | обработка `check`, включая `--since-previous` |
| `scripts/team/queue.py:1270-1283` | dispatch `review` |
| `scripts/team/queue.py:1285-1298` | dispatch `release` |
| `scripts/team/queue.py:1300-1320` | dispatch `close` |
| `scripts/team/queue.py:1321-…` | dispatch `mode` |
| `docs/team/QUEUE.md:88-94` | §4 — один канонический список `depends_on` |
| `docs/team/QUEUE.md:95-123` | §5 — claim и порядок записи |
| `docs/team/QUEUE.md:124-137` | §6 — CAS и не-fast-forward = отказ |
| `docs/team/QUEUE.md:138-158` | §7 — пауза и resume |
| `docs/team/QUEUE.md:159-178` | §8 — закрытие после merge, срезы и `queue-scope` |
| `docs/team/QUEUE.md:179-186` | §9 — где и когда проверяются переходы |
| `docs/team/QUEUE.md:193-202` | §11 — что запрещено |
| `docs/team/QUEUE.md:203-208` | §12 — откат |
| `Makefile:222-228` | `make queue-check` — `check --since-previous` |
| `tests/test_team_queue.py:148-163` | `done` требует merge SHA и evidence |
| `tests/test_team_queue.py:172-181` | ревизия +1 только при изменении очереди |
| `tests/test_team_queue.py:408-445` | пауза между чтением и записью отклоняет запись |
| `tests/test_team_queue.py:479,500` | `check --since-previous` на стенде |
| `tests/test_team_queue.py:505-597` | `close` по факту GitHub, полный и частичный срез |
| `tests/test_team_queue.py:648-…` | под паузой каждая запись отклоняется |
| `docs/team/queue.yaml` (ветка `governance/queue`, `befccda`) | `revision: 6`; `:66-70` `MERGESTORM-212`; `:89-93` `E05-T03`; `:115` запись о ручном CAS |

Чем проверено: `git show origin/main:<path>`, `grep -n` по каждому файлу, `git diff f202967 befccda`,
`git log -1 befccda` и фактический запуск `queue.py check --since-previous`.

## 3. Execution paths

Запись очереди в коде одна:

```text
main() -> fetch_queue(origin, refs/heads/governance/queue) -> <plan>(...) -> copy + validate()
      -> validate_transitions(previous, new_data) -> cas_write()
      -> _write_tree() -> git commit-tree -p <прочитанный commit> -> git push (без force)
      -> _read_after_write() / ls-remote сверка tip
```

Планы: `claim_plan` (`:765`), `review_plan` (`:902`), `release_plan` (`:854`), `close_plan` (`:952`),
`set_mode_plan` и `init`. Каждый план сам вызывает `validate_transitions`, поэтому таблица проверяется
дважды: внутри плана и в `commit_queue` через `cas_write` (`:641-671`).

Второй путь чтения/записи — стенд `scripts/team/queue_stand.py`: он поднимает временный bare-origin и
вызывает тот же CLI (`queue_stand.py:46-70`, `claim` на `:73-93`), то есть стенд проверяет ровно тот
исполняемый механизм, а не его копию. Третий путь — `make queue-check` (`Makefile:224-228`), тоже CLI.

Legacy/fallback-путей записи нет: прямой правки `queue.yaml` в `main` не существует, а `git push`
делается только из `cas_write`.

## 4. Контракты и invariants

Что обязано сохраниться при любом расширении таблицы:

1. **Таблица — единственная проверка перехода.** Расширять `ALLOWED_TRANSITIONS` (`:54-62`) и больше
   ничего: `validate_transitions` не должен получать второй список допустимых переходов, а `close_plan`
   и `release_plan` — свои локальные списки статусов вместо таблицы.
2. **CAS не меняется.** `cas_write` (`:641-671`) остаётся commit-tree поверх прочитанного commit и push
   без force; non-fast-forward — отказ, не перезапись; после push сверяется tip.
3. **Ревизия +1 на каждое изменение очереди** (`:403-435`, `:450-451`): расширение таблицы не даёт
   права писать без `revision + 1` и без нового `updated_at`.
4. **Инварианты `validate` остаются.** Расширение переходов не ослабляет требования полей: `done`
   по-прежнему требует `pr`, `merged_sha` и `evidence` (`:352-363`); `ready` — `refinement` и файл
   пакета (`:336-351`); `blocked` — `blocker` (`:327-333`); ACTIVE — `claim` (`:364-378`,
   `:458-462`).
5. **Дедупликация проверки.** `closed_plan`/`done` не должны обходить `parse_scope` (`:945-950`) и
   частичный срез (`docs/team/QUEUE.md:159-178`).
6. **Пауза.** Под `mode: paused` каждая запись отклоняется `_require_active` (`:759-762`,
   `docs/team/QUEUE.md:138-158`); новое правило переходов не открывает обход паузы.
7. **Опубликованная история не легализуется задним числом.** Ревизия 5 → 6 остаётся фактом с
   записанной причиной обхода, и расширение таблицы не может обосновываться тем, что «прошлое должно
   пройти проверку». Проверяемое требование обратное: после reconcile `check --since-previous` зелёный
   на новой паре, а историческая пара 5 → 6 остаётся воспроизводимо красной (проверка «прошлое зелёное»
   в acceptance не входит).
8. **Тикеты не удаляются** (`:440-441`); расширение переходов не вводит удаление как «откат».

Проверено: пункты 1-6 следуют из чтения перечисленных строк; пункт 7 подтверждён фактическим
exit 1 на паре 5 → 6.

## 5. State ownership и границы

- Владелец состояния — `docs/team/queue.yaml` на `governance/queue`; `STATE.md` там же — проекция
  (`queue.py:555-562`, `docs/team/QUEUE.md:3-32`). Расширение таблицы не создаёт второго источника
  истины и не пишет очередь в `main`.
- `ALLOWED_TRANSITIONS` — статическая модель жизненного цикла в коде `main`, не состояние. Её правка —
  обычный PR в `main`, а не запись очереди; ревизия очереди от неё не меняется.
- Кто владеет переходом: `claim` — исполнитель, который резервирует (`muse`/`dot`/`td` из `WRITERS`,
  `:49`); `review` и `release` — исполнитель; `close` — факт merge из GitHub, а не роль в
  `updated_by` (`docs/team/QUEUE.md:187-192`).
- Scope: правила переходов — общая модель для всех тикетов и principal'ов; ни таблица, ни планы не
  содержат состояния конкретного principal'а, сессии или run.
- Isolation: расширение таблицы не должно давать одному исполнителю права закрывать чужой тикет: `close`
  по-прежнему требует факта GitHub (`:952-990`).
- Освобождение слота устроено несимметрично: `release` обнуляет `claim`, `worktree`, `branch`, `pr`
  (`:881-893`), а `close` обнуляет только `claim` и `blocker` (`:1002-1012`), оставляя `worktree` и
  `branch` заполненными. Слот считается свободным потому, что `validate` занимает его только для
  `ACTIVE`-тикетов (`:364-378`). Это существующее поведение; расширение переходов его не меняет и не
  должно на него опираться.

## 6. Failure paths

- **Неизвестная пара.** Переход, которого нет в таблице, — `QueueError`, exit 1, сообщение
  `ticket <id>: переход <old> -> <new> недопустим` (`:455-457`). Именно это сейчас и происходит.
- **Non-fast-forward.** `cas_write` поднимает `QueueConflict`, exit 2 (`:657-664`, `_error_code`).
  Расширение таблицы не должно превращать конфликт в retry/перезапись.
- **Tip не совпал после push.** `QueueConflict` «после push указывает не на …» (`:666-671`).
- **Пауза.** `_require_active` — `QueueError`, exit 1, ветка не меняется (`:759-762`).
- **Неизвестная цель отказа.** Если расширять таблицу так, что переход станет допустимым, но не будет
  отдельного плана, состояние можно записать мимо `claim`/`review`/`close`. Поэтому правило перехода
  и план перехода должны оставаться парой: таблица только разрешает, план выполняет и заполняет поля.
- **Частичный успех.** `close` при неполном срезе поднимает `PartialScope`, exit 3 (`:987-990`).
  Расширение переходов не должно превращать частичный срез в полное закрытие.

## 7. Scope и non-goals

В scope: привести `ALLOWED_TRANSITIONS` (`:54-62`) к реальному жизненному циклу и записать это в
`docs/team/QUEUE.md` §9 рядом с таблицей, чтобы обход больше не был нужен.

Вне scope:

- ручная правка уже опубликованной ревизии 6 — она остаётся фактом; исправление делается вперёд,
  новой ревизией;
- пауза, resume, claim, close-семантика и CAS (`:641-671`);
- правила срезов (`parse_scope`, §8 QUEUE.md);
- права и роли (`WRITERS`, Owner-распоряжения);
- новые подкоманды `add`/`edit` — они вынесены в §12 как отдельный контракт, а не в этот scope;
- переписывание `STATE.md`/`ROADMAP.md`.

## 8. Зависимости и prerequisite decisions

- Нет тикетов-зависимостей: `queue.py` и `QUEUE.md` в `main` — самодостаточный механизм.
- **Нужно решение TD до реализации:** какие переходы разрешать, а какие оставить отказом. Расширение
  таблицы — правка политики, поэтому список не должен выбираться исполнителем по удобству (§12, Q2).
- **Нужно решение TD:** нужна ли подкоманда точечной правки полей и добавления тикета (§12, Q3-Q4).
- **Нужно решение DOT:** идентификатор и epic этого пакета (§12, Q1).
- Baseline `4b6dff0` фиксирован; при старте работы — сверить `origin/main` и перепроверить номера
  строк, если `queue.py` ушёл вперёд.

## 9. Acceptance criteria

Positive:

1. `make queue-check` (`Makefile:223-228`) зелёный на актуальном head ветки очереди после reconcile —
   без «OK с пропуском» и без ручного CAS.
2. Историческая пара 5 → 6 (`f202967` → `befccda`) **не** обязана быть зелёной: она остаётся
   воспроизводимо красной как зафиксированный факт обхода. Требование «сделать её зелёной» исключено из
   acceptance — это и есть легализация задним числом.
3. Штатный `close` доводит `blocked`-тикет, у которого PR влит, до `done` с `pr`, `merged_sha`,
   `evidence` и освобождённым `claim` — без ручного CAS.
4. Штатный `release` (или другой план) доводит `in_review` до `needs_refinement` с `note`/`blocker`
   и освобождённым слотом — без ручного CAS.
5. Остальные переходы, которые были запрещены, остаются запрещёнными: тест на каждую запрещённую пару
   в таблице падает с exit 1, а ветка не меняется.

Negative:

1. Нельзя получить разрешение перехода `done -> *` (`:62` — `done` остаётся терминальным).
2. Нельзя закрыть тикет без `merged_sha`, `pr`, `evidence` (`:352-364`, `:463-464`).
3. Нельзя записать переход, минуя CAS и `revision + 1` (`:403-435`).
4. Нельзя записать ничего под паузой (`:759-762`).
5. Нельзя превратить это в ослабление паузы, срезов или прав.

## 10. Тесты

Есть: `tests/test_team_queue.py` — `validate`/`validate_transitions` (`:115-215`), `claim`
(`:329-407`), пауза (`:408-445`, `:648`), `check --since-previous` на стенде (`:479`, `:500`),
`close` полный/частичный/неверный SHA (`:505-597`), откат (`:597-647`). Стенд
`scripts/team/queue_stand.py` поднимает настоящий bare-origin и вызывает настоящий CLI.

Не хватает:

- **regression (обязателен):** `check --since-previous` зелёный на паре «предыдущая ревизия → текущая»
  после reconcile; ставится на синтетическом стенде (`scripts/team/queue_stand.py`), не на живом
  `governance/queue`.
- **regression (обязателен):** пара 5 → 6 остаётся красной на копии опубликованных файлов — тест
  фиксирует, что легализация задним числом не появилась.
- **unit:** каждая пара из расширенной таблицы — разрешена; каждая пара вне её — exit 1 и сообщение
  `недопустим`.
- **unit:** `close` из `blocked` с влитым PR — `done`; `close` из `blocked` без merge SHA — отказ.
- **unit:** `release` из `in_review` в `needs_refinement` — разрешён; `release` из `in_review` в
  `blocked`/`ready` — что именно решено (см. Q2).
- **integration (стенд):** полный путь `claim → review → release → claim → review → close` для одного
  тикета проходит без ручного CAS и без второго источника истины.
- **negative:** пауза по-прежнему отклоняет запись после расширения таблицы.

## 11. Threat model

Очередь — авторитет для claim и merge, поэтому её запись и есть граница доверия.

- Кто пишет: любой с `push` в `governance/queue`. CAS закрывает обычную гонку, но не злонамеренный
  force-push; это уже зафиксировано (`docs/team/QUEUE.md:124-137`).
- `updated_by` — журнал, не мандат (`docs/team/QUEUE.md:187-192`): расширение таблицы не должно
  делать `updated_by` доказательством полномочий и не должно разрешать переход по имени роли.
- Principal: состояния principal'а в очереди нет; расширение переходов не должно привязывать запись к
  principal'у браузера или сессии — это отдельный контракт, а не часть таблицы.
- Новые поверхности: `add`/`edit` (§12) расширяют запись очереди, то есть добавляют возможность
  создания тикетов и точечной правки полей мимо `validate_transitions`. Это требует отдельного threat
  model до реализации, а не в этом пакете.
- Approvals: `close` не создаёт approval-гейт, он опирается на факт GitHub; расширение переходов не
  должно позволять «закрыть» тикет без факта merge.

## 12. Открытые вопросы

**Q1 — идентификатор и epic пакета (DOT).** `GOV-QUEUE-01` — предложение, не присвоенный id. В
`queue.yaml` такого тикета нет, в `ROADMAP` epic для queue-tooling не описан (`E00` — baseline/docs).
Варианты: (A) новый epic `E09 — governance tooling`; (B) тикет внутри `E00`; (C) без эпика, свободный
id как `MERGESTORM-212`.

**Q2 — какие переходы разрешать вперёд (TD).** Задним числом ничего не разрешается (см. §4 п.7),
поэтому вопрос сужается: какие рёбра нужны для будущих записей. Реально нужны:

- `in_review -> ready` и `in_review -> paused`: `release_plan` (`:864`) принимает эти цели и не
  ограничивает исходный статус, поэтому сейчас `release` из `in_review` в любую свою цель падает.
  Варианты: (A) добавить эти рёбра в таблицу; (B) запретить `release` из `in_review` в самом
  `release_plan`, то есть сделать отказ явным и ранним.
- Ни одного способа выставить `blocked` через CLI нет: таблица разрешает вход, но плана нет. Варианты:
  (A) новая подкоманда; (B) `blocked` остаётся только ручной правкой, и это записать как решение.
- `blocked -> done`: либо разрешать прямо, либо требовать `blocked -> in_review`; но `in_review`
  требует `claim`, а `claim` — только из `ready` (`:785`), поэтому честный путь `blocked -> ready ->
  claim -> in_progress -> in_review -> done` тоже не выражается (перевод `blocked -> ready` есть только
  через `release`, который чистит `worktree`/`branch`/`pr`). Это отдельная развилка, а не следствие Q2.
- `done -> *`: `done` терминален (`:62`). Если ошибочный merge нужно откатывать, вариант (A) —
  откат отдельной ревизией без reopen; (B) — новое ребро `done -> ready` с обязательным evidence.

**Q3 — минимальный контракт `edit` (TD).** Не проектируется здесь. Открытые пункты: какие поля
правимы (`status`, `priority`, `note`, `blocker`, `refinement`, `scope`, `depends_on`); проходит ли
`edit` через `validate_transitions` (обязан, иначе появляется второй путь правки статуса); может ли
`edit` менять `id`; нужен ли `updated_at` и `revision + 1` (по §4 — да); кто вправе править — любой
`WRITERS` или только владелец claim.

**Q4 — минимальный контракт `add` (TD).** Обязательные поля `id`/`title`/`epic`/`stream`/`status`/
`priority`; проверка уникальности `id`; может ли `add` создавать `ready` (тогда нужен существующий
файл пакета, `:336-351`) или только `needs_refinement`; должен ли `add` писать `note` для
`needs_refinement` (`:334-335`).

**Q5 — запись об обходе (TD).** Утверждение, что обход задокументирован в `docs/team/QUEUE.md` §12,
не подтверждается: §12 там — «Откат» (`QUEUE.md:203-208`) и про ручной CAS перехода не говорит.
Обход зафиксирован только в `note` тикета (`queue.yaml:115`) и в body commit `befccda`. Варианты:
(A) добавить в §9 подраздел про исправление опубликованных переходов; (B) оставить как есть и
считать это долгом.

**Q7 — механизм reconcile-merge (TD, выполнение — Muse/DOT).** Ветка очереди orphan, общей истории с
`main` нет. (A) merge-коммит на `governance/queue` со вторым родителем `origin/main`: связывает историю,
дерево не меняет, `git log` очереди становится проверяемым относительно `main`; (B) оставить orphan и
фиксировать связь документом — дешевле, но связь остаётся утверждением без истории. Rebase и force-push
исключены: reconcile не перезаписывает опубликованные ревизии.

**Q6 — состояние `STATE.md` (TD).** Проекция `STATE.md` повторила ручной CAS и ту же неверную ссылку на
§12 (`STATE.md:19`). Обновляется ли проекция после исправления таблицы отдельной записью очереди или
остаётся как есть до следующего изменения.

## 13. Проверено / не подтверждено

Проверено по коду на `4b6dff0`:

- состав `ALLOWED_TRANSITIONS` и отсутствие двух переходов (`:54-62`);
- что проверка перехода идёт по этой таблице (`:452-457`) и что `check --since-previous` на 5 → 6
  даёт exit 1 с двумя строками (фактический запуск);
- что `close_plan` требует `in_review` (`:968`) и фактов GitHub (`:970-999`);
- что `release_plan` принимает `ready|paused|needs_refinement` (`:864`) и не ограничивает исходный
  статус;
- что `claim` возможен только из `ready` (`:785`);
- что подкоманд `add`/`edit` нет (`:1170`);
- состав `queue.yaml` ревизии 6 и diff 5 → 6 (`git diff f202967 befccda`);
- что `make queue-check` использует тот же вызов (`Makefile:224-228`).

**Перепроверено на `fcae4b0` (2026-12-06, фактические запуски):** `check` → exit 0;
`check --since-previous` → exit 0 на head `b59827f` (ревизия 7); `check --previous f202967` → exit 1
(ошибка ревизии + два недопустимых перехода); `git merge-base origin/main origin/governance/queue` →
exit 1 (orphan). Отсюда исправлены утверждение о красном `make queue-check` и acceptance, требовавший
легализации пары 5 → 6.

Не подтверждено:

- `make queue-check` в его собственном виде (`make`, не прямой вызов `queue.py`) не запускался;
- `queue_stand.py` и полный набор тестов не запускались;
- текущее состояние GitHub по PR #214/#217 не перепроверялось — использован commit message и
  `queue.yaml`;
- что именно нужно для `done -> *`: исходный откат по §12 не применялся;
- решения TD/DOT по Q1-Q6 отсутствуют.

Код SlavikAI не менялся; `queue.py`, `ROADMAP.md`, `STATE.md`, `AGENTS.md`, `queue.yaml` не тронуты;
`READY`/`DONE` не присваивались.
