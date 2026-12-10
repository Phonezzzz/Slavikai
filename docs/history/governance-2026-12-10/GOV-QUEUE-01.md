# GOV-QUEUE-01 — переходы очереди, которые `queue.py` не может записать штатно

**Baseline:** `fcae4b0fb1c3de7eaff2c4c5ed90043e161f1e87` (`origin/main`, `git fetch` 2026-12-06).
**Сверка с прежним baseline:** `4b6dff0` → `fcae4b0` меняет `scripts/team/queue.py` (`5ed9a46`:
`DEFAULT_RESUME_REQUIRES`, +3 строки), `tests/test_team_queue.py`.
Номера строк ниже перепроверены на `fcae4b0`.
Ветка `governance/queue` (`b59827f`, ревизия 7, `mode: paused`) — **orphan**: `git merge-base
origin/main origin/governance/queue` возвращает exit 1, общей истории нет; в дереве ровно два файла
(`docs/team/queue.yaml`, `STATE.md`).
**Поток / worktree:** не назначен; запись очереди — только на `governance/queue` через `queue.py`.
**Зависимости:** нет.
**Утверждённый reconcile-merge (TD, 2026-12-06).** Это отдельный переход очереди с проверяемым фактом
продукта, а не Git-операция: связанный PR действительно влит в `main`, его точный merge SHA — предок
`main`, scope доказан как `full` или `partial`, новая ревизия записывается штатным CAS. Истории `main` и
`governance/queue` **не соединяются** (ветка остаётся orphan), общая таблица `ALLOWED_TRANSITIONS` и
обычные `close`/`release` ради ревизии 6 **не расширяются**. Переход ревизии 5 → 6 (`blocked -> done`,
`in_review -> needs_refinement`) задним числом **не легализуется**: он остаётся фактом опубликованной
истории с записанной причиной обхода.
**Статус пакета:** `needs_refinement` — открытые вопросы §12 (Q1, Q3–Q6; Q2 и Q7 закрыты TD). Статус тикета в этом ходе не
меняется: `mode: paused` (#225). Идентификатор `GOV-QUEUE-01` остаётся предложением — в `queue.yaml`
такого тикета нет.

## 1. Цель и фактическое состояние

Нужен штатный план `queue.py`, который записывает уже случившийся факт продукта (PR влит в `main`) как
новую ревизию очереди — без ручного CAS поверх ветки и без расширения общих переходов.

Фактически два таких перехода уже были записаны ручным CAS (ревизия 5 → 6):

- `MERGESTORM-212`: `blocked -> done`;
- `E05-T03`: `in_review -> needs_refinement`.

Проверка: `git diff f202967 befccda -- docs/team/queue.yaml` меняет `revision: 5 -> 6` (`queue.yaml:2`) и содержимое двух блоков статуса (`queue.yaml:66,70` и
`queue.yaml:89,93`): сами статусы плюс сопутствующие поля блоков (`note`, `evidence`, `merged_sha`). Commit — `befccda`,
сообщение фиксирует и сам обход.

`scripts/team/queue.py:57-65` — таблица `ALLOWED_TRANSITIONS`:

```python
"in_review": frozenset({"done", "in_progress", "blocked"}),
"blocked": frozenset({"ready", "in_progress", "needs_refinement", "paused"}),
```

`blocked -> done` и `in_review -> needs_refinement` в ней отсутствуют. Валидатор
`validate_transitions` проверяет переход именно по этой таблице
(`scripts/team/queue.py:457`, текст ошибки — `:459`).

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

`ALLOWED_TRANSITIONS:57-65`, `validate:272`, `validate_transitions:406`, проверка перехода `:457`,
`claim_plan:768`, `release_plan:857`, `review_plan:905`, `parse_scope:948`, `close_plan:955`,
`set_mode_plan:1098`, `DEFAULT_RESUME_REQUIRES:53`, `cas_write:644`, `make queue-check` `Makefile:223-228`.
Все номера строк ниже даны по `fcae4b0`; при сверке с точкой среза `4b6dff0` они смещены (таблица переходов — на +3).

| Файл и строки | Что там |
|---|---|
| `scripts/team/queue.py:39-47` | `STATUSES` — закрытый список статусов |
| `scripts/team/queue.py:48` | `ACTIVE = ("in_progress", "in_review")` |
| `scripts/team/queue.py:57-65` | `ALLOWED_TRANSITIONS` — единственная таблица переходов |
| `scripts/team/queue.py:61` | строка `in_review -> {done, in_progress, blocked}` |
| `scripts/team/queue.py:62` | строка `blocked -> {ready, in_progress, needs_refinement, paused}` |
| `scripts/team/queue.py:272-392` | `validate` — инварианты статусов и полей |
| `scripts/team/queue.py:330-336` | `blocked` требует `blocker`, не держит `claim` |
| `scripts/team/queue.py:337-338` | `needs_refinement` требует `note` или `blocker` |
| `scripts/team/queue.py:339-354` | `ready` требует `refinement` и файл пакета, без `blocker`/`claim` |
| `scripts/team/queue.py:355-366` | `done` требует `pr`, `merged_sha`, `evidence`, пустой `claim` |
| `scripts/team/queue.py:367-377` | `in_progress`/`in_review` требуют `worktree`, `branch`, `claim`; `in_review` — ещё и `pr` |
| `scripts/team/queue.py:406-468` | `validate_transitions` |
| `scripts/team/queue.py:444` | тикеты нельзя удалять |
| `scripts/team/queue.py:457` | проверка перехода по `ALLOWED_TRANSITIONS` |
| `scripts/team/queue.py:461-465` | вход в ACTIVE требует `claim` |
| `scripts/team/queue.py:358-359` | `done` требует `merged_sha` |
| `scripts/team/queue.py:558-565` | `state_document` — проекция `STATE.md` |
| `scripts/team/queue.py:644-673` | `cas_write` — commit-tree поверх прочитанного commit + push без force |
| `scripts/team/queue.py:676-688` | `dump_queue` — стабильная сериализация `queue.yaml` |
| `scripts/team/queue.py:762-765` | `_require_active` — под паузой любая запись отклоняется |
| `scripts/team/queue.py:768` | `claim_plan`; ограничение `:787` — только из `ready` |
| `scripts/team/queue.py:857` | `release_plan`; `:866` — только `ready/paused/needs_refinement` |
| `scripts/team/queue.py:905` | `review_plan`; `:918` — только из `in_progress` |
| `scripts/team/queue.py:948-952` | `parse_scope` — маркер `queue-scope` в теле PR |
| `scripts/team/queue.py:955` | `close_plan`; `:970` — только из `in_review` |
| `scripts/team/queue.py:1172` | `choices=(...)` — `show, check, claim, review, release, close, mode, init` |
| `scripts/team/queue.py:1228-1240` | обработка `check`, включая `--since-previous` |
| `scripts/team/queue.py:1272-1285` | dispatch `review` |
| `scripts/team/queue.py:1287-1300` | dispatch `release` |
| `scripts/team/queue.py:1302-1321` | dispatch `close` |
| `scripts/team/queue.py:1323-…` | dispatch `mode` |
| `docs/team/QUEUE.md:88-94` | §4 — один канонический список `depends_on` |
| `docs/team/QUEUE.md:95-123` | §5 — claim и порядок записи |
| `docs/team/QUEUE.md:124-137` | §6 — CAS и не-fast-forward = отказ |
| `docs/team/QUEUE.md:138-158` | §7 — пауза и resume |
| `docs/team/QUEUE.md:159-178` | §8 — закрытие после merge, срезы и `queue-scope` |
| `docs/team/QUEUE.md:179-186` | §9 — где и когда проверяются переходы |
| `docs/team/QUEUE.md:193-202` | §11 — что запрещено |
| `docs/team/QUEUE.md:203-208` | §12 — откат |
| `Makefile:223-228` | `make queue-check` — `check --since-previous` |
| `tests/test_team_queue.py:148-163` | `done` требует merge SHA и evidence |
| `tests/test_team_queue.py:172-181` | ревизия +1 только при изменении очереди |
| `tests/test_team_queue.py:408-445` | пауза между чтением и записью отклоняет запись |
| `tests/test_team_queue.py:562,583` | `check --since-previous` на стенде |
| `tests/test_team_queue.py:588-679` | `close` по факту GitHub, полный и частичный срез |
| `tests/test_team_queue.py:731-…` | под паузой каждая запись отклоняется |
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

Планы: `claim_plan` (`:768`), `review_plan` (`:905`), `release_plan` (`:857`), `close_plan` (`:955`),
`set_mode_plan` и `init`. Проверку делает **сам план**: он собирает новую копию, вызывает `validate()` и
`validate_transitions(previous, new)` и только потом отдаёт данные в `commit_queue`. `commit_queue`
(`:1130-1138`) — тонкая обёртка над `cas_write` (`:644-673`), а `cas_write` только сериализует
`queue.yaml`/`STATE.md`, пишет tree, делает `commit-tree -p <прочитанный commit>` и публикует push;
`validate`/`validate_transitions` он не вызывает, `init` — тоже. Значит таблицу проверяет ровно один
слой — план; новый план `reconcile` обязан сам вызвать `validate()` и свои правила до `cas_write` и не
может рассчитывать на повторную проверку общим writer'ом.

Второй путь чтения/записи — стенд `scripts/team/queue_stand.py`: он поднимает временный bare-origin и
вызывает тот же CLI (`queue_stand.py:52-76`, `claim` на `:79-99`), то есть стенд проверяет ровно тот
исполняемый механизм, а не его копию. Третий путь — `make queue-check` (`Makefile:224-228`), тоже CLI.

Legacy/fallback-путей записи нет: прямой правки `queue.yaml` в `main` не существует, а `git push`
делается только из `cas_write`.

## 4. Контракты и invariants

Что обязано сохраниться при новом плане перехода (reconcile-merge):

1. **Таблица не расширяется.** `ALLOWED_TRANSITIONS` (`:57-65`) остаётся как есть: reconcile-merge не
   добавляет рёбер и не даёт `validate_transitions` второй список допустимых переходов. Отдельный план
   проверяет свой факт продукта до записи, а таблица продолжает отклонять ручную смену статуса без него.
2. **CAS не меняется.** `cas_write` (`:644`) остаётся commit-tree поверх прочитанного commit и push
   без force; non-fast-forward — отказ, не перезапись; после push сверяется tip.
3. **Ревизия +1 на каждое изменение очереди** (`:403-435`, `:450-451`): расширение таблицы не даёт
   права писать без `revision + 1` и без нового `updated_at`.
4. **Инварианты `validate` остаются.** Новый план не ослабляет требования полей: `done`
   по-прежнему требует `pr`, `merged_sha` и `evidence` (`:355-366`); `ready` — `refinement` и файл
   пакета (`:339-354`); `blocked` — `blocker` (`:330-336`); ACTIVE — `claim` (`:367-377`,
   `:461-465`).
5. **Дедупликация проверки.** `closed_plan`/`done` не должны обходить `parse_scope` (`:948`) и
   частичный срез (`docs/team/QUEUE.md:159-178`).
6. **Пауза.** Под `mode: paused` каждая запись отклоняется `_require_active` (`:762-765`,
   `docs/team/QUEUE.md:138-158`); новое правило переходов не открывает обход паузы.
7. **Опубликованная история не легализуется задним числом.** Ревизия 5 → 6 остаётся фактом с
   записанной причиной обхода, и расширение таблицы не может обосновываться тем, что «прошлое должно
   пройти проверку». Проверяемое требование обратное: после reconcile `check --since-previous` зелёный
   на новой паре, а историческая пара 5 → 6 остаётся воспроизводимо красной (проверка «прошлое зелёное»
   в acceptance не входит). Зелёный на новой паре достигается не изменением таблицы и не «OK с
   пропуском»: `check` (`scripts/team/queue.py:1228-1238`) сам вызывает `validate_transitions`, поэтому
   предикат проверки должен узнавать подтверждённый reconcile по durable-маркеру основания в тикете.
   Историческая ревизия 5 → 6 такого маркера не имеет и остаётся красной.
8. **Тикеты не удаляются** (`:444`); расширение переходов не вводит удаление как «откат».

Проверено: пункты 1-6 следуют из чтения перечисленных строк; пункт 7 подтверждён фактическим
exit 1 на паре 5 → 6.

## 5. State ownership и границы

- Владелец состояния — `docs/team/queue.yaml` на `governance/queue`; `STATE.md` там же — проекция
  (`queue.py:558`, `docs/team/QUEUE.md:3-32`). Новый план не создаёт второго источника истины и не
  пишет очередь в `main`.
- `ALLOWED_TRANSITIONS` — статическая модель жизненного цикла в коде `main`, не состояние. Её правка —
  обычный PR в `main`, а не запись очереди; ревизия очереди от неё не меняется.
- Кто владеет переходом: `claim` — исполнитель, который резервирует (`muse`/`dot`/`td` из `WRITERS`,
  `:49`); `review` и `release` — исполнитель; `close` — факт merge из GitHub, а не роль в
  `updated_by` (`docs/team/QUEUE.md:187-192`).
- Scope: правила переходов — общая модель для всех тикетов и principal'ов; ни таблица, ни планы не
  содержат состояния конкретного principal'а, сессии или run.
- Isolation: reconcile-merge не даёт одному исполнителю права закрывать чужой тикет: факт GitHub
  (`:955` и ниже) остаётся обязательным, `updated_by` — журнал, а не мандат.
- Освобождение слота устроено несимметрично: `release` обнуляет `claim`, `worktree`, `branch`, `pr`
  (`:881-893`), а `close` обнуляет только `claim` и `blocker` (`:1013`), оставляя `worktree` и
  `branch` заполненными. Слот считается свободным потому, что `validate` занимает его только для
  `ACTIVE`-тикетов (`:367-377`). Это существующее поведение; расширение переходов его не меняет и не
  должно на него опираться.

## 6. Failure paths

- **Неизвестная пара.** Переход, которого нет в таблице, — `QueueError`, exit 1, сообщение
  `ticket <id>: переход <old> -> <new> недопустим` (`:457-460`). Именно это сейчас и происходит.
- **Non-fast-forward.** `cas_write` поднимает `QueueConflict`, exit 2 (`:657-664`, `_error_code`).
  Расширение таблицы не должно превращать конфликт в retry/перезапись.
- **Tip не совпал после push.** `QueueConflict` «после push указывает не на …» (`:666-671`).
- **Пауза.** `_require_active` — `QueueError`, exit 1, ветка не меняется (`:762-765`).
- **Нет плана — нет перехода.** Разрешение ребра без отдельного плана позволило бы записать состояние
  мимо `claim`/`review`/`close`. Поэтому reconcile-merge существует только как план, который сам проверяет
  факт продукта и заполняет `pr`/`merged_sha`/`evidence`.
- **Частичный успех.** `close` при неполном срезе поднимает `PartialScope`, exit 3 (`:992`).
  Reconcile-merge не превращает частичный срез в закрытие родителя: `#217` → evidence T-D, `E05-T03`
  остаётся `needs_refinement`.

## 7. Scope и non-goals

В scope: один штатный план `reconcile` для уже случившегося merge — проверка, что связанный PR
действительно влит в `main`, его merge SHA — предок `main`, а scope доказан как `full` или `partial`;
запись новой ревизии штатным CAS с `pr`/`merged_sha`/`evidence`. Для `full` тикет становится `done`; для
`partial` тикет переводится в `needs_refinement` с evidence среза, а claim освобождается — слот
действительно свободен. Сохранить `in_review` нельзя: этот статус требует claim и занимает worktree
(`scripts/team/queue.py:367-387`), поэтому «оставить статус и освободить слот» несовместимо. Переход
`in_review -> needs_refinement` выполняет сам `reconcile` по собственным правилам (как ручной CAS для
rev 5), а не новое ребро в `ALLOWED_TRANSITIONS`.

Проверка опубликованного перехода — часть scope. `check --since-previous` (`:1228-1238`) вызывает
`validate_transitions` независимо от плана, поэтому одной проверки внутри `reconcile` мало: ревизия
после записи обязана проходить `check`. Контракт: `reconcile` записывает в тикет durable-маркер
основания перехода (`reconcile` с `pr`, `merged_sha`, `evidence`); `validate_transitions` (`:455-460`)
допускает пару вне таблицы только при наличии этого маркера, совпадающего с фактическим merged PR,
SHA-предком `main` и evidence. Маркер — не ребро таблицы: `ALLOWED_TRANSITIONS` не меняется.
Историческая ревизия 5 → 6 маркера не имеет и остаётся воспроизводимо красной; подделка маркера без
merged PR, SHA-предка `main` и доказанного scope отклоняется.

Вне scope:

- расширение `ALLOWED_TRANSITIONS` и любые новые рёбра для `blocked -> done`/`in_review -> needs_refinement`;
  единственная запись `in_review -> needs_refinement` — partial-ветка самого `reconcile` (§7 выше), не
  ребро таблицы;
- ручная правка уже опубликованной ревизии 6 — она остаётся фактом; исправление делается вперёд,
  новой ревизией;
- соединение Git-историй `main` и `governance/queue` (ветка остаётся orphan);
- пауза, resume, claim, close-семантика и CAS (`:644`);
- правила срезов (`parse_scope`, §8 QUEUE.md);
- права и роли (`WRITERS`, Owner-распоряжения);
- новые подкоманды `add`/`edit` — они вынесены в §12 как отдельный контракт, а не в этот scope;
- переписывание `STATE.md`/`ROADMAP.md`.

## 8. Зависимости и prerequisite decisions

- Нет тикетов-зависимостей: `queue.py` и `QUEUE.md` в `main` — самодостаточный механизм.
- **Решение TD получено:** отдельный reconcile-merge утверждён; общая таблица переходов не расширяется.
- **Открыто до реализации:** технический контракт плана — откуда берётся факт продукта (GitHub API или
  вход), где проверяется ancestry merge SHA и как доказывается `full`/`partial` scope (§12, Q7).
- **Нужно решение Buffy:** идентификатор и epic этого пакета (§12, Q1); новый epic — TD/Owner.
- Baseline `4b6dff0` фиксирован; при старте работы — сверить `origin/main` и перепроверить номера
  строк, если `queue.py` ушёл вперёд.

## 9. Acceptance criteria

Positive:

1. `make queue-check` (`Makefile:223-228`) остаётся зелёным на актуальном head ветки очереди: план не
   добавляет рёбер в таблицу и не требует «OK с пропуском»; после reconcile `check --since-previous`
   зелёный за счёт маркера основания перехода, а не за счёт отключения проверки.
2. Историческая пара 5 → 6 (`f202967` → `befccda`) **не** обязана быть зелёной: она остаётся
   воспроизводимо красной как зафиксированный факт обхода. Требование «сделать её зелёной» исключено из
   acceptance — это и есть легализация задним числом.
3. `reconcile` от rev 5 воспроизводит `#214` как `full`: PR влит в `main`, merge SHA `4ec765a` — предок
   `main`, scope доказан по факту; тикет получает `done` с `pr`, `merged_sha`, `evidence` и маркером
   основания `reconcile` штатным CAS, без ручной правки `queue.yaml`; `check --since-previous` на этой
   паре зелёный.
4. `reconcile` от rev 5 воспроизводит `#217` как `partial`: evidence T-D записан, claim освобождён, слот
   свободен, `E05-T03` переведён в `needs_refinement` (из `in_review`) собственным правилом reconcile с
   маркером основания; `done` родителя не выставляется. Результат проходит `queue.py check
   --since-previous`: `in_review` с claim не остаётся, пара новая и подтверждена маркером.
5. Любая запись без проверяемого факта продукта (PR не merged, SHA не предок `main`, scope не доказан)
   отклоняется с exit 1, и ветка не меняется.
6. Остальные переходы, которые были запрещены, остаются запрещёнными: тест на каждую запрещённую пару
   в таблице падает с exit 1, а ветка не меняется.

Negative:

1. Нельзя получить разрешение перехода `done -> *` (`:62` — `done` остаётся терминальным).
2. Нельзя закрыть тикет без `merged_sha`, `pr`, `evidence` (`:352-364`, `:358-359`).
3. Нельзя записать переход, минуя CAS и `revision + 1` (`:403-435`).
4. Нельзя записать ничего под паузой (`:762-765`).
5. Нельзя расширить `ALLOWED_TRANSITIONS`, добавить reconcile-ребро в таблицу или соединить истории
   `main` и `governance/queue`.
6. Нельзя превратить это в ослабление паузы, срезов или прав.
7. Нельзя пройти `check` парой вне таблицы без маркера `reconcile` или с маркером, не совпадающим с
   merged PR, SHA-предком `main` и evidence.

## 10. Тесты

Есть: `tests/test_team_queue.py` — `validate`/`validate_transitions` (`:115-215`), `claim`
(`:329-407`), пауза (`:408-445`, `:731`), `check --since-previous` на стенде (`:562`, `:583`),
`close` полный/частичный/неверный SHA (`:588-679`), откат (отдельный тест отката). Стенд
`scripts/team/queue_stand.py` поднимает настоящий bare-origin и вызывает настоящий CLI.

Не хватает:

- **regression (обязателен):** `check --since-previous` зелёный на паре «предыдущая ревизия → текущая»
  после reconcile; ставится на синтетическом стенде (`scripts/team/queue_stand.py`), не на живом
  `governance/queue`.
- **regression (обязателен):** пара 5 → 6 остаётся красной на копии опубликованных файлов — тест
  фиксирует, что легализация задним числом не появилась.
- **regression (обязателен):** `ALLOWED_TRANSITIONS` не изменилась: тест сравнивает таблицу с `fcae4b0`
  и падает при добавлении любого ребра.
- **unit:** `reconcile` с merged PR, SHA-предком `main` и доказанным `full` scope → `done` с `pr`,
  `merged_sha`, `evidence`.
- **unit:** `reconcile` с доказанным `partial` scope → evidence T-D, слот освобождён, родитель не `done`.
- **unit:** `reconcile` при PR не merged, SHA не предке `main` или недоказанном scope → exit 1, ветка не
  изменена.
- **integration (стенд):** `reconcile` от rev 5 на `#214` и `#217`, затем `check --since-previous` зелёный
  на новой паре — без ручного CAS и без второго источника истины.
- **regression (обязателен):** пара вне таблицы проходит `check` только с маркером `reconcile`, который
  совпадает с merged PR/SHA/evidence; тикет без маркера, как и поддельный маркер (PR не merged, SHA не
  предок `main`), отклоняются, ветка не меняется.
- **negative:** пауза по-прежнему отклоняет запись; ручная смена статуса без факта продукта отклоняется.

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

**Q1 — идентификатор и epic пакета (Buffy; новый epic — TD/Owner).** `GOV-QUEUE-01` — предложение, не
присвоенный id. В `queue.yaml` такого тикета нет, в `ROADMAP` epic для queue-tooling не описан (`E00` —
baseline/docs). Идентификатор и размещение внутри существующего эпика решает Buffy как владелец пакетов
и очереди; создание нового эпика или изменение объёма ROADMAP — TD/Owner (`docs/team/TEAM.md` §3-4).
Варианты: (A) новый epic `E09 — governance tooling` — требует решения TD/Owner; (B) тикет внутри `E00`
— решает Buffy; (C) без эпика, свободный id как `MERGESTORM-212` — решает Buffy. DOT независимо
проверяет результат и решение не принимает.

**Q2 — расширение таблицы (TD).** Закрыт: общая таблица `ALLOWED_TRANSITIONS` не расширяется, обычные
`close`/`release` не меняются (§7). Случаи rev 5 обслуживает отдельный `reconcile`, а не новые рёбра.
Отдельно и вне этого пакета остаются: `release` из `in_review` в цели `release_plan` (`:866`), отсутствие
плана для `blocked` и обратимость `done` (`:62`). Их нельзя решать как побочный эффект reconcile-merge.

**Q3 — минимальный контракт `edit` (TD).** Не проектируется здесь. Открытые пункты: какие поля
правимы (`status`, `priority`, `note`, `blocker`, `refinement`, `scope`, `depends_on`); проходит ли
`edit` через `validate_transitions` (обязан, иначе появляется второй путь правки статуса); может ли
`edit` менять `id`; нужен ли `updated_at` и `revision + 1` (по §4 — да); кто вправе править — любой
`WRITERS` или только владелец claim.

**Q4 — минимальный контракт `add` (TD).** Обязательные поля `id`/`title`/`epic`/`stream`/`status`/
`priority`; проверка уникальности `id`; может ли `add` создавать `ready` (тогда нужен существующий
файл пакета, `:339-354`) или только `needs_refinement`; должен ли `add` писать `note` для
`needs_refinement` (`:337-338`).

**Q5 — запись об обходе (TD).** Утверждение, что обход задокументирован в `docs/team/QUEUE.md` §12,
не подтверждается: §12 там — «Откат» (`QUEUE.md:203-208`) и про ручной CAS перехода не говорит.
Обход зафиксирован только в `note` тикета (`queue.yaml:115`) и в body commit `befccda`. Варианты:
(A) добавить в §9 подраздел про исправление опубликованных переходов; (B) оставить как есть и
считать это долгом.

**Q7 — технический контракт reconcile-плана (TD, выполнение — Muse/DOT).** Решение: Git-истории не
соединяются, ветка остаётся orphan; связь с продуктом доказывается полями ревизии (`pr`, `merged_sha`,
`evidence`). Открыто до реализации и **не закрывается одним переданным значением**: контракт плана обязан
задавать (1) источник факта продукта (`pr`, `merged_sha`, состояние `merged`, base `main`) и режим —
чтение из GitHub API либо явный вход только с независимой сверкой, а не доверие аргументу; (2) проверку,
что merge SHA действительно предок `main` на момент записи; (3) способ доказательства `full`/`partial`
scope — полный объявленный объём тикета против фактически слитого, с проверяемым evidence, а не
декларацией. Пока эти три пункта не оформлены как контракт, `reconcile` не реализуется и rev 5 не
переписывается. Rebase и force-push исключены: reconcile не перезаписывает опубликованные ревизии.

**Q6 — состояние `STATE.md` (TD).** Проекция `STATE.md` повторила ручной CAS и ту же неверную ссылку на
§12 (`STATE.md:21`). Обновляется ли проекция после исправления таблицы отдельной записью очереди или
остаётся как есть до следующего изменения.

## 13. Проверено / не подтверждено

Проверено по коду на `fcae4b0`:

- состав `ALLOWED_TRANSITIONS` и отсутствие двух переходов (`:57-65`);
- что проверка перехода идёт по этой таблице (`:457`) и что `check --since-previous` на 5 → 6
  даёт exit 1 с двумя строками (фактический запуск);
- что `close_plan` требует `in_review` (`:970`) и фактов GitHub (`:974-982`);
- что `release_plan` принимает `ready|paused|needs_refinement` (`:866`) и не ограничивает исходный
  статус;
- что `claim` возможен только из `ready` (`:787`);
- что подкоманд `add`/`edit` нет (`:1172`);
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
- решения DOT по Q1 (идентификатор и epic) нет; решение TD по reconcile-merge записано в шапке и в §12 Q7.

Код SlavikAI не менялся; `queue.py`, `ROADMAP.md`, `STATE.md`, `AGENTS.md`, `queue.yaml` не тронуты;
`READY`/`DONE` не присваивались.
