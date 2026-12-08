# Единая очередь: контракт состояния

## 1. Что чем является

- **GitHub** — факты о коде: коммиты, ветки, PR, checks, reviews, merge SHA. Эти факты не
  копируются в файлы. Если файл утверждает «merged», а GitHub этого не показывает, прав
  GitHub.
- **`docs/team/queue.yaml` на ветке `governance/queue`** — единственный источник того, что
  нельзя вывести из GitHub: режим проекта, порядок и приоритет, зависимости, назначение на
  worktree, блокеры, резервации и решения по тикетам.
- **`STATE.md` на ветке очереди** — генерируемая проекция `queue.yaml`. В `main` лежит только
  снимок-указатель; авторитетным он не является. Обычный PR не обязан обновлять проекцию.
- **`ROADMAP.md`** — объём и намеренный порядок. Исполняемые зависимости — только в
  `queue.yaml`; вторая копия списка запрещена.
- **`docs/team/rollout.md`** — порядок включения модели и откат. Это governance, а не
  операционное состояние.

GitHub assign не является захватом задачи, CODEOWNERS не даёт merge-полномочий.

## 2. Где физически живёт очередь

Ветка `governance/queue` — отдельная data-only ветка того же репозитория. Она никогда не
мержится в `main` и не участвует в PR. В её дереве только:

- `docs/team/queue.yaml`;
- `STATE.md`.

В `main` и в implementation PR файла `docs/team/queue.yaml` нет. Поэтому implementation PR
не может содержать вторую копию очереди и не требует `revision +1`.

Чтение и запись идут через `scripts/team/queue.py`; ветка не checkout-ится.

## 3. Схема

```yaml
version: 2
revision: 2                 # целое, +1 на каждый commit очереди
mode: paused                # active | paused
mode_reason: "..."          # обязательно при paused
mode_changed_at: "YYYY-MM-DD"
resume_requires: "..."      # при paused
mode_order: null            # или {url, author, marker, verified_at}
worktrees_order: null       # обязательно при изменении worktrees
updated_at: "YYYY-MM-DD"
updated_by: buffy           # журнал: buffy | muse | dot | td | owner

policy:
  stall_after_hours: {ready: 24, in_progress: 8, in_review: 12, main_red: 2}

worktrees:
  Slavikai-rebuild:
    path: /home/ki/Project/Slavikai-rebuild
    stream: A
    approved: true
    purpose: implementation  # implementation (по умолчанию) | integration —
                              # только JIT rebase и FF, без implementation claim

tickets:
  - id: E03-T10
    title: "..."
    epic: E03
    stream: A
    status: blocked           # ready|in_progress|in_review|blocked|needs_refinement|paused|done
    priority: 10              # меньше — раньше
    depends_on: [E03-T09]     # канонический список зависимостей
    scope: []                 # объявленные срезы тикета; пусто = весь тикет
    worktree: Slavikai-rebuild
    branch: pr-e03-t10-...
    pr: 213
    merged_sha: null
    refinement: docs/refinement/E03-T10.md
    evidence: null
    claim:                    # при in_progress/in_review
      base_main: "<40-hex SHA origin/main на момент claim>"
      queue_revision: 41      # ревизия, поверх которой сделана резервация
      worktree: Slavikai-rebuild
      branch: pr-e03-t10-...
      by: muse
      at: "2026-12-05T10:00:00+00:00"
    blocker: {reason: "...", gate: "...", unblock: "...", owner: "owner|td|muse"}
    audit: {state: "none|planned|done", report: null}
    note: "..."
    updated_by: muse
    updated_at: "2026-12-05T10:12:31+00:00"
```

`updated_by` — только журнал. Валидатор не использует его для допуска и не считает
доказательством полномочий.

## 4. Один канонический список зависимостей

`depends_on` в `queue.yaml` — единственный исполняемый список. `queue.py` читает
зависимости только оттуда, проверяет существование id, самоссылку и циклы. `ROADMAP.md`
описывает объём, но не задаёт исполняемый порядок; ручное дублирование DAG запрещено.
`ready` требует, чтобы все `depends_on` были `done`.

## 5. Claim: резервация тикета и worktree

Claim — **одно обновление общей очереди**. Оно переводит тикет в `in_progress` и записывает
`worktree`, `branch` и `claim` в том же commit. Отдельного захвата worktree нет.

Перед записью проверяются:

1. `mode: active`;
2. тикет существует и `status: ready`;
3. пакет `refinement` существует;
4. все `depends_on` в `done`;
5. `blocker` отсутствует;
6. worktree есть в закрытом списке, `approved: true` и не занят другим `ACTIVE` тикетом;
7. `base_main` — полный 40-hex SHA.

Порядок:

```bash
git fetch origin
python scripts/team/queue.py claim E03-T10 \
  --worktree Slavikai-rebuild --branch pr-e03-t10-...
```

Команда читает текущий commit ветки очереди, строит commit с родителем ровно этого commit и
публикует его обычным push без force. Если другой исполнитель или пауза уже изменили ветку,
Git отклоняет push как non-fast-forward, инструмент возвращает код 2 и требует перечитать
состояние. После успешного push инструмент сам перечитывает ветку и проверяет, что резервация
видна. Только после этого начинается реализация.

## 6. Compare-and-swap и закрытый отказ

CAS не опирается на branch protection:

- commit строится поверх прочитанного commit;
- push выполняется без `--force`;
- non-fast-forward — отказ, а не перезапись;
- после push проверяется, что tip равен опубликованному commit.

Остаточный риск: при одном GitHub-аккаунте с `admin: true` и пустых rulesets любой агент
технически может сделать force-push в `governance/queue` и обойти CAS. Это зафиксировано как
блокер прав; новые права не выдаются, защита не обходится. CAS отклоняет обычную гонку
закрыто, но не является защитой от злонамеренного force-push.

## 7. Пауза и resume

Смена `mode` требует `mode_order`, подтверждённого по GitHub-источнику:

- `author` совпадает с owner репозитория;
- тело содержит `[QUEUE-PAUSE]` или `[QUEUE-RESUME]`.

`updated_by: owner` сам по себе ничего не разрешает. Проверка выполняется командой:

```bash
python scripts/team/queue.py mode --pause --order <github-api-url> --reason "..."
python scripts/team/queue.py mode --resume --order <github-api-url>
```

Изменение `worktrees` требует `worktrees_order` с той же проверкой.

Под паузой `claim`, `review`, `release` и `close` завершаются отказом (код 1) и не меняют
ветку; `show` и `check` работают. Сверка промптов, Goals и расписаний — read-only:
`python scripts/team/queue_audit.py`, результат и текст resume-распоряжения —
`docs/team/pause-audit.md`.

## 8. Закрытие после merge

Close PR не создаётся. Интегратор, выполнивший merge (Muse или Buffy), после merge:

1. Берёт факты из GitHub: PR merged, base `main`, head SHA и merge SHA.
2. Передаёт точный SHA в `close`.
3. Если у тикета объявлен `scope`, читает маркер в теле PR
   `<!-- queue-scope: slice-a,slice-b -->` и требует **весь** объявленный набор. Частичный
   срез тикет не закрывает (код 3).
4. Одним CAS-обновлением переводит тикет в `done`, записывает `pr`, `merged_sha`, `evidence`,
   освобождает claim и слот.
5. Печатает следующий `READY`, у которого закрыты зависимости.

```bash
python scripts/team/queue.py close E03-T10 --pr 220 --sha <40-hex> --by <интегратор>
```

Повторное review ради переноса уже подтверждённого факта не требуется. Гейты самого
implementation PR не меняются.

## 8.1. Правка, добавление и регистрация дерева (DEC-GOV-QUEUE-01-001)

Три операции закрывают то, что раньше требовало ручной правки YAML. Все они идут тем же
CAS-писателем (`cas_write`), поднимают `revision` на 1, пишут `updated_at`/`updated_by`,
перегенерируют `STATE.md` и прогоняют `validate` + `validate_transitions` до push.

```bash
# Q3: незанятая non-DONE запись; whitelist полей
python scripts/team/queue.py edit E05-T04 --set status=ready --set note="..." --by buffy

# Q4: новая запись строго в needs_refinement
python scripts/team/queue.py add GOV-QUEUE-01 --title "..." --epic E05 --stream D \
  --priority 5 --note "..." --by buffy

# worktrees: только существующее integration-дерево и только по распоряжению Owner
python scripts/team/queue.py worktrees --name Slavikai-integration \
  --path /home/ki/Project/Slavikai-integration --purpose integration \
  --order <github-api-url> --by buffy
```

- `edit` разрешает только `priority`, `note`, `blocker`, `refinement`, `depends_on`, `scope` и
  статус из `ready`/`needs_refinement`/`blocked`/`paused`. Запрещены `id`, `title`, `claim`,
  `worktree`, `branch`, `pr`, `merged_sha`; занятые (`in_progress`/`in_review`) и `done` записи
  не редактируются, старт/review/done остаются за `claim`/`review`/`close`. `blocker` задаётся
  JSON-объектом (`reason`/`gate`/`unblock`/`owner`), снимается значением `none`.
  `edit` выполняет владелец очереди — PM/BA (`buffy`) или Owner (`owner`); `muse`, `dot` и `td`
  меняют записи только через `claim`/`review`/`close`, а не `edit` (`TEAM.md`, Q3). `scope`
  **только дополняется**: ранее принятый срез нельзя стереть через `edit`, иначе `close` сверял бы
  доставленное с урезанным объёмом и частичный merge закрывался бы как DONE.
- `add` требует уникальный `id`, `title`, существующие `epic`/`stream`, `priority` и `note`;
  создаёт `needs_refinement` без claim, READY, PR и worktree. Новый epic — решение Owner.
- `worktrees` регистрирует только дерево с `purpose: integration`, путь обязан присутствовать в
  `git worktree list`, физические деревья не создаются. Изменение `worktrees` требует
  проверенного `worktrees_order` (маркер `[QUEUE-WORKTREES]`, автор — Owner, через GitHub).
  Распоряжение обязано **называть имя записи, purpose и само дерево в строке маркера** (`[QUEUE-WORKTREES]`):
  связывают только строки, несущие маркер, поэтому общее разрешение и упоминание в прозе («не
  регистрируй W9») регистрацию не открывают. Дерево называется абсолютным путём, `~`-формой или именем каталога;
  имя каталога принимается только при единственном дереве с таким именем (иначе требуется путь), а
  упоминание сверяется целым токеном без учёта регистра, причём символы пути (`. _ / ~ -`)
  принадлежат токену — иначе `Slavikai-integration` подтверждало бы дерево `Slavikai`. Тестовый
  источник `SLAVIK_QUEUE_ORDER_FIXTURE` недопустим при записи в живую очередь: признак живости —
  **любой GitHub-адресат записи**, а не имя remote и не наличие `origin`. Адресатами считаются и
  fetch-, и push-URL remote (запись идёт по push-URL), поэтому `--remote upstream` с тем же URL,
  удалённый `origin` и remote с локальным fetch-URL и GitHub push-URL
  (`git remote set-url --add --push`) проверку не обходят. Распоряжение обязано лежать **в том же
  репозитории, куда идёт запись**: владелец проверяется по логину, поэтому распоряжение из другого
  репозитория того же Owner запись не подтверждает. Поле `source` честно фиксирует происхождение
  распоряжения. Тот же признак живости применяется к фактам PR: `SLAVIK_QUEUE_PR_FIXTURE` недопустим
  при живой очереди, иначе тестовый источник управлял бы `close`.
  Implementation-claim в integration-дереве отклоняется.

## 9. Проверки: где и когда

- `make check` **не** проверяет ревизию и переходы очереди. Обычный PR без изменений очереди
  не требует `revision +1`.
- `make queue-check` проверяет текущую ветку очереди и переходы от её родителя. Запускается
  вручную/на ветке очереди, а не в каждом PR.
- Переходы также валидируются внутри `claim`, `review`, `release`, `close`, `mode` до записи.

## 10. Владение полями

`updated_by` — журнал, не мандат. Полномочия задаются процессом и подтверждаются отдельно:
пауза/resume и `worktrees` — распоряжением Owner; реализация — claim до кода; закрытие —
фактом merge из GitHub. Роль в `updated_by` нужна для истории и аудита.

## 11. Что запрещено

- Вторая копия `queue.yaml` в `main` или implementation PR.
- Второй список зависимостей в ROADMAP или где-либо ещё.
- Запись очереди force-push или поверх устаревшего commit.
- `updated_by` как доказательство полномочий.
- Close PR после merge.
- Частичный срез, закрывающий весь тикет.
- `revert -m 1` для отката governance PR: в линейной истории нет merge-коммита.

## 12. Откат

Откат выполняется под паузой, до новых стартов, одним обратным commit, который восстанавливает
дерево до состояния перед governance PR. Диапазон коммитов берётся из фактической истории
(`git rev-list`), а не из жёстко записанного SHA. Merge-коммитов в `main` нет, поэтому
`revert -m 1` неприменим. После отката `make check` обязан быть зелёным, история — линейной.

## 13. Исторический обход ревизии 5→6 (факт, не легализация)

Коммит `befccda1` (`queue: record #214 as merged and #217 as a merged slice`, автор Phonezzzz,
2026-12-06) поднял ревизию 5 → 6 прямой правкой `docs/team/queue.yaml` и `STATE.md`, без `queue.py`,
без CAS-проверки и без `validate_transitions`. Фактически в нём:

- `MERGESTORM-212` переведён `blocked → done` с `merged_sha` и строковым `evidence`;
- у `E05-T03` снят `claim` и статус изменён `in_review → needs_refinement` вручную, без `release`.

Запись хранится как историческая и не легализуется: действующая таблица `ALLOWED_TRANSITIONS`
не содержит ни `blocked → done`, ни `in_review → needs_refinement` (из `in_review` допустимы только
`done`, `in_progress`, `blocked`), поэтому `queue.py` отклонит оба перехода и сегодня, а `merged_sha`
и `evidence` из этого коммита не проходили проверку `close` по фактам GitHub (MERGED, base `main`,
точный SHA, объявленный scope). Повторять этот путь запрещено: закрытие тикета — только штатной
операцией после проверки факта merge; механизм reconcile (Q7 `DEC-GOV-QUEUE-01-001`) остаётся
отдельным планом и здесь не вводится.
