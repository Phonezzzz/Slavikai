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

Чтение идёт через `scripts/team/queue.py`; запись — командами того же скрипта, а там, где
команды нет (добавление тикета, точечная правка полей), — ручной CAS-записью по §12. Ветка не
checkout-ится.

## 3. Схема

Пример ниже показывает поля, а не текущее состояние: фактические значения — только в
`queue.yaml`. Не читайте `mode` из этого документа.

```yaml
version: 2
revision: 6                 # целое, +1 на каждый commit очереди
mode: active                # active | paused
mode_reason: null           # обязателен при paused
mode_changed_at: "YYYY-MM-DD"
resume_requires: null       # при paused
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

## 12. Чего нет в `queue.py`

`main()` принимает только `show`, `check`, `claim`, `review`, `release`, `close`, `mode`,
`init`. Двух операций нет:

1. **Добавление тикета.** Отдельной подкоманды нет — тикет появляется ручной CAS-записью:
   прочитать `origin/governance/queue`, добавить запись в `queue.yaml`, пересобрать `STATE.md`
   (`queue.state_document`), собрать commit с родителем ровно прочитанного tip
   (`git commit-tree <tree> -p <tip>`), запушить без force, затем
   `python scripts/team/queue.py check --since-previous`.
2. **Точечная правка полей.** `release` умеет только `ready|paused|needs_refinement` и
   обнуляет `worktree`/`branch`/`pr`/`claim`; `close` требует `in_review` и факта PR из
   GitHub. Любая другая правка — та же ручная CAS-запись.

`ALLOWED_TRANSITIONS` вдобавок не покрывает уже случившийся merge:

- `blocked -> done` недопустим, поэтому тикет, влитый без предварительного `in_review`,
  нельзя закрыть штатным `close`;
- `in_review -> needs_refinement` недопустим, поэтому частичный merge (срез влит, тикет
  остаётся неготовым) нельзя записать штатным `release`.

Ручная запись CAS не обходит: родитель — прочитанный tip, push без force, повтор отклоняется
как non-fast-forward. Отличие одно: `check --since-previous` на таком commit сообщает
недопустимый переход. Это известный разрыв валидатора, а не признак подлога; он указывается в
commit message. `queue.py` исполнитель очереди не правит — нужен отдельный тикет на подкоманды
`add`/`edit` и переходы для post-merge (`merged`, `partial-merge`).

## 13. Откат

Откат выполняется под паузой, до новых стартов, одним обратным commit, который восстанавливает
дерево до состояния перед governance PR. Диапазон коммитов берётся из фактической истории
(`git rev-list`), а не из жёстко записанного SHA. Merge-коммитов в `main` нет, поэтому
`revert -m 1` неприменим. После отката `make check` обязан быть зелёным, история — линейной.
