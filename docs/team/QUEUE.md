# Единая очередь: контракт состояния

## 1. Что чем является

- **GitHub** — факты о коде: коммиты, ветки, PR, checks, reviews, merge SHA, claim-refs.
  Эти факты не копируются в файлы. Если файл утверждает «merged», а GitHub этого не
  показывает, прав GitHub, а файл содержит дефект.
- **`docs/team/queue.yaml`** — единственный источник того, что нельзя вывести из GitHub:
  режим проекта, порядок и приоритет, зависимости, назначение на worktree, блокеры с
  условием снятия, решения по тикетам, audit-ссылки, claim-записи.
- **`STATE.md`** — генерируемая проекция `queue.yaml`. Вручную не редактируется; расхождение
  ловит `queue-check` (цель внутри `make check`).
- **`ROADMAP.md`** — объём и намеренный порядок работ, не статусы и не исполняемые
  зависимости. Если ROADMAP и очередь расходятся в порядке, для старта и merge действует
  `queue.yaml`, а расхождение — дефект, который исправляет Buffy.
- **`docs/team/rollout.md`** — состояние и порядок включения самой модели. Это governance,
  а не operational state: тикеты модели в очередь не попадают.
- **`docs/runtime_contract_claims.json`** — capability-truth, к очереди не относится.

GitHub assign не является захватом задачи, CODEOWNERS не даёт merge-полномочий.

## 2. Схема

```yaml
version: 2
revision: 1                 # целое, каждая правка +1 (см. §5)
mode: active                # active | paused
mode_reason: "..."          # обязательно при paused
mode_changed_at: "YYYY-MM-DD"
resume_requires: "..."      # при paused
updated_at: "YYYY-MM-DD"
updated_by: buffy           # buffy | muse | dot | td | owner

policy:
  stall_after_hours: {ready: 24, in_progress: 8, in_review: 12, main_red: 2}

worktrees:
  Slavikai-rebuild:
    path: /home/ki/Project/Slavikai-rebuild
    stream: A
    approved: true          # false = работать нельзя, только blocked с решением Owner

tickets:
  - id: E03-T10               # уникальный
    title: "..."
    epic: E03
    stream: A
    status: blocked           # ready|in_progress|in_review|blocked|needs_refinement|paused|done
    priority: 10              # меньше — раньше
    depends_on: [E03-T09]     # только id из этой же очереди
    worktree: Slavikai-rebuild
    branch: pr-e03-t10-...
    pr: 213
    merged_sha: null          # обязателен при done: полный 40-hex merge SHA
    refinement: docs/refinement/E03-T10.md   # обязателен при ready
    evidence: null            # при done: ссылка на CI/review/тесты, называет PR или SHA
    claim:                    # при in_progress/in_review
      ref: refs/heads/claims/E03-T10
      base_main: "<40-hex SHA origin/main на момент claim>"
      queue_revision: 41      # ревизия очереди, по которой сделан claim
      worktree: Slavikai-rebuild
      branch: pr-e03-t10-...
      by: muse
      at: "2026-12-05T10:00:00+00:00"
    claim_legacy: false       # true только для PR, открытых до включения протокола
    blocker: {reason: "...", gate: "...", unblock: "...", owner: "owner|td|muse"}
    audit: {state: "none|planned|done", report: null}
    note: "..."
    updated_by: muse
    updated_at: "2026-12-05T10:12:31+00:00"
```

## 3. Правила валидации (`scripts/team/queue.py check`)

1. `version: 2`, целочисленная `revision ≥ 1`, `mode` из перечисления; при `paused` есть
   `mode_reason` и `resume_requires`.
2. Уникальные `id`; зависимости существуют, не самоссылаются и не образуют цикл.
3. `status` из перечисления.
4. `blocked` требует `blocker.reason` и `blocker.unblock` и не держит `claim`.
5. `needs_refinement` требует `note` или `blocker` с причиной.
6. `ready` требует существующий файл `refinement`, все `depends_on` в `done`, отсутствие
   `blocker` и отсутствие `claim`. Наличие файла — не единственное условие допуска.
7. `in_progress`/`in_review` требуют `worktree`, `branch`, валидный `claim` (или
   `claim_legacy` для миграционного PR) и разрешённый worktree; `in_review` требует `pr`.
8. `claim.ref` ровно `refs/heads/claims/<ID>`, `claim.base_main` — 40-hex, `claim.queue_revision`
   меньше текущей `revision`, `claim.worktree`/`branch` совпадают с полями тикета.
9. `done` требует `pr`, точный 40-hex `merged_sha`, `evidence`, называющее `#PR` или SHA, и
   освобождённый `claim`.
10. Один активный тикет на worktree. Worktree с `approved: false` недопустим в `ready`,
    `in_progress` и `in_review` (это не предупреждение, а ошибка проверки); `blocked`,
    `paused` и `done` лишь хранят историю такой записи.
11. `--previous <ref>` дополнительно проверяет: `revision` ровно +1, допустимость перехода
    статуса, право роли на изменённые поля и на новый статус, обязательный `updated_at`,
    запрет удаления тикетов и запрет выставлять `claim_legacy` на новом старте.
12. `--remote <name>` сверяет claim-refs с удалённым репозиторием: ref существует, а
    `base_main`/`queue_revision` в нём совпадают с очередью.

## 4. Владение полями

| Поле | Buffy | Muse | DOT | TD | Owner |
|---|---|---|---|---|---|
| `mode`, `mode_reason`, `resume_requires`, `worktrees` | — | — | — | — | да |
| `priority`, `depends_on`, `refinement`, `status` (`ready`/`needs_refinement`/`paused`/`blocked`) | да | `needs_refinement` | — | — | да |
| `worktree`, `branch`, `pr`, `merged_sha`, `evidence`, `claim`, `claim_legacy`, `status` (`in_progress`/`in_review`/`done`/`blocked`/`ready`) | — | да | — | — | да |
| `blocker` | да | да (свой блокер реализации) | да (факт) | да (факт) | да |
| `audit` | — | — | да | да | да |
| `note` | да | да | да | да | да |

Владелец изменения — `updated_by` тикета; `check --previous` отвергает правку чужого поля.
Две роли, правящие разные поля одного тикета в один момент, получают текстовый конфликт в
`queue.yaml`; конфликт разрешается по владельцу поля, а не «кто последний запушил».

## 5. Сериализация записи и ожидаемая ревизия

- `revision` монотонна: каждая правка увеличивает её ровно на 1 и обновляет `updated_at`/
  `updated_by`. Две параллельные правки от одной базы дают конфликт на строке `revision` —
  это и есть проверка ожидаемой ревизии; повторная правка делается после rebase и
  перечитывания очереди.
- `--previous origin/main` выполняется локально и внутри `make git-check`, а в CI — если база
  содержит `docs/team/queue.yaml`. Первое введение очереди базы не имеет, и проверка честно
  сообщает об этом, а не молчит.
- Правка очереди едет в том же PR, что и работа, кроме закрытия после merge (§7).

## 6. Claim: видимый захват до реализации

Claim — не запись в файле, а **атомарное создание git-ref** `refs/heads/claims/<TICKET>` на
origin. Порядок обязателен:

```bash
git switch -c pr-<ticket> origin/main
python scripts/team/queue.py claim <TICKET> --worktree <W> --branch pr-<ticket>
git add docs/team/claims/<TICKET>.yaml docs/team/queue.yaml STATE.md
git commit -m "claim <TICKET>"
git push origin HEAD:refs/heads/claims/<TICKET>   # атомарный захват
git push -u origin HEAD                            # PR-ветка начинается с claim-коммита
```

- Успешный push claim-ref — единственное разрешение начинать реализацию. Первый коммит
  PR-ветки — claim, поэтому реализация и тесты физически не могут оказаться раньше него.
- Второй претендент на тот же тикет получает `non-fast-forward` (ref уже существует с
  независимой историей). Он не начинает работу, перечитывает очередь и берёт другой `ready`.
- `claim.queue_revision` фиксирует базу: claim, сделанный по устаревшей очереди, отвергается
  валидатором.
- Ветку `claims/<TICKET>` удаляют после закрытия тикета: `git push origin :refs/heads/claims/<TICKET>`.

## 7. Жизненный цикл

```
needs_refinement ──(Buffy: пакет)──▶ ready ──(Muse: claim-ref)──▶ in_progress
                                        │                            │
                                        │                            ▼
                                        └──(Buffy: блокер)── blocked ──▶ in_review
                                                                         │ merge PR
                                                                         ▼
                                                              close PR (done) ──▶ следующий ready
```

- **ready** — пакет полон, зависимости закрыты, блокеров нет. Muse проверяет это ещё раз
  своим `claim`.
- **in_progress** — claim-ref опубликован, ветка и worktree записаны.
- **in_review** — PR открыт, номер записан. Review и checks идут на текущем HEAD.
- **done** — только после merge. Fast-forward коммит не может содержать собственный SHA,
  поэтому закрытие вынесено в отдельный шаг: сразу после merge Muse выполняет
  `python scripts/team/queue.py close <TICKET> --pr <N> --sha <merge-sha> --evidence <...>`,
  открывает **close PR** (только `queue.yaml`, `STATE.md` и удаление claim-файла), получает
  review и merge. Merge close PR разблокирует зависимые тикеты.
- Пока close PR не влит, тикет остаётся `in_review`; это видимое состояние, а не забытый
  тикет. Простой сверх `in_review` порога фиксирует DOT.
- **blocked** — конкретный gate и условие снятия, а не «ждём».
- **Освобождение claim** без merge: `queue.py release <TICKET> --status ready|paused --note
  "<причина>"` и удаление claim-ref.

## 8. Проверка и проекция

```bash
python scripts/team/queue.py check                     # схема + проекция STATE
python scripts/team/queue.py check --previous origin/main  # + ревизия, переходы, владение
python scripts/team/queue.py check --remote origin      # + claim-refs на origin
python scripts/team/queue.py write                      # перегенерировать блок в STATE.md
python scripts/team/queue.py show                       # сводка очереди в stdout
```

`queue-check` — цель `make queue-check`, включённая в полный `make check`. Дрейф ловит именно
она (плюс `make git-check`), а не `check-contracts`: там проверяется source-of-truth registry.
Сверяется только блок между маркерами `<!-- team-queue:begin -->` / `<!-- team-queue:end -->`;
остальной текст STATE.md генератор не трогает и не проверяет.

## 9. Пропущенные события и восстановление

Журнала событий нет. Восстановление — сверка: `git fetch --prune`, `gh pr list --state open`,
`git ls-remote origin refs/heads/main 'refs/heads/claims/*'`, содержимое `queue.yaml`, затем
действие по фактическому состоянию. `updated_at` показывает, когда очередь сверялась в
последний раз; устаревшая дата — повод для внепланового аудита DOT, а не для повторного
выполнения уже сделанного.

## 10. Чего не делать

- Не писать статус в ROADMAP, Slack, PR-описание и STATE одновременно.
- Не заводить вторую очередь или «сводный план» для DOT.
- Не помечать `done` без merge SHA; не помечать `ready` без пакета и закрытых зависимостей.
- Не начинать реализацию до опубликованного claim-ref.
- Не удалять тикеты: только `done`/`paused`.
- Не использовать assign/CODEOWNERS как захват или мандат.
