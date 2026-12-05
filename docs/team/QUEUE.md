# Единая очередь: контракт состояния

## 1. Что чем является

- **GitHub** — факты о коде: коммиты, ветки, PR, checks, reviews, merge SHA. Эти факты не
  копируются в файлы. Если файл утверждает «merged», а GitHub этого не показывает, прав
  GitHub, а файл содержит дефект.
- **`docs/team/queue.yaml`** — единственный источник того, что нельзя вывести из GitHub:
  режим проекта, порядок и приоритет, зависимости, назначение на worktree, блокеры с
  условием снятия, решения по тикетам, audit-ссылки.
- **`STATE.md`** — генерируемая проекция `queue.yaml`. Вручную не редактируется; расхождение
  ловится проверкой в `make check-contracts`.
- **`ROADMAP.md`** — объём и зависимости, не статусы. `docs/runtime_contract_claims.json` —
  capability-truth, к очереди не относится.

GitHub assign не является захватом задачи, CODEOWNERS не даёт merge-полномочий. Оба
механизма для этого не используются.

## 2. Схема

```yaml
version: 1
mode: active            # active | paused
mode_reason: "..."      # обязательно при paused
mode_changed_at: "YYYY-MM-DD"
resume_requires: "..."  # при paused
updated_at: "YYYY-MM-DD"
updated_by: buffy       # buffy | muse | dot | td | owner

policy:
  stall_after_hours: {ready: 24, in_progress: 8, in_review: 12, main_red: 2}

worktrees:
  Slavikai-rebuild:
    path: /home/ki/Project/Slavikai-rebuild
    stream: A
    approved: true

tickets:
  - id: E03-T10                 # уникальный
    title: "..."
    epic: E03
    stream: A
    status: blocked             # ready|in_progress|in_review|blocked|needs_refinement|paused|done
    priority: 10                # меньше — раньше
    depends_on: [E03-T09]
    worktree: Slavikai-rebuild  # ключ из worktrees; для done/needs_refinement может быть null
    branch: pr-e03-t10-...
    pr: 213                     # номер PR или null
    merged_sha: null            # обязателен при done
    refinement: docs/refinement/E03-T10.md   # обязателен при ready
    evidence: null              # ссылка на доказательство при done
    blocker: {reason: "...", gate: "...", unblock: "...", owner: "owner|td|muse"}
    audit: {state: "none|planned|done", report: null}
    note: "..."
    updated_by: buffy
    updated_at: "YYYY-MM-DD"
```

Правила валидации (`scripts/team/queue.py`):

1. Уникальные `id`; зависимости существуют и не образуют цикл.
2. `status` из перечисления; `ready` требует существующий файл `refinement`.
3. `blocked` требует `blocker.reason` и `blocker.unblock`.
4. `done` требует `pr`, `merged_sha`, `evidence`.
5. `in_progress`/`in_review` требует `worktree`, `branch` и номер PR либо явный `note`
   о том, что PR ещё не открыт.
6. Один `in_progress` на worktree.
7. `worktree` — ключ из `worktrees`; неразрешённое дерево (`approved: false`) даёт
   предупреждение в проекции, а не скрывается.

## 3. Владение полями

| Поле | Buffy | Muse | DOT |
|---|---|---|---|
| `mode`, `mode_reason`, `resume_requires` | по распоряжению Owner | — | — |
| `priority`, `depends_on`, `refinement`, `status` (`ready`/`needs_refinement`/`paused`) | да | только `needs_refinement` при отказе от пакета | — |
| `worktree`, `branch`, `pr`, `merged_sha`, `evidence`, `status` (`in_progress`/`in_review`/`done`) | — | да | — |
| `blocker` | да | да (свой блокер реализации) | да (факт блокера) |
| `audit` | — | — | да |
| `note` | да | да | да |

Правки одного поля разными ролями одновременно создают текстовый конфликт, а не скрытое
расхождение; конфликт разрешается по владельцу поля.

## 4. Жизненный цикл

```
needs_refinement ──(Buffy: пакет)──▶ ready ──(Muse: claim)──▶ in_progress
                                        │                          │
                                        │                          ▼
                                        └──(Buffy: блокер)── blocked ──▶ in_review ──(merge)──▶ done
```

- **Claim:** первый коммит PR-ветки, меняющий `status: in_progress`, `worktree`, `branch`.
  До этого коммита работа не начата. Атомарность обеспечивает Git-конфликт двух претендентов
  на один тикет; повторный захват обнаруживает DOT.
- **in_review:** PR открыт или обновлён; номер PR записан.
- **done:** Muse записывает точный `merged_sha` и ссылку на evidence после подтверждения
  merge на GitHub.
- **blocked:** конкретный gate и условие снятия, а не «ждём».
- Одна запись очереди обновляется в том же PR, что и работа; отдельный docs-PR не нужен.

## 5. Проверка и проекция

```bash
python scripts/team/queue.py check     # схема + отсутствие дрейфа STATE.md
python scripts/team/queue.py write     # перегенерировать блок в STATE.md
python scripts/team/queue.py show      # сводка очереди в stdout
```

`check` включён в `make check-contracts`, поэтому расхождение очереди и STATE ломает CI.
Проекция детерминирована: одинаковый `queue.yaml` даёт одинаковый текст.

## 6. Пропущенные события и восстановление

Журнала событий нет. Восстановление — сверка: `git fetch`, `gh pr list --state open`,
`git ls-remote origin refs/heads/main`, содержимое `queue.yaml`, затем действие по
фактическому состоянию. Запись `updated_at` показывает, когда очередь сверялась в последний
раз; устаревшая дата — повод для внепланового аудита DOT, а не для повторного выполнения
уже сделанного.

## 7. Чего не делать

- Не писать статус в ROADMAP, Slack, PR-описание и STATE одновременно.
- Не заводить вторую очередь или «сводный план» для DOT.
- Не помечать `done` без merge SHA; не помечать `ready` без пакета.
- Не использовать assign/CODEOWNERS как захват или мандат.
