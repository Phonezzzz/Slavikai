# Сверка промптов, Goals и расписаний под паузой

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
| `docs/team/prompts/buffy.md` | согласован | конфликт | роль PM/BA и право записи `queue.yaml` против read-only мандата |
| `docs/team/goals.md` | согласован | конфликт | заголовок «Buffy — PM / BA»; сама цель не даёт полномочий |
| `docs/team/schedules.md` | согласован | согласован | исправлена устаревшая формулировка `revision +1`; добавлено поведение под паузой |

Механизм очереди:

- `prompts/buffy.md` ссылается на ветку `governance/queue`, CAS-commit поверх прочитанного
  commit и `queue.py show`; close PR не упоминается.
- `goals.md` требует CAS-claim и закрытие «по факту GitHub»; `claim-ref` и close PR
  отсутствуют.
- `schedules.md` после правки: событие `[BUFFY]` даёт CAS-правку в `governance/queue`,
  §4 фиксирует, что под паузой `claim`/`review`/`release`/`close` отклоняются, а
  `show`/`check` и эта сверка работают.

## 2. Конфликт роли Buffy

Факты в репозитории:

- `docs/team/prompts/buffy.md:1` — «Buffy — Project Manager / Business Analyst»;
  строка 3 прямо заменяет прежнюю роль Ticket Refinement Specialist;
- `docs/team/prompts/buffy.md`, раздел «Полномочия» — «Вести `docs/team/queue.yaml`»;
- `docs/team/TEAM.md:29` — та же роль с очередью и приоритетами;
- `docs/team/goals.md:7` — «Buffy — PM / BA».

Действующий мандат этой сессии: Buffy — Ticket Refinement Specialist без управленческих и
merge-полномочий, с запретом менять файлы репозитория, создавать commits/branches и делать
push. Поэтому запись `queue.yaml` от Buffy одновременно нарушает read-only мандат и не имеет
per-agent ограничения на стороне GitHub (см. блокер прав в PR #220).

Предложение (не применено, меняет полномочия — нужно решение Owner/TD):

```diff
--- docs/team/prompts/buffy.md
+++ docs/team/prompts/buffy.md
@@
-# Buffy — Project Manager / Business Analyst
+# Buffy — Ticket Refinement Specialist
@@
-Постоянная инструкция. Заменяет прежнюю роль Ticket Refinement Specialist.
+Постоянная инструкция. Роль — подготовка пакетов и сверка состояния, без записи очереди.
@@
-- Вести `docs/team/queue.yaml`: приоритет, порядок, `depends_on`, `refinement`,
-  `status: ready | needs_refinement | paused`, `blocker`, `note`. Каждая правка — CAS-commit
-  поверх прочитанного commit ветки `governance/queue` и новый `updated_at`; `updated_by` — журнал.
+- Готовить предложение правки `docs/team/queue.yaml` (приоритет, `depends_on`, `refinement`,
+  `blocker`, `note`) и передавать его владельцу записи; сам `governance/queue` Buffy не пишет.
```

Сопутствующие правки при этом решении: `docs/team/TEAM.md:29` (роль и запреты),
`docs/team/TEAM.md:64` (владелец очереди), `docs/team/goals.md:7` (заголовок). Запись
`governance/queue` остаётся у Muse (implementation-поля) и Owner (mode/worktrees); Buffy
готовит пакеты и проверяет состояние.

Точный вопрос Owner/TD: **сохраняется ли за Buffy право CAS-записи в `governance/queue`
(тогда read-only мандат этой сессии отменяется и должен быть заменён явно), или роль
фиксируется как read-only Ticket Refinement Specialist с правками выше?** До ответа
действует текущий read-only мандат; prompt и Goals не изменялись.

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
- сверка артефактов и расхождения зафиксированы в docs/team/pause-audit.md;
- роль Buffy: <read-only Ticket Refinement Specialist | PM/BA с записью очереди>;
  соответствующие правки промпта, Goals и TEAM внесены отдельным PR;
- гейты implementation PR не менялись.

Разрешаю снять паузу командой:
python scripts/team/queue.py mode --resume --order <URL этого распоряжения>
```

Пока строка о роли не заполнена и правки не внесены, resume неполон: распоряжение должно
называть одно из двух состояний роли, иначе конфликт остаётся неразрешённым.
