# E06: отображение цели/действий/approval/процессов/финала — seam недостающих фактов

**Статус:** отображение по существующим фактам реализовано срезом
`pr-interaction-e06-display` (Auto run strip в chat lane, risk/свежесть/
blocking/executing в decision panel, fail-closed битые options, убраны
выдуманные pool_size/plan_revision/goal/tool-summary). Этот документ —
требование на факты, которых не существует; клиент их не изобретает.

**Baseline:** `dbf3ced9` (origin/main на момент среза)
**Двигатель / worktree:** Interaction / `Slavikai-e06-display`,
ветка `pr-interaction-e06-display`
**Контекст:** roadmap E06 — «открыто полное отображение цели, действия,
approval, effects, verification, процессов, STOP и финала». STOP и
состояние bridge/browser закрыты предыдущими срезами; effects/
verification/outcome — K-7 Execution, здесь только ссылка.

## 1. Что существует и уже показано

- Цель: `plan.goal` (PlanPanel) и `autoState.goal` (workspace-заголовок
  и chat run strip). Пустая/нечитаемая цель stated явно, не blank.
- Действия: live tool activity, шаги плана с `allowed_tool_kinds`,
  computer events в workspace. Без execution_summary/stop_reason_code один
  trace_id доступен в рабочей области как трассировка и не создаёт
  карточку инструмента в обычном чате.
- Approval: decision packet (summary/reason/options с risk low/medium/
  high, blocking, updated_at). Нечитаемый risk — `unknown`, битые
  options — fail-closed без кнопок, executing виден без кнопок.
- Процессы: счётчик активных исполнителей только по известным
  active-статусам `coders`; bridge stop-registry counter в target-state.
- Финал: terminal-статус Auto/плана/задачи, error, свежесть
  `updated_at` в chat и workspace.

## 2. Недостающие факты (seam)

### 2.1 Worker/process факты Auto

Факт: Auto preset честно не имеет planner/coders/merge — `coders: []`,
`planner: {}`, `merge: {}` в каждом состоянии (`core/auto_preset.py`),
`pool_size` удалён сервером как progress theatre. UI считает активных
исполнителей по `coders`, но сервер список никогда не наполняет:
отображение процессов Auto — пустой класс, а не доказанное «один
исполнитель».

Владелец факта: Execution (семантика Run и его исполнителей).
Требование: если появятся реальные worker/process сущности Run —
typed read-only проекция в workflow snapshot (id, статус из закрытого
enum, updated_at; неизвестный статус — explicit unknown), principal-
scoped, без раскрытия чужих Run. До этого UI не показывает выдуманный
pool/worker count.
Acceptance: UI показывает процессы только из проекции; absent —
ничего не утверждает; unknown-статус не считается активным и не
прячется; тесты known/unknown/stale/denial на клиенте.

### 2.2 Локальные Desktop-процессы вне bridge scope

Факт: `run_stop` settlement перечисляет свои области в `covers`
(`host_bridge_processes` и/или `workspace_processes` с E04-T05 срез 3);
локальные Desktop-процессы вне bridge-реестра фактом не покрыты, их
cleanup не входит в settlement.
Владелец: Execution/Host Bridge контракт K-12/K-5. UI формулировки
обязаны сохранять scope-оговорку, пока факта нет.
Acceptance: отдельный typed факт с явным scope и read_at за
verified-owner гейтом (прецедент target-state), либо явное решение,
что scope не расширяется.

### 2.3 Effects/verification/outcome

K-7 Execution: привязка effects/verification/outcome к RunState —
не Interaction. UI не строит outcome из текста финального сообщения,
audit_log плана или MWV report как доказательство результата.
Acceptance: read-only RunState projection от Execution; Interaction
рендерит fail-closed (unknown явный, свежесть, denial без oracle).
Статус 2026-12-20: projection подключена серверно
(`GET /ui/api/sessions/{session_id}/runs/{run_id}/projection`, denial без
oracle, unknown процессов явный); UI-рендер поверх неё ещё открыт.
Контракт приватности для будущего рендера (DOT P3 по #556): `run.goal`
в projection — приватный пользовательский контент владельца, не
log-safe метка; рендерить только владельцу сессии, не логировать и не
класть в аналитику/телеметрию.
