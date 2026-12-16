# E06: состояние браузера в UI — seam-требование Interaction

**Статус:** реализовано срезом browser state projection
(`pr-interaction-e06-browser-state`): проекция в
`core/browser_service.py`, reader в `server/http/common/browser_state.py`,
факт в `GET /ui/api/target-state` за verified-owner гейтом, рендер в
UI. Отклонение от §3.1 с обоснованием: enum lease дополнен scoped
`not_held` (в этом процессе сессия lease не удерживает и stranded
lease нет) — док не покрывал чистое отсутствие, а `unknown` там
утверждал бы незнание, которого нет; flock чужих процессов чтением
не пробуется. Привязка к Run остаётся seam Execution (§3.2).

**Baseline:** `3ae51aed` (origin/main на момент среза)
**Двигатель / worktree:** Interaction / `Slavikai-e06-bridge-state`,
ветка `pr-interaction-e06-bridge-state`
**Контекст:** roadmap E06 — «открыто полное отображение цели, действия,
approval, effects, verification, процессов, состояния browser/bridge,
STOP и финала». Этот срез закрывает отображение состояния bridge по
существующему факту; состояние браузера честно показано как unknown,
потому что серверного факта для UI не существует. Этот документ —
требование на недостающий факт, а не его реализация.

## 1. Фактическое состояние на baseline

- Факт моста существует: `DesktopHealthReader`
  (`server/http/common/desktop_health.py`) читает реестр
  неподтверждённых остановок демона (`host.desktop.stop_state`,
  read-only, без doctor и spawn) и отдаёт typed
  known/unknown/not_configured. До этого среза факт жил только в
  owner-diagnostics (`GET /ui/api/diagnostics`), UI его не дёргал.
- Факта браузера для UI не существует. `BrowserService`
  (`core/browser_service.py`) держит сессии в приватной map по ключу
  профиля и список неподтверждённых lease; экземпляр живёт внутри
  `tools/desktop_browser_tool.py`. Read-only snapshot API нет,
  серверного реестра живых browser-сессий, который мог бы прочитать
  HTTP-слой, нет; в `server/http` browser session/lease/profile не
  отдаётся ни одним payload.
- UI состояние target не показывал вообще: среда «Этот компьютер»
  выбиралась и отображалась без единого утверждения о доступности
  моста или браузера; пользователь узнавал о проблеме только по
  упавшему действию.

## 2. Что этот PR доказывает (Interaction-сторона)

- `GET /ui/api/target-state` — owner-only (тот же gate, что вход в
  desktop mode; member/automation получают явный 403 и никакого
  факта) — отдаёт существующий bridge-факт с серверным `read_at` и
  явный `browser: null`.
- UI в среде «Этот компьютер» рендерит факт fail-closed:
  known/unknown/not_configured различаются, malformed count не
  читается как значение, absent ничего не утверждает, свежесть
  показана временем чтения, устаревший факт маркируется, а не
  выдаётся за текущий. Формулировка утверждает только отвеченный
  registry read и счётчик неподтверждённых остановок рабочего стола
  (desktop-реестр; host-процессы вне его); готовность
  desktop control и capabilities не заявляются — этот read их не
  доказывает.
- Браузер рендерится явным «состояние неизвестно», пока факта нет.
  Клиент состояние не изобретает.

## 3. Seam-требование: read-only проекция состояния браузера

Interaction нужен серверный факт о browser target, который UI может
показать честно, не дёргая tool runtime и не создавая второй
механизм владения сессией.

### 3.1 Состав факта

- Наличие живой browser-сессии для principal/профиля вызывающего:
  `present` / `absent` / `unknown` (нечитаемо — unknown, не absent).
- Состояние lease профиля: удерживается этой сессией /
  неподтверждённый lease существует / неизвестно. Счётчик
  неподтверждённых lease — только если он не раскрывает чужие
  principal; иначе boolean для своего профиля.
- Класс профиля (например, owner/member/automation scope), без
  путей, URL, заголовков страниц и содержимого: UI показывает
  состояние target, а не данные браузера.
- `read_at` серверного чтения, как у bridge-факта; устаревание
  маркируется клиентом по тому же правилу.

### 3.2 Владелец и границы

- Источник — владелец browser resource (Interaction:
  `core/browser_service.py`, `core/browser_lease.py` по ENGINES.md),
  проекция регистрируется в серверно-читаемое место владельцем
  экземпляра сервиса, а не собирается HTTP-слоем из приватных полей.
- Проекция read-only: чтение не создаёт сессию, не берёт и не
  отпускает lease, не запускает браузер (тот же принцип, что
  stop_state read у моста: наблюдение не создаёт наблюдаемое).
- Principal isolation: факт отдаётся только владельцу профиля;
  member не видит installation-состояние и чужие сессии; отказ
  явный, без oracle существования чужой сессии.
- Привязка к Run (какой Run держит сессию) — семантика Execution;
  если UI понадобится показывать владельца-Run, это отдельный seam
  к Execution, не поле, изобретённое Interaction.

### 3.3 Acceptance

- UI в среде «Этот компьютер» показывает состояние браузера по
  факту: сессия есть/нет/неизвестно, lease-состояние, свежесть;
  stale маркируется.
- Негативные тесты двух principals: чужая сессия неотличима от
  отсутствующей, member не получает installation-факт.
- Чтение факта не имеет side effect: тест доказывает, что snapshot
  не создаёт сессию/lease и не запускает backend.
- Claim/roadmap обновляются по доказанному объёму; до реализации
  seam браузер в UI остаётся явным unknown.
