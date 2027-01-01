# UI

Текущий browser UI SlavikAI (React + Vite + TypeScript). Backend раздаёт собранный
UI сам: `/` и `/ui/` — приложение, `/ui/workspace` — workspace-экран,
`/ui/assets/` — статика сборки. Отдельный UI-сервер в production не нужен.

## Основные элементы интерфейса

- Один компактный выбор модели рядом с вводом сообщения. Если модель не выбрана,
  попытка отправки открывает выбор и оставляет текст и вложения в поле ввода.
  После подтверждённого выбора отправка выполняется только новым нажатием `Send`.
  `Configure model connections` открывает `Settings → Models and connections`;
  пустой список и недоступный каталог не означают, что есть рабочая модель.
- Компактная кнопка доступа показывает последний прочитанный профиль текущего
  чата (или недоступность статуса). По нажатию открывает прежнюю панель управления
  доступом: явные подтверждения опасного режима и approvals не отменены.
- Workspace: начальный `Overview`, `Files` и `Changes` через выбор представления,
  `Terminal` отдельной кнопкой. Панели появляются по запросу; встроенного
  браузера в этом workspace нет.
- `Settings → Connectors → GitHub` — запрос импорта для текущего чата, не вход в
  аккаунт GitHub. Штатный clone-исполнитель здесь недоступен; импорт на подключённый
  компьютер не реализован. Запрос не равен выполненному clone; MCP Store
  не заявлен.
- Для ручной озвучки (`Listen`) нужны модель текущего чата, настроенный backend
  речи и сохранённое отдельное согласие владельца в `Settings → Models and connections → Manual read aloud`.
  Выбранный текст отправляется провайдеру речи, возможны расходы; отзыв согласия
  блокирует новые запросы. Это не grant агенту на TTS/STT и не доступ к микрофону.

## Сборка

Требуется Node.js 20 (см. `../.nvmrc`) и npm. Из корня репозитория:

```bash
make ui-ci      # npm ci в ui/
make ui-build   # npm run build -> ui/dist/
```

Эквивалентно вручную: `cd ui && npm ci && npm run build`.

`ui/dist/` в git **не коммитится** (он в `.gitignore`): сборка — часть установки
(`make install-beta` делает `ui-ci` + `ui-build`). Без собранного `ui/dist/index.html`
backend жив, но `/healthz` честно показывает `status=degraded`, `ui_built=false`.

## Разработка

```bash
make ui-type    # npm run typecheck (tsc --noEmit)
make ui-test    # npm test (vitest run)
```

Рабочий локальный путь — собрать UI и запустить backend
(`SLAVIK_ALLOW_UNAUTH_LOCAL=true make run`, см. корневой README), после изменений
UI пересобрать `make ui-build`. `make ui-dev` запускает Vite dev-сервер, но proxy
к backend в `vite.config.ts` не настроен, а UI ходит в относительный `/ui/api/*`,
поэтому сам по себе он с backend не свяжется.

Атрибуции: [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md). Внутренние UI-гайдлайны:
[`Guidelines.md`](Guidelines.md).
