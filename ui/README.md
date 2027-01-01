# UI

Текущий browser UI SlavikAI (React + Vite + TypeScript). Backend раздаёт собранный
UI сам: `/` и `/ui/` — приложение, `/ui/workspace` — workspace-экран,
`/ui/assets/` — статика сборки. Отдельный UI-сервер в production не нужен.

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
