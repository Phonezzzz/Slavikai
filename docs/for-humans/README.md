# Human-facing docs

Пользовательские и эксплуатационные документы.

- [`DEPLOYMENT.md`](DEPLOYMENT.md) — production/deployment: быстрый beta-запуск,
  Cloudflare Access, фоновый режим и `make up-cloudflare`, systemd, проверка
  после старта (`/healthz`, `make smoke-prod`), clean/backup/restore состояния.
- [`RUNTIME_AUDIT.md`](RUNTIME_AUDIT.md) — датированный аудит runtime
  (2026-08-25: режимы, стриминг, TTS); исторический evidence-документ, не
  действующая инструкция — актуальное поведение определяет код.
- [`../agent/COMMAND_LANE_POLICY.md`](../agent/COMMAND_LANE_POLICY.md) — политика
  командного режима.

Быстрый старт и описание возможностей — в корневом [`README.md`](../../README.md),
карта всей документации — [`../README.md`](../README.md).
