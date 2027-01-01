# Host Bridge

Опциональный компонент среды `This computer`: desktop observe/control на ПК
владельца (Linux, Wayland-сессия) через локальный AF_UNIX сокет. Для чата,
workspace и HTTP API он не нужен; без него desktop-цель просто недоступна.

## Состав

- Worker: `python -m host_bridge` — демон под UID владельца (никогда root),
  слушает только `$XDG_RUNTIME_DIR/slavikai/host-bridge.sock` (каталог `0700`,
  сокет `0600`); без `XDG_RUNTIME_DIR` отказывается стартовать.
- Broker: `python -m host_bridge.broker_server` — отдельная spawn-поверхность
  confined worker'а (split boundary): закрытый протокол на
  `$XDG_RUNTIME_DIR/slavikai/host-bridge-broker.sock`, тот же UID
  (SO_PEERCRED). Confinement + broker включены по умолчанию; недоступный broker
  или Landlock — typed отказ старта (fail-closed), молчаливого unconfined
  fallback нет. Явный opt-out: `SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled` /
  `SLAVIK_HOST_BRIDGE_BROKER=disabled` в unit worker'а.
- Честное исключение: у самого broker'а OS FS-границы нет; split сужает
  spawn-поверхность до этого малого процесса и его закрытого протокола, но не
  изолирует broker от файлов владельца.

## Установка

Готовые systemd **user**-unit примеры с полными комментариями по hardening и
порядку запуска лежат в [`../deploy/`](../deploy):

- [`slavikai-host-bridge-broker.service.example`](../deploy/slavikai-host-bridge-broker.service.example) — broker, стартует первым;
- [`slavikai-host-bridge.service.example`](../deploy/slavikai-host-bridge.service.example) — worker, тянет broker через `Wants=`.

Ставятся оба unit'а вручную владельцем (`cp` в `~/.config/systemd/user/`,
`systemctl --user daemon-reload`, `systemctl --user enable --now ...` — точные
команды в шапке каждого примера). Worker без broker при default-on откажется
стартовать — это задумано, не баг. После рестарта broker'а worker нужно
перезапустить: reconnect нет, desktop/process capabilities до рестарта
typed-unavailable, fs/diag продолжают работать.

Пути в примерах (`WorkingDirectory=/opt/slavikai`,
`ExecStart=/opt/slavikai/venv-prod/bin/python -m host_bridge`) поправь под свой
checkout и venv.

## Границы

- Consent и цель проверяются до эффекта; password-поля и elevation агент не
  трогает и останавливается с явным отказом. STOP-семантика — Execution,
  Host Bridge — target adapter.
- Контракт K-5 и архитектура: [`../docs/architecture/`](../docs/architecture),
  сценарий 4 в [`../docs/USABLE.md`](../docs/USABLE.md).
