# DEPLOYMENT (production)

Документ описывает минимальный production-сценарий запуска SlavikAI в текущей архитектуре backend+UI.

## 1) Требования

- Linux/macOS сервер с Python 3.12+.
- `git`, `make`, `venv`.
- Для UI-сборки: Node.js 20 (см. `.nvmrc`) + npm.

## 2) Быстрый beta-запуск (DeepSeek)

```bash
git clone <repo-url>
cd slavikai
cp .env.example .env
make install-beta
```

Минимальный `.env`:

```dotenv
SLAVIK_API_TOKEN=replace-with-a-long-random-automation-token
SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN=your-team.cloudflareaccess.com
SLAVIK_CLOUDFLARE_ACCESS_AUD=your-access-application-aud
SLAVIK_OWNER_EMAIL=owner@example.com
DEEPSEEK_API_KEY=replace-with-your-deepseek-key
```

`provider` для chat-модели поддерживает: `xai`, `openrouter`, `local`, `inception`,
`deepseek`, пользовательские OpenAI-compatible подключения (`custom-<id>`, создаются в
Settings) и модели подписки ChatGPT (`chatgpt-plan-<id>`; только для
проверенного Owner через Cloudflare Access в Cloudflare-режиме без
unauth-local bypass, при включённых effects и
`SLAVIK_CHATGPT_PLAN_LOCAL=true` — одной переменной недостаточно,
`make up-cloudflare` выставляет её сама. Подписочная модель действует
только в сессии Owner, не как global main/default и не как fallback).
`openai` как chat provider в runtime нет: OpenAI key используется для STT/TTS и, при явном выборе, remote embeddings.

После входа выбери `Settings → Models and connections → Default chat model`, загрузи live-список
DeepSeek models и сохрани выбранную модель. Конфиг `.run/model_config.json`
(persistent state, переживает смену дерева деплоя) будет создан автоматически;
новые сессии наследуют эту модель. В обычном чате можно выбрать другую модель. При отсутствии выбранной модели попытка отправки открывает компактный выбор и сохраняет текст и вложения; после выбора нужно снова нажать `Send`. Кнопка `Configure model connections` ведёт к настройкам подключений, а не запускает запрос к модели. API-ключи аналогично хранятся в
`.run/api_keys.json`, а env-ключи можно держать в `.run/.env` — файлы внутри
дерева кода (`config/api_keys.json`, `config/model_config.json`, `.env`)
мигрируют в `.run/` один раз при первом чтении и дальше не используются.

Дополнительные ключи/настройки:

```bash
# xAI (optional)
export XAI_API_KEY="..."

# optional: OpenRouter
export OPENROUTER_API_KEY="..."

# optional: Local endpoint (OpenAI-compatible)
export LOCAL_LLM_URL="http://localhost:11434/v1/chat/completions"
export LOCAL_LLM_API_KEY=""

# optional: Inception endpoint
export INCEPTION_API_KEY="..."
export INCEPTION_API_URL="https://api.inceptionlabs.ai/v1"

# optional: OpenAI key for STT/TTS and explicitly selected remote embeddings
export OPENAI_API_KEY="..."

# выбранная в UI модель должна быть доступна у настроенного провайдера
```

Запуск сервера:

```bash
make run-prod PROD_HOST=127.0.0.1 PROD_PORT=8000
```

Backend по умолчанию слушает только `127.0.0.1` за Cloudflare Access (туннель/TLS-прокси); внешний bind — только явный opt-in оператора, когда прокси/туннель на другом хосте и origin закрыт от всех, кроме него, и при выключенном `SLAVIK_ALLOW_UNAUTH_LOCAL` (bypass на не-loopback адресе сервер отвергает при старте). Значения-примеры из блока выше
(`your-team.cloudflareaccess.com`, `your-access-application-aud`,
`owner@example.com`) сервер отвергает при старте: замени их реальными
team domain, AUD приложения Access и email владельца.

Cloudflare email OTP остаётся единственным browser login: origin проверяет Access JWT через
team JWKS, включая signature, `iss`, `aud`, `exp`, `nbf` и email. `/v1/*` и `/slavik/*`
используют отдельный `Authorization: Bearer <SLAVIK_API_TOKEN>` lane. Bearer token не
аутентифицирует `/ui/api/*` и не должен передаваться browser UI.

Для локальной разработки без auth можно явно задать
`SLAVIK_ALLOW_UNAUTH_LOCAL=true`. Этот режим предназначен только для loopback/local development:
сервер отказывается стартовать с bypass на любом не-loopback адресе
(включая bind на все интерфейсы, LAN-адрес и hostname), проверка — до bind.

Границы ответственности, которые код проверить не может:

- Состав закрытой группы (member-allowlist) живёт в политике приложения
  Cloudflare Access, а не в коде: origin доверяет подписанному Access JWT и
  различает только owner по `SLAVIK_OWNER_EMAIL`, остальных вошедших считает
  member. Оператор обязан держать политику Access закрытой и вручную
  проверить вход member и отказ не-member.
- TLS и непубликация origin port — ответственность туннеля/reverse proxy;
  код не терминирует TLS и не знает, виден ли его порт снаружи.
- При старте сервер не пробует JWKS team domain (нет сетевой зависимости
  boot): опечатка в AUD/team domain ловится отказом на placeholder-значениях
  и ручной проверкой входа через Access, а не стартом. Placeholder-значения
  `SLAVIK_API_TOKEN`/`SLAVIK_ADMIN_TOKEN` из документации boot также
  отвергает: скопированный placeholder — публично известный Bearer-токен,
  а не рабочий credential. `/healthz` готовность
  auth не заявляет — зелёный healthz не означает, что browser login работает.

## 3) HTTP-конфиг (опционально)

Можно задать `config/http_server.json`:

```json
{
  "host": "127.0.0.1",
  "port": 8000,
  "max_request_bytes": 1000000
}
```

Либо переопределять переменными окружения:

- `SLAVIK_HTTP_HOST`
- `SLAVIK_HTTP_PORT`
- `SLAVIK_HTTP_MAX_REQUEST_BYTES`

## 4) Проверка после старта

```bash
curl -sS http://127.0.0.1:8000/healthz
curl -sS -H "Authorization: Bearer $SLAVIK_API_TOKEN" http://127.0.0.1:8000/v1/models
make smoke-prod
```

UI-проверку выполняй через домен за Cloudflare Access; прямой Bearer-запрос к `/ui/api/*`
должен возвращать `401`. `make smoke-prod` проверяет это автоматически:
Bearer → `/ui/api/settings` = `401`, без auth → `/ui/api/diagnostics` и
`/ui/api/metrics` = `401`, в `/healthz` нет `version`/`build_sha`; сервер с
включённым local bypass smoke не проходит. Bearer-токен smoke не отправляет
по plaintext HTTP на не-loopback адрес и не ходит через env-прокси
(`http_proxy`/`https_proxy` игнорируются: smoke говорит с origin напрямую).
Smoke целится в origin напрямую (loopback/внутренний адрес сервера), а не в
публичный домен за Cloudflare Access: против публичного домена Access отдаст
302 на login вместо ожидаемых 401, и smoke честно упадёт. Browser login
smoke не доказывает — нужен реальный вход через Access (owner и member).

`/v1/models` возвращает один публичный proxy model id `slavik`. Реальный provider/model
выбирается в Settings и не является публичным model id этого API.

## 5) Фоновый режим (без systemd)

### Запуск на своём компьютере через Cloudflare Access

Один раз настрой в Cloudflare Tunnel правило для домена SlavikAI с origin
`http://127.0.0.1:8000` и защити этот домен приложением Cloudflare Access.
Запуск предполагает установленную службу `cloudflared` и заполненные параметры
Cloudflare Access и владельца в `.env`.

Для установленной системной службы `cloudflared` один раз выполни
`make setup-cloudflare-token`. Вставь только значение токена в скрытый ввод
и нажми Enter. Команда хранит токен в файле `/etc/cloudflared/slavikai.token`
с доступом только для root, настраивает службу через `--token-file` и
перезапускает её. Повторять это нужно только при смене токена.

```bash
make up-cloudflare
```

Один раз собери интерфейс командой `make ui-build`. Повтори сборку после изменения
файлов UI. При обычном перезапуске достаточно `make up-cloudflare`. Команда
запускает production на loopback с обязательным входом,
выставляет opt-in флаг подключения подписки ChatGPT (сам по себе он недостаточен: нужны Cloudflare-режим без local bypass, включённые effects и проверенный Owner) и запускает службу туннеля при необходимости.
Если у туннеля уже настроен другой порт origin, передай его как
`make up-cloudflare CLOUDFLARE_ORIGIN_PORT=8001`. Сначала освободи этот порт,
если на нём работает сервер разработки.

Открой защищённый домен SlavikAI в браузере того же компьютера, войди как
проверенный Owner через Cloudflare Access (без local bypass, effects
включены) и выбери **Settings → Models and connections → ChatGPT subscription →
Sign in with ChatGPT**.
Для остановки приложения используй `make down-prod`. Эта команда оставляет
службу туннеля запущенной для её остальных маршрутов.

### Обычный production-запуск

```bash
make up-prod PROD_HOST=127.0.0.1 PROD_PORT=8000
make status-prod
make logs-prod
```

Остановка: `make down-prod`. Development background использует отдельные `make up/down/status/logs`
и окружение `venv`; не используй его как production-команду.

## 6) systemd

Используй `deploy/slavikai.service.example`: он запускает `venv-prod`,
слушает только localhost и пинит в unit `SLAVIK_HTTP_HOST`/`SLAVIK_HTTP_PORT`,
`SLAVIK_ALLOW_UNAUTH_LOCAL=false` + `SLAVIK_BROWSER_AUTH=cloudflare`,
`UMask=0077`. В unit сознательно нет `EnvironmentFile=`: systemd применяет
`EnvironmentFile` поверх `Environment=` независимо от порядка директив, и
случайный bypass (или host/port) в `.env` перекрыл бы пины. Вместо этого
приложение само грузит `<корень проекта>/.env` с `override=False` до
разрешения конфига: пины из unit уже в окружении процесса и выигрывают,
`.env` только дополняет незаданные значения (секреты). Не добавляй
`EnvironmentFile=` обратно; `WorkingDirectory` должен оставаться корнем
проекта (`/opt/slavikai`), откуда резолвится `.env`.

После добавления:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now slavikai
sudo systemctl status slavikai
```

## 7) Что важно проверить перед выкладкой

- `make check` проходит локально.
- UI собран (`make ui-build`), `ui/dist` актуален.
- `curl /healthz` возвращает `status=ok` и `ui_built=true` (`status=degraded` — UI не собран либо изолированное workspace-исполнение было недоступно при старте; смотри `checks`. Workspace-статус в `/healthz` — стартовая квалификация, не текущая готовность backend; текущую готовность owner смотрит в `GET /ui/api/diagnostics` за проверенной identity (Cloudflare Access или browser cookie; local bypass и Bearer её не открывают; там же `version`/`build_sha` — публичный `/healthz` их не отдаёт)).
- Логи сервера — JSON-lines (одна строка = один объект: `ts`, `level`, `logger`, стабильный `event`, `message` и allowlist полей `component`/`state`/`reason_code`/`run_id`/`session_id`); legacy free-text записи помечены `event=legacy`. Секретов, email, principal id и абсолютных путей в структурированных полях нет; внешняя конфигурация логирования, если задана, не перебивается.
- Метрики процесса — `GET /ui/api/metrics` за той же границей, что diagnostics (owner + проверенная identity): bounded счётчики auth-отказов, исходов diagnostics probe и наблюдений `/healthz` по стабильным кодам, без principal/run/session в лейблах. Scope процессный: с нуля при старте, reset на рестарте, не долговечные тоталы.
- Целевая модель видна в списке моделей выбранного провайдера в UI.
- Для выбранного провайдера выставлен корректный API key.
- Cloudflare Access email OTP открывает UI, а Bearer smoke-check проходит только для `/v1/*`.
- Plan/Agent используют provider с native tools: `deepseek`, `local`, подписку
  ChatGPT или custom-подключение после явной проверки квалификации модели. У
  `openrouter`/`xai`/`inception` native tools в текущем коде не заявлены; без такой
  проверки custom-подключение native tools не получает.
  Native tool adapter подписки ChatGPT сам по себе не означает квалифицированную
  связку connected-компьютера/Auto — она для подписочного маршрута не заявлена.
- Для local embeddings установлен beta bundle; `Settings → Memory → Local model availability`
  отличает наличие файлов от активированного runtime. При выборе OpenAI embeddings
  состояние локальной библиотеки к удалённому сервису не относится; UI сообщает,
  что его доступность не проверялась, и не заявляет готовность.
- В обычном чате есть один компактный выбор модели; при отсутствии модели попытка
  отправки сохраняет черновик/вложения, а выбор сам ничего не отправляет. Проверяй
  каталог, явный выбор и последующее нажатие `Send` раздельно.
- Компактная кнопка доступа показывает последнюю прочитанную конфигурацию профиля
  текущего чата. Панель открывается по запросу; наличие выбранного профиля не
  заменяет проверку разрешений и approvals. Для опасного профиля сохраняются
  явный ввод подтверждения и отметка согласия.
- Workspace начинается с `Overview`. `Files`, `Changes` и отдельный `Terminal`
  открываются по запросу; встроенного браузера в этой поверхности нет.
- `Settings → Connectors → GitHub` — запрос импорта для текущего чата, не
  подключение аккаунта. Штатный clone-исполнитель недоступен; импорт на
  подключённый компьютер не реализован. Не считай отправку запроса или approval
  доказательством clone — нужны явные серверные результаты. MCP Store в этой
  сборке не заявлен.
- Ручная озвучка (`Listen`) требует модели активного чата, настроенного backend
  речи, доступа Owner к текущему чату и отдельного сохранённого согласия в
  `Settings → Models and connections → Manual read aloud → Enable manual read aloud`.
  Она передаёт текст настроенному провайдеру (возможна плата); после отзыва
  согласия и сохранения новые запросы отклоняются. Это не разрешает агенту
  вызовы TTS/STT и не включает микрофон.

## 8) Clean, backup и restore состояния

`make clean` — только кэши, build output и ephemeral pid/log/CI-артефакты.
Durable state он не удаляет: `.run` (UI-сессии, preferences/settings,
desktop approvals, журналы task runs и bridge effects), локальный config,
memory-базы и файлы `sandbox`/`sandbox-principals` сохраняются. Обычные
цели очистки, удаляющие обслуживаемые артефакты (`make clean`,
`make ui-clean`, `make ui-dist-clean`, `make clean-venv`), держат тот же
flock-lease, что backup/restore: при живом сервере — включая systemd-сервер
без pid-файла — они отказывают до любого удаления, чтобы не снести
обслуживаемый `ui/dist` или venv, из которого работает сервер; `RUN_DIR`
принимается только как прямой `.run`-потомок корня проекта. Перед очисткой
сервер останавливают так же, как перед backup.

Удаление именно runtime state — отдельная destructive операция:

```bash
make down-prod   # или make down / sudo systemctl stop slavikai
make clean-runtime-state CONFIRM=DELETE-RUNTIME-STATE
```

Она удаляет только `.run`; config, memory и sandbox остаются. Без точного
`CONFIRM=DELETE-RUNTIME-STATE` и при живом сервере команда отказывает.

Backup project-local state делается только на остановленном сервере и
только вне checkout (архив внутри корня и перезапись существующего архива
запрещены):

```bash
make down-prod   # или make down / sudo systemctl stop slavikai
make backup-state BACKUP_FILE=/path/outside-checkout/slavikai-state.tar.gz
```

Архив создаётся с правами `0600`, содержит manifest с SHA-256 каждого файла
и SQLite-снимки через SQLite backup API. В него входят `.run` без
pid/log/CI-эфемериды, не-секретный локальный config
(`model_config.json`, `memory.json`, `tools.json`; embedded
`api_key`/`extra_headers` и legacy `providers` в ui settings
вырезаются с записью в manifest),
memory-базы owner и principals, файлы `sandbox`/`sandbox-principals` и
`skills/_candidates`. Архив содержит приватное состояние (сессии, memory,
approvals) — храни его как credential, в зашифрованном/офлайн месте.

В backup сознательно не входят секреты и credentials: `.env`, `.run/.env`,
`.run/api_keys.json`, `.run/web_search_api_key.txt` (и их legacy-копии в
`config/`), browser
profile/lease и ChatGPT-plan state вне checkout. Также не входят
security-posture config (`config/http_server.json`,
`config/shell_config.json`), derived `vectors.db` (перестраивается после
restore; до reindex поиск деградирован), `logs/`, managed/index/yolo
workspace roots вне `sandbox` и tracked fixtures. Архив доверенный:
restore откатывает approvals, сессии и STOP-состояние к точке backup;
hash в manifest защищает от порчи, не от подмены архива.
После restore секреты вводятся заново, browser/ChatGPT вход выполняется
заново; внешние workspace roots оператор восстанавливает отдельно.
Согласованность набора гарантируется только для остановленного сервера:
скрипт держит flock-lease на inode `.run/task_runs.db` (тот же, что живой
сервер) всю операцию и отказывает, если lease занят, включая
systemd-сервер без pid-файла. Standalone-писатели вне сервера (например
CLI-агент, пишущий memory) flock не покрывает — их оператор останавливает
сам.

Restore — только в пустой state нового экземпляра, без перезаписи:

```bash
# свежий checkout, сервер НЕ запущен, state ещё пуст
make restore-state BACKUP_FILE=/path/outside-checkout/slavikai-state.tar.gz
```

Restore проверяет manifest, allowlist путей, размеры и SHA-256 до записи,
не принимает traversal/symlink/hardlink/произвольные пути, проверяет
SQLite integrity/foreign keys и JSON в staging, staging-ит файлы внутри
корня и откатывает созданные файлы при ошибке. Цель должна быть пустым
экземпляром: существующий state-файл, WAL-sidecar или чужой файл в state
деревьях — отказ без перезаписи. Crash посреди публикации оставляет
marker `.run/.restore-in-progress`; следующий backup/restore/clean/clean-state
откажет и укажет на `make restore-state-rollback
CONFIRM=ROLLBACK-RESTORE`; сервер при старте тоже отказывает на
marker/staging, чтобы не обслуживать частично восстановленное
состояние. Сервер и эффекты restore не запускает.

Первый старт после restore — проверка в effects-disabled режиме:

```bash
SLAVIK_EFFECTS_DISABLED=true make run-prod PROD_HOST=127.0.0.1 PROD_PORT=8000
```

Режим — явный opt-in только литералами `true`/`false`: любое другое
значение (`yes`, `1`, опечатка) — отказ boot, а не молчаливый обычный
старт с эффектами. В режиме сервер поднимается и отдаёт read-поверхности
восстановленного состояния (`/healthz`, owner diagnostics/metrics,
state/status, список и чтение сессий, export, settings), а каждая
мутация/эффект — chat send/cancel, decision, plan, settings write,
создание/удаление/импорт сессий, workspace git/file write и run,
terminal, desktop approvals, memory write, TTS/STT, provider probe,
automation `/v1` и `/slavik/*` — отклоняется до handler'а typed
`503 effects_disabled`, без записи состояния, egress и spawn. Startup
recovery не выполняется: незавершённые task runs не помечаются
recovery_required, executing session-end decision не переписывается,
principal migration и prune сессий не идут, workspace qualification и
bridge-клиенты не запускаются; всё это сделает первый обычный boot.
`/healthz` и diagnostics честно показывают `effects.state=disabled`,
статус при этом `degraded` (экземпляр не готов к обычному трафику).
Auth-границы режим не расширяет: diagnostics/metrics по-прежнему
только verified owner, local bypass и Bearer их не открывают.
Честный остаток: локальные store при boot по-прежнему открываются
обычным путём (schema-ensure/migration SQLite и WAL), а проверка
Cloudflare JWT может ходить за JWKS — это auth lane, не эффект
восстановленного состояния. После проверки режим выключается
(`SLAVIK_EFFECTS_DISABLED=false` или убрать переменную) и сервер
стартует обычно, уже после повторного ввода секретов и проверки
config.
