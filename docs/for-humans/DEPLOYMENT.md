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

`provider` для chat-модели поддерживает: `xai`, `openrouter`, `local`, `inception`, `deepseek`.
`openai` в runtime используется только для STT-транскрипции (не как chat provider).

После входа выбери `Settings → API Keys → Default chat model`, загрузи live-список
DeepSeek models и сохрани выбранную модель. Конфиг `config/model_config.json` будет
создан автоматически; новые сессии наследуют эту модель.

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

# optional: OpenAI key for STT transcription endpoint
export OPENAI_API_KEY="..."

# выбранная в UI модель должна быть доступна у настроенного провайдера
```

Запуск сервера:

```bash
make run-prod PROD_HOST=0.0.0.0 PROD_PORT=8000
```

Cloudflare email OTP остаётся единственным browser login: origin проверяет Access JWT через
team JWKS, включая signature, `iss`, `aud`, `exp`, `nbf` и email. `/v1/*` и `/slavik/*`
используют отдельный `Authorization: Bearer <SLAVIK_API_TOKEN>` lane. Bearer token не
аутентифицирует `/ui/api/*` и не должен передаваться browser UI.

Для локальной разработки без auth можно явно задать
`SLAVIK_ALLOW_UNAUTH_LOCAL=true`. Этот режим предназначен только для loopback/local development;
на публичном интерфейсе его не использовать.

## 3) HTTP-конфиг (опционально)

Можно задать `config/http_server.json`:

```json
{
  "host": "0.0.0.0",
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
должен возвращать `401`.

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
включает подключение подписки ChatGPT и запускает службу туннеля при необходимости.
Если у туннеля уже настроен другой порт origin, передай его как
`make up-cloudflare CLOUDFLARE_ORIGIN_PORT=8001`. Сначала освободи этот порт,
если на нём работает сервер разработки.

Открой защищённый домен SlavikAI в браузере того же компьютера, войди как
владелец и выбери **Settings → Models and connections → Войти через ChatGPT**.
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

Используй `deploy/slavikai.service.example`: он запускает `venv-prod`, читает
секреты из `/opt/slavikai/.env` и по умолчанию слушает только localhost.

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
- Plan/Auto используют provider с native tools: `deepseek` или `local`.
- Для local embeddings установлен beta bundle и модель имеет статус `ready` в UI.
