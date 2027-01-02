# SlavikAI

SlavikAI — self-hosted AI workspace с browser UI, сессиями, памятью, инструментами,
режимами Discuss/Plan/Agent и OpenAI-compatible HTTP API. Текущий релиз — **beta**
(`0.1.0-beta.1`, см. `server/version.py`): основной рекомендуемый путь запуска
использует DeepSeek; установка и активация local embeddings доступны владельцу через Settings при подходящей конфигурации.

## Что уже можно использовать

- Browser UI использует Cloudflare Access для owner и members. Для локальной разработки предусмотрен явный unauth-local bypass (только loopback). Обычный защищённый запуск отвергает token login; `SLAVIK_BROWSER_AUTH=token` для server boot не поддерживается.
- Chat-провайдеры: DeepSeek, OpenRouter, xAI, Inception, OpenAI-compatible local endpoint и пользовательские OpenAI-compatible подключения (custom providers), добавляемые в Settings. Отдельно — модели подписки ChatGPT: `Sign in with ChatGPT` доступен только проверенному Owner (Cloudflare Access, роль owner) в Cloudflare-режиме без unauth-local bypass и при включённых effects; одной переменной `SLAVIK_CHATGPT_PLAN_LOCAL=true` недостаточно (команда `make up-cloudflare` выставляет её сама, остальные условия проверяет сервер). Подписочная модель действует только в сессии Owner: её нельзя сохранить как global main/default или fallback. Вход — `Settings → Models and connections → ChatGPT subscription → Sign in with ChatGPT`.
- В коде есть native tool adapters для DeepSeek, local endpoint и подписки ChatGPT. Для инструментов Plan/Agent необходим поддерживаемый маршрут и соответствующие разрешения. Само наличие native tool adapter у подписки ChatGPT не означает квалифицированную связку connected-компьютера/Auto — такая связка для подписочного маршрута не заявлена. У OpenRouter, xAI и Inception native tools в текущем коде не заявлены. У custom-подключений native tools работают только после явной проверки квалификации модели в сессии; без такой проверки их нет.
- Выбор глобальной chat-модели и API key через `Settings → Models and connections` (секции `Provider connections` и `Default chat model`); модель можно переопределить на уровне сессии.
- Local или OpenAI embeddings; local model скачивается через
  `Settings → Memory` (секции `Semantic search processing` и
  `Local model availability`, кнопка `Download model` или другое предлагаемое действие для текущего состояния). При выбранных OpenAI embeddings локальная библиотека не является условием их доступности; UI не выдаёт непроверенную готовность удалённого сервиса за факт.
- Режимы Discuss/Plan/Agent (внутренние `ask`/`plan`/`auto`), workspace tools и terminal, approvals для рискованных действий, память с подтверждением изменений.
- В обычном чате у поля ввода один компактный выбор модели. Если модель не выбрана, попытка `Send` открывает выбор и сохраняет текст и вложения; выбор модели сам по себе ничего не отправляет. После выбора нажми `Send` снова. `Configure model connections` открывает `Settings → Models and connections`.
- Компактная кнопка доступа у поля ввода отображает последний прочитанный профиль чата (`Restricted`, `Project access` или `Unrestricted (dangerous)`; при отсутствии данных — статус недоступен). Открывает существующие настройки безопасности и инструментов только по запросу; не выдаёт разрешений. Для опасного режима по-прежнему нужны явные подтверждения, а для отдельных действий действуют проверки доступа и approvals.
- Workspace открывается на `Overview`; `Files`, `Changes` и отдельный `Terminal` загружаются по выбору пользователя. Это не встроенный браузер.
- `Settings → Connectors → GitHub` позволяет запросить импорт репозитория в текущем чате, не подключить аккаунт GitHub. Штатный clone-исполнитель в этой сборке недоступен; импорт на подключённый компьютер не реализован. Запрос не доказывает успешное клонирование, а решения и результаты показывает сервер. MCP Store в этой сборке не заявлен.
- Среда `This computer` (desktop observe/control через Host Bridge) — опциональная, Linux/Wayland, требует отдельной установки user-сервисов; см. [`host_bridge/README.md`](host_bridge/README.md). Для чата и workspace она не нужна.
- Опционально, при своих ключах: web-поиск (Serper/SerpApi), STT/TTS (OpenAI key), генерация изображений (xAI). При настроенных модели чата и backend речи ручная озвучка ответа (`Listen`) включается владельцем отдельно в `Settings → Models and connections → Manual read aloud → Enable manual read aloud`, затем `Save changes`. Согласие сохраняется между чатами, по умолчанию выключено. При `Listen` текст передаётся настроенному провайдеру речи (возможна плата); выключение и сохранение блокирует новые запросы. Это не разрешение агенту на TTS/STT или микрофон.
- `/v1/chat/completions`, `/v1/models` и `/healthz` для интеграции и мониторинга.
  Публичный API использует единый proxy model id `slavik`; provider/model из Settings
  остаются внутренней конфигурацией runtime.

## Быстрый beta-запуск (DeepSeek)

Требования: Linux/macOS, Python 3.12+ (Makefile по умолчанию вызывает `python3.12`),
Node.js 20 (см. `.nvmrc`), npm, git и make. Desktop/Host Bridge — только Linux,
см. выше.

```bash
git clone https://github.com/Phonezzzz/Slavikai.git
cd Slavikai
cp .env.example .env
```

Заполни browser identity, automation token и provider key в `.env`:

```dotenv
SLAVIK_API_TOKEN=replace-with-a-long-random-token
SLAVIK_CLOUDFLARE_ACCESS_TEAM_DOMAIN=your-team.cloudflareaccess.com
SLAVIK_CLOUDFLARE_ACCESS_AUD=your-access-application-aud
SLAVIK_OWNER_EMAIL=owner@example.com
DEEPSEEK_API_KEY=replace-with-your-deepseek-key
```

Установи production-зависимости, embeddings и собери UI:

```bash
make install-beta
make run-prod PROD_HOST=127.0.0.1 PROD_PORT=8000
```

`make install-beta` создаёт `venv-prod/`, ставит production- и embeddings-зависимости
и собирает UI в `ui/dist/` (`npm ci` + `npm run build`); `ui/dist/` в git не коммитится.
Сервер запускается как `python -m server` из `venv-prod`; консольная команда
`slavikai` из `setup.py` этим путём не устанавливается.

Открой production-домен через Cloudflare Access email OTP, затем:

1. В `Settings → Models and connections` проверь DeepSeek key.
2. В `Default chat model` выбери DeepSeek, нажми `Load models`, выбери модель и
   `Save changes`.
3. При необходимости открой `Settings → Memory`, сохрани local model и нажми
   `Download model`.
4. Создай новый чат. Если сохранена глобальная модель, она задаёт начальную конфигурацию; выбранную модель можно изменить в компактном селекторе чата. Если модели нет, выбери её при первой попытке отправки и затем нажми `Send` снова.

### Bounded read-only (DeepSeek Flash)

Функция влита в `main` в [PR #749](https://github.com/Phonezzzz/Slavikai/pull/749)
(tested head `96a3c66d`); это не production rollout и не deploy, полный
сценарий S1 ещё не принят. Домашний engineering acceptance test на
test-stand identity прошёл полный путь: обычный per-session чат → Agent +
Restricted → явный `Bounded read-only` → чтение одного synthetic owned test
file; 2 оплаченных API requests, после restart ответ сохранён без дубля.
Genuine production Owner login проверяется отдельно — test-stand auth его
не заменяет.

1. В обычном чате выбери provider DeepSeek и точную модель `deepseek-flash`
   в селекторе сессии; сохранять её как global default не требуется. Нужен
   существующий оплаченный баланс DeepSeek API.
2. Включи режим Agent и профиль доступа Restricted.
3. В меню действий у поля ввода включи `Bounded read-only` и отправь сообщение.
   Опция действует только на следующее сообщение: поддерживаемые owned managed
   workspace-чтения выполняются read-only, без fallback на другой маршрут.
4. Лимит — максимум 4 API requests на это сообщение; это не универсальный
   денежный лимит, расход зависит от фактических запросов и баланса провайдера.
   При несовместимой модели, режиме, профиле или вложениях сообщение не
   отправляется молча обычным путём — UI показывает причину.

Проверка работающего сервера:

```bash
curl -sS http://127.0.0.1:8000/healthz
SLAVIK_API_TOKEN=replace-with-your-real-token make smoke-prod
```

## Локальная разработка без Cloudflare

Только loopback: явный bypass даёт owner-identity без входа, поэтому сервер
отказывается стартовать с ним на не-loopback адресе.

```bash
make venv
make ui-ci
make ui-build
SLAVIK_ALLOW_UNAUTH_LOCAL=true make run   # dev-сервер на 127.0.0.1:8001
```

UI раздаётся тем же backend из собранного `ui/dist/` (`/` и `/ui/`). Отдельный
`make ui-dev` (Vite) proxy к backend в `ui/vite.config.ts` не настраивает, поэтому
сам по себе рабочим dev-путём не является: после изменения UI пересобери
`make ui-build`.

## Production-заметки

- Не публикуй origin port: browser UI должен быть доступен только через Cloudflare Access;
  `SLAVIK_API_TOKEN` используется отдельно для `/v1` automation.
- Backend по умолчанию слушает только `127.0.0.1` за Cloudflare Access (туннель/TLS-прокси); внешний bind — только явный opt-in оператора, когда прокси/туннель на другом хосте и origin закрыт от всех, кроме него, и при выключенном `SLAVIK_ALLOW_UNAUTH_LOCAL` (bypass на не-loopback адресе сервер отвергает при старте).
- Значения-примеры Cloudflare Access из быстрого запуска сервер отвергает при
  старте — замени реальными. Member-allowlist живёт в политике Cloudflare
  Access (код её не проверяет): держи политику закрытой и вручную проверь
  вход owner/member и отказ не-member. `/healthz` готовность auth не
  заявляет; `make smoke-prod` проверяет границы Bearer/unauth, но browser
  login доказывает только реальный вход через Access.
- Пример systemd unit: [`deploy/slavikai.service.example`](deploy/slavikai.service.example).
  Примеры Host Bridge (worker + broker): [`deploy/`](deploy) и
  [`host_bridge/README.md`](host_bridge/README.md).
- Полная инструкция: [`docs/for-humans/DEPLOYMENT.md`](docs/for-humans/DEPLOYMENT.md).

## Разработка

```bash
make venv
make ui-ci
make check
```

Работа ведётся только через PR-ветки. На чистой новой ветке используется `make preflight`.
Проверки перед merge — по уровню риска из [`docs/WORKFLOW.md`](docs/WORKFLOW.md):
лёгкий docs-батч — без полного check и независимого review; `make git-check`
с полным canonical check — для уровней, где полный check обязателен. Правила:
[`docs/workflow/CONTRIBUTING.md`](docs/workflow/CONTRIBUTING.md).

Иерархия контрактов описана в [`docs/SOURCE_OF_TRUTH.md`](docs/SOURCE_OF_TRUTH.md),
процесс и гейты по риску — в [`docs/WORKFLOW.md`](docs/WORKFLOW.md), финиш и статусы —
по сценариям [`docs/USABLE.md`](docs/USABLE.md) и фактическому коду, не по
замороженному архиву `docs/runtime_contract_claims.json`. Архитектура и поведение
agent runtime — в [`docs/architecture`](docs/architecture) и [`docs/agent`](docs/agent).
Карта документации — [`docs/README.md`](docs/README.md), пользовательские и
эксплуатационные инструкции — [`docs/for-humans/`](docs/for-humans/README.md).

## Статус beta

Beta предназначена для контролируемого self-hosted использования. Origin проверяет Cloudflare Access JWT. Сессии, состояние агента и хранилища памяти разделены по субъекту; текущий объём разделения определяется фактическим кодом и проверками, а не замороженным архивом доказательств `docs/runtime_contract_claims.json` (`identity.principal_isolation` — историческая запись в нём). До закрытия [оставшихся проверок](docs/roadmaps/interaction.md) не открывай экземпляр нескольким внешним пользователям. Ограничивай доступ к критичным workspace и секретам через approvals и права пользователя ОС.
