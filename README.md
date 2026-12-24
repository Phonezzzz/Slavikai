# SlavikAI

SlavikAI — self-hosted AI workspace с browser UI, сессиями, памятью, инструментами,
режимами Ask/Plan/Auto и OpenAI-compatible HTTP API. Текущий релиз — **beta**:
основной рекомендуемый путь запуска использует DeepSeek, а local embeddings можно
установить и скачать прямо из Settings.

## Что уже можно использовать

- Browser UI использует Cloudflare Access для owner и members. Для локальной разработки предусмотрен явный unauth-local bypass. Обычный защищённый запуск отвергает token login.
- DeepSeek, OpenRouter, xAI, Inception и OpenAI-compatible local chat providers.
- Выбор глобальной chat-модели и API key через `Settings → API Keys`.
- Local или OpenAI embeddings; local model скачивается через
  `Settings → Memory → Advanced indexing`.
- Ask/Plan/Auto workflow, workspace tools, approvals и session-level model override.
- `/v1/chat/completions`, `/v1/models` и `/healthz` для интеграции и мониторинга.
  Публичный API использует единый proxy model id `slavik`; provider/model из Settings
  остаются внутренней конфигурацией runtime.

## Быстрый beta-запуск (DeepSeek)

Требования: Linux/macOS, Python 3.12+, Node.js 20 (см. `.nvmrc`), npm, git и make.

```bash
git clone https://github.com/Phonezzzz/Slavikai.git
cd Slavikai
cp .env.example .env
```

Заполни browser identity, automation token и provider key в `.env`:

```dotenv
SLAVIK_API_TOKEN=replace-with-a-long-random-automation-token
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

Открой production-домен через Cloudflare Access email OTP, затем:

1. В `Settings → API Keys` проверь DeepSeek key.
2. В `Default chat model` выбери DeepSeek, нажми `Load models`, выбери модель и
   `Save changes`.
3. При необходимости открой `Settings → Memory`, сохрани local model и нажми
   `Download model`.
4. Создай новый чат — выбранная глобальная модель будет применена автоматически.

Проверка работающего сервера:

```bash
SLAVIK_API_TOKEN=replace-with-the-same-token make smoke-prod
```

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

## Статус beta

Beta предназначена для контролируемого self-hosted использования. Origin проверяет Cloudflare Access JWT. Сессии, состояние агента и хранилища памяти разделены по субъекту; текущий объём разделения определяется фактическим кодом и проверками, а не замороженным архивом доказательств `docs/runtime_contract_claims.json` (`identity.principal_isolation` — историческая запись в нём). До закрытия [оставшихся проверок](docs/roadmaps/interaction.md) не открывай экземпляр нескольким внешним пользователям. Ограничивай доступ к критичным workspace и секретам через approvals и права пользователя ОС.
