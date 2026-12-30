---
id: model-routes
title: "Модели, провайдеры и маршруты"
summary: "Выбор точной модели и экземпляра провайдера; опции сессии, фактические возможности и ошибки маршрута."
read_when: ["Выбрать или заменить модель", "Понять, почему effort, thinking, summary, cache или контекстный бюджет не применились", "Подключить совместимый provider instance"]
related_tools: []
dependencies: []
related_docs: ["docs/agent/capabilities/model-qualification.md", "docs/agent/capabilities/context-assembly.md", "docs/agent/capabilities/chatgpt-plan.md", "docs/agent/capabilities/user-settings.md"]
---

# Модели, провайдеры и маршруты

Выбирай модель по требуемому протоколу/инструментам, контексту, цене и доступному ключу, а не по названию. Main config несёт provider/model/base URL; точный provider ID (включая custom instance) и key access имеют значение. Factory выбирает OpenRouter, xAI, local HTTP, Inception, DeepSeek, ChatGPT-plan или валидный custom HTTP Chat adapter; неизвестный provider без поддерживаемого ID отказывается. Custom base URL сам по себе не даёт native tools.

В UI выбор модели относится к сессии. SessionRouteOptions наследуют unset из ModelConfig, явно заданные значения заменяют их; не путай с per-message override. Сравни requested/effective:
- DeepSeek: для предусмотренных `deepseek-flash`, `deepseek-v4-pro`, `deepseek-v4-flash`, `deepseek-v4-flash-vision-exp` thinking enabled допускает low/high/max, medium отображается как high; off подавляет effort. Summary не отправляется.
- Inception: effort/summary сериализуются, default instant/true; thinking выражен системной инструкцией.
- local/custom/OpenRouter/xAI: thinking через prompt, не native-поле; effort/summary не отправляются по умолчанию. Только явно настроенный built-in local Qwen3:8b на буквальном loopback HTTP /v1/chat/completions, с verified_capability лимитами и instant/off, сериализует reasoning_effort=none, а SSE запрашивает include_usage. Только в guarded connected Run с исходным monotonic сроком этот маршрут получает cancellable per-attempt timeout до 90 секунд и не более остатка срока, с повторной сверкой после резервирования; другие маршруты сохраняют 30 секунд. Точный адаптер/модель и фактические лимиты квалифицируются отдельно; другие модели, custom и remote route сохраняют прежнее поведение.
- ChatGPT-plan: эти три опции не отправляются. Unknown provider остаётся unknown.

При ошибке смотри типизированный статус/код, не выдумывай расход или доступность. Если route изменился, перепроверь конфигурацию/ключ, затем повторяй только при разрешённом retry; fallback только по явной политике, не автоматический платный failover. При слишком длинном запросе используй отчёт context budget, а не предполагаемый токенный лимит.

Пример: Owner выбирает DeepSeek thinking off с max; UI должен показывать, что max эффективным не стал. Проверяй отчёт capabilities и сериализованный запрос в синтетическом тесте, не запускай реальную платную генерацию ради каталога.

## Ограничения
- Наличие адаптера не гарантирует доступность сервиса, подписки или модели.
- GET /v1/models возвращает публичный proxy ID, а не каталог upstream моделей.
- Cache control и pinning не отправляются; live provider support обозначен как not_verified_live.
- Нет неявного разрешения на платные вызовы или fallback.

## Проверка и источники
Код:
- `llm/brain_factory.py:create_brain`
- `config/model_store.py:load_model_configs`
- `config/model_store.py:load_fallback_route_configs`
- `llm/route_contract.py:apply_session_options`
- `llm/route_contract.py:effective_route_options`
- `llm/route_contract.py:decide_fallback`
- `llm/route_contract.py:classify_provider_error`
- `llm/route_capability.py:route_capability_report_for_config`
- `server/http/handlers/models.py:handle_models`
- `server/http/handlers/settings.py:handle_ui_provider_create`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_route_contract.py`
- `tests/test_route_capability.py`
- `tests/test_provider_payload_coverage.py`
- `tests/ui_api/test_bounded_provider_instances.py`
- `tests/ui_api/test_model_switch.py`
- `tests/ui_api/test_provider_model_settings.py`

Целевая совместная проверка: 159 passed, EXIT 0, без full-repo coverage (route contract/capability/limits, context pipeline, engineering skills/index, cold canonical recall; mock/local fixtures). Не Owner live acceptance.
