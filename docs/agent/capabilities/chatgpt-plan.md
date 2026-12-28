---
id: chatgpt-plan
title: "ChatGPT-plan подключение"
summary: "Изолированное подключение подписочного route для проверенного браузерного Owner."
read_when: ["Подключить или отключить ChatGPT account", "Почему авторизация не доступна на другом устройстве"]
related_tools: []
dependencies: ["model-routes"]
related_docs: ["docs/agent/capabilities/model-routes.md"]
---

# ChatGPT-plan подключение

GET /ui/api/chatgpt-plan показывает статус, accounts, authorization modes. Если unavailable, подключение не включено. POST .../authorize с account_id/reconsent/host_loopback инициирует браузерную процедуру; Owner проходит её сам. Mutations проверяют origin; secrets не копировать в prompt или отчёт. POST .../disconnect принимает account_id; это отдельный effect, выполняется по запросу Owner.

Если native mode отказан, использовать браузер компьютера сервера только с отдельным разрешением. Если credentials invalid/reconsent требуется, не пытаться обходить OAuth; покажи точный код ошибки. Verify accounts/status и затем авторизованный тест на точном route, не доказывай подписку только наличием brain.

## Ограничения
- Native authorization mode явно unavailable; не переносить callback/credentials через стороннее устройство.
- Интеграция может быть отключена в deployment.
- Код не доказывает текущую upstream доступность или право на использование любой модели.

## Проверка и источники
Код:
- `server/http/handlers/chatgpt_plan.py:require_chatgpt_plan`
- `server/http/handlers/chatgpt_plan.py:handle_chatgpt_plan_status`
- `server/http/handlers/chatgpt_plan.py:handle_chatgpt_plan_authorize`
- `server/http/handlers/chatgpt_plan.py:handle_chatgpt_plan_disconnect`
- `llm/chatgpt_plan.py:ChatGPTPlan`
- `llm/brain_factory.py:create_brain`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_chatgpt_plan.py`
- `tests/test_chatgpt_plan_brain.py`
- `tests/ui_api/test_chatgpt_plan_route.py`
