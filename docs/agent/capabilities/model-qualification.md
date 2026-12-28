---
id: model-qualification
title: "Квалификация native tools custom-модели"
summary: "Явная Owner-проверка протокола sync/stream на точном маршруте до допуска native tools."
read_when: ["Custom модель отвечает текстом, но не вызывает инструменты", "Проверить native tool protocol без реальных host-эффектов"]
related_tools: []
dependencies: ["model-routes"]
related_docs: ["docs/agent/capabilities/model-routes.md"]
---

# Квалификация native tools custom-модели

GET /ui/api/sessions/{session_id}/model/capabilities показывает state/source/can_check для custom route. POST .../model/qualify принимает ровно {"confirm":true}. Owner должен разрешить потенциально оплачиваемый тест. Адаптер проверяет sync/stream обмен инертным tool protocol, не исполняя реальные host tools. Proof привязан к exact route/key/session, переизбрание модели/ротация/смена incarnation могут отозвать его.

Если 409 qualification_unavailable, заверши текущий run либо pending approval; не обходи lock. При protocol failure, disconnect, unknown или missing key не открывай tools. Проверяй status повторно после смены маршрута; используй собственный ключ, не наследуй другой provider key. Даже при supported Gateway применяет политику, safe mode и approvals.

Пример: custom route умеет чат. Запросить у Owner подтверждение проверки; без него оставить текстовый маршрут. Тестировать fake provider, который возвращает inert tool call и continuation.

## Ограничения
- Проба обращается к upstream и может стоить денег, несмотря на инертный инструмент.
- Квалификация не является разрешением на действие или подтверждением всех возможностей провайдера.
- Нет положительного live evidence для произвольных моделей.

## Проверка и источники
Код:
- `server/http/handlers/qualification.py:handle_model_capabilities`
- `server/http/handlers/qualification.py:handle_model_qualify`
- `server/http/handlers/qualification.py:_context_validator`
- `llm/qualification.py:run_inert_qualification`
- `llm/capabilities.py:NativeToolQualification`
- `llm/brain_factory.py:create_brain`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_route_qualification.py`
- `tests/ui_api/test_model_qualification.py`
- `tests/test_tool_qualification_integration.py`
