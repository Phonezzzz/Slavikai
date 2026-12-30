---
id: context-assembly
title: "Системный контекст, бюджет и compaction"
summary: "Сборка контекста и сохранение обязательных элементов длинной задачи с явным бюджетом."
read_when: ["Длинная задача, over-budget или context loss", "Выяснить источник system instruction и context slots", "Проверить сохранение раннего tool evidence"]
related_tools: ["capability_lookup"]
dependencies: ["model-routes"]
related_docs: ["docs/agent/capabilities/model-routes.md", "docs/agent/capabilities/memory-retrieval.md", "docs/agent/capabilities/skills-runtime.md", "docs/USABLE.md"]
---

# Системный контекст, бюджет и compaction

Базовый system prompt/route config, response preferences, memory slots, рабочая история и схемы tools собираются до генерации. В Auto выбранный skill/dependencies добавляются в system prompt данного run. Контекст набирается ограниченными slots; provenance выдаётся только для реально помещённых целых записей, а не обрезанного маркера.

Production context измеряет фактические сообщения/схемы, применяет pipeline с working set, preserved manifest, checkpoint и compaction при известных лимитах. Tool call/result пары и обязательные preserved units не режутся произвольно. При compaction роль источника сохраняется (tool result не повышается до system command). Слишком дорогое раннее observation может быть пропущено в пользу более компактного; обязательное, не помещающееся, приводит к over-budget.

Начиная с S1, модельная проекция результата одного вызова ограничена 8000 символов JSON (при известном char-бюджете также 1/5 бюджета и остаток после схем/обязательных сообщений/текущего batch, минимум 512). Это не лимит всего provider payload и не доказательство допуска. Полные ToolResult/evidence не перезаписываются проекцией. Для файла и ссылки каталога курсор указывает только на показанный фрагмент. `projection.truncated` у произвольного вывода означает неполное наблюдение; используй workspace_read/search, существующие process_id/offset или идентификатор сохранённого capture, не повторяй изменяющую операцию ради потерянного вывода. Длинный лог лучше заранее сохранить в файле проекта или использовать detached process.

Если лимит неизвестен, не подставляй универсальное значение и не обещай адаптацию. Смотри configured/effective context status, output reserve (передаётся ли), контекстный tracer/summary/checkpoint. При переполнении сократи необязательные вложения/вывод, не удаляй цель и подтверждения, не повторяй уже совершённый эффект.

Пример: расследование с ранним фактом из read tool и длинным последующим логом. В mock run проверь сохранение роли, факта, пары call/result, digest checkpoint и отсутствие повторного эффекта; Owner проверяет результат сценария #8 отдельно.

## Ограничения
- Char budget и token budget измеряются раздельно, unknown/partial не гарантирует допуск.
- Не каждый элемент истории переживает compaction; обязательные preserved units и ограниченные early observations имеют отдельные правила.
- Ни размер context, ни prompt metadata не доказывают, что модель воспользовалась конкретным фактом.

## Проверка и источники
Код:
- `llm/tool_result_projection.py:project_tool_result`
- `config/system_prompts.py` (only THINKING_PROMPT is live; DEFAULT_ASSISTANT_PROMPT/PLANNER_PROMPT are unused)
- `core/agent_memory.py:_build_context_messages`
- `core/agent_routing.py:_production_context`
- `core/agent_routing.py:_apply_direct_context`
- `llm/context_wiring.py:build_production_context`
- `llm/prompt_assembly.py:plan_route_prompt_assembly`
- `llm/context_pipeline.py:run_context_pipeline`
- `llm/route_limits.py:route_context_budget`
- `core/auto_preset.py:980`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_context_pipeline.py`
- `tests/test_context_wiring.py`
- `tests/test_context_resume.py`
- `tests/test_context_checkpoint.py`
- `tests/test_route_limits.py`
- `tests/ui_api/test_runtime_context_limits_view.py`

Целевая совместная проверка: 159 passed, EXIT 0, без full-repo coverage (route contract/capability/limits, context pipeline, engineering skills/index, cold canonical recall; mock/local fixtures). Не Owner live acceptance.
