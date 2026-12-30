---
id: skills-runtime
title: "Skills: discovery, зависимости и кандидаты"
summary: "Детерминированное сопоставление активного manifest и per-run injection в Auto; черновики не активны."
read_when: ["Выбрать workflow skill", "Понять почему skill не применился или ambiguous/deprecated", "Найти инструкцию по новой потребности внутри задачи"]
related_tools: ["workspace_list", "workspace_read", "web", "workspace_create", "capability_lookup"]
dependencies: ["context-assembly"]
related_docs: ["docs/agent/capabilities/context-assembly.md", "docs/agent/capabilities/model-routes.md", "skills/README.md", "docs/agent/capabilities/tool-gateway.md", "docs/agent/capabilities/run-workflow.md"]
---

# Skills: discovery, зависимости и кандидаты

Runtime читает generated skills/_generated/skills.manifest.json (v2, includes instructions), проверяет schema/ids/dependencies; runtime файловое сканирование не применяется. Dev-mode rebuild существует, но не нужен для чтения catalog. Индекс нормализует строку, ищет substring patterns, выбирает самый длинный active match; при равной оценке ambiguous, deprecated блокируется, если active не найден. Supporting entry разрешается рекурсивно в порядке зависимостей, cycle/missing/deprecated dependencies — ошибки. Supporting entries не match напрямую.

Auto routing в respond/respond_stream передаёт resolved skill в Auto frame, затем system prompt включает supporting bodies и workflow body на данный run; другие режимы не считать эквивалентной skill injection. Проверяй actual runtime report и verifier, не наличие markdown. Skill instructions подчиняются Gateway, approvals, sandbox, safe mode и verifier. Нет основания читать все bodies в каждый запрос; размер входит в общий prompt budget.

CandidateWriter создаёт draft для unknown tool/code request/repeated errors, с fingerprint/cooldown/cap/TTL/archive. Кандидат не активируется сам; ручное promotion, lint/build/check и review — отдельный разрешённый dev workflow. Не превращать docs-only каталог в автоматически исполняемые skills.

Пример: в Auto запрос с уникальной matching phrase, fake brain проверяет assembled system block, supporting dependency и metadata. Ambiguous phrase требует уточнения, а не выбора наугад. No match не доказывает отсутствие самой capability.

## Ограничения
- Активный manifest v2, а не произвольное сканирование docs.
- Подстроковый match не semantic discovery; supporting skill не match напрямую.
- Каталог #693 подбирается для начальной задачи; capability_lookup разрешает модели запросить ограниченную, проверяемую версию инструкции и позднее. Это справка, не автоматическая активация skill и не каталог сторонних расширений.
- Инъекция не добавляет tools или полномочия; skill metadata не proof эффекта.

## Проверка и источники
Код:
- `tools/capability_lookup_tool.py:CapabilityLookupTool`
- `llm/capability_catalog.py:select_capabilities`
- `core/skills/manifest.py:load_manifest`
- `core/skills/index.py:SkillIndex.match_decision`
- `core/skills/index.py:SkillIndex.resolve`
- `core/skills/index.py:SkillResolution.system_instruction`
- `core/agent_routing.py:_resolve_skill_run`
- `core/auto_preset.py:980`
- `core/skills/candidates.py:SkillCandidateWriter`
- `core/agent_tools.py:_record_unknown_skill_candidate`
- `skills/tools/build_manifest.py`
- `skills/tools/lint_skills.py`

Тестовые контракты (наличие теста не означает live-приёмку):
- `tests/test_engineering_skills_runtime.py`
- `tests/test_skill_index.py`
- `tests/test_skill_candidate_lifecycle.py`
- `tests/test_skill_candidate_integration.py`
- `tests/test_decision_ambiguous_skill.py`

Целевая совместная проверка: 159 passed, EXIT 0, без full-repo coverage (route contract/capability/limits, context pipeline, engineering skills/index, cold canonical recall; mock/local fixtures). Не Owner live acceptance.
