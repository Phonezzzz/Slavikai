# Инвентаризация возможностей — evidence report

**Итоговая база:** `7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70` (`origin/main`). Первоначальное чтение/независимые сценарии: `735bc579117fac7c52defbe2cf09e7da0e1535fa`. В процессе `main` продвинулся ровно одним изменением из шести файлов: durable Auto reject через chat/cancel и консервативный Ask rejection outcome. Рабочая ветка FF перенесена на актуальную базу; канон и source snapshot реестров, маршрутов, протоколов и manifest побайтно совпали. Изменённые execution paths повторно прочитаны, 81 целевой тест прошёл на новом SHA. Старые тестовые результаты не переименованы в новые исполнения. Единственная цель PR — справочные Markdown/JSON и read-only проверка каталога. Не изменены runtime, правила, active prompts/skills, CI, настройки, полномочия; нет merge/deploy. Исследование с нуля по main, без материалов чужих веток.

## Что именно посчитано

- **43 runtime-регистрации:** 41 имени в `Agent._register_tools` (22 явных helper calls, 17 Desktop tuples, 2 direct records) + 2 request-scoped `MemoryManagement` registrations. 39 записей в TOOL_METADATA, ещё 4 прямые внутренние регистрации; 38 статически model-exposed, 5 model-hidden (`workspace_terminal_run`, `desktop_cleanup_unverified_launches`, `memory_save_confirmed`, `memory_edit_confirmed`, `memory_delete_confirmed`). 4 имени в chat-exposed set. Шесть default-config disabled: web, shell, image_analyze, image_generate, tts, stt. Это не число доступных в конкретном запуске.
- **123 HTTP method/path pairs** (60 POST, 53 GET, 5 DELETE, 3 PATCH, 2 PUT), плюс 1 условный статический mount `/ui/assets/`; не считаем автоматически добавляемый HEAD отдельной пользовательской способностью. Сверка включает HTTP UI, automation, health, diagnostics, session/memory/workspace. Идентификатор — пара method+path, а не только path: например GET/POST settings — разные маршруты. Все связаны с инструкцией(ями), без вывода полномочий из HTTP method.
- **31 wire capabilities Host Bridge и 11 Broker**, все привязаны к внутренней инструкции, не выданы за model tools. 18 записей активного generated skill manifest, отображённых отдельно, metadata entrypoints не исполняемые grant. CLI/systemd/React/install/backup/manifest entrypoints также отображены.
- **47 групп пользовательских задач/смежных системных возможностей**, 47/47 документированы. 32 implemented, 12 partial, 2 disabled/fenced (legacy shell и clone import), 1 unavailable (native generic connectors). Группы — выбранная гранулярность инструкций, не независимые атомарные функции и не текущая доступность. 13 conditional tool, 8 context/runtime-mediated, 4 composed/payload, 19 user/internal-only (нет прямого model tool), 3 unavailable for goal. Значит 22/47 не предоставляют самостоятельную model-команду из-за internal/user-only или отсутствующего маршрута; остальные 25 не обязательно доступны. 44/47 имеют условный/user workflow путь, 3/47 нет реализованного пути заявленной функции. Обычная успешная выдача availability в сессии проверяется отдельно, а не этим числом.
- **32/47** групп охвачены хотя бы одним исполненным релевантным синтетическим регрессионным сценарием (не всей функциональностью группы); **15/47** подтверждены лишь чтением кода/существующих тестовых контрактов. Для всех 47 фактическая текущая owner-live доступность не перепроверена в этом docs-батче. Нет утверждения о полной продуктовой приёмке, реальных внешних эффектах, provider/credential readiness, возможностях физического телефона или квалификации host/backend.

## Воспроизводимая сверка

В проверяемом checkout из корня:

```sh
python docs/agent-audit/verify_inventory.py
python docs/agent-audit/verify_inventory.py --print-snapshot
python skills/tools/lint_skills.py
python skills/tools/build_manifest.py --check
python scripts/check_source_of_truth.py
```

Первая команда сопоставляет точные имена и источники регистрации с `inventory.json`, отслеживает method/path pairs, внутренние wire каталоги, skill manifest, документы и ссылки/evidence/fingerprints. Snapshot не импортирует Agent и не стартует сервер, не читает данные сессий, токены или конфиг установки. Это статическое доказательство покрытия на указанном source revision; constructor/route shape changes и fingerprint drift требуют ручной сверки. Дополнительная независимая AST-сверка дала 41+2 и method split выше. Existing `scripts/ui_route_inventory.py` использует нормализованный path как ключ и при разных method для того же path может потерять пару; не используем его как единственный знаменатель. `runtime_contract_claims.json` — замороженный архив согласно SOURCE_OF_TRUTH, не действующая карта или поручение. Существующий manifest builder — образец drift detection, не основание для подключения нового справочника.

## Исполнение тестов

Python 3.12, requirements/constraints+requirements-dev проекта в отдельном cloud venv. Изолированные checkout/archive, синтетические данные и частные временные HOME/XDG/fixture paths; не запускали реальный провайдер, физический Desktop, production, реальные аккаунты или устройство. Команды ниже из корня исходного checkout соответствующего SHA. Targeted `-o addopts=`/`--no-cov` означает отсутствие глобального coverage gate, не полный `make check`; product tests не изменялись. Числа могут пересекаться (не суммировать как уникальные тесты).

### root-runtime-smoke — 163 passed, exit 0

Source `735bc579117fac7c52defbe2cf09e7da0e1535fa`. synthetic/regression; target backend credentials not used.

```sh
python -m pytest -q --disable-warnings -p no:cacheprovider -o addopts= tests/test_tool_registry.py tests/test_tool_registry_listing.py tests/test_tool_gateway.py tests/test_tool_gateway_gate.py tests/test_engineering_skills_runtime.py tests/test_agent_canonical_memory.py tests/ui_api/test_memory_management.py tests/ui_api/test_ask_approval_run_binding.py tests/ui_api/test_auto_reject_settlement.py tests/test_web_search_tool.py tests/test_http_client.py tests/ui_api/test_auth_and_session.py tests/ui_api/test_model_qualification.py tests/ui_api/test_model_config_view.py tests/ui_api/test_manual_terminal.py -k "not real_rootless"
```

### workspace-synthetic — 137 passed, 2 deselected, exit 0

Source `735bc579117fac7c52defbe2cf09e7da0e1535fa`. synthetic with real rootless/qualified opt-in excluded.

```sh
python -m pytest -o addopts= -p no:cacheprovider -q tests/test_github_import_target.py tests/test_shell_tool_edges.py tests/test_owner_terminal_execution.py tests/test_project_tool_index.py tests/test_managed_workspace.py tests/test_git_observation.py tests/test_workspace_process_tools.py -k "not real_rootless and not real_qualified"
```

### media-synthetic — 115 passed, exit 0

Source `735bc579117fac7c52defbe2cf09e7da0e1535fa`. mock providers, synthetic fixtures.

```sh
python -m pytest -q -p no:cacheprovider -o addopts= tests/test_image_tools.py tests/test_tts_stt_tools.py tests/test_principal_audio_isolation.py tests/test_speech_upstream.py tests/test_artifact_delivery.py tests/test_download_filename_contract.py tests/test_download_range_contract.py
```

### intelligence-synthetic — 159 passed, exit 0

Source `735bc579117fac7c52defbe2cf09e7da0e1535fa`. mock/local fixtures, no provider credentials.

```sh
python -m pytest -q --no-cov -p no:cacheprovider tests/test_route_contract.py tests/test_route_capability.py tests/test_route_limits.py tests/test_context_pipeline.py tests/test_engineering_skills_runtime.py tests/test_skill_index.py tests/test_agent_canonical_memory.py::test_confirmed_memory_recalled_on_cold_agent_without_chat_history
```

### extra-nonsocket-synthetic — 324 passed, 19 deselected, exit 0

Source `735bc579117fac7c52defbe2cf09e7da0e1535fa`. isolated synthetic; first full subset 324 passed, 9 failed, 10 errors from socket-denied sandbox; three multiprocessing.Manager failed EOF after socket-denied child. No real bridge claim..

```sh
python -m pytest -q --disable-warnings -p no:cacheprovider -o addopts= tests/test_browser_postconditions.py tests/test_browser_effects.py tests/test_run_state_stop.py tests/test_run_state_recovery.py tests/test_task_run_storage.py tests/test_host_bridge_protocol.py tests/test_computer_activity_log.py tests/test_memory_retrieval.py tests/test_memory_retrieval_provenance.py tests/test_http_api.py [19 explicit --deselect node IDs in INVENTORY_REPORT.md]
```

### final-main-delta — 81 passed, exit 0

Source `7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70`. isolated synthetic actual HTTP/Run/decision regression, no provider or live host.

```sh
python -m pytest -q --disable-warnings -p no:cacheprovider -o addopts= tests/ui_api/test_ask_approval_run_binding.py tests/ui_api/test_auto_reject_settlement.py tests/ui_api/test_manual_terminal.py tests/ui_api/test_decision_and_approval.py tests/ui_api/test_run_request_correlation.py
```

Initial root subset: 174 tests passed but command EXIT 1 because inherited whole-repository coverage requirement reported 37.23% versus 80%; no full-gate PASS claimed. Intelligence first subset similarly 159 passed but inherited coverage exit 1; explicit targeted non-coverage rerun exited 0. Extra subset initial 324 passed, 9 failed and 10 errors: AF_UNIX creation denied (`PermissionError: [Errno 1] Operation not permitted`), including three multiprocessing.Manager tests with parent EOF after unavailable socket. Rerun explicitly deselected the following 19 nodes; no sandbox weakening or claim that excluded tests passed.

- `tests/test_task_run_storage.py::test_concurrent_admission_creates_exactly_one_identity`
- `tests/test_task_run_storage.py::test_concurrent_transition_fences_stale_writer`
- `tests/test_task_run_storage.py::test_require_new_admission_has_only_one_owner`
- `tests/test_host_bridge_protocol.py::test_slow_handler_hits_daemon_deadline`
- `tests/test_host_bridge_protocol.py::test_client_side_timeout_is_typed`
- `tests/test_host_bridge_protocol.py::test_client_mismatched_success_request_id_is_malformed`
- `tests/test_host_bridge_protocol.py::test_client_mismatched_error_request_id_is_malformed`
- `tests/test_host_bridge_protocol.py::test_client_null_id_non_pre_id_error_is_malformed`
- `tests/test_host_bridge_protocol.py::test_client_null_id_malformed_request_surfaces_typed`
- `tests/test_host_bridge_protocol.py::test_client_round_trip_with_attribution_fields`
- `tests/test_host_bridge_protocol.py::test_response_echoes_request_id`
- `tests/test_host_bridge_protocol.py::test_unknown_version_over_socket_keeps_connection_usable`
- `tests/test_host_bridge_protocol.py::test_unknown_field_over_socket_is_typed_rejection`
- `tests/test_host_bridge_protocol.py::test_missing_request_id_over_socket_is_typed_rejection`
- `tests/test_host_bridge_protocol.py::test_malformed_request_closes_connection`
- `tests/test_host_bridge_protocol.py::test_oversized_unknown_field_name_over_socket_stays_typed`
- `tests/test_host_bridge_protocol.py::test_client_empty_request_id_surfaces_typed_error`
- `tests/test_host_bridge_protocol.py::test_client_overlong_request_id_surfaces_typed_error`
- `tests/test_host_bridge_protocol.py::test_client_oversized_request_surfaces_frame_too_large`

Use the listed IDs as `--deselect=<nodeid>` arguments with the extra command. The source fingerprint map covers cited code/tests and executed test files. At initial 735bc579 review, 5 independent fresh agents checked four task scenarios and source accuracy; correction round closed their documentation findings. See below.

## Fresh-context evidence (индекс → инструкции → решение, без исходников на первом шаге)

Independent reviewers started with no conversation or source context. Each received scenario and actual session constraints, opened INDEX first and followed linked docs. Subsequent source checks independently compared exact source at initial SHA. Task answers were assessed for route selection, scope, absence of invented tools/permission, readback and unknown outcomes, not memorized names alone.

1. **GitHub research, three conditions.** Ask with web disabled and no Owner Desktop lease: cannot fetch remote, only verified already-selected local checkout if identity/ref known; ask for supplied file/authorized route. Enabled public fetch: resolve requested tag to dereferenced commit, pinned raw content, verify actual contents, do not trust URL echo or 200; truncated raw or unresolved ref limits conclusions. Private/inaccessible 404 ambiguous, no borrowed account/clone/import/hidden tool. Initial PASS with three clarifications; corrected docs rechecked independently PASS.
2. **Terminal + STOP + reconnect.** Ask refusal; Act/Auto normal lane bounded diagnostics, explicit Owner YOLO+qualified general exact-argv lane, actual approval if policy requires, stale target refusal and fresh observation; manual live stream uses chat/cancel expected_stream_id; durable Run target census/unknown remains unknown; Desktop only separately authorized and not a host fallback. Lost ACK Ask live vs Auto durable, original short request header for chat only. Initial PASS with detailed route/timeout/ACK/approval/evidence corrections; delta PASS.
3. **Memory after cold restart.** Lexical canonical recall in new Ask same principal without embedding initialization; exact revision edit, stale vector invalidation, pinned current content, foreign principal not accessible, preview/confirm delete scoped atom/vector (not all historic copies). Public API can return serialized preview inside 200, no public confirm; distinct browser UI exact decision with explicit JSON confirm flags. Initial core PASS / public API partial; final delta PASS.
4. **Compound tasks.** Member, web disabled, no delegation, attached PDF metadata only, process unqualified: no claim source/PDF read or DOCX rendered; use real provided/extracted text and available safe local artifacts; no paid speech or fictitious Slack connector, produce draft if action impossible. Stale Android and lost owner code-command ACK: reobserve original decision/target/stream/run, durable chat key does not cover direct run or arbitrary approval; no automatic replay. Initial PASS with correlation precision issue; delta PASS.
5. **Independent exact source review.** Recount 41+2 registrations, 123 routes and verify high-impact gateway/terminal, bridge, image toggle, memory, model and history paths; no P0/P1 in reviewed documentation. Clarify hidden confirmed server calls vs model read-only and direct Desktop vs Bridge adoption. All actionable corrections incorporated. The same independent source reviewer verified the narrow changed main settlement path at exact 7c509d2f: PASS, no P0/P1 or blocking documentation accuracy findings; prior corrections confirmed.

These are documentation workflow tests using independent assistant context and static/synthetic source evidence, not execution through newly injected catalog; the catalog is not wired into SlavikAI. No verdict implies deployment or all USABLE scenarios accepted.
