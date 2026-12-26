# Execution: остаток до usable

Одна страница. Только то, что блокирует сценарии `../USABLE.md`.
База сверки: origin/main `b9a8759f`, roadmap-журнал — в
`docs/history/2026-12-slice-factory/roadmaps/execution-journal.md`.
Страница Buffy из треда задания 2 (2026-12-24), перенесена без
изменения содержания.

Уже работает (только тесты; owner-live по сценариям 6–7 ещё не
пройдено, backend не зарегистрирован в HTTP-композиции): durable STOP
fence и типизированный settlement (K-12, E05-T07), реестр
workspace-процессов, canonical workspace FS (E04-T02), durable
TaskRunStore.

## Что уже работает (дополнение 2026-12-25)

- Ошибка провайдера в chat и auto-run проходит типизированно по контракту `llm/route_contract.py` (#678): `TypedProviderError` с полями `code`, `retryable`, `dispatch_state`, `outcome_unknown`, `status_code`, `retry_after_seconds`, `provider_error_code` доходит из `core/agent_routing.py` и `core/tool_loop.py` через `ResponseFailure`/SSE в `generation_error.typed_error` и UI.
- Переключение маршрута идёт только через `decide_fallback` по явному `fallback_routes` из конфига; UI получает `route_change` и показывает смену маршрута.
- При `unknown_sent`/`outcome_unknown` автоматический повтор и fallback запрещены: пользователь видит честное сообщение о неизвестном исходе с требованием проверить вручную, уже выполненные эффекты auto-run не повторяются.

## Осталось

1. **STOP по всему Run, не только desktop (сценарий 6).**
   Сейчас есть: durable STOP fence и типизированный settlement (K-12,
   E05-T07), реестр workspace-процессов, `stop_workspace_processes`,
   STOP-адаптер `UnifiedStop` (E04-T05, срезы 1–5 и follow-up).
   Нет: backend в HTTP-композиции — `server/http/app.py` всё ещё на
   `UnavailableWorkspaceProcessBackend` (регистрация — зона Interaction,
   отдельный PR); STOP-fence для не-desktop Run в `ToolGateway` не
   проведён; фонового timeout-reaper по расписанию нет.
   Видимый результат: во время долгого `workspace_run` Owner нажимает
   STOP — новых вызовов инструментов нет, контейнер либо подтверждённо
   остановлен, либо честно `unconfirmed`, повторный STOP новых эффектов
   не создаёт.
   Тест готовности: owner-live `workspace_run` на rootless Podman →
   STOP → poll/kill → повторный STOP; dispatch нового инструмента после
   STOP даёт typed refusal, исход назван в UI.
2. **Рестарт и reconnect без дублей (сценарий 7).**
   Сейчас есть: durable TaskRunStore, scoped restart slice (PR #272),
   история `run_target_reconciliations` и gate по последней сверке
   (schema v11).
   Нет: worker не гейтится до ready по
   `unresolved_target_settlements()`; полный рестарт процесса сервера с
   новым staging pool live не проверен; «финал ровно один раз на
   экране» — сторона Interaction.
   Видимый результат: Owner перезагружает страницу или перезапускает
   сервер посреди задачи — видит тот же Run и один финал, второй работы
   не появляется.
   Тест готовности: owner-live рестарт посреди Run; в коде — тест
   worker-гейта по unresolved settlements.
3. **Workspace-файлы и одна ревизия (сценарий 2).**
   Сейчас есть: canonical workspace FS (E04-T02); opt-in real
   workspace E2E (SLAVIK_RUN_QUALIFIED_EXECUTION_E2E=1) доказывает
   canonical Run path на rootless Podman живыми тестами.
   Нет: приёмка E04-T06 «index/download/tools читают одну ревизию; при
   смене корня нет публикации» не закрыта; остаток того же класса в
   `tools/project_tool.py` (stat до чтения, FIFO блокирует, размер до
   чтения, MAX_DEPTH без бюджета записей/байтов — DOT P2).
   Видимый результат: Owner просит создать или изменить файл, видит
   содержимое и путь; index видит ту же ревизию; после смены корня
   старый результат не публикуется.
   Тест готовности: owner-live создание и правка файла плюс повторное
   открытие после смены корня.
4. **Честный отказ, когда backend не готов (сценарий 1).**
   Сейчас есть: публикуется только доказанно `available`;
   `workspace_run` скрыт без backend; прямой вызов fail-closed;
   `unknown` не выдаётся за успех.
   Нет: generic process backend зависит от квалификации E04-T03 S5;
   live-прогоны под флагами не входят в обычный `make check`.
   Видимый результат: вопрос с инструментом даёт реальный вызов и
   реальный результат; при неготовом backend — явный отказ, а не
   выдуманный ответ.
   Тест готовности: owner-live вопрос с чтением файла; отдельно вопрос
   при выключенном backend.
5. **Привязка эффекта (сценарии 1–2, «эффект заявлен без проверки»).**
   Сейчас есть: частичный срез E05-T02.
   Нет: привязка эффекта к postcondition за пределами принятого случая.
   Видимый результат: результат не засчитан, пока postcondition не
   подтверждён; иначе `unconfirmed`.
   Тест готовности: тест на отказ postcondition при уже выполненном
   эффекте; owner-live не нужен.

## Backlog одной строкой

P3 из review #625/#636 (stage `unknown` без
освобождения слота, мягкий fake pool в части тестов, `has_allocation`
не различает чужой путь, `_log_growth` эвристика); spool-лог при
недоступном движке; `lost` без `reap_orphans`; E05-T06 TTL и косметика;
desktop close E05-T03 — по факту проблем при использовании.
