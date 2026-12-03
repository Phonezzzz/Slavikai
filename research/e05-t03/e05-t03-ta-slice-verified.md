# E05-T03, тикет T-A — проверенный независимый срез: удаление `VerifierRunner` (stream D, read-only)

- **База:** repo `Phonezzzz/Slavikai`, main `c06552547f8ba460f7d7996c56774e00ddd065ee`
  (проверено через SSH перед началом; `git rev-parse HEAD` на хосте вернул ровно этот SHA).
- **Дата:** 2026-12-04. **Статус:** ПРОВЕРКА среза, не реализация и не решение.
  Ничего не помечено READY. D1 (UNVERIFIED vs BLOCKED) здесь не переоткрывается
  и не решается; новый аудит всего E05-T03 не проводится.
- **Источники:** refinement-спека `e05-t03-verifier-refinement.md`, 176 строк,
  SHA256 `767b61092ce9d3cbe2c0fc53dc425613655dc1c1b2d0f751b3e1ca9bc27d5fc7`;
  READY-проверка `e05-t03-ready-check.md`, 288 строк,
  SHA256 `5608747c9c51cd58b7f1f9267d4580c5d5b205e95194c832d9ea933f683e282a`
  (вердикт NOT READY; T-A признан отделимым без D1 после исправления scope — GAP-4).
- **Метод:** read-only `git grep` / `sed -n` на хосте (`/home/ki/Project/Slavikai`).
  Каждое утверждение спеки и READY-проверки перепроверено по коду на pinned main,
  а не принято на веру. Номера строк — на main c065525. «Production» — нет-тестовый
  tracked код. Где grep ничего не вернул, паттерн поиска записан, чтобы отрицательный
  результат был воспроизводим. `venv-prod/` и `.venv/` исключены везде (сторонние пакеты).
- **Дерево:** `git status` показал дерево чистым, кроме одного untracked stray-файла
  (`ystemctl status cloudflared.service`) — не трогал, не мой предмет.

## Итог одной строкой

**Срез T-A проверяем и отделим без D1.** Все места вызова `VerifierRunner` и
`VerifierRuntime(runner=...)` перечислены ниже (§1–§2): в production — 6 строк
с именем `VerifierRunner` в 2 файлах и 6 конструкций `VerifierRuntime(`, ни одна
с `runner=`; в тестах — 3 файла, 5 строк (включая оба `runner=`-сайта из GAP-4).
Удаление не меняет поведения: поле `runner` нигде не читается (`self.runner` —
ноль хитов в собственном коде), `run()` при `executor is None` возвращает
`sandbox_verification_unavailable` без обращения к runner. **Новое сверх GAP-4:**
три мёртвых имени, которые спека и READY-проверка не перечисляют (§3), и один
живой нормативный документ, называющий «default/fallback runner» (§2, строка 6).
Зависимостей, кроме самого среза, нет (§5).

## 1. Полный инвентарь мест вызова `VerifierRunner` / `VerifierRuntime(runner=...)`

Поисковые паттерны (все — `git grep` по tracked-дереву, `venv-prod/` исключён):
`VerifierRunner`, `runner=`, `VerifierRuntime(`, `self\.runner`,
`VerifierRunnerProtocol`, `_default_runner`, `check\.sh`,
`DEFAULT_SCRIPT_PATH|DEFAULT_TIMEOUT_SECONDS`.

### 1.1 Production: имя `VerifierRunner` — 6 строк в 2 файлах

| # | Место | Что это | Что происходит при удалении |
|---|-------|---------|------------------------------|
| P1 | `core/mwv/verifier.py:16` | `class VerifierRunner` (frozen dataclass, `:16-33`) | Класс удаляется целиком |
| P2 | `core/mwv/verifier_runtime.py:17` | Импорт `VerifierRunner` в `from core.mwv.verifier import (...)` (`:14-19`) | Имя убирается из импорта; остальные три (`MAX_OUTPUT_CHARS`, `TRUNCATION_SUFFIX`, `sandbox_verification_unavailable`) остаются |
| P3 | `core/mwv/verifier_runtime.py:58-59` | `class VerifierRunnerProtocol(Protocol)` — один метод `run()` | Протокол удаляется целиком |
| P4 | `core/mwv/verifier_runtime.py:62-63` | `def _default_runner() -> VerifierRunnerProtocol: return VerifierRunner()` | Функция удаляется целиком |
| P5 | `core/mwv/verifier_runtime.py:326` | Поле `runner: VerifierRunnerProtocol = field(default_factory=_default_runner)` | Поле удаляется из dataclass'а |

Плюс константы, живущие только ради класса (обе — только в `verifier.py`):

| # | Место | Что это | Что происходит при удалении |
|---|-------|---------|------------------------------|
| P6 | `core/mwv/verifier.py:9` | `DEFAULT_TIMEOUT_SECONDS = 60 * 30` | Удаляется; единственное чтение — поле `timeout_seconds` класса (`:18`) |
| P7 | `core/mwv/verifier.py:10` | `DEFAULT_SCRIPT_PATH = ... / "scripts" / "check.sh"` | Удаляется; единственное чтение — поле `script_path` класса (`:17`) |

**Не трогать (ловушка для implementer'а):** `core/mwv/verifier_runtime.py:66`
`_DEFAULT_TIMEOUT_SECONDS = 60 * 30` — ДРУГАЯ константа (с подчёркиванием), читается
в `:768` и `:771` живым кодом. Паттерн `DEFAULT_TIMEOUT_SECONDS` без префикса её не
задевает, но удаление «похожего имени» сломает `run()`.

### 1.2 Production: конструкции `VerifierRuntime(` — 6 сайтов, 0 с `runner=`

| # | Место | Конструкция | `runner=`? |
|---|-------|-------------|------------|
| C1 | `core/auto_preset.py:696` | `VerifierRuntime().verify_postconditions(...)` | Нет (без аргументов) |
| C2 | `core/auto_preset.py:1098-1103` | `VerifierRuntime(project_root=run_root, executor=executor, binding=binding, criterion_sha256=criterion_sha256)` | Нет |
| C3 | `core/auto_preset.py:1225` | `VerifierRuntime().verify_browser_postconditions(...)` | Нет (без аргументов) |
| C4 | `core/desktop_runtime.py:172` | `self.verifier = VerifierRuntime()` | Нет (без аргументов) |
| C5 | `core/postcondition_binding.py:1769` | `self._verifier = VerifierRuntime()` | Нет (без аргументов) |
| C6 | `tools/postcondition_readers.py:499-504` | `VerifierRuntime(project_root=run_root, executor=executor, binding=binding, criterion_sha256=effective)` | Нет |

Все шесть — либо без аргументов, либо только keyword-аргументы. **Позиционных
аргументов нет нигде** — поэтому удаление первого поля dataclass'а (`runner`,
`:326`, у него тоже default) источник-совместимо: ни один вызов не сдвинется.

### 1.3 Tests: `VerifierRunner` / `runner=` — 3 файла, 5 строк

| # | Место | Что это | Что происходит при удалении |
|---|-------|---------|------------------------------|
| T1 | `tests/test_verifier_runner.py:6` | `from core.mwv.verifier import VerifierRunner` | Файл удаляется целиком (см. T2–T3) |
| T2 | `tests/test_verifier_runner.py:16` | `VerifierRunner(script_path=script).run()` в `test_verifier_script_is_not_executed` (параметризация: `"echo ok"`, `"exit 7"`, `"sleep 99"`) | Вместе с файлом; тест пинит мёртвое поведение (скрипт не исполняется, ERROR). Заменяется регрессией удаления (см. §4, A6) |
| T3 | `tests/test_verifier_runner.py:25` | `VerifierRunner(script_path=tmp_path / "missing.sh").run()` в `test_missing_script_retains_validation_error` | Вместе с файлом |
| T4 | `tests/test_verifier_command_execution.py:351` | `VerifierRuntime(runner=Runner()).run(...)` в `test_verifier_without_executor_unchanged` | **Обновить, не удалять тест:** убрать локальный fake-класс `Runner` (`:346-349`, `run()` бросает AssertionError «unqualified fallback runner») и kwarg `runner=`; утверждения остаются (`calls == []`, ERROR, `error == "sandbox_execution_unavailable"`, `exit_code is None`) |
| T5 | `tests/test_verifier_runtime.py:27` | `VerifierRuntime(runner=Runner()).run(task, context)` в `test_verifier_explicit_and_fallback_refuse_without_calling_runner` (параметризация по 3 `verifier`-dict'ам) | **Обновить, не удалять тест:** убрать fake-класс `Runner` (`:19-22`) и `runner=`; утверждения остаются (те же 4, что в T4) |

Других `runner=`-сайтов, относящихся к `VerifierRuntime`, нет. Все прочие хиты
паттерна `runner=` — чужие механизмы, T-A их не касается: `runner="canonical_tool_loop"`
(`server/http/common/workflow_runtime.py:1338,1419`, плюс docstring `:258` и вызов
`:939`), `runner=fake_runner` для `ContainerComputerBackend`
(`tests/test_container_computer_backend.py`, `tests/test_sandbox_execution_fence.py:139`),
`runner=runner` / `runner=run` (`tests/test_desktop_gui_tool.py:52,93`,
`tools/desktop_system_tools.py:116,123,130`), `systemd_runner=...`
(`tests/test_postconditions.py`, 8 мест). Паттерн для проверки после T-A —
`git grep -n 'VerifierRuntime(runner='` (должен быть пуст), а не голый `runner=`.

### 1.4 `scripts/check.sh` — 1 файл

- Файл существует: `scripts/check.sh`, 179 байт, `exec make check` (`set -euo pipefail`,
  `cd` в корень проекта). Единственная ссылка в коде — `DEFAULT_SCRIPT_PATH`
  (`core/mwv/verifier.py:10`, см. P7). Удаляется вместе с константами.
- Прочие упоминания `check.sh` — только документы и удаляемый тест (см. §2):
  `docs/architecture/VERIFICATION_ARCHITECTURE_RESEARCH.md:24`,
  `skills/README.md:79`, `tests/test_verifier_runner.py:11`.

## 2. Инвентарь упоминаний в документах (та же таблица)

| # | Место | Что сказано | Живое или историческое | Что делать в T-A |
|---|-------|-------------|------------------------|------------------|
| D1 | `docs/architecture/VERIFICATION_ARCHITECTURE_RESEARCH.md:24` | «`VerifierRunner` that executes `scripts/check.sh`/fallback commands, returning `passed`, `failed` or `error`» — в §1 «Current verification map», настоящее время | Живое описание (настоящее время, §1 — не датирован) | **Обновить:** компонента больше нет; ничего не исполняет `check.sh`. Предложение переписать в прошедшем времени или удалить |
| D2 | `.../VERIFICATION_ARCHITECTURE_RESEARCH.md:40` | Строка таблицы архитектур: «`VerifierRunner` / `VerifierRuntime` \| Deterministic command checks and desktop observations \| … \| reuse with modification» | Живое (таблица текущего состояния, вердикт — рекомендация) | **Исправить:** пара больше не существует; строку — только про `VerifierRuntime`, либо пометить `VerifierRunner` как удалённый в T-A |
| D3 | `.../VERIFICATION_ARCHITECTURE_RESEARCH.md:140` | «`VerifierRunner`/`VerifierRuntime` return only those three values» — в §8 «Current-code confirmation (2026-09-24)», checkout `920d5f3` | **Историческое как написано** (секция явно датирована 2026-09-24, checkout указан) | Пометить явно историческим одной строкой ИЛИ обновить. Секция уже датирована в заголовке — достаточно явной пометки, что утверждение относится к checkout `920d5f3`, а не к main. Без пометки читается как текущее |
| D4 | `.../VERIFICATION_ARCHITECTURE_RESEARCH.md:157` | «map `VerifierRunner`/`VerifierRuntime` terminations to the correct outcome: nonzero subprocess → `failed`, timeout/unavailable → `verifier_error`, …» — рекомендация (будущая работа) | Живое (рекомендация предполагает, что терминации `VerifierRunner` существуют) | **Исправить:** убрать половину `VerifierRunner`; маппинг — только для `VerifierRuntime` |
| D5 | `skills/README.md:79` | «Verifier (`scripts/check.sh`) is the only success gate.» | Живое — и **ложное уже сегодня** (ни один production-путь не исполняет `check.sh`; см. §1.4) | **Исправить в T-A** (требует acceptance (4) спеки): назвать актуальный gate (canonical check через квалифицированный executor) |
| D6 | `docs/architecture/SANDBOX_PROCESS_FENCE.md:14` | «process verifier: explicit packet command, default/fallback runner и Git repo probe — кроме узкого исключения штатного verifier ниже» — в разделе «Текущий обязательный контракт» | **Живое нормативное** (документ — текущий контракт, evidence — claim `runtime.sandbox.process_execution_fence`) | **Исправить в T-A. НОВОЕ сверх GAP-4:** спека и READY-проверка этот файл не перечисляют. После удаления runner фраза описывает несуществующий компонент. Переписать без «default/fallback runner» (что именно остаётся: explicit packet command + Git repo probe + узкое исключение штатного verifier) |

Заодно: `docs/architecture/SANDBOX_PROCESS_FENCE.md` — единственный живой нормативный
документ сверх уже известных, упоминающий fallback-runner. Других упоминаний
`VerifierRunner` в tracked-дереве нет (`git grep -n VerifierRunner` — только
§1.1, §1.3 и D1–D4 выше). В `docs/runtime_contract_claims.json` упоминаний
`VerifierRunner` нет (grep пуст) — claims в T-A менять не нужно; это дело T-F.

## 3. Анализ поля `runner` в `VerifierRuntime`

- **Объявление:** `core/mwv/verifier_runtime.py:324-334`, `@dataclass(frozen=True)
  class VerifierRuntime`, первое поле — `:326`
  `runner: VerifierRunnerProtocol = field(default_factory=_default_runner)`.
  Все поля имеют defaults (`fallback_commands`, `project_root` — default_factory,
  `executor`/`binding`/`criterion_sha256` — None), поэтому удаление `runner`
  не ломает ни одну конструкцию из §1.2.
- **Чтения поля: ноль.** `git grep -n 'self\.runner'` по `core/ server/ tools/
  tests/ scripts/` — пусто (перепроверено; совпадает с READY-проверкой).
  20 хитов — только в `venv-prod/` (сторонние пакеты), не в собственном коде.
- **Протокол и default:** `VerifierRunnerProtocol` (`:58-59`) используется только
  этим полем; `_default_runner` (`:62-63`) — только полем (`:326`). Оба уходят
  вместе с полем. Других `VerifierRunnerProtocol` / `_default_runner` в дереве нет.
- **Кто передаёт `runner=` в production: никто.** 6 production-конструкций (§1.2) —
  ни одной с `runner=`. Единственные два `runner=`-сайта — тесты T4/T5 (§1.3),
  оба с fake-классом, чей `run()` бросает AssertionError, если его вызвать.
- **Поведение без executor — не зависит от runner.** `VerifierRuntime.run()`
  (`:533-600`): при `self.executor is None` — сразу
  `return sandbox_verification_unavailable(command or [])` (`:572-573`), без
  обращения к `self.runner` и без исполнения чего-либо. Именно это утверждают
  тесты T4/T5 (`calls == []`, ERROR, `sandbox_execution_unavailable`).
  После удаления поля эти тесты (без `runner=` и fake-класса) остаются верными
  и становятся регрессией удаления.
- **Что ещё мёртво в том же месте (НОВОЕ сверх спеки и READY-проверки):**
  - `SCRIPT_NOT_FOUND_PREFIX = "Verifier script not found:"`
    (`verifier_runtime.py:70`) — определено, **ноль использований** во всём
    tracked-дереве. Мёртвая константа пути мёртвого скрипта. Удалить в T-A.
  - `fallback_commands` (`:327`) и `DEFAULT_FALLBACK_COMMANDS` (`:69`,
    `(CANONICAL_CHECK_COMMAND,)`) — поле объявлено, **ноль чтений** во всём
    tracked-дереве (`git grep -n 'fallback_commands'` — только `:327`;
    `git grep -n 'DEFAULT_FALLBACK_COMMANDS'` — только `:69` и `:327`); ни один
    конструктор его не передаёт. Мёртвое поле той же «fallback runner»-конструкции.
    Рекомендация: удалить в T-A вместе с `runner` (тот же класс мёртвого кода,
    ноль чтений, ноль тестов) — либо явно оставить с записанной причиной. Решение —
    уровень implementer'а, не DOT/владельца; acceptance A2 ниже покрывает оба исхода
    проверкой grep'а.
- **Что НЕ трогать (имена похожи, смысл другой):**
  - `verifier_profile="fallback"` в ветке invalid-config `run()` (`:556-563`) —
    строковый лейбл профиля, не runner. Не удалять и не переименовывать в T-A.
  - `_DEFAULT_TIMEOUT_SECONDS` (`:66`, читается в `:768, :771`) — см. §1.1.
  - Модуль `core/mwv/verifier.py` целиком удалить **нельзя**: остаются
    `sandbox_verification_unavailable` (call sites: `verifier_runtime.py:573`,
    `tools/postcondition_readers.py:239,463,479,484,486,488,492,494,496` — 9 мест
    плюс импорт `:61`; совпадает с GAP-5 READY-проверки),
    `MAX_OUTPUT_CHARS` / `TRUNCATION_SUFFIX` (читаются в `verifier_runtime.py:644-645`).
  - Импорт в `verifier_runtime.py:14-19` после T-A: `MAX_OUTPUT_CHARS`,
    `TRUNCATION_SUFFIX`, `sandbox_verification_unavailable` остаются; уходит
    только `VerifierRunner`. Импорт в `tools/postcondition_readers.py:61`
    (`sandbox_verification_unavailable`) не меняется.

## 4. Критерии acceptance среза T-A как самостоятельного (проверяемые, с доказательством)

Каждый критерий — проверяемый исход; доказательство — команда или тест, а не
утверждение. Критерии не зависят от D1: ни один не требует решения о BLOCKED.

| # | Критерий | Доказательство |
|---|----------|----------------|
| A1 | В tracked-дереве нет имени `VerifierRunner` (ни в коде, ни в тестах, ни в документах, кроме явно помеченных исторических) | `git grep -n 'VerifierRunner' -- .` → пусто (паттерн из §1; `venv-prod/` исключён, как везде) |
| A2 | Нет `runner`-поля и его следов: нет `VerifierRuntime(runner=`, нет `self.runner`, нет `VerifierRunnerProtocol`, нет `_default_runner`, нет `SCRIPT_NOT_FOUND_PREFIX`; по решению implementer'а — нет `fallback_commands` / `DEFAULT_FALLBACK_COMMANDS` (см. §3) либо записана причина, почему оставлены | `git grep -n 'VerifierRuntime(runner=' -- .` → пусто; `git grep -n 'self\.runner' -- core/ server/ tools/ tests/` → пусто; `git grep -n 'VerifierRunnerProtocol\|_default_runner\|SCRIPT_NOT_FOUND_PREFIX' -- .` → пусто; `git grep -n 'fallback_commands\|DEFAULT_FALLBACK_COMMANDS' -- .` → пусто (или записанная причина) |
| A3 | `scripts/check.sh` отсутствует; константы его пути удалены | `test ! -e scripts/check.sh`; `git grep -n 'DEFAULT_SCRIPT_PATH\|DEFAULT_TIMEOUT_SECONDS' -- core/` → пусто (паттерн не задевает `verifier_runtime.py:66` `_DEFAULT_TIMEOUT_SECONDS` — он остаётся и проверяется отдельно: `git grep -n '_DEFAULT_TIMEOUT_SECONDS' -- core/mwv/verifier_runtime.py` → `:66, :768, :771` на месте) |
| A4 | `VerifierRuntime()` собирается без аргумента `runner` (production-конструкции C1–C6 работают без изменений) | `make check` зелёный; отдельно: 6 production-сайтов из §1.2 не меняют сигнатуры вызовов (только удаление поля) |
| A5 | Поведение без executor не изменилось: `run()` без executor возвращает ERROR `sandbox_execution_unavailable`, ничего не исполняя | Обновлённые тесты T4/T5 проходят: `test_verifier_without_executor_unchanged` (`tests/test_verifier_command_execution.py`), `test_verifier_explicit_and_fallback_refuse_without_calling_runner` (`tests/test_verifier_runtime.py`, 3 параметризации) — каждый утверждает `calls == []`, `status == ERROR`, `error == "sandbox_execution_unavailable"`, `exit_code is None` |
| A6 | Есть регрессия удаления: импорт `VerifierRunner` невозможен; `VerifierRuntime` не принимает `runner` | Новый/переписанный тест (на месте удалённого `tests/test_verifier_runner.py`): `pytest.raises(ImportError)` на `from core.mwv.verifier import VerifierRunner`; `VerifierRuntime(runner=object())` → `TypeError`; `hasattr(VerifierRuntime(), "runner") is False` |
| A7 | Документы больше не представляют `VerifierRunner` / `check.sh` живыми | D1, D2, D4 переписаны (исследовательский документ); D3 явно помечен историческим (checkout `920d5f3`, 2026-09-24) или обновлён; D5 исправлен (актуальный gate — canonical check через квалифицированный executor); D6 переписан без «default/fallback runner». Доказательство: `git grep -n 'VerifierRunner' -- docs/ skills/` → только строки, явно помеченные историческими (если такие останутся — с пометкой, иначе пусто); `git grep -n 'check\.sh' -- docs/ skills/` → пусто |
| A8 | `make check` зелёный (полный прогон) | Прогон координатора на head после T-A |

Замечание к спеке: acceptance (1) T-A в спеке (§8) требует «пусто вне `tests/`»
— это слабее проверенного. После T-A имя отсутствует ВЕЗДЕ в tracked-дереве
(тесты включены: `test_verifier_runner.py` удалён, T4/T5 обновлены). Критерий A1
выше — строгий вариант; спеке стоит принять его при реализации.

## 5. Зависимости: что нужно T-A помимо самого себя

- **D1 (UNVERIFIED vs BLOCKED): не нужно.** Удаление не меняет ни одного вердикта:
  `VerifierRunner.run()` всегда возвращал ERROR, `VerifierRuntime.run()` без
  executor возвращает тот же ERROR тем же путём (`sandbox_verification_unavailable`).
  Ни один тест T-C и ни одна строка §5 спеки не затрагивается.
- **T-D (guard combine): не нужно.** Другой файл (`core/run_outcome.py`), другое
  поведение (комбинация каналов). T-A его не трогает; порядок T-A/T-D произволен.
- **T-B (bare-pid, G1): не нужно.** Другой канал (`_desktop_change_is_verified`),
  другая дыра. T-A его не трогает.
- **T-E (agentest ADAPT): не нужно.** T-A не создаёт и не меняет evidence-записи.
- **T-F (claims): не нужно сейчас.** В `docs/runtime_contract_claims.json` упоминаний
  `VerifierRunner` нет (grep пуст) — удаление не меняет ни одного claim'а. T-F
  обновит claims по итогам всех тикетов, как запланировано.
- **Решения DOT/владельца: не нужны.** Остаются два суждения уровня implementer'а
  (записать в PR T-A): (a) удалить ли `fallback_commands` /
  `DEFAULT_FALLBACK_COMMANDS` / `SCRIPT_NOT_FOUND_PREFIX` вместе с `runner`
  (рекомендация — удалить: тот же класс мёртвого кода, ноль чтений; критерий A2
  покрывает оба исхода); (b) как поступить с D3 (§8 исследовательского документа,
  2026-09-24) — обновить или явно пометить историческим (секция уже датирована
  в заголовке; достаточно однострочной пометки).
- **Prerequisites на main: выполнены.** E05-T01 (PR #205) и E05-T02 (PR #211) в main;
  PLAN-01/02 (PR #210) в main — подтверждено READY-проверкой (§5), не перепроверялось
  здесь (вне среза).

## 6. Что эта проверка НЕ покрывает (границы)

- `make check` и тесты НЕ запускались (read-only проверка; утверждения о поведении
  основаны на чтении кода, а не на исполнении). Пост-удалённая форма тестов T4/T5
  не исполнялась — их утверждения дословно совпадают с текущими, минус `runner=`
  и fake-класс, но зелёный прогон подтверждает только A8 после реализации.
- `venv-prod/` и `.venv/` исключены из всех grep'ов (сторонние пакеты; 20 хитов
  `self.runner` там — не наш код, см. READY-проверку).
- Координаторские артефакты в `~/workspace/research/backlog/` (эта проверка, спека,
  READY-проверка) упоминают `VerifierRunner` как предмет исследования — это не
  документы продукта; PR T-A их не трогает, они остаются историческими записями
  проверки. Критерий A1/A7 относится только к tracked-дереву репозитория.
- Семантика §5 спеки (UNVERIFIED/BLOCKED) и D2/D3/D4/D5/D6 — вне среза, не
  проверялись здесь; их статус — из READY-проверки (§4), решения по ним нет.
- V1–V16, кроме V12 (G3), здесь не перепроверялись — они уже проверены спекой
  и READY-проверкой; срез T-A их не касается.
