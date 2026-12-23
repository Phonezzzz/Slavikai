# Roadmap — Intelligence Engine

**Владелец:** разработчик, назначенный на Intelligence Engine (решение Owner).
**Миссия и пути:** [`docs/team/ENGINES.md`](../team/ENGINES.md) §3.
Сверено с `8dde5911`. Датированные срезы показывают границы доказательства.

## Что уже работает

- Canonical Memory: атомы с revision, подтверждением, конфликтами, поиском и проверенным
  удалением; persistent Memory разделена по principal.
- Сборка контекста: слоты с лимитами в символах, short-term buffer (20 user/assistant), session
  summary как отдельный кандидат, а не автоматическая запись.
- LLM: generic OpenAI-compatible onboarding, brain factory/manager, каталог моделей, usage,
  opt-in owner ChatGPTPlanBrain.

## Что осталось

### E07 — Memory и контекст

**Дополнительная приёмка (target).** Восстановить canonical memory и provenance по principal и пересобрать vectors без автоматического внешнего egress.

**Факт.** Три SQLite-хранилища сведены по смыслу, а не физически в один файл
(решение Intelligence в рамках мандата, Slice 28): canonical — единственная
curated memory и единственный источник retrieval; categorized — staging
(inbox/triage), откатегоризированные записи сами по себе не curated knowledge
и попадают в canonical только promotion-путём через явный confirm;
companion — история Run и feedback, не curated memory (K-8), promotion из
него нет. Физическое слияние файлов не требуется: границы владения и
principal-scoping у хранилищ разные, а смысловая граница теперь одна.
По K-8 требуется явное подтверждение каждой записи.

**Объём.**
1. Инвентаризация текущих путей чтения и записи памяти (E07-T01-подобная работа): кто пишет,
   кто читает, какая граница владения у каждого хранилища. Выполнено в Slice 1:
   [`intelligence-memory-inventory.md`](intelligence-memory-inventory.md) (база `main` `c0aa657`),
   модуль замера — `llm/prompt_budget.py`: замер по отдельно собранному телу запроса в chat tool loop
   для диагностики (не основание для admission или compaction), плюс оценочная проба первой
   итерации direct-generate пути в `core/agent_routing.py` (`prompt_budget_probe`, measure-only).
2. Принятое правило promotion authority — без явного approve авто-промоушен запрещён (K-8).
3. Сведение хранилищ либо явное обоснование, почему их несколько; vector index остаётся
   rebuildable derived.
   Slice 14 дал доказательство воспроизводимости derived vector index:
   `AtomEmbeddingIndex.rebuild` принимает полный набор атомов, удаляет stale-строки
   (удалённые/deprecated/остатки старого индекса), отчитывается frozen
   `VectorRebuildReport` (synced/skipped_stale/removed_stale/indexed/problems/digest),
   `verify` без мутаций называет расхождения (missing/unexpected/duplicate/stale content/
   meta revision/empty embedding/разная размерность), digest по фактическим строкам —
   удаление namespace и rebuild с детерминированной моделью воспроизводят тот же digest.
   Meta строки вектора теперь несёт `atom_id`+`revision` атома, из которого построена.
   Slice 16: aggregator не считает claim другого типа поддержкой по тому же
   stable_key (conflict, не support), `last_seen_at` монотонен, deprecated-атом
   автоматическими claims не мутирует (включая revision); retrieval ranking
   пропускает semantic-хиты, чья meta revision не совпадает с текущей ревизией
   атома (stale derived row не продвигает атом, fallback сохраняет его в выдаче).
   Граница: вызывающий обязан передать полный набор атомов; сведение хранилищ и promotion
   решаются соответственно Intelligence в рамках мандата и Owner, live embedding provider не проверялся.
   Slice 23 закрыл recovery-границу Slice 14: `rebuild_from_store` читает полный набор
   атомов principal-store курсорной пагинацией внутри одной immediate-транзакции
   (snapshot без молчаливого лимита `list_atoms` и без пропуска конкурентной записи
   позади курсора), remote embeddings provider в обоих массовых путях
   (`rebuild_from_store` и прямой `rebuild`) без явного `allow_remote_egress=True`
   отклоняется до первого encode (восстановление не становится тихим массовым egress),
   частичный сбой sync попадает в `problems` отчёта, а не в тихий частичный индекс,
   cleanup чинит corrupt-meta/NULL-path строки namespace `atoms`, total-cap prune
   публикации атома ограничен namespace `atoms` и не вытесняет чужие namespace
   (code/docs); `verify_from_store` — та же полнота без мутаций.
   Граница: wiring recovery entrypoint в runtime — отдельный запрос владельцам
   Execution/Interaction; live remote provider не проверялся.
   Slice 31 закрыл P3-остатки Slice 23/24/27: total-cap prune
   VectorIndex не вытесняет namespace atoms при индексации code/docs
   (жертвы — только не-atoms, самые старые); конфликтующие значения
   output reserve под разными ключами — явный unknown, а не выбор по
   приоритету; preserved manifest отклоняет whitespace-only content и
   entries не tuple[PreservedEntry].
   Slice 29 также закрыл DOT-обязательство по свежести снимка #409: отчёт
   rebuild/verify несёт `snapshot_digest` набора канона
   (stable_key+revision+status), против которого посчитан, а
   `*_from_store` пути после прохода перечитывают канон и при изменении
   ставят `snapshot_stale=True` с явной проблемой — `verified` тогда
   False, отчёт относится к названному снимку, а не выдаётся за
   полноту текущего индекса. Транзакция на время embedding не
   держится.
   Slice 29 закрыл DOT-обязательство по #411: повреждённая строка
   derived-индекса (meta не JSON-объект, битый JSON, NULL
   path/content/embedding) пропускается в `VectorIndex.search`, а не
   роняет поиск и сборку капсулы; retrieval дополнительно проверяет
   форму meta на границе индекс → retrieval (не-объект — stale, атом
   доходит через fallback и назван в explanation). Строгий
   `list_namespace` по-прежнему называет повреждение проблемой
   rebuild/verify, а не прячет его.
4. Провенанс: retrieval объясним ссылкой на источник и ревизию; правка curated memory не меняет
   историю Run. Slice 5 дал provenance рядом с капсулой
   (`memory/memory_retrieval.py`: `atom_provenance`, поле `provenance` в items и
   капсуле; текст капсулы для prompt не изменён). Slice 21 закрыл честную
   границу Slice 5: canonical store персистит агрегированные источники
   claims (`atom_claim_source`: source_kind/source_id, relation
   support/contradict/type_conflict, claim_count, first/last claim time) в
   той же транзакции, что и атом; provenance капсулы версии 2 несёт список
   источников (кап 20 строк на атом, истинный `source_count` различных
   источников и явный `sources_truncated` при обрезке), legacy-атомы —
   явный пустой список (unknown), deprecated автоматическим claim не
   мутирует включая provenance, подтверждённое удаление чистит источники
   атомарно, orphan provenance без атома запрещён. Одновременно удалён
   публичный bypass K-8 `capture_memory_claims_from_text`/
   `_apply_memory_claims`: запись в curated memory только через preview +
   явный confirm (`memory_save_confirmed`) либо явный resolve
   `set_value`, класс claim остался rating-фильтром preview. Граница:
   история источников агрегирована по источнику, claim_type и relation, а
   не по каждому claim; `relation` — отношение claim к значению атома на
   момент claim (`relation_basis="at_claim_time"`), после `set_value`
   исторические relation не переписываются. Slice 25 дал объяснение
   retrieval рядом с капсулой (поле `explanation`, текст капсулы не
   изменён): усечение кандидатов на лимите 400 явное
   (`candidates_truncated` через fetch limit+1), счётчики фильтра по
   причинам (status/claim_type/confidence/recency, каждый атом ровно в
   одной), основание каждого ranked-атома (semantic+score либо
   fallback), stale semantic-строки и unknown/duplicate semantic-хиты
   просмотренного префикса с явным `semantic_examined`/
   `semantic_unexamined` хвостом после раннего заполнения top_k,
   тип ошибки vector search при полном fallback, packed и
   pack-dropped ключи. Граница: объяснение — метаданные потребителя,
   в prompt не попадает и доверие к retrieved-контенту не повышает;
   Slice 28 дал promotion categorized → canonical
   (`memory/categorized_promotion.py`): preview ничего не пишет и показывает
   claim, совместимый с memory_save preview; запись только при явном
   `confirmed=True`, dangerous категории (rules/preferences) требуют
   отдельного `allow_dangerous=True`, inbox не промоутится до triage,
   deprecated-атом promotion не воскрешает. Идемпотентность по fingerprint:
   stable_key детерминирован от (category, fingerprint), проверка
   provenance и upsert — одна immediate-транзакция, повторный confirm —
   `already_promoted` без роста support/confidence/revision/claim_count;
   provenance — `source_kind="categorized_item"`, `source_id=fingerprint`
   (идентичность — category+fingerprint, не item.id; title/tags — staging-
   метаданные вне curated value),
   staging-запись и история Run не мутируют. Граница: wiring promotion в
   HTTP/UI и vector sync после promotion — композиция Interaction/Execution
   поверх этого механизма; авто-промоушена нет.
   Slice 30 добавил привязку подтверждения к показанной записи
   (DOT-обязательство по #415): preview несёт category, fingerprint и
   updated_at записи, confirm с expected_fingerprint/
   expected_item_updated_at при расхождении возвращает
   `blocked_stale_preview` без записи — изменившуюся запись надо
   показать заново. Привязка к principal остаётся за сервером
   Interaction при подключении UI.
   Slice 32 закрыл целостность categorized staging: dangerous-граница
   triage выводится из категории (единый `DANGEROUS_CATEGORIES` в
   `shared/memory_category_models.py`, promotion и triage используют
   один источник), флаг клиентского плана гейт rules/preferences не
   выключает; `update_item` — UPDATE вместо INSERT OR REPLACE:
   коллизия fingerprint в целевой категории даёт явный
   `CategorizedFingerprintCollision` (triage — `skipped_collision`),
   ни одна staging-запись не удаляется молча.
   Slice 33 закрыл идентичность русскоязычных claims: разные русские
   факты и предпочтения больше не схлопываются в `*:general` и не
   спорят как contradict по одному ключу — при значимом не-ASCII
   тексте ключ несёт детерминированный hash исходного текста (slug
   по-прежнему ASCII, идентичность несёт hash; тот же текст — тот же
   ключ, NFC-нормализация), чисто ASCII ключи (включая границу
   truncation) и известные hint-ключи не меняются. Существующие
   legacy-атомы (`*:general` и смешанные ключи с ASCII-остатком)
   автоматически не мигрируют — разрешаются явно. Заодно коллизия
   `triage_undo` названа явно (`skipped_collision`, P3 review
   Slice 32).
   Slice 34 дал идемпотентность повторного confirm: идентичность
   claim — ключ+тип+значение+источник (`value_fingerprint` в
   provenance); дубль в батче, retry после unknown и двойной confirm
   того же preview не растят support/confidence/revision/claim_count.
   Новый источник с тем же значением — настоящий support и считается;
   другое значение того же источника считается. Slice 46 (2026-12-17):
   value_fingerprint входит в PK provenance — чередование значений
   одного источника (long→medium→long) идемпотентно, миграция схемы
   сохраняет строки. Legacy provenance без fingerprint: первый
   повтор после апгрейда считается один раз.
   Slice 47 (2026-12-17): triage сохраняет исходный source в meta,
   undo восстанавливает его и исходный fingerprint (legacy без meta —
   прежний source=triage).
   Slice 48 (2026-12-17): promotion при занятом другим значением ключе —
   blocked_conflict в preview/confirm без записи и ложного promoted.
   Slice 49 (2026-12-17): capsule без conflicts не тратит кандидатный
   лимит на conflict-атомы; pack пропускает невмещающийся атом и точный fit.
   Slice 50 (2026-12-17): stub называет ближайший вызов, имя инструмента
   санитизируется, stub очищает reasoning/tool_calls/responses_items.
   Slice 51 (2026-12-17): cache accounting provider-aware; unknown
   маршруты не вычисляют fresh, read/write сохраняются как reported.
   Slice 52 (2026-12-17): deprecated skill не перекрывает активный
   более длинным pattern; deprecated только при отсутствии active match.
   Slice 53 (2026-12-17): ModelConfig строгий — finite temperature/top_p,
   bool-флаги без коэрсии, неизвестные ключи конфига отклоняются.
   Slice 54 (2026-12-17): extra_headers не могут заменить
   Authorization/Content-Type credential handle.
   Slice 55 (2026-12-17): delete_confirmed нормализует padded stable_key,
   deleted означает фактическое удаление атома и provenance.
   Slice 56 (2026-12-17): VectorIndex caps/batch/top_k положительные,
   нулевой embedding — malformed в verify.
   Slice 57 (2026-12-17): usage total < prompt+completion — unknown;
   cache_read > prompt при subset — cache unknown.
   Slice 58 (2026-12-17): triage allow_dangerous только True.
   Slice 59 (2026-12-17): hit+miss != prompt — cache unknown.
   Slice 60 (2026-12-17): companion limit положительный.
   Slice 61 (2026-12-17): пустой canonical filter — пустой результат.
   Slice 62 (2026-12-17): sources padded keys нормализуются.
   Slice 63 (2026-12-17): set_pinned идемпотентен по revision.
   Slice 64 (2026-12-17): cleanup только inbox, writer params > 0.
   Slice 65 (2026-12-17): publish_vector malformed embedding отклоняется.
   Slice 66 (2026-12-17): LLMUsage инварианты.
   Slice 67 (2026-12-18): compaction сохраняет последний turn.
   Slice 68 (2026-12-18): foreign tool id не приклеивается к вызову.
   Slice 69 (2026-12-18): padded source/is_explicit отклоняются.
   Slice 70 (2026-12-18): value_json конечный JSON.
   Slice 71 (2026-12-18): categorized source/category валидируются.
   Slice 72 (2026-12-18): extra_headers immutable, без CRLF/дублей.
   Slice 73 (2026-12-18): model_config atomic 0600.
   Slice 74 (2026-12-18): padded identity/sampling range отклоняются.
   Slice 75 (2026-12-18): skills normalize NFC/whitespace/ё.
   Slice 76 (2026-12-18): replaced_by не supporting.
   Slice 77 (2026-12-18): malformed tool arguments — protocol error.
   Slice 78 (2026-12-18): triage tx_id нормализуется.
   Slice 79 (2026-12-18): checkpoint cross-field validation.
   Slice 80 (2026-12-18): checkpoint deep copy tool_calls.
   Slice 81 (2026-12-18): checkpoint result_chars cross-field.
   Slice 82 (2026-12-19): api_keys parent mkdir raw OSError.
   Slice 83 (2026-12-19): categorized input validation явная (category/source/meta).
   Slice 35 (2026-12-16): NaN/Inf-embedding derived-строки и
   не-конечный query embedding не продвигают атом с score=NaN —
   search пропускает повреждённую строку как прочее повреждение;
   meta.atom_id сверяется в retrieval (stale → fallback) и в
   verify (meta atom_id mismatch), legacy без atom_id принимается.
   Slice 43 (2026-12-17): идентичность памяти — обрезанный ASCII slug
   несёт hash (длинные факты не схлопываются), padded stable_key
   отклоняется моделью, LIKE-prefix экранирует wildcards, source_count
   не склеивает источники разделителем, categorized fingerprint
   NFC-нормализован.
   Slice 44 (2026-12-17): companion FK действует на каждом соединении
   (не только init-поток), categorized id не коллидирует при одинаковом
   created_at, vector verify называет TEXT-embedding проблемой,
   publish отклоняет пустой embedding активного атома и неположительные
   caps, OpenAI embeddings валидируются по index/finite/размерности.

**Приёмка.** Запись в curated memory без approve невозможна; удаление памяти не ломает историю
Run; retrieval возвращает провенанс; vector index восстанавливается с нуля.

**Проверка K-8 после изменения источника.** В новой сессии обновить или отозвать
запись, оставив старую проекцию и похожую запись другого principal. Проверить
фактически собранный запрос, включая pinned, session и canonical слоты, при
недоступном поиске, после перестройки индекса и после восстановления. Старая
ревизия не должна снова стать действующей инструкцией. Различать отсутствие
результата и недоступный источник. Проверить повторное подтверждение и конфликт
версий вместе с [Interaction](interaction.md#открытые-решения).

### Эпик Context Compression

**Текущее состояние на `dad235f1`, 23.12.2026.** Execution подключил
преобразование перед генерацией (#510), Intelligence подключила обработчик и
наблюдение (Slice 84–87, `llm/context_wiring.py`). Бюджет входа в символах
берётся из эффективной конфигурации конкретного маршрута. При его отсутствии
идёт наблюдение. При превышении сокращается только копия для текущего обращения.
Неустранимое превышение блокирует отправку. История с `responses_items` пока
не сокращается. Статус AC-15 и сквозную приёмку эпика проверять раздельно.

**Остаток по [Foundation](README.md#foundation-first).**

1. AC-15 открыт. Intelligence и Execution обосновывают бюджет по измерениям.
   Owner разрешает изменение конфигурации, live-проверку и расходы. Подтвердить
   источник и фактическую активацию на реальном маршруте, включая повторный
   выбор модели и продолжение. Пример конфигурации, тест с подменённой сетью
   и токенный лимит без бюджета входа не закрывают AC-15.
2. Сравнить одинаковую длинную задачу до и после сокращения. Проверить
   промежуточное решение пользователя, исключение из правила, незакрытое
   обязательство, пары инструментов и корректность результата. Проверять
   итоговый запрос, а не только отсутствие пропусков в заранее заданном manifest.
   Не извлекать разрешения из текста. Восстановление — [Execution](execution.md#зависимости-и-порядок).
3. Измерить свежие токены на принятый результат с разбивкой по модели, включая
   первое обращение после сжатия, тёплый кэш и повтор после простоя. Сравнить
   с исходной серией при одинаковом качестве. Фиксировать input, cache read/write,
   output, неизвестные вызовы и стоимость, когда известен тариф. Сходство
   префикса не доказывает попадание в кэш. Вычитать cache read только при
   подтверждённом включении в input. Не подменять unknown нулём.
4. Проверить, оправданы ли раннее сжатие и отдельный порог простоя на каждом
   маршруте. Оставить их гипотезами до замеров. Числа другого агента, пример
   120000 и диагностический предел 32000 не являются настройками по умолчанию.
   Отдельно проверить длинную цепочку ChatGPT с вызовами инструментов, сохранением
   служебных элементов и продолжением после восстановления. Успех DeepSeek
   не подтверждает этот путь.

**История реализации.** Ниже ограничения ранних срезов указаны на момент их
выполнения. Пометка «AC-15 за Owner» в журнале означает согласие на реальный
запуск и расходы. Подбор параметров остаётся за двигателями. На старте преобразования в tool loop не было. Слоты в 12 000 символов не ограничивают
весь prompt с tool schemas, историей и output reserve. Slice 1 (`eb794c71`) дал измерение
полного бюджета в chars (`llm/prompt_budget.py`, проба первой итерации — оценка, не admission).
Slice 2 дал чистый механический компектор истории с preserved set
(`llm/history_compaction.py`: system + цель + явные preserve_indices, атомарные tool-пары,
версионированный stub только с метаданными, явный over_budget) — механизм на фикстурах.
Slice 4 дал working set (`llm/working_set.py`: свежие tool results целиком, старые крупные —
metadata-stub без выбрасывания сообщений и разрыва tool-пар, preserved set, явный
over_budget). Диагностический `on_before_generate` остаётся наблюдателем.
Для изменения входа используется отдельный transform из Slice 84–85.
Slice 7 дал версионированный формат checkpoint контекста
(`llm/context_checkpoint.py`: сообщения после compaction/working-set, отчёты
компакции, provenance-ссылки памяти stable_key+revision из Slice 5, sha256
digest канонического JSON для целостности формата — не подпись; строгая
загрузка с ValueError на неизвестной версии/kind, битом digest, лишних полях
и невалидных ролях; `responses_items` не сериализуются). Формат подключён к pipeline. Checkpoint не является
approval и не повышает доверие. Хранилище, RunState и решение о resume остаются
за Execution (K-7), запись в память ограничена K-8.
Slice 8 дал интеграционный чистый pipeline контекста
(`llm/context_pipeline.py`: история + явный `budget_chars` +
`preserve_indices` + memory refs/provenance -> compaction ->
working set -> checkpoint -> serialize/deserialize roundtrip
validation -> измерение бюджета и, при previous snapshot,
стабильности префикса; frozen результат с checkpoint, payload/digest,
отчётами стадий и явными over_budget фактами). На этапе Slice 8 pipeline ещё не был
подключён к runtime. По контракту сохранены защищённые записи и tool-пары
(индексы переводятся в координаты после compaction, пара защищается
целиком), роли не повышаются, `responses_items` отклоняются до
compaction, одинаковый вход даёт одинаковый digest. Подключение описано
в Slice 84–87. Управление кэшем провайдера отдельно не включено.
Slice 9 дал аллокацию полного бюджета prompt assembly
(`llm/prompt_assembly.py`: явный `total_budget_chars` минус system,
memory slots, tool schemas, policy и output reserve в chars =
`history_budget_chars` для pipeline Slice 8; infeasible план — явный
факт с дефицитом, pipeline не запускается и история не трогается).
Граница: источник полного бюджета не выдуман (K-13, Intelligence + Execution), резерв из
токенов в символы не пересчитывается, фиксированные компоненты не
обрезаются. Интеграцию см. в Slice 84–87.
Slice 10 дал валидацию восстановления контекста из checkpoint
(`llm/context_resume.py`: строгая десериализация Slice 7, сверка
provenance-ссылок памяти с текущими ревизиями вызывающей стороны —
stale/unknown явными фактами, обязательное содержимое дословно,
целостность tool-пар без orphan/dangling, лимит system-сообщений).
Граница: решение о resume и хранилище — Execution (K-7), доверие не
повышается, роли как в checkpoint, promotion не выполняется.

**Объём и контракты** (K-9):
- preserved set — что обязано пережить сжатие (цель, политика, approvals, открытые
  postconditions, факты пользователя); Slice 27 дал семантический manifest
  (`llm/preserved_manifest.py`: frozen записи kind/id/content+sha256 digest,
  дубли запрещены), pipeline принимает manifest и отчитывается
  `preserved_verification` дословного присутствия каждой записи в итоговых
  сообщениях (перефразирование/stub не засчитываются, missing — данные).
  Manifest не даёт разрешений. Подключение описано в Slice 84–87;
  Slice 39 (2026-12-17): manifest не теряется по пути — pipeline и
  `assemble_context` кладут его в checkpoint (сериализация с digest,
  legacy payload без поля принимается), `validate_resume` проверяет
  manifest сам и называет `missing_preserved` без required_contents;
  Slice 40 (2026-12-17): stub прежней compaction не занимает место
  первого user (цели) при повторной compaction/working set/pipeline —
  цель после stub не теряется молча;
  Slice 41 (2026-12-17): tool-пара атомарна и при неплотном результате
  (группировка по tool_call_id в compaction и pipeline) — compaction
  не создаёт orphan tool result;
  Slice 42 (2026-12-17): строгая загрузка checkpoint проверяет смысл
  отчётов compaction/working_set (не только типы), NaN не проходит как
  JSON; PromptAssemblyPlan валидирует инварианты при конструировании;
- версионированный формат сжатой истории;
- стабильность префикса для cache;
- учёт `fresh = max(0, input − cacheRead)` только для подтверждённой семантики
  `subset_of_prompt` и известных счётчиков, иначе unknown;
- checkpoint/resume семантика при сжатии;
- extraction → rating → promotion как отдельный путь, а не побочный эффект сжатия;
  Slice 15 укрепил выход extraction перед rating/promotion: LLM-claims всегда
  slug-нормализуют stable_key, NaN/Infinity confidence не роняет extraction,
  summary/value ограничены по размеру и глубине, дубли stable_key — first-wins
  (детерминированные claims не перекрываются повторным LLM-упоминанием),
  один битый LLM-item не теряет остальные. По K-8 требуется явное approve, автозаписи в curated memory нет;
- постепенная интеграция, а не одномоментная замена истории.

Slice 84 (2026-12-19) подключил чистый pipeline к transform-seam
Execution (#510) со стороны Intelligence: `llm/context_transform.py` —
callable consumer `transform_generation_request` без импорта
`core.tool_loop` (композиция инжектит `result_factory`, бюджет маршрута
K-13, preserved manifest и fixed chars адаптера). Неизвестный char-бюджет
(включая token-only partial) — observe-only с явным unknown, без
компакции по выдуманному лимиту и без пересчёта chars<->tokens; резерв
ответа остаётся в токенах. Известный `input_budget_chars`: tool schemas
и fixed chars считаются до генерации, остаток — бюджет истории для
pipeline (compaction → working set → preserved manifest → checkpoint);
within-budget история не заменяется, изменённая заменяет только вызов
адаптера. Infeasible fixed-часть, preserved история сверх известного
бюджета или отсутствующая запись manifest — fail-closed
`ContextTransformError` (seam даёт `generation_transform_failed`,
провайдер не вызывается), а не отправка сверх бюджета или потеря
защищённых фактов. История с `responses_items` не трансформируется
(checkpoint-формат не сериализует stateless Responses-контекст), но
известный бюджет и для неё enforced fail-closed с честным замером,
включая JSON `responses_items`; within-budget проходит без изменений
(`unsupported_history`), неизвестный бюджет — observe-only. Последний checkpoint payload/digest exposed
композиции; durable storage и resume — Execution (K-7), manifest
approval и checkpoint не являются approval.

Slice 85 (2026-12-19, спецификация Owner K-9/K-13 Production Context
Integration) подключил consumer к production: тонкий композиционный
слой `llm/context_wiring.py` (бюджет эффективного маршрута из
`ModelConfig` через `route_context_budget`, fixed chars адаптера без
двойного вычитания компонентов messages, preserved manifest из system
instructions и начальной задачи без вывода approval из текста,
memory provenance из слотов `core/agent_memory.py`, per-run изоляция
checkpoint/prefix/observer state) передан во все production-вызовы
`AgentToolLoop`: Agent chat sync/stream, Auto Run, Desktop, approval
resume, plan step; direct-generate и xAI-native пути применяют ту же
политику без loop. `GenerationObserver` получает преобразованный вход
и учитывает fixed chars в вердикте; summary без содержимого пишется в
tracer (Agent) и `context_transform` state (Auto). Unknown/partial без
char-бюджета — observe-only без статуса допуска (`k9_active=false`);
известный `input_budget_chars` enforced fail-closed до провайдера;
`responses_items` — явный `unsupported_history`, не теряется.
Активация маршрута требует сконфигурированного бюджета с источником:
`config/model_config.example.json` — production-shaped конфигурация
DeepSeek с `route_configuration` char-бюджетом и загружается штатным
loader (transport-тест тела запроса — на отдельной known-budget
конфигурации того же маршрута); текущая локальная
конфигурация без бюджета остаётся observe-only. Durable checkpoint
storage/resume (K-7), cache hit, полный token admission и live
acceptance маршрутов не заявляются.

Slice 86 (2026-12-19) закрыл DOT P2 findings по Slice 85 (#517):
выбор защищённых сообщений сведён в один источник
`llm/preserved_selection.PreservedSelection` (system + saved
preferences + initial/current task; preferences защищены как
настройки, но не считаются задачей) — его потребляют wiring
manifest/`preserve_indices`, compaction, working set и pipeline,
прежде три независимых селектора расходились и compaction могла
выбросить initial task с `preserved_missing`. Бюджет transform на
resume берётся из `continuation.config` через
`effective_route_config` во всех четырёх continuation-точках —
тот же маршрут, что фактически генерирует; observer fault в plan
compiler больше не блокирует генерацию; provenance refs требуют
точного маркера строки слота, а не substring stable_key. Durable
checkpoint/resume (K-7) по-прежнему не заявляется.

Slice 87 (2026-12-19) закрыл остаток наблюдаемости AC-12: content-free
summary transform пишется во всех production-точках (Agent tracer,
Auto state, Desktop, approval resume, plan step, plan compiler) через
общий `log_context_summary`; fault tracer не блокирует генерацию.
AC-01–AC-14 подтверждены тестами Slice 84–87. AC-15 открыт до проверки
операторской конфигурации на реальном маршруте, см. остаток в начале эпика.

Slice 88 (2026-12-19) закрыл DOT P2 по #521 о достоверности
provenance: pinned/session/canonical слоты упаковываются целыми
записями (`_append_slot_entries`), ref добавляется только вместе с
принятой целой записью; вывод refs из текста слота удалён. Раньше
посимвольная обрезка могла сохранить маркер `key:` при отброшенном
значении, и checkpoint ссылался на факт, которого не было во входе
модели. Запись, не влезающая целиком, пропускается, меньшие
последующие могут влезть; запись, обрезанная бюджетом слота, в слот
не попадает (session-запись по-прежнему строится из явного
500-символьного excerpt summary до упаковки).

Slice 89 (2026-12-19) закрыл DOT P2 по #527: canonical slot больше
не восстанавливает записи делением текста капсулы по строкам.
`pack_context` и капсула отдают целые пары «запись + ref»
(`entries`), потребитель упаковывает только их; значение с
Unicode-разделителем строки (U+2028/U+2029/NEL) остаётся одной
записью, фрагмент не может занять бюджет слота и унести ref целого
факта. Malformed entries пропускаются, а не размещаются без ref.

Slice 90 (2026-12-19): канонический stable_key policy/preference
чеканится только при совпадении полярности и контекста слова.
Противоположная политика («всегда делай emoji», «do not include
sources», «всегда делай unsafe») больше не получает ключ своего
отрицания (avoid_emoji/include_sources/safety_guardrails) и не
сталкивается с настоящим атомом; substring без границ слова
(shortbread, «русский чай») не даёт response_length/language.
Несовпадение — value-derived ключ с полярностью.

Slice 91 (2026-12-19): model-supplied canonical stable_key в LLM
enrichment требует детерминированного подтверждения полярности/
конструкции по исходному тексту (Slice 90); без подтверждения ключ
квалифицируется digest-ом и не сталкивается с настоящим атомом.

Slice 92 (2026-12-19): provider message content парсится общим
message_content_to_text без фабрикации str(value): list-parts
соединяются по text, None/числа/dict дают пустой текст вместо
None/Python-repr (deepseek/local/openrouter/xai/inception).

Slice 93 (2026-12-19): тот же message_content_to_text вынесен в
llm/content_text.py и используется streaming-парсером вместо локального
_content_text: str-части list-content в stream delta больше не теряются,
семантика sync и stream одинакова.

Slice 94 (2026-12-19): сокращения-отрицания в детерминированном
экстракторе (don't/dont, aren't/arent, can't/cant, ain't) и русские
маркеры полярности распознаются только на границе слова: основа
сокращения внутри обычного слова (arent в transparent/parent, cant
в scant) больше не переворачивает полярность правила и не блокирует
канонический ключ. Настоящие сокращения с апострофом и без него
по-прежнему отрицают (DOT P2).

Slice 95 (2026-12-20): evidence выполненного xAI web_search требует
сам токен web_search/web_search_call/web_search_calls на границе
слова: имя, лишь содержащее подстроку (not_web_search,
web_search_disabled), больше не засчитывается как доказательство
поиска в tool call и server_side_tool_usage.

Slice 96 (2026-12-20): дублирующиеся ключи front matter skill.md
отклоняются при lint/build: PyYAML молча оставлял последнее значение,
вторая строка risk: могла незаметно изменить метаданные skill.
Unique-key SafeLoader в skills/tools/skill_utils.py.

Slice 97 (2026-12-20): дискретные слоты legacy_notes/feedback/prefs
в core/agent_memory.py пакуются целыми записями, как pinned/session/
canonical: char-обрезка могла оставить частичное правило/значение.
last_hints_used/meta называют только подсказки, реально попавшие
в слот. Векторные и workspace выдержки остаются char-обрезаемыми.

Slice 98 (2026-12-20): \bdoes\s+not\b в _policy_polarity —
"does nothing" больше не читается как отрицание (residual Slice 94).

Slice 99 (2026-12-20): provider refusal — текст ответа, не тишина:
message.refusal и refusal-parts в llm/content_text.py, все chat
brains через message_to_text, stream delta refusal -> TextDelta.

Slice 100 (2026-12-20): unique-key YAML loader вынесен в
core/skills/yaml_loader.py и общий для lint/build front matter,
schema и fingerprint кандидатов: дублирующиеся fingerprint: строки
больше не заявляют cooldown identity последним значением, merge
keys (<<:) сохраняют стандартную семантику YAML (explicit
переопределяет merged, в последовательности раньше — сильнее),
нехешируемый ключ — чистая YAMLError вместо TypeError.

Slice 101 (2026-12-20): aint без апострофа в _policy_polarity
отрицает наравне с остальными сокращениями; граница слова
по-прежнему не даёт saint/paint флипнуть полярность.

Slice 102 (2026-12-20): list- и dict-формы xAI
server_side_tool_usage закреплены тестами как evidence web_search
(строка, type/name записи, положительное значение); нулевая/false/
пустая запись в dict больше не veto-ит позднюю положительную, а
пустой usage evidence не даёт.

Slice 103 (2026-12-20): policy trigger детерминированного
экстрактора обязан заканчиваться границей слова: "do nothing"
больше не читается как "do not", "alwaysomething" — как "always",
а основа русского триггера внутри длинного слова ("избегайка") не
фабрикует policy claim с искажённым rule ("hing about emoji").
Настоящие триггеры и "правило:"/"rule:" не изменены.

Slice 104 (2026-12-20): front matter skill-кандидата пишется
настоящим YAML-дампом вместо ручной интерполяции: production title
всегда содержит ": " ("Unknown request: ...", "Tool error: ..."),
plain scalar с ": " не парсился, fingerprint/cooldown кандидата
после рестарта не читался и кандидат переписывал себя.

Slice 105 (2026-12-20): закрывающий разделитель front matter —
только колонка 0. Отступной `---` внутри YAML block scalar
(`title: |`) раньше закрывал front matter во всех трёх
экстракторах: parse падал, а остаток front matter протекал в
инструкции skill. Теперь отступной `---` — содержимое скаляра.

Slice 106 (2026-12-20): front matter skill.md и fingerprint
кандидата читаются через utf-8-sig: BOM из Windows-редактора
больше не ломает открывающий разделитель (lint/build отклоняли
валидный skill, cooldown кандидата терялся). Обычный utf-8
декодируется идентично.

**Seam'ы от Execution** (заказчик — Intelligence, исполнитель — Execution):
- точка вызова компакции в `core/tool_loop.py` — transform-seam реализован Execution (#510), consumer Intelligence — Slice 84; production wiring выполнен Slice 85 по спецификации Owner;
- формат RunState/checkpoint;
- проба бюджета на каждой итерации tool loop — hook `on_before_generate` в
  `core/tool_loop.py` (см. `intelligence-memory-inventory.md` §6). Подключено (measure-only,
  диагностика) в chat для двух провайдеров: DeepSeek и local OpenAI-compatible HTTP. На каждой
  итерации измеряется тело запроса, которое builder провайдера (`prepare_provider_payload`)
  передаёт в отправку, включая tool schemas и провайдерские поля (`tool_choice`, `max_tokens`,
  `thinking`, `stream`); резерв ответа виден как значение `max_tokens` в токенах и в символы не
  пересчитывается. Slice 24 расширил покрытие `prepare_provider_payload` на все brain'ы
  (OpenRouter/Inception/xAI включая Responses web-search/ChatGPT plan в дополнение к
  DeepSeek/local): тот же builder, что отправка, без вызова credential handle/grant и сети;
  неподдерживаемые native tools и невалидный маршрут ChatGPT plan дают явный `None`
  (payload не раскрыт), а не приблизительную пересборку. `measure_provider_payload`
  распознаёт резерв ответа под именами `max_tokens`/`max_output_tokens`/
  `max_completion_tokens`, отсутствие резерва — явный unknown, вердикт бюджета —
  tri-state `unknown`/`within`/`over`. Вердикт `over_budget` выносится только при явно известном char-бюджете:
  Slice 19 дал источник K-13 внутри Intelligence (`llm/route_limits.py` +
  `ModelConfig.context_limit_tokens`/`input_budget_chars`/`context_limit_source`,
  roundtrip в `config/model_store.py`). Диагностика тела и управление входом
  адаптера различаются. Без бюджета в символах вердикт остаётся unknown.
  Slice 36 (2026-12-16): сконфигурированный output reserve не равен
  effective на Responses-маршрутах (chatgpt-plan-*, xAI web_search поле
  резерва не отправляют): `output_reserve_sent`/`effective_*` в бюджете
  маршрута, состояние не `known`, discrepancy
  `output_reserve_configured_but_not_sent` блокирует
  `matches_configuration`; отправка `max_output_tokens` без live
  acceptance не включается. Capability признаёт только квалифицированные
  dynamic provider id (`custom-<32hex>`, `chatgpt-plan-<32hex>`).
  Slice 37 (2026-12-16): присутствующий невалидный cache-shape или
  reserve-alias рядом с валидным даёт явный unknown, а не игнорируется
  в пользу валидного значения.
- Граница этого среза: Auto Run (`core/auto_preset.py`) вызывает тот же `AgentToolLoop` без
  callback и замеров не даёт; проба и отправка собирают payload одним builder'ом, и тест
  сверяет замер с телом mock POST, но это не один объект, измеренный в точке отправки.
  Покрытие Auto Run и замер того же объекта, который реально отправлен, — отдельный evidence
  для бюджетного контракта K-13, в этом срезе не закрываются.
  (Superseded Slice 85: Auto Run подключён к тому же transform/observer;
  transport-тест подтверждает отправляемое тело на known-budget маршруте.)

**Приёмка.** Один настоящий Ask, один длинный tool loop и restart после сжатия сохраняют
обязательные факты; сжатие не теряет approvals и открытые postconditions; prompt укладывается в
бюджет с tool schemas и output reserve; повторная prompt injection после compaction не
становится доверенной инструкцией.

### Модели, capability и usage

**Дополнительная приёмка (target).** Для каждого маршрута проверить ADR-0007, отмену до и после отправки, запрет повтора unknown и полную агрегацию cache через checkpoint.

**Целевой набор провайдеров по решению Owner от 23.12.2026.** DeepSeek,
ChatGPT по подписке, локальные модели и универсальный OpenAI-compatible адаптер.
Выводить отдельные интеграции Inception, OpenRouter и xAI из встроенного набора
с проверкой сохранённых ссылок, сессий, функций и делегирования ключей. Не
перенаправлять запросы или секреты автоматически. Старые упоминания ниже
описывают фактическое покрытие и историю. Каталог запрашивать у провайдера
с учётом полномочий, неизвестные лимиты и возможности не угадывать по имени.

**Факт.** Generic provider path есть; subscription route помечен `target` в реестре claims, и
условный путь присутствует. Нужны live acceptance точного account/route/deployment перед
повышением claim, общая таблица model capability и usage, видимость различий
configured/effective. Slice 3 (Lane B) дал таблицу cache/pinning capability по фактической
сериализации каждого brain (`llm/capabilities.py`: cache control нигде не отправляется,
content — плоская строка, pinning отсутствует, поддержка провайдерами live не проверена) и
cache usage accounting (`LLMUsage.cache_read/write_tokens` + семантика, `fresh_prompt_tokens`,
`sum_reported_usage`); включение cache control требует live probe и capability-gate.
Slice 11 дал агрегацию reported usage по маршрутам provider+model
(`llm/usage_report.py`: fresh-токены и cache hit ratio только при
известной семантике учёта у каждого вызова; unknown usage и смешанная
семантика — явные `None`/счётчики, а не частичные суммы, занижающие
расход маршрута). Граница: чистая агрегация уже reported данных,
live probe и включение cache control по-прежнему требуют
разрешённого маршрута Owner.
Slice 12 дал отчёт configured vs effective capability маршрута
(`llm/route_capability.py`: запрошенные cache control/pinning против
фактов Slice 3 — расхождения явными кодами, неизвестный провайдер —
unknown, а не выдуманная таблица). Граница: cache control и pinning
не включаются, live acceptance по-прежнему требует разрешённого
маршрута Owner.
Slice 19 дал доступную часть K-13 внутри Intelligence: явный лимит
маршрута в конфигурации (`context_limit_tokens` — полный лимит в
токенах, `input_budget_chars` — отдельный бюджет сериализованного
входа в символах, `context_limit_source` обязателен при заданном
лимите; `max_tokens` — резерв ответа отдельно в токенах и обязан
оставлять место внутри лимита), валидацию при создании/загрузке
конфига, roundtrip в model store и вывод бюджета
(`llm/route_limits.py`: unknown/partial/known, токенный бюджет входа =
лимит минус резерв, пересчёт chars<->tokens запрещён — токенный лимит
без char-бюджета даёт partial и никакого char-вердикта). Отчёт
capability показывает состояние бюджета явными кодами
`context_budget_unknown`/`context_budget_partial`. Граница: значения
лимитов по конкретным маршрутам не заданы (не копируются из
документации провайдеров), live-проверка capability не проводилась,
подключение в runtime выполнено в Slice 84–87. Без char-бюджета действует observe-only.
Slice 107 (2026-12-20): загрузка операторского model config строгая —
duplicate JSON-ключи на любом уровне отклоняются вместо молчаливого
last-wins (дубль input_budget_chars мог тихо расширить K-13 бюджет,
дубль main — заменить маршрут), UTF-8 BOM переносится (класс
Slice 106), двойной BOM по-прежнему отклоняется. Значения лимитов
по маршрутам по-прежнему не заданы, AC-15 открыт за Owner.
Slice 108 (2026-12-20): форма верхнего уровня model config строгая —
не-объект (`[]`, строка, число, null) и неизвестные ключи верхнего
уровня (опечатка `mian` молча роняла маршрут в observe-only)
отклоняются единым ValueError вместо молчаливого None и трёх разных
TypeError; `{}` по-прежнему честный None. AC-15 открыт за Owner.
Slice 109 (2026-12-20): битый model config больше не молчит —
load_model_configs логирует warning (путь и тип исключения, без
значений и имён ключей) перед re-raise, поэтому вызывающие, которые
деградируют в None, больше не маскируют corrupt под missing;
отсутствующий файл и валидный `{}` по-прежнему тихий None.
AC-15 открыт за Owner.
Slice 110 (2026-12-20): хранилище API-ключей строгое тем же классом —
duplicate JSON-ключи и коллизия провайдера после нормализации
(`OpenAI` vs ` openai `) отклоняются вместо молчаливого last-wins,
который мог тихо заменить используемый credential; UTF-8 BOM
переносится, пустые записи по-прежнему пропускаются и не коллидируют,
значения ключей в ошибки не попадают.
Slice 111 (2026-12-21): та же строгость на стороне записи —
`save_api_keys` отклоняет коллизию провайдера после нормализации
до касания файла (прежний credential сохраняется), пустые записи
по-прежнему пропускаются без коллизии, значения в ошибки не
попадают; load/save симметричны.
Slice 112 (2026-12-21): memory config строгий тем же классом —
duplicate JSON-ключи в memory.json (включая вложенный
context_budget) отклоняются вместо молчаливого last-wins, который
мог тихо заменить бюджет контекста или лимиты inbox; неизвестные
ключи по-прежнему игнорируются (forward-compat).
Slice 113 (2026-12-21): тот же класс строгости на JSON-границах
ChatGPT plan — duplicate-ключи в JWT header/claims, в записи
credentials-хранилища и в upstream-ответах token/JWKS/discovery
отклоняются вместо молчаливого last-wins (дубль exp/alg или поля
credential мог тихо заменить используемое значение); ошибки
остаются типизированными, ключи и значения в них не попадают.
Slice 114 (2026-12-21): тот же класс на оставшихся границах
Intelligence — duplicate JSON-ключи в skills manifest (runtime
load и build_manifest --check drift) и в LLM claim extraction
отклоняются вместо молчаливого last-wins (дубль instructions/risk
или stable_key/confidence мог тихо заменить используемое
значение); manifest-ошибки типизированы SkillManifestError,
LLM-путь сохраняет deterministic fallback.
Slice 115 (2026-12-21): тот же класс на границах ответов провайдеров —
duplicate JSON-ключи в sync-ответах всех brain-ов, SSE-событиях,
строках tool arguments и ответе embeddings отклоняются вместо
молчаливого last-wins (дубль content/usage/tool-аргумента мог тихо
заменить используемое значение) через общий llm/strict_json;
ошибка — JSONDecodeError без ключа и документа, существующие
типизированные error-пути сохранены.
Slice 116 (2026-12-21): тот же класс на границах persistence
memory/* — duplicate JSON-ключи в canonical value_json, companion
payload и policy trigger/action, categorized metadata, vector meta
и legacy memory meta отклоняются вместо
молчаливого last-wins (дубль revision/source/key мог тихо заменить
используемое значение) через llm/strict_json.loads_strict; search
по-прежнему пропускает повреждённую vector-строку, list_namespace
называет её проблемой rebuild/verify.
Slice 117 (2026-12-21): тот же класс строгости для чисел —
`llm/strict_json.loads_strict` отклоняет не-JSON константы
`NaN`/`Infinity`/`-Infinity` и переполнение float-литерала
(`1e999` молча становился `inf`) на всех границах, которые уже
проходят через него: ответы провайдеров, SSE-события, строки tool
arguments, embeddings и persistence memory/*. Раньше NaN в tool
arguments принимался в ToolCall и ре-сериализовался как невалидный
JSON; ошибка по-прежнему JSONDecodeError без ключа и документа.
Остальные strict-парсеры Intelligence (model config, api_keys,
memory config, ChatGPT plan, skills manifest, claim extraction)
проверены: их float-поля уже finite/int-only, дублирующего
механизма не вводилось. AC-15 открыт за Owner.
Slice 118 (2026-12-21): тот же класс строгости для строк и глубины —
`loads_strict` отклоняет lone surrogates (не Unicode scalar values;
раньше принимались и ломали UTF-8 ре-сериализацию tool arguments и
persisted memory вдали от границы парсинга) и вложенность глубже
100 (та же граница, что у Interaction HTTP body parser; раньше
глубина 10000 уходила голым RecursionError мимо типизированных
error-путей провайдеров и memory). Валидная surrogate pair и
глубина ровно 100 принимаются; ошибка по-прежнему JSONDecodeError
без ключа и документа. Остальные strict-парсеры Intelligence в
этом срезе не менялись. AC-15 открыт за Owner.
Slice 119 (2026-12-21): строгость Slice 117/118 доведена до
оставшихся парсеров Intelligence — model config, api_keys, memory
config, ChatGPT plan, skills manifest (runtime и drift-check) и LLM
claim extraction теперь идут через тот же `loads_strict` вместо
локальных duplicate-hook копий. Раньше surrogate-credential в
api_keys и NaN/surrogate в ChatGPT identity принимались, а глубокая
вложенность уходила голым RecursionError мимо типизированных
error-путей (ApiKeyStoreError, SkillManifestError, degrade-to-None
model config, ValueError-catch claim extraction). Именование
duplicate-ключа в ошибках операторских конфигов сохранено
(`duplicate_key_prefix`), значения не называются. AC-15 открыт за
Owner.
Slice 120 (2026-12-21): тот же класс строгости на YAML-границе
skills — `load_yaml_unique` (front matter lint/build, schema,
fingerprint кандидата) отклоняет alias bomb по расширенному
размеру графа (anchor-алиасы разделяют объекты при конструировании
и взрываются только у потребителя), вложенность глубже 100,
`.nan`/`.inf` и lone surrogates; голые `RecursionError`/`ValueError`
конструирования (глубокая вложенность, int за лимитом цифр) —
`yaml.YAMLError`, поэтому fail-closed fingerprint не падает мимо
catch. Тот же bare-ValueError (int за лимитом цифр, недекодируемые
байты) в `loads_strict` — `JSONDecodeError`. Merge-key и
recursive-anchor семантика сохранены. AC-15 открыт за Owner.
Slice 121 (2026-12-21): strict-JSON доведён до оставшихся
операторских config-загрузчиков (`http_server`, `shell`, `tools`,
embeddings settings) — duplicate-ключи больше не перепривязывают
сервер на 0.0.0.0, не расширяют shell sandbox, не выключают
safe_mode и не переключают embeddings на remote provider молча
(last-wins); UTF-8 BOM принимается как в model/memory config,
surrogate/глубина остаются внутри существующих error-путей
(embeddings деградируют в local defaults). Собственный blob-loader
Interaction в `server/http/common/ui_settings.py` не тронут.
AC-15 открыт за Owner.
Slice 122 (2026-12-21): остаток того же класса — последние plain
`json.loads` в Intelligence-путях (categorized tags, management
cursor) переведены на `loads_strict`: surrogate-тег и surrogate-id в
курсоре больше не принимаются (курсор — `memory_cursor_invalid`),
глубокая вложенность — `ValueError`, а не `RecursionError` мимо
типизированных error-путей. Имя duplicate-ключа в операторской
ошибке санитизируется: непечатаемые и surrogate-символы экранируются
как `\uXXXX`, поэтому текст ошибки сам печатаем и UTF-8-кодируем, а
ключ с newline не инжектит строки в лог; обычные ключи называются
дословно. AC-15 открыт за Owner.
Slice 123 (2026-12-22): write-сторона того же класса —
`llm.strict_json.dumps_strict` на persistence-границах, которые читает
`loads_strict` (private config JSON, ChatGPT plan record, vector/memory
meta, categorized/companion/canonical value): plain `json.dumps` писал
`NaN`/`Infinity` и lone surrogates, поэтому запись проходила, а
собственный strict loader её потом отклонял (surrogate падал уже при
UTF-8 записи). Теперь нечитаемое значение отклоняется `ValueError` до
пересечения границы, предыдущий файл/строка не трогаются; claims не
повышены, AC-15 открыт за Owner.
Slice 124 (2026-12-22): границы накопления потокового ответа
провайдера в `llm/stream_model.py` — размер одного SSE-события,
число незавершённых tool calls, накопленные аргументы одного вызова
и всех вызовов, суммарный append-текст (replace-режим не
суммируется: событие — полный текст) и длина id/name ограничены; раньше custom/local
endpoint или зациклившийся поток мог неограниченно наращивать память
агента (probe на базе: 5M символов аргументов, 20k pending calls,
5M-символьное событие принимались). Нарушение — терминальный
`stream_limit_exceeded` без молчаливой обрезки и без фабрикации tool
call; материализация строки транспортом до адаптера вне этой границы.
Claims не повышены, AC-15 открыт за Owner.
Slice 125 (2026-12-22): суммарные границы потока тем же классом —
общий сырой объём SSE в `llm/stream_model.py` и в ChatGPT plan
brain, плюс суммарные deltas ChatGPT plan: бесконечные
keepalive/пустые события и индивидуально легальные deltas раньше
не завершали поток и наращивали накопление без предела (probe на
базе: 200k keepalive-строк без terminal-события, 50k событий /
50M символов deltas приняты), хотя текст, аргументы и одно
событие уже были ограничены Slice 124. Нарушение — терминальная
типизированная ошибка без молчаливой обрезки. Claims не повышены,
AC-15 открыт за Owner.
Slice 126 (2026-12-22): транспортная граница одной строки потока —
остаток Slice 124/125: адаптер отклонял событие после материализации
строки, но requests `iter_lines` (DeepSeek/Inception/OpenRouter/xAI)
и pending в `llm/provider_http.py` (local, ChatGPT plan) накапливали
строку без newline без предела (probe на базе: одна строка 13.1M
символов принята транспортом). Теперь `iter_bounded_stream_lines`
поверх `iter_content` и cap pending в `_stream_post` дают терминальный
`StreamLineTooLong` при накоплении, адаптер отображает его в
`stream_limit_exceeded`, ChatGPT plan — в protocol error; молчаливой
обрезки нет. Claims не повышены, AC-15 открыт за Owner.
Slice 127 (2026-12-22): граница sync (непотокового) тела ответа тем же
классом — остаток Slice 124–126: поток ограничен, но sync-ответы
материализовались без предела (requests brains с `stream=False`
скачивали тело целиком до классификации статуса/retry, включая
error body на каждой попытке 429; embeddings читали `response.text`
целиком; `provider_http._post` — `upstream.read()` без границы;
ChatGPT plan `_request` — `response.content` целиком; probe на базе:
70 MiB sync-тело принято). Теперь sync-сайты постят с `stream=True`,
классификация статуса/retry предшествует чтению тела (error response
закрывается без скачивания), тело материализуется чанками под
`MAX_PROVIDER_RESPONSE_BYTES` (64 MiB, вровень с суммарной границей
потока) в `read_bounded_response_body`/`response_json_strict`,
embeddings error body ограничен без маскировки статуса,
`_post` читает bounded `readexactly`, ChatGPT plan — bounded read с
сохранением классификации статуса. Превышение — терминальный
`ResponseBodyTooLarge` без повтора и молчаливой обрезки. Claims не
повышены, AC-15 открыт за Owner.
Slice 128 (2026-12-22): известный HTTP-статус ошибки не маскируется
обрывом чтения error body — остаток review Slice 127: transport-drop
при чтении тела ошибки ChatGPT plan `_request` превращал известный
401/429 в generic transport 503 без `upstream_status`, embeddings
пробрасывал сырой `ConnectionError` вместо статуса; синтетический
ответ `provider_http` падал на `close()`/`iter_content()` до первого
доступа к телу. Теперь статус авторитетен (теряется только код ошибки
из тела), embeddings сохраняет статус и закрывает ответ,
`_content_consumed=True` делает синтетический ответ полностью
requests-совместимым. Claims не повышены, AC-15 открыт за Owner.
Slice 129 (2026-12-22): обрыв чтения sync-тела после известного
статуса — unknown outcome, а не retryable network: сырой
transport-exc вне `request_with_retry` классифицировал mid-body
SSLError как `not_sent` («сетевая ошибка, повторите») при уже
обработанной генерации. `response_json_or_unknown` в `llm/retry.py`
оборачивает чтение тела sync brains (DeepSeek/Inception/OpenRouter/
xAI chat+Responses/local) в `ProviderRequestError`
(`unknown_sent`, `retryable=False`, статус сохранён); parse/oversize
`ValueError` проходит без изменений. Claims не повышены, AC-15
открыт за Owner.
Slice 130 (2026-12-22): остаток review Slice 129 тем же контрактом —
пустое 200-тело больше не маскируется unknown outcome (requests
`JSONDecodeError` одновременно `ValueError`, parse/oversize проходит
раньше transport-обёртки), а unknown после admission-retry несёт
реальный счётчик dispatch в `attempts` вместо заниженной единицы
(`request_with_retry` несёт счётчик на response до parse-границы).
Claims не повышены, AC-15 открыт за Owner.
Slice 131 (2026-12-22): stream-сторона того же контракта — обрыв
чтения принятого потока (после `raise_for_status`, delta уже выдана)
больше не выходит сырым transport-исключением: mid-stream
`SSLError` классифицировался как `not_sent` («повторите запрос») и
мог маскироваться отменой при уже обработанной генерации.
`stream_events_or_unknown` в `llm/retry.py` оборачивает
`iter_openai_sse_events` на requests-сайтах (DeepSeek/Inception/
OpenRouter/xAI) в `ProviderRequestError` (`unknown_sent`,
`retryable=False`, статус сохранён); parse/limit `ValueError`
проходит без изменений. Local/ChatGPT plan идут через
`provider_http` с уже помеченной фазой и не тронуты. Claims не
повышены, AC-15 открыт за Owner.
Slice 132 (2026-12-22): embeddings-граница того же класса —
`memory/vector_index.py::_encode_openai` был единственным provider
POST без `allow_redirects=False`: 307/308 переотправил бы POST с
текстами на redirect-target, а 3xx-тело с `data[]` парсилось как
успешные векторы (probe на базе: 302 принят). Теперь redirect не
следуется, 3xx — явная ошибка статуса с bounded error body, обрыв
чтения success-тела после принятого запроса — outcome unknown, а не
«JSON parse failed» (parse/oversize `ValueError` по-прежнему parse),
response закрывается на всех путях. Claims не повышены, AC-15 открыт
за Owner.
Slice 133 (2026-12-22): файловая граница того же accumulation-класса —
operator config loaders (model/api_keys/memory/tools/shell/http/
ui_embeddings), skills manifest и candidate fingerprint читали файл
целиком через `read_text` до strict parse: oversize или подменённый
файл материализовался в память до любой границы (probe на базе:
8M-символьный system_prompt принят, 50MB candidate прочитан ради
fingerprint). Теперь `read_bounded_text_file` в `llm/strict_json.py`
читает не больше `MAX_JSON_FILE_BYTES` (4 MiB; легитимные конфиги —
сотни байт, manifest — 24 КБ), oversize — типизированный
`ValueError` без содержимого в существующих error paths
(ui_embeddings деградирует в local, candidate fingerprint — None),
а `write_private_json` отклоняет payload больше лимита до касания
target, чтобы save не создавал файл, который собственный loader
потом не читает. Claims не повышены, AC-15 открыт за Owner.
Slice 134 (2026-12-22): retention кандидатов skills ограничен тем же
классом — `max_candidates` ограничивал только живую директорию, а
overflow/TTL-черновики накапливались в `_archive` навсегда (probe на
базе: 30 записей при cap 3 дали 3 живых и 27 архивных файлов), реестры
ключей и fingerprint writer'а росли за жизнь процесса Agent. Теперь
архив хранит новейшие `max_candidates` черновиков (суммарно не больше
двойного cap после истечения cooldown), реестр ключей — FIFO-окно того
же размера, fingerprint ограничен временем cooldown, а не количеством
(вытеснение активного отключало бы cooldown), cooldown проверяет и
архив; вытесненный ключ может быть предложен снова под тем же
cooldown. Claims не
повышены, AC-15 открыт за Owner.
Slice 135 (2026-12-23): sync-ответ провайдера получил те же
семантические границы, что stream (Slice 124-126): текст+reasoning
16 MiB, 256 tool calls, аргументы 4 MiB на вызов и 16 MiB суммарно,
id/name 1024. Раньше sync ограничивало только тело 64 MiB, и один
ответ превращался в десятки тысяч ToolCall (probe: 50000 вызовов,
20 MiB текста принимались), хотя стримом тот же ответ отклонялся.
Валидатор общий в llm/stream_model.py, применён во всех sync brains
и ChatGPT completed, тип ошибки каждого brain сохранён, число
вызовов проверяется до парсинга аргументов. Claims не повышены,
AC-15 открыт за Owner.
Slice 136 (2026-12-23): SQL-границы вместо cap после fetchall.
Vector prune строил DELETE IN по всем excess id: при 40000 строк
падал too many SQL variables внутри транзакции индексации и
отравлял namespace навсегда. sources_for_atoms материализовал всю
provenance ради per_atom_limit, cleanup_inbox — все id inbox ради
overflow. Теперь подзапросы с LIMIT/OFFSET и ROW_NUMBER в SQL,
семантика и порядок сохранены. Claims не повышены, AC-15 открыт
за Owner.
Slice 137 (2026-12-23): P3-остаток Slice 134 без удаления чужих
файлов — writer кандидатов управляет только собственными
черновиками (writer-shaped имя с fingerprint-префиксом, формат
стабилен с первого коммита). Раньше любой `*.md` в live/_archive
считался кандидатом: чужой старый файл архивировался по TTL,
чужие архивные удалялись prune до cap, а cooldown читал каждый
файл целиком до проверки времени (probe на базе: чужой live уехал
в архив, 3 из 5 чужих архивных удалены, 200 истёкших чужих
прочитаны ради одного write). Теперь чужие `*.md` не считаются,
не архивируются, не удаляются и не читаются; cooldown сканирует
streaming, отбрасывает истёкшее evidence по mtime без чтения,
prefilter по fingerprint-префиксу имени и читает не больше
новейших 2*max_candidates совпадений, полный fingerprint
по-прежнему верифицируется по front matter. Claims не повышены,
AC-15 открыт за Owner.
Slice 138 (2026-12-23): поиск по векторам не материализует весь
namespace ради top_k. Запись ограничена (max_records=5000,
content[:5000]), но `VectorIndex.search` на каждой сборке
контекста делал fetchall всех строк с полным content и embedding
и строил список всех результатов, хотя нужны top_k (единицы) и
snippet из 200 символов (probe на базе: 5000 строк по 5000
символов, top_k=5 — peak 28.5 MB). Теперь substr(content,1,200)
в SQL, streaming-итерация курсора и bounded heap на top_k с
сохранением tie-порядка стабильной сортировки; повреждённые
строки по-прежнему пропускаются, meta парсится до допуска в heap,
чтобы битая строка с высоким score не вытесняла валидную.
Семантика и API не изменены. Claims не повышены, AC-15 открыт
за Owner.
Slice 20 закрыл запрет повтора unknown из дополнительной приёмки:
`llm/retry.py` классифицирует фазу отправки (`not_sent`/`responded`/
`unknown_sent`), авто-повтор только при доказуемо необработанном
запросе (DNS/connect до HTTP и admission-отказы 425/429; TLS/сертификат —
`not_sent` без повтора); read
timeout, обрыв после отправки, неклассифицируемая транспортная ошибка
и 408/5xx не повторяются и дают типизированный `outcome_unknown` без
синтеза usage. `llm/provider_http.py` сохраняет фазу aiohttp-ошибок
(connect timeout/connector — not_sent, read timeout/disconnect —
unknown), отмена до первой попытки даёт ноль dispatch, в backoff —
нет следующей попытки и не маскирует случившийся unknown. Slice 22
закрыл дыры интеграционной проверки Slice 20: отмена не маскирует
unknown и на уровне обёрток (`provider_http.post_plain_completion`,
xAI Responses, `iter_cancellable`, ChatGPT plan), ни один requests-brain не следует redirect
(`allow_redirects=False`, 3xx — отказ `responded` без повтора, иначе
connect-ошибка на redirect-hop давала ложный `not_sent`), цепочка
SSLError+unknown-cause классифицируется как unknown; завершённый
результат и terminal-события не discards как cancelled. Граница:
явная отмена пользователем in-flight/started запроса без error-evidence
остаётся `cancelled` (исход неизвестен, автоматический повтор не
выполняется; маскирование запрещено, когда unknown уже случился —
408/5xx, transport unknown, started без completed при ошибке/EOF);
streaming по-прежнему без replay, live acceptance маршрутов — отдельно,
видимые коды ошибок сохранены. Slice 26 закрыл P3-остаток Slice 22 по
честности исхода: generic aiohttp `ClientSSLError` (TLS handshake)
переводится в `SSLError` (`not_sent` без повтора), а не в retryable
connector; ChatGPT plan классифицирует transport unknown той же
функцией с cause-chain, что retry/cancellation; generic SSE EOF без
`[DONE]` и без `finish_reason` — явный `stream_incomplete` error, а не
`Done(finish_reason=None)`.
Slice 30 закрыл DOT-обязательство по #412: TLS handshake failure
проверяется через настоящий транспортный слой (локальный сервер
отвечает plain HTTP на ClientHello) — ровно одна попытка, исход
`not_sent` без повтора и без outcome_unknown, а не только
классификация готового SSLError.



**Приёмка.** Capability-таблица строится по фактической проверке провайдера, а не копируется из
документации; claim повышается только после live acceptance; различия configured/effective
видны в интерфейсе состояния.

### Prompt assembly и бюджет

**Дополнительная приёмка (target).** Считать tools и output reserve до отправки, различать неизвестный бюджет и превышение. Без разрешения не включать live cache control.

**Факт.** Slice 6 дал измерение стабильности префикса и конструктор
stable/volatile (`llm/prefix_stability.py`). Сравнение префикса подключено
через observer, само по себе оно не переставляет части запроса и не включает
управление кэшем. Диагностический замер тела запроса в chat (DeepSeek, local)
отделён от преобразования входа адаптера в chat и Auto Run.

Slice 17 дал consumer для observer-seam Execution (`on_generation_request`,
каждая итерация tool loop, frozen копии adapter input): `llm/generation_observer.py`
— frozen observation на итерацию (system/history/tool-schema chars, prefix
stability против предыдущей итерации Slice 6, over_budget только при явно
заданном бюджете) и bounded агрегат без роста памяти на длинном loop.
Observer измеряет вход адаптера. Преобразование выполняет отдельный
обработчик перед наблюдением (Slice 84–87).
Slice 19 подключил observer и assembly к бюджету маршрута K-13:
`GenerationObserver(route_budget=...)` выносит вердикт только при известном
`input_budget_chars`, различает unknown/partial/known, считает
unknown-итерации отдельно и отклоняет конфликтующий явный `budget_chars`;
`plan_route_prompt_assembly` считает system/memory/tools/policy до отправки
по явному char-бюджету входа, резерв ответа остаётся в токенах, а при
неизвестном бюджете план не строится (`state="unknown"`, не infeasible и не
превышение). Проверка в точке отправки остаётся отдельной задачей.

**Приёмка.** В chat и Auto Run сопоставить замер с телом, которое реально
уходит в транспорт, включая system, слоты памяти, историю, инструменты,
поля провайдера и резерв ответа. Учесть отличия сериализации от замера
адаптера. Проверить неизменённый вход, сокращение, отказ до сети и unknown.
Молчаливая обрезка недопустима.

### Skills

**Факт.** Два формата: markdown-источник и сгенерированный манифест v2; риск рассинхрона ловится
`skills-check`. Нужна одна проверяемая модель источника и генерации; заглушки собственных
навыков заменяются работающими или удаляются.
Slice 13 закрыл проверяемость источника и генерации: неизвестные front-matter ключи
отклоняются (раньше молча терялись мимо `additionalProperties: false`), `lint_skills`
проверяет граф между навыками (id = каталог, зависимости существуют и supporting, циклы,
`replaced_by` не висит и не ведёт на deprecated, одинаковые паттерны двух workflow-навыков,
дубли в списках, tests-пути не выходят за репозиторий), `build_manifest --check` называет
добавленные/удалённые/изменённые навыки и поля вместо голого «out of date», runtime-парсер
манифеста отклоняет дубли id и пустые элементы списков вместо тихого фильтра. Граница:
формат манифеста v2 и runtime-поведение не изменены; заглушек среди 18 навыков не найдено
(все с инструкциями и паттернами, supporting — без паттернов), кандидаты `_candidates`
по-прежнему не активируются автоматически.

Slice 18 закрыл lifecycle кандидатов `_candidates`: cap точный (cleanup перед
записью резервирует слот входящего файла, раньше каталог оседал на
`max_candidates + 1`), cooldown якорится на время существующего файла и не
продлевается каждой проверкой (раньше кандидат блокировался, пока его
продолжали предлагать), `suggest_patterns(limit<=0)` пуст, отрицательный
`max_length` в `sanitize_text` — ошибка вызывающего. Автоактивации кандидатов
по-прежнему нет.

Slice 38 (2026-12-17): runtime-парсер манифеста не слабее schema/lint —
неизвестные ключи, id/semver паттерны, workflow без entrypoints/patterns,
deprecated без replaced_by, висячий/deprecated replaced_by, path вне
`skills/.../skill.md`, не-sha256 content_hash отклоняются при загрузке;
deprecated supporting dependency не инжектится (runtime resolve и lint).

Slice 45 (2026-12-17): Local prepare_provider_payload не вызывает
credential handle и не раскрывает payload запрещённых tools (None при
qualification); невалидный prompt_cache_miss_tokens даёт cache unknown;
skills runtime-парсер дополнительно отклоняет whitespace-only строки,
дубли списков, pattern collision активных workflow, id != каталог path,
tests-пути с `..`.

## Зависимости и порядок

Порядок — намеренный, не очередь.

1. Инвентаризация выполнена. Для выбора схемы использовать её результаты и K-8.
2. Execution реализовал transform до генерации (#510); хранение checkpoint
   и resume по K-7 остаются за Execution.
3. Intelligence подключила чистый pipeline к seam (Slice 84) и к
   production Agent/Auto Run (Slice 85). Маршрут без сконфигурированного
   char-бюджета с источником — observe-only с явным unknown.
   Нужны проверки сохранения защищённых фактов и tool-пар, отказа при
   неизвестном бюджете от гарантий допуска и восстановления без повышения прав.

4. Capability/usage и subscription acceptance — независимо, можно параллельно.
5. Skills — независимо, отдельными срезами.

Пересечения:

- `core/agent_memory.py` — владелец Intelligence, композиция `core/agent.py` — Execution;
- `config/model_store.py` и `config/settings.py` читают все двигатели: изменение сигнатур — по
  согласованию (K-13);
- security-чувствительная конфигурация (`config/api_keys.py`) — Intelligence совместно с затронутыми владельцами, границы безопасности определяет Owner.

## Открытые решения

| Вопрос | Владелец |
|---|---|
| Wiring categorized promotion в HTTP/UI (confirm-поверхность) | Interaction, механизм — Intelligence (Slice 28) |
| Конкретные значения лимитов по маршрутам и резерва ответа в токенах | Intelligence и Execution в пределах выделенных ресурсов |
| Допуск локальной модели (Ollama) и members | Owner, после проверки роли и middleware |

## Non-goals

Vector-first memory architecture, layered memory из target PDF целиком, generic plugin framework,
новая provider abstraction ради красоты, делегирование субагентам как runtime-механизм.
