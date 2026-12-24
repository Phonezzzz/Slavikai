# Interaction: остаток до usable

Одна страница. Только то, что блокирует сценарии `USABLE.md`.
База сверки: origin/main `b9a8759f`, roadmap-журнал (3506 строк) — в
`docs/history/2026-12-slice-factory/roadmaps/interaction-journal.md`.

Уже работает (только тесты и прежние live-прогоны по частям; сценарии
USABLE owner-live целиком ещё не пройдены) и не переделывается: Host Bridge daemon и allowlist
capability, BrowserService с persistent-профилем, UI/HTTP/WebSocket,
Cloudflare Access как основной вход.

## Осталось

1. **Приёмка Desktop (сценарий 4).** Закрыть открытые блокеры E03-T10:
   session-split и explicit close (C1, upstream CUL), scoped-авторизация
   PD-002 вместо boolean-флага, pixel isolation (Gate 3, решение
   Owner), A14 live (Gate 4). Готово: Owner руками проходит сценарий 4,
   включая отказ на password-поле; merge без приёмки не считается.
2. **Доставка результатов при reconnect (сценарий 7).** Delivery-ID
   replay из RunState (seam Execution projection) и UI-обработчики
   `session_replaced`/`replay_truncated` после интеграции UI #503.
   Готово: разрыв после результата и повторный reconnect дают финал
   ровно один раз, без новой работы.
3. **Подтверждение записи памяти в UI (сценарий 5).** Categorized →
   canonical promotion: preview, подтверждение конкретной версии,
   конфликт при изменении (механизм Intelligence, поверхность
   Interaction). Готово: Owner подтверждает и отклоняет запись в UI,
   в память попадает только подтверждённое.
4. **Честное отображение Run (сценарии 1, 6).** Effects, verification
   и outcome в UI по K-7 projection (seam Execution), STOP и финал —
   по фактам, без выдуманных статусов. Готово: Owner видит цель,
   действия, approval, STOP и финал такими, какие они есть; unknown
   показан как unknown.
5. **T11: граница Host Bridge (сценарий 4).** Broker с OS FS-границей
   вместо нынешнего исключения §5.4 и разделение GUI по решению Owner.
   Готово: confinement+broker по умолчанию без исключений, отказ вне
   матрицы доказан live. Если Owner принимает исключение как есть —
   пункт закрывается его решением, а не кодом.
6. **Restore после сбоя (сценарий 7).** Внешний остаток backup/restore:
   секреты, security-posture config и credentials вне checkout либо
   входят в restore, либо честно перечислены оператору до восстановления.
   Готово: Owner восстанавливает состояние из backup и сценарии 1–8
   проходят без ручной археологии.

## Backlog одной строкой

E08-hardening (bounds сторов, заголовков и лимитов), identity/members
сверх одного Owner, observability-детали, судьба `server/http_api.py`
shim, UI-полировка и TTS — по факту проблем при использовании.
