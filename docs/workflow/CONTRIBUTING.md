# CONTRIBUTING

Процесс, гейты по риску и merge — `docs/WORKFLOW.md`. Финиш —
`docs/USABLE.md`.

## Локальная разработка

- Python 3.12+, зависимости из lock-файлов (`requirements.txt`,
  `constraints.txt`; source: `requirements.in`).
- Окружение: `make venv`; запуск: `make run`.
- Зависимости: `make deps-compile` (обновить lock), `make deps-sync`.

## Техника

- Любой новый tool возвращает `ToolResult`.
- Для рискованных инструментов: safe-mode (`SAFE_MODE_TOOLS_OFF`) и
  тесты на блокировку.
- Пути и файловые операции остаются в sandbox.
- Проверки батча задаёт его уровень риска в WORKFLOW; CI сейчас гоняет
  полный `make check` на каждый PR — это отложенное расхождение,
  зафиксированное в манифесте замены канона.
