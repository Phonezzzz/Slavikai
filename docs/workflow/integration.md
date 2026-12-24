# Сериализация merge

Процесс и гейты — `docs/WORKFLOW.md`. Здесь только механика очереди
merge, без условий фабрики срезов.

- Один merge за раз. Merge — fast-forward из своего worktree:
  `git push origin <branch>:refs/heads/main`. Force-push в main
  запрещён; non-fast-forward — стоп, а не обход.
- Перед пушем перепроверить head ветки и актуальный main. Если main
  ушёл, rebase; перенос evidence — по правилу WORKFLOW (неизменность
  контрактов, execution paths и проверок), для тяжёлого батча финальная
  пара HEAD/base подтверждается независимо.
- Reviewer тяжёлого уровня — любой допущенный независимый reviewer с
  доказательным охватом, не только Codex. Нет reviewer — тяжёлый батч
  park, waiver по квоте PASS не заменяет.
- Очередь автора ORD-001 отозвана (ORD-002/ORD-003).
  `scripts/team/integrate.py` не является обязательным маршрутом;
  его обновление под новый канон — отдельный кодовый батч из манифеста
  замены.
