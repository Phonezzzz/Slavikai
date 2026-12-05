# Записи claim

Файл `docs/team/claims/<TICKET>.yaml` — содержимое первого коммита PR-ветки. Его
публикует `python scripts/team/queue.py claim`; вручную файл не пишется.

Атомарность даёт не файл, а git-ref, на который этот коммит запушен:

```bash
git push origin HEAD:refs/heads/claims/<TICKET>
```

Первый push создаёт ref. Второй претендент на тот же тикет пушит независимую историю и
получает `non-fast-forward` — ref уже существует. Поэтому claim виден до реализации
(он и есть первый коммит) и не может быть выигран двумя исполнителями одновременно.

Формат:

```yaml
ticket: E04-T02
ref: refs/heads/claims/E04-T02
base_main: "<40-hex SHA origin/main на момент claim>"
queue_revision: 41        # ревизия очереди, по которой сделан claim
worktree: Slavikai-workspace
branch: pr-e04-t02-canonical-fs
by: muse
at: "2026-12-05T10:12:31+00:00"
```

- `queue.py check` сверяет запись в очереди с этим файлом по структуре и ревизии.
- `queue.py check --remote origin` сверяет ref на origin и содержимое файла в нём.
- После закрытия тикета ref удаляется: `git push origin :refs/heads/claims/<TICKET>`.
