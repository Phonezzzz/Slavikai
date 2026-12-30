# S1: explicit clarification of an untouched connected task prefix

This narrow contract supports one Owner clarification at a live Auto approval
pause. It is not generic task rewriting or autonomous retry. The old revision
and Run identity are immutable. There is no implicit amendment through ordinary
chat send while an exact connected approval is pending.

## API

- `GET /ui/api/connected/sessions/{session_id}/runs/{run_id}/clarify` is a
  scoped advisory preflight. Returns `eligible`, `task_run_id`, `task_id`,
  `task_revision`, `expected_run_version`, `decision_id` (null if ineligible).
  The current exact pending decision, model, connected pin, trusted verifier,
  unconsumed grant, observed read-only prefix and remaining budget are required.
- `POST` to the same route is explicit Owner action. Body is exactly
  `{content, decision_id, expected_run_version}`; `Idempotency-Key` required.
  The server obtains the pause version from its own durable record, queries the
  previous device receipts, claims the same decision via CAS, commits an exact
  STOP fence and obtains authenticated device settlement, then atomically
  revokes the old grant and admits revision 2 under the same `task_id`.
- The response is the normal detached chat send response with additive
  `task_run_id`, `task_id`, `task_revision`. It can include a separate pending
  approval for the new Run. The actual user-visible message is the supplement;
  the immutable combined goal is used only for the model. Already-completed
  idempotency requests return the cached response and never run again. A stale,
  exhausted, uncertain or inadmissible pause gives 409, not an automatic retry.
- Scope mismatch is 404. Any uncertainty after the old decision is claimed
  keeps the old Run fenced/recoverable rather than recreating its approval.

## Storage and budget

TaskRunStore v15 safely rebuilds the v14 `task_revisions` CHECK constraint
inside a transaction, keeps every existing revision, foreign key and immutable
trigger, and checks foreign keys before/after. New logical tasks still start at
revision 1. Only the typed clarification CAS can create revision 2. A second
clarification, multi-call pause, non-read-only/failed/incomplete prefix,
previous process, missing exact policy/criterion or pending provider/effect is
not qualified by this MVP.

The new immutable capsule contains parent Run/revision/pause version, prior
receipt census digest/count, old policy/route digest, remaining authoritative
token and tool budget, file budget (the original prefix must be untouched),
and absolute original deadline. Retry allowance is deliberately zero.
Execution re-proves old receipt identities and project/criterion, caps current
budget at the remaining values, requires the original policy, and enforces
inherited route/token/time/dispatch caps at the SQLite admission boundary.
No old approval grants transfer. The prior source observations are verified
hash references, not reconstructed raw tool history. Re-observe files if needed
inside the reduced budget; no previous mutation is ever replayed.

## Evidence and bounds

Synthetic native HTTP provider + local authenticated WebSocket DeviceExecutor
integration tests: source search/read, pending Git operation, fresh exact
clarification, old STOP+grant revoke, immutable same task/revision 2, original
and supplemental goal in child model request, new pending approval (no write),
explicit child approval (one exact write), stale version, duplicate request and
old approval refusal. Tests also exercise concurrent CAS, tampered caps,
missing STOP, v14 migration, policy/token/file/time invariants. No physical host,
real model/provider or production qualification is implied. Loss-of-ACK handling
for an ongoing amended Run is a distinct reconciliation contract, not part of
revision amendment.
