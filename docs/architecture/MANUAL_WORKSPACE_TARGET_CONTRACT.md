# Manual workspace target precondition

This additive UI HTTP contract is for a client which first renders a
workspace observation and later submits an explicit Owner action. Existing
bodyless index requests and old terminal/Git request payloads are
compatible; a client requiring target binding **must** use it, never
retry without it.

- `GET /ui/api/workspace/root` returns `target` (object or null).
- `GET /ui/api/workspace/git/status` returns `target` (object or null).
  A usable Git target comes from a write-eligible exact qualified Git
  observation, including the captured bounded snapshot digest.
  Do not use the root endpoint's target for Git writes.
- POST existing `/ui/api/workspace/git/{stage,unstage,commit}`,
  `/ui/api/workspace/terminal/run`, or `/ui/api/workspace/index` with
  `expected_target` equal to that object. The index request accepts no
  body (legacy) or a JSON object with exactly `expected_target`.
  Malformed/incomplete objects are 400; stale targets refuse before
  dispatch (409 `workspace_target_changed`). Existing qualification
  refusals (e.g. unavailable Sandbox execution) still apply.
  Session replacement/foreign access retain existing 409/404 semantics.

The object contains `root_path` (canonical selected path), `incarnation`,
`selection_revision`, `security_revision`, `mode`, `workspace_id`,
`revision`, `environment_revision`, and `snapshot_sha256`.
All fields are required for an echo. The last four may be null where
not applicable; `workspace_id` and `revision` are both present or both
null. Managed root and environment revisions are ephemeral, so a restart
requires a new observation. The Git snapshot digest is a lowercase
64-character SHA256 over the bounded captured snapshot. For root GET
`snapshot_sha256` is null, including managed workspaces.
A bound terminal call requires Desktop or a managed selected root.
Unmanaged Desktop/legacy index does not claim an immutable host
filesystem snapshot: the precondition binds selection, mode, principal
and incarnation, not arbitrary independently edited host files.

A target is **only a precondition**, not an authorization or an approval.
Server-owned session, root-selection and security revisions are rechecked
under the existing admission locks. The managed terminal Gateway compares
the expected binding to its current trusted binding and the isolated
executor captures that same binding; a change before capture cannot
dispatch the newer workspace. Managed index holds the inspection revision
through its synchronous index effect. Git comparison runs on the exact
bounded snapshot captured for the existing one-use approval ticket;
the isolated mutation checks the same digest before staging and validates
publication as before. Pending Desktop and Git approvals revalidate the
original expected target. Existing Owner/role, policy, mode, approval,
deny, STOP, qualified process and no-host-fallback guards remain binding.
A target conflict known to have occurred before effect may be 409; a
later refused/uncertain effect keeps the existing typed result, including
publication/cleanup facts. Do not retry unknown outcomes. Refresh only
for a newly confirmed action.
