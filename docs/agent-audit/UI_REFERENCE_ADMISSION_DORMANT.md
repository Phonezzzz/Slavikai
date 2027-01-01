# Dormant source-referenced UI Run admission

This storage-only candidate is not an enabled runtime route or an erasure retrofit.

## Contract

`UIReferenceAdmission` carries exact `RunScope`, stable `lineage:<uuid4 hex>`,
canonical `rev:<32 lowercase hex>`, ordered bounded `InputReference` tuple, and a
required `UIGoalReference` that binds one included user original. No goal text,
attachments, summary or arbitrary content fields are accepted. `admit_ui_reference`
requires independently supplied expected lineage, transcript revision and UI goal;
request key and request fingerprint are the existing 64-lowercase-hex identities.
Only Ask/Auto storage admission is supported, not execution. Caller authority and
surviving-original verification are future prerequisites, not facts created by a
Python type or digest.

The single Run DB transaction writes task revision (`goal=''`), ADMITTED Run v0,
initial transition, exact typed metadata with checksum, and immutable
`run_ui_goal_origins` marker. Existing key conflict/replay semantics remain: exact
same scoped metadata may be read if explicitly `require_new=False`; `require_new`
refuses an existing Run; a changed scope, mode, fingerprint, snapshot, source goal
or refs never creates/reuses an alternate admission on that key. The existing
legacy raw-goal `admit` path remains untouched. `ui_reference_origin=False` means
unknown provenance, not independent non-UI provenance, even if a v13 metadata row
exists. The independent canonical-goal lifecycle is not implemented here.

## Schema, safety and limitations

v14 adds an explicit immutable origin marker table and typed-only SQL fences to
v13 without rewriting any existing row or guessing historical provenance. Existing
raw goals, receipts, approvals, and STOP remain as they were. Exact new schema
objects are validated at reopen; incompatible experimental v14 is rejected. Back up
before eventual migration; there is no supported downgrade. No migration of live data
has been performed. Existing legacy schema fixtures reconstruct their old tables
without the new v14 table or guards.

A marked reference-only Run (or inconsistent empty-goal Run) may remain ADMITTED,
move to RECOVERY_REQUIRED on restart, or ABORT. It cannot enter RUNNING, write an
old raw-goal continuation, grant, submission, capture or dispatch permit. Existing
STOP records remain available. Existing raw-goal projection rejects empty goal;
no placeholder is sent to the model. The old raw-goal recovery/projection behavior
for legacy records has not been changed and must not be used by a future reference
resolver. No handler, provider, gateway, API, or live resolver has been activated.

For activation, a trusted UI producer must first commit the source original under
current owner/lineage/CAS, then resolve only currently surviving original IDs and
exact source digests. UI DB and Run DB are separate: failed later Run commit can
leave an accepted message without a Run, not evidence that a tool ran. Retry must
revalidate exact original and request identity; no automatic replay. Re-resolve
lineage and survivor state at relevant runtime/recovery boundaries, preserve STOP,
receipt, deadline and approval fences, and never reconstruct an erased original from
legacy task goals, pause payloads, summaries or metadata. This candidate gives no
cross-database atomicity or erasure of already stored raw history and does not claim
revocation of effects that have already happened.
