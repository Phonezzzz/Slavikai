# S1 connected-executor implementation slice

This is the initial one-project device implementation. It is not a claim that
S1, all eight USABLE scenarios, pairing UX, or production deployment are complete.

## Trust and binding

The backend controls the user/session/Run policy and dispatches only after the
existing ToolGateway's authorization. The device is a separate, unprivileged
local identity. It makes an outbound WSS connection; it never exposes the Host
Bridge AF_UNIX socket or accepts a browser credential as a device credential.
TLS validation uses the system trust store; redirects and cleartext outside
explicit loopback tests are rejected. The TLS endpoint must be the configured
service; terminate TLS only at the trusted ingress, keep the backend listener
private, and exempt only `/executor/v1/connect` from browser authentication
(the Ed25519 proof gate independently authenticates it). Do not expose an
unprotected backend listener or disable verification.

An operator-provisioned immutable binding fixes `principal_id`, `project_id`,
`machine_id`, installation `generation`, positive binding `epoch` and opaque
`root_handle`. The device proves the fresh server nonce, machine/generation,
ledger incarnation, exact binding digest and qualified capability list with its
Ed25519 private key; no model argument specifies a machine or grant. A reconnect
with another binding, a replaced root inode, or an unrecognized ledger is
refused. Capabilities are requalified locally before use and absence is not a
server-side fallback. A physical machine ID can host multiple independently
provisioned project workers, each with a distinct installation generation,
Ed25519 key, ledger incarnation, root handle and actual root. Exactly one
registered (machine ID, generation) pair maps to exactly one binding; keys and
ledgers may not be reused, and root handles may not be duplicated on a physical
machine. The server routes by binding digest, not by machine ID. Each worker
remains scoped to its one root; disconnect/STOP/unknown receipts for one worker
do not affect another. Distinct local roots and disjoint private state
directories must be ensured by the operator; opaque handles alone do not prove
physical path disjointness. No migration or dynamic pairing is implemented.

## Local operator setup (not a production install procedure)

Use a dedicated non-root Linux account and an isolated project copy without
credentials, historical secret material, user state or unrelated files. The
executor must be the exclusive writer to this dedicated project; no IDE,
external Git process, or unrelated same-UID process may mutate that root while
it is bound. The private root is not an OS isolation boundary against the
account itself. The
private project root and its parent must be canonical, owned, and mode 0700;
executor state is disjoint from the project and has its own private directory.
Install the pinned product dependencies in an isolated venv. No key is placed
in the project, on GitHub, in model context, or in shared Agent-Workspace.

Create `config.json` mode 0600 under the private executor state directory:

```json
{
  "binding": {
    "principal_id": "owner@example.invalid",
    "project_id": "project-a",
    "machine_id": "linux-home",
    "generation": "initial-unique-generation",
    "epoch": 1,
    "root_handle": "local-root-a"
  },
  "root": "/home/slavik-executor/projects/project-a",
  "server_url": "wss://executor.example.invalid/executor/v1/connect",
  "writable": true,
  "max_changed_paths": 64
}
```

Run `python -m executor --config /absolute/private/config.json provision` once.
Outputs only the four public registration fields (machine ID, generation,
ledger ID, public key hex). The raw private key and SQLite ledger remain mode
0600 in the state directory. A second provision refuses even when the previous
attempt was incomplete. Register the public fields and exact binding in the
trusted server configuration; the server ledger must be explicitly initialized
once, then reopened on subsequent boots. Do not initialize a missing or restored
ledger with a previously registered generation. Loss/restoration needs owner
review and a new registration/binding generation; no automatic replay.

`python -m executor --config /absolute/private/config.json run` starts the
worker. The example `deploy/slavikai-executor.service.example` is a user-unit
template, not an installed service. A lifecycle without GUI login requires an
operator-configured persistent service account / user manager. Do not enable
rootful or unconfined execution to satisfy readiness.

Optional `process` in local config requires an already independently qualified
RootlessPodmanProfile state root, explicit positive capture limits
(`file_bytes`, `total_bytes`, `entries`, `depth`), staging limits (`slot_bytes`
page-aligned, `slot_inodes`, `slots`), and `max_output_bytes` 1024..131072. The
worker does not automatically download images, install packages, change host
configuration, or create the qualified rootless state. If qualification fails,
terminal/verifier capabilities are absent; file capabilities remain scoped.

## Effects and recovery

The server records exact `(operation ID, immutable binding, Run ID, canonical
name/args/budget digest)` before sending. The device reserves the same operation
before executing and persists terminal receipts or known no-effect refusals.
A lost reply returns `execution_started=null`, `executor_result_unknown`,
`execution_review_required=true`. Reconnect queries the exact receipt; it does
not resend an uncertain effect. A different payload under the same ID is never
executed. Unresolved reservations block new project operations until reconciled;
there is no generic retry or automatic migration. Server-side and device-side
STOP fences are durable; while an admitted effect remains active/unconfirmed,
STOP is not reported settled. A subsequent STOP may confirm only after worker
settlement. File mutations are scoped existing HostFs primitives, relative paths,
fd/no-follow boundary, atomic publication; no creation of implicit parent
folders, no arbitrary root selection. Distinct changed paths are additionally
capped by the locally configured hard maximum and admitted Run limit.

Text reads support byte/line selection, SHA256 version, cursor, 4096-byte model
chunk; list is a bounded page, search scans bounded text and returns limited
matches. File writes/patches are bounded single-file operations; static hidden
and obvious credential paths are denied. A safe project is a provisioning
requirement, not a claim that filenames identify all possible secrets.

Process commands include the fixed forms `python -m unittest discover`,
`python -m compileall -q .`, `git status`, `git diff`. The latter two use the
existing fixed Git observation image. A diagnostic command may also run a canonical project-owned Python module or `.py` script with bounded validated argv and a snapshot-qualified exact entrypoint. This remains a 20-second, isolated no-publication operation; installed-only modules, interpreter options, reserved artifact entries and arbitrary shell are refused. `executor_verify` is an internal server
operation with the exact admitted Makefile SHA256, not a model tool. All process
work uses the prequalified rootless engine, immutable image, bounded staged
snapshot, no network/host shell, read-only container root, and no publication for ordinary test/observation commands.
Model-authored code and verifier stages omit `.git` entirely and deny
credential-like/hidden state except explicit harmless build metadata. The
fixed Git observer uses a separate validated projection and does not return
raw buffers or diffs for protected changed paths. Failure/cleanup ambiguity is
not a successful receipt.

Application integration, additive Web/Android surfaces, exact-run STOP and separate project workers on one physical machine are implemented in this candidate. Remaining work includes real model-driven end-to-end acceptance, permanent operator-approved enrollment, general machine migration, long-running/background process handles, local Project Journal and comprehensive permission/grant revocation. All connected process containers opt into the pinned
Podman 5.7.0/conmon engine's `--timeout=20` runtime cap for standard fixed operations, independent of the
worker-side timeout and STOP. Other runtime profiles are not changed. The
opt-in `SLAVIK_RUN_CONNECTED_DEADMAN_E2E=1` test kills the actual synthetic
controller after observing its container and descendant, checks their
PID/start identities independently (no engine stop during observation), and
requires both to exit under the cap. A stopped orphan can retain exited
container metadata, stage, and unknown durable ledger receipt; timing out
does not settle STOP, authorize retry, or prove publication did not occur.
The sample systemd unit is not proof of production readiness.

## Qualified Git stage/commit slice

The optional device command profile now offers two explicit state-changing
operations (not shell aliases): `workspace_git_stage` with exact existing file
`paths` and `expected_snapshot_sha256`, and `workspace_git_commit` with exact
`paths`, commit `message`, and the same expected digest. The preceding fixed
`git status`/`git diff` observation returns `git.snapshot_sha256`, `head_oid`, and
`index_sha256`; the full-tree digest binds HEAD, index, mode and worktree bytes.
The commit lane independently re-observes the complete staged set and must find
exactly the approved paths, then revalidates the full digest at mutation
admission. Gateway approval covers exact name, paths, message, observed digest,
scoped project binding and Run; the device cannot infer approval from chat.

The qualified rootless Git command script uses literal pathspecs, local fixture
identity, no hooks/network/global config/signing, and only `stage`/`commit`.
The standalone Git repository is validated; its .git directory must not be group-
or world-writable (initialize with a restrictive umask). Linked worktrees, submodules,
external object stores, in-progress Git operations, hidden/protected paths,
whole-tree adds, arbitrary commands and push/rebase/force are excluded. The
canonical `guard_git_publication` validates the staged result; only the `.git`
subtree is exchanged atomically on the same filesystem using pinned dirfds.
Ordinary file content and project root/file inodes are not replaced. Final STOP
admission precedes the swap; no conditional copy fallback. A successful response
with `publication=git_metadata_only` carries independently reread head/index/
snapshot metadata and zero ordinary workspace changed paths. The original Git
graph is recaptured through the still-pinned displaced descriptor after
exchange and again immediately before disposal; any different bytes, modes,
inode fingerprints, added entries or unconfirmed capture retain the private
retired stage for inspection and leave the operation unknown. This detects
observable races at those checkpoints; exclusive account/project ownership is
still mandatory, not a promise of hostile same-UID isolation. Uncertain
publication/sync/cleanup remains a quarantined receipt, not a second commit.
Never reset the ledger or manually retry an unknown Git mutation; inspect the
actual project and retained sibling stage under the local operator account.

Run the isolated, real authenticated Linux qualification explicitly with
`SLAVIK_RUN_CONNECTED_GIT_E2E=1` and a dedicated `SLAVIK_VERIFIER_E2E_STATE` root.
The test uses synthetic Git repository/identity, actual fixed rootless stage and
commit, STOP before exchange, exact old digest/foreign path/staged-set refusals,
and lost ACK followed by reopened device/server ledgers. It is not owner-live
product acceptance or authority to mutate a real repository.

The explicitly operator-qualified absent-only artifact operation has a separate trusted 30–45 s cap and no-clobber publication; see [artifact contract](connected-artifact-s1.md). Exact-run STOP survives client disconnect and restart, and connected operation receipts are queried without replay. Physical test evidence is limited to declared synthetic project roots, not Owner-live acceptance.

At an eligible read-only connected approval pause, explicit Owner clarification admits a new immutable revision of the same logical task with remaining budgets, after verified old receipts, exact STOP and grant revocation. See [clarification contract](../refinement/connected-task-clarification.md). In a live Run with a single final artifact effect, an exact authenticated receipt may be supplied by explicit reconciliation before the original deadline; the worker continues using the original result, without command replay. This live wait is not backend-restart continuation.
