# S1: dispatch admission, unknown results and model spending bounds

The existing task/run SQLite authority remains the source of truth. This is a
narrow S1 extension, not a new job scheduler, approval authority or remote
executor. Existing durable approval claims continue to consume exact
principal/session/run attempt, call, subject, policy revision and grant. STOP
and unresolved dispatch now also block pause claim before consumption.

## Tool execution

- Gateway continues to apply workspace binding and approval policy. The
  registry's normal tool availability, execution target, mode and safe-mode
  gates remain in force. Only inside the workspace effect guard, immediately
  before calling the handler, acquire the new durable dispatch permit.
- `TaskRunStore.admit_tool_dispatch` uses the same `BEGIN IMMEDIATE` ordering as
  `request_run_stop`. A permit is a UUID with one outstanding admission per run;
  its identity, tool name, subject SHA256 and timestamps are retained in
  `run_dispatch_evidence` (v12, maximum 4096 records per run). Connected dispatch
  additionally checks exact originating session and durable RUNNING state.
- The SQLite transaction does not surround the handler; STOP cannot be delayed
  by a long call. If STOP wins admission, the handler is not called. If the
  permit wins admission, it is in-flight and STOP must not claim it settled.
  The device itself must fence effect admission against its own STOP/revocation
  and maintain an operation ledger keyed by the exact UUID.
- An observed handler result settles the exact permit with a receipt digest.
  A lost receipt, explicit unknown result or unexpected handler exception
  retains the pending admission. Do not retry or consume a continuation grant
  while it is outstanding. Recovery reads bounded metadata; a receipt hash
  proves this observation was recorded, not that every external effect was
  independently verified. Query a remote executor by the original UUID; only
  a trusted exact terminal receipt may settle that permit. No TTL or restart
  releases it. No user/model-accessible "clear pending" authority is added.
- STOP writes the permanent dispatch ban even while a permit is pending, but
  defers committing the process census and target reports. Existing target
  kills may proceed; if a permit was outstanding when census began, a fresh
  STOP observation after settlement is required. Empty census cannot imply
  settlement while an earlier admitted handler can still create an effect.
- For a pinned connected project, an unsupported workspace/tool route or one
  disappearing after policy returns typed refusal; never invoke backend-local
  workspace/desktop/shell as fallback. The adapter has an explicit local
  capability allowlist (trusted read-only packaged docs only).

## At-wire model reservation (strict connected S1 Auto sync lane)

- Only exact `LocalHttpBrain` configured as `provider=local` with literal loopback native Ollama `/api/chat`, verified context token bound, and actual `options.num_predict` output cap is eligible. `truncate=false` and `shift=false` are explicit, not inferred from OpenAI compatibility routes. Eligibility still requires separate real model qualification;
  a configured limit alone is not proof of provider behavior. The local
  transport's existing no-redirect / no-loopback-proxy protections remain.
- Before each actual HTTP attempt in `LocalHttpBrain.generate`, reserve the
  full independently qualified context token bound from the immutable run
  token cap. Exact provider-reported usage at or below reservation, with
  completion count at or below the wire output cap, settles actual tokens.
  A known no-send or HTTP 425/429 refusal is recorded conservatively; the strict native connected route does not retry automatically. Ambiguous outcome, missing usage, protocol failure or reported
  over-bound usage stays pending and cannot be automatically repeated.
- The cap and route digest are pinned on first wire admission in
  `run_provider_attempts` (v14). Requests on the same Run, including retries
  and after restart, cannot widen the cap or silently switch model/endpoint.
  STOP, a non-RUNNING run or unresolved tool permit refuses transmission.
  Cancellation and runtime deadline are also checked before every retry.
  A pending provider attempt blocks strict connected tool admission, even
  after restart. STOP exposes pending provider attempts separately from
  pending tool permits and process census; an unresolved provider attempt
  cannot silently be called a settled overall STOP.
- This is token reservation on the qualified local route with zero direct
  external API charges, not currency metering or a general provider billing
  guarantee. Provider-native streaming, the OpenAI-compatible local endpoint and other/paid/fallback routes are explicitly unqualified for this strict lane. Existing other lanes retain their prior
  policies and must not be reported as satisfying this new spending contract.

`TaskRunStore.run_provider_budget_status(scope, run_id)` exposes bounded totals:
actual reported tokens, conservatively charged refusal reservations, pending
reservations, remaining tokens, number of admitted wire attempts. The same
snapshot is reported in recovery evidence. These are control-plane facts, not
model prose. Existing outer-loop reported usage remains separately identified.

## Validation / limits

`tests/test_run_state_stop.py` covers deterministic STOP after the initial
Gateway fence, in-flight concurrent STOP without blocking, unknown result
replay refusal after reopening DB, exact receipt-digest history and connected
support-loss without local fallback. `tests/test_connected_provider_budget.py`
uses the actual synchronous loop and local provider adapter with inert HTTP
responses: cap before first call, retry cap, immutable budget after restart,
STOP and unqualified route refusal, unknown receipt and over-bound usage.
This evidence is not qualification on a real model or home device. Heavy
review, full suite and real S1 execution/fault trials are separate gates.
