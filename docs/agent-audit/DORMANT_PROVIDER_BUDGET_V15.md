# Dormant provider reservation ledger (v15)

This is a new bounded storage adaptation of the reviewed reservation and unknown
outcome semantics available in `93116ac5eaf4c34a18934f33e245f81c43c398f6`
(`core/task_run_storage.py`, token ledger plus STOP guards). It is **not** a
byte-identical reconstruction of `6cafaadc` or `ce3a944`: intermediate ledger
blobs are absent from available local object libraries. The separate pending
provider STOP count follows the surviving exact `ce3a944` STOP projection source.

## Contract

- `ProviderBudgetEnvelope` binds exact `RunScope`, `task_run_id`, original Run
  attempt, route digest, immutable integer unit, amount cap, maximum attempts,
  canonical UTC deadline. Supported units are tokens, requests, USD micros, EUR
  micros. No price calculation, currency conversion, subscription entitlement,
  credit or token-to-cost assumption is made. Max attempt count is 4096 and max
  integer amount is 2^53−1. Requests charge one per attempt; all units separately
  consume the attempt-count cap. These are per-Run limits, not the prepaid
  account balance or a cross-Run aggregate spending limit.
- `enroll_provider_budget` is a private trusted-only storage seam on fresh owned
  ADMITTED v0, with exact matching envelope and STOP checks. No live caller exists.
  Typed UI reference-only Runs (including inconsistent empty legacy goal rows)
  remain unable to enroll or spend. Existing legacy Runs are not enrolled or
  given guessed limits by migration.
- `reserve_provider_attempt` checks the current owned RUNNING Run/attempt,
  immutable route and unit, STOP, pending tool/previous provider attempt, count,
  amount and original durable wall deadline in one IMMEDIATE transaction. A new
  explicit request nonce and request digest bind one intended attempt; receipt
  identity is a store-generated UUID. The nonce cannot reacquire an existing
  permit even after settlement. Known refusal may be retried only as a distinct
  request nonce with new reservation and remaining cap.
- `finish_provider_attempt` requires the exact Run attempt, route/unit, provider
  attempt UUID, request nonce/digest, explicit outcome and receipt digest. A known
  refusal charges the full reservation; a known observed amount must be within
  the bound. Only exact settled receipt replay is idempotent and a receipt digest
  cannot settle another attempt in the same Run. Missing, unknown, contradictory
  or out-of-bound receipt remains pending; no estimate/refund. A late trustworthy
  receipt can record truth after STOP/deadline without reopening admission.
  A ledger status of `observed` means every attempt is settled by known facts;
  it includes conservatively charged refusals and does not mean model success.
- The ledger stores identifiers, digests, integer amounts, enum states and
  timestamps only. It never stores request payloads, response bodies, keys,
  messages or attachments. Digests do not by themselves prove identity or
  anonymize low-entropy material.

## Defensive integration and limits

v15 adds exact validated immutable envelope/attempt tables with no row rewrite,
raw goal copy, provenance inference or downgrade. Existing v14 metadata, Run and
STOP/receipt records survive. Incompatible experimental v15 schema fails closed;
backup before future deployment. No live database has been migrated.

Pending provider uncertainty is distinct from pending tool dispatch. It blocks
further tools, canonical submission, Run re-entry and recovery reconciliation.
The existing STOP/workspace summary carries it independently, so an empty local
process census or confirmed process target cannot turn an unknown provider attempt
into a confirmed STOP. No enrolled provider means the existing local behavior
remains the same (explicit zero pending-provider count). Malformed enrolled
ledger facts cannot unblock these safety checks.

This does not implement a provider adapter, route registration, public endpoint,
authorization, grant, model eligibility, pricing, actual expense or live pre-wire
receipt binding. There is no production caller. Any future integration must prove
trusted ownership and route entitlement, pricing/units and conservative bound,
exact request/receipt digest binding, and active deadline/STOP checks at the
actual wire boundary. The durable UTC deadline alone is not certification of an
in-process monotonic deadline or clock correctness. Never activate the ledger by
assuming configuration or a synthetically enrolled budget authorizes a request.
