# Dormant synthetic DeepSeek text transport

Scope: **injected synthetic stub only**, based on the prior exact route
evidence at 59e35044773a1cf648a9c1165940b94d76ff1cc3 and strict reply
checks at 736fe808. This is not a live-route qualification or an S1 result.
The endpoint and model identifier are fixed to that candidate evidence;
the current availability or billing semantics of the real service have
not been tested.

- The only accepted input is bounded text messages with no tool/reasoning
  or Responses fields. The exact immutable ASCII-escaped UTF-8 JSON bytes
  specify `deepseek-flash`, no tools, disabled thinking, explicit output
  limit and `stream:false`. The route identity uses a separate synthetic
  text protocol digest, not a qualified tool-route identity.
- The synthetic reservation is exact serialized bytes plus full explicit
  output reserve (the earlier route's conservative accounting experiment).
  Input bytes are limited to 65,536, output reserve to 4,096. This **does
  not establish** an actual provider tokenizer bound, internal template
  overhead, quota, account balance, pricing or cost. No currency is inferred.
- The trusted caller supplies an independent expected digest, already
  enrolled immutable TOKENS envelope with exactly one attempt, and original
  monotonic deadline. The SQLite ledger verifies scope/run
  attempt, route, unit, wall deadline, STOP, pending effects, nonce and
  request digest. The adapter checks original wall and monotonic deadline,
  cancellation and STOP before reservation, at the injected boundary and
  before returning an ephemeral result. Legacy enrollment alone does not bind
  the request digest. The new synthetic ordinary Ask qualification below binds
  exact request digest and reservation at fresh admission.
- A known pre-call refusal, explicit synthetic not-sent fact or 425/429
  observed refusal conservatively charges the full reservation. A bounded,
  exact route response with coherent reported prompt/completion/total
  tokens can settle observed usage even if its assistant result is refused.
  Missing, ill-shaped, over-bound or ambiguous route/usage evidence stays
  pending. No automatic retry, fallback, model substitution or guessed
  refund exists. A STOP or expired deadline can suppress text even after
  authoritative usage settlement; settlement is not authorization.
- Raw request/response text exists only ephemerally in the stub argument or
  result. Ledger records only identities, integer amount facts and exact
  digests. No provider credential accessor, HTTP client, endpoint
  registration or live provider handler is implemented. The private test-only
  diagnostic composition below has no live runtime selector. Prior dormant
  UI-reference admissions remain non-executable.

This checks the synthetic boundary only, not a live wire linearization.
STOP may race a future external send or result publication after a process
check; live integration requires independently reviewed authoritative
transport/admission/publication fences and real route/usage proof. The
adapter never itself publishes a result into Run or UI state.

## v16 restricted ordinary Ask prerequisite

The new immutable `ordinary_ask` origin is not a provider qualification.
Only a fresh reference-bound ordinary Ask admission may insert it together with
an explicit `synthetic_deepseek_text_v1` qualification, exact fixed synthetic
route/request digest, one TOKENS reservation and original deadline. Existing
`ui_reference` origins are preserved, immutable, and never promoted. Generic
execution, dispatch, tool capture, approval, continuation and restart/resume
fences remain blocked for both origins. The only additional lifecycle is fresh
qualified Ask RUNNING, digest claim RESULT_SUBMITTED, exact UI receipt ACCEPTED
and COMPLETED; an unresolved or interrupted claim is nonaccepted. The adapter's
observed response settlement binds exact producing attempt, request, receipt,
response-byte digest and validated output digest; a malformed output may settle
usage but cannot claim a result. The v16 claim uses the existing submission FK
with a discriminated digest-only payload and strict immutable observation,
claim and publication records; legacy text submission methods cannot consume it.
The existing scoped projection identifies the goal as reference-only and reports
claimed versus accepted without inventing or copying goal/output text.

The caller must independently verify owned durable source, exact lineage/CAS,
user message and no tools/attachments/commands, then independently publish one
exact surviving original with owner/lineage/CAS, parent/message equality and
output digest. The receipt contract does not itself prove the other database.
The read-only pending check alone is not an atomic STOP/UI append fence.
The private composed diagnostic below obtains the exact short Run write fence
under the shared UI generation lock before appending, and accepts only after
separate exact durable UI receipt revalidation. Real use requires a distinct
reviewed official-route qualification
kind restricted to **fresh** admissions, verified provider usage and actual
prepaid/no-top-up spending and explicit exposure gates, and independently
verified live transport. Never relabel an existing synthetic/dormant Run.
The v15→v16 transactional migration preserves prior rows and replaces only the
specific origin/schema and ordinary lifecycle guards. Use a single stopped
writer with backup; a pre-v16 reader must refuse v16 rather than downgrade.


## Actual handler composition (private synthetic diagnostic only)

The existing `POST /ui/api/chat/send` handler has a private Python AppKey
fixture, absent by default and not installable by an HTTP request, settings,
model selection or environment variable. A fixture binds one exact verified
Cloudflare owner and existing session; other sessions retain the legacy handler.
The fixture can deliver only bounded preconstructed synthetic reply values,
never an HTTP transport or provider credential. It refuses non-Ask/pinned
contexts, commands, attachments, regeneration, web search, canvas and unknown
body fields. This is a one-current-user-original diagnostic, not full memory or
conversation-context qualification. No fake model is added to the selector.
A stable server-derived UUID binds the accepted attempt key to the durable user
original; the independent stream UUID is freshly minted. Retrying an existing
Run or already persisted orphan refuses without sending or replaying a response.
The user original is persisted and revalidated before the exact reference-only
Run admission; the request is derived from that durable frame, never the hot tail.
The registry shares the Hub lock and verifies the exact generation object.
STOP commits the bound token and durable Run fence under that lock; there is no
host STOP call for this text-only generation. The short Run write transaction
serializes independent durable STOP against the assistant append (Hub lock ->
Run transaction -> UI storage CAS); it holds no provider work and is released
before separate receipt revalidation and acceptance. A STOP committed after the
UI append but before canonical acceptance leaves the committed original as
history without claiming success. Unknown attempt/failed append or split commit
is explicitly nonaccepted/recovery-required, never automatically replayed.
The two databases are not atomically committed together.

The actual HTTP diagnostic test proves only this restricted synthetic boundary:
no external network, real credentials, provider balance/pricing/token guarantee,
production owner setup, tool loop, S1 or real model usability. Production
legacy send behavior is unchanged when the private fixture is absent.

## v17 separately qualified official-route composition (mocked transport only)

The existing ordinary Ask handler can consume an explicitly preinstalled
private Python official gate for one exact verified Cloudflare Owner/session,
durable request identity, exact fixed official route and exact text request.
No production boot installs the gate. There is no HTTP/settings/environment
activation or fake model selector. A trusted independent funding verifier
must provide an unexpired exact grant/account binding, verified prepaid
funding, no auto-top-up or credit spillover, and Owner approval of one request.
A funding digest on its own is not verification. The supplied credential
handle is invoked only after a durable one-REQUESTS reservation; its ephemeral
credential fingerprint must match the independently verified account.
The verifier and credential handle run outside Hub and Run locks, off the
event loop, with original deadline bounds. Funding is checked again after
credential retrieval, and the exact durable UI original/CAS, generation
and pending Run permit are revalidated before the sole wire invocation.
The transport is required explicitly; there is no ambient key or transport
fallback. The fixed official sender uses the already reviewed exact request
bytes, no tools, no redirects, retries or fallback, bounded nonstream response
and shared deadline. The route and account still need independent real-world
qualification before installation of a live gate.

The v17 ledger charges exactly **one request**, not a proved token/currency
ceiling. Strict observed usage is stored separately and bound to the exact
response/attempt/output digest. Unknown results remain pending; unqualified
output can record observed usage without a claim. STOP/deadline or stale
source prevent publication; no automatic replay or second request. The
existing exact assistant append and separate acceptance preserve the Hub
lock/worker-fenced SQLite CAS boundary. A late STOP or split failure after
append may leave a historical assistant original, not a successful Run.
The Run fence and UI CAS are synchronous in a single worker, released
independently of event-loop progress before in-memory state installation.
Actual account balance, funding rules, provider/model availability, credentials,
real wire and live S1 usability have not been tested or claimed; all official
handler and transport tests are mocked/synthetic.
