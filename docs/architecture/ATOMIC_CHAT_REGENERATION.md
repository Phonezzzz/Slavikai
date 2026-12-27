# Atomic chat regeneration (explicit native client contract)

The legacy browser `DELETE /ui/api/sessions/{id}/messages/last` and ordinary
`POST /ui/api/chat/send` remain compatible. Native clients that advertise
atomic regeneration must use the single-request contract below. Do not
perform a DELETE before the send, and do not silently fall back to it.

1. Read the owned `GET /ui/api/sessions/{id}/history?lane=chat` (or session
   detail) and present the last assistant and its exact parent user message.
   The snapshot includes opaque `history_revision` (32 lowercase hex).
   Any chat/workspace history write, import or process restart invalidates
   earlier revisions. A missing explicit parent binding is unsupported.
2. Submit `POST /ui/api/chat/send` with the exact existing session in
   `X-Slavik-Session`, a fresh `Idempotency-Key` for this explicit action,
   the original user `content` and `attachments` (unchanged), and:

   ```json
   {
     "content": "original question",
     "attachments": [],
     "regenerate": {
       "assistant_message_id": "old-assistant-id",
       "parent_user_message_id": "original-user-id",
       "history_revision": "opaque revision from history response"
     }
   }
   ```

3. The server verifies principal, existing incarnation, exact current
   revision, last assistant, parent and original prompt/attachments before
   dispatch and again under the history lock at replacement. It admits the
   same durable scoped Send/Run identity as ordinary chat, including target
   and revision in request fingerprints. The original turn remains in stored
   history during the request. The model sees the original conversation up
   to the original user message, not the answer being regenerated.
4. Supported now: ordinary Ask responses only. Explicit commands, forced
   canvas, web-search modifier, other modes and pending decisions are
   rejected before model dispatch. A response that is not proven ordinary
   provider success (including a decision, read-tool/approval continuation,
   failure, unfinished stream or unknown provider result) is **not** replacement
   evidence. An unexpected local Ask pause is cancelled without publishing
   or binding an approval. No general Auto/Plan/Act/Desktop regeneration,
   canvas artifact replacement, or continuation replay is implemented here.
5. A successful response contains `regeneration.status: "replaced"`,
   `old_assistant_message_id`, `parent_user_message_id`,
   `assistant_message_id`, `task_run_id`, `history_revision` (the committed
   history revision) and `run_completion_confirmed` (separate canonical Run
   lifecycle settlement). Only after typed producer result submission does
   a CAS persist the new answer and output in one session transaction;
   the original user and every unrelated message remain untouched. Rejected,
   cancelled or pre-commit failed operations do not remove the original.
   STOP and final CAS share the hub/registry lock: STOP before CAS prevents
   replacement, STOP after admitted commit does not undo that commit. There
   is no streamed partial replacement: existing subscribers receive the two
   existing must-deliver events (`message.append` then `messages.removed`)
   only after persistence. The top-level `messages`/`history_revision` are
   the snapshot; normal output/artifact fields remain compatible and earlier
   artifacts are not deleted or regenerated.
6. Ordinary sends and regeneration claim one atomic live key namespace;
   a key used by a legacy non-TaskRun send (e.g. Plan) cannot start a
   regeneration while the live claim exists. A key replay with the same
   live incarnation and exact binding in the existing cache returns the
   immutable receipt plus current snapshot, not stale history; other payloads
   or successor incarnations with the key are refused. After cache
   expiry/process restart or lost acknowledgement with a durable admission,
   the request is refused with `task_run_continuation_unavailable`, with no
   second provider dispatch even if the original answer is still present.
   Never retry with a new key automatically. Reconcile from authoritative
   current history and the canonical Run lookup for the original key.
   A replacement has message identity `regenerated-<canonical task_run_id>`
   and the explicit parent binding. A missing message or nonterminal Run
   does not establish a final result. If the commit landed but Run acceptance
   could not be confirmed, the distinct receipt flag reports that fact.
   This is atomic history/output mutation, not a distributed transaction
   across provider, TaskRun DB and UI session DB. An HTTP/network failure
   alone cannot prove whether the commit landed. After a successful commit,
   no client or recovery path replays the model call automatically. Legacy
   non-TaskRun sends still have the existing bounded live cache only; this
   contract does not create durable admissions for those older modes.

The old browser's DELETE/send pair is not an atomic regeneration protocol;
existing web behavior is intentionally unchanged in this additive batch.
