---
id: public-api
title: "OpenAI-shaped API client"
summary: "Public proxy model slavik for automation clients; distinct from interactive UI chat and provider catalogs."
read_when: ["Use a third-party API client", "Configure base URL and model", "Handle unsupported streaming or mode"]
related_tools: []
dependencies: ["browser-auth", "model-routes", "chat-delivery"]
related_docs: ["docs/agent/capabilities/browser-auth.md", "docs/agent/capabilities/model-routes.md", "docs/agent/capabilities/run-workflow.md", "docs/agent/capabilities/run-observability.md", "docs/agent/capabilities/memory-save.md", "docs/agent/capabilities/run-stop-recovery.md"]
---

# OpenAI-shaped API client

## Selection

Use /v1/models to discover the public proxy alias and POST /v1/chat/completions with model "slavik", messages, stream:false under authorized automation identity. Use Ask by default or an explicit runtime_mode=auto where allowed; use UI workflow for Plan/Act. No SSE under /v1, unlike UI; don't infer OpenAI feature compatibility beyond the parsed request contract.

Synthetic request shape (no actual secret or network request):

```json
{"model":"slavik","messages":[{"role":"user","content":"Summarize this synthetic text."}],"stream":false}
```

All declared session IDs (header, session_id, runtime session ID) must agree. Send an explicit unique Idempotency-Key per intended submission and keep that key when reconciling; do not generate a new key just because a response was lost. Static agent mode refuses foreign principals before admission. Errors such as model_not_found, session_scope_mismatch, streaming_not_supported are typed refusals. Approval, effect verification and run outcome remain distinct from receipt status. Retrieve only authorized trace/recovery evidence and avoid leaking request keys or credentials. UI recovery-by-request covers only durable ui.chat.send; it is not a public /v1 arbitrary-action lookup. An explicit remember request can yield HTTP 200 with serialized `decision_type: memory_save` inside `choices[0].message.content` and `slavik_meta.trace_id=null` when claims were extracted; if claims are absent it may return the extraction failure instead. This is preview, not persisted memory. No public /v1 decision/respond endpoint exists. Do not retry/send another chat as confirmation; the separately authorized browser UI uses `/ui/api/decision/respond` with the exact current session/decision and offered confirm/edit_and_confirm/reject response. See memory-save.


## Evidence at source baseline

Code:
- `server/http/handlers/chat.py:handle_chat_completions`
- `server/http/common/proxy_model.py:PUBLIC_PROXY_MODEL_ID`
- `server/http/routes.py`
- `server/http/common/auth.py:_resolve_automation_request_identity`

Regression tests (source references, not an execution claim):
- `tests/test_http_api.py`
- `tests/ui_api/test_api_task_run_admission.py`
- `tests/ui_api/test_idempotency_http.py:test_v1_chat_refuses_against_pre_upgrade_legacy_run`

Limitations:
- Not a full OpenAI API replacement: stream=true and runtime_mode=plan|act are rejected.
- Model ID is proxy alias, not permission to choose arbitrary upstream model; configured model and runtime gate still apply.
