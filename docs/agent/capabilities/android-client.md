---
id: android-client
title: "Native Android remote client (separate project)"
summary: "Read the Android candidate capabilities and server integration requirements; distinguish implemented native adapters from release, real Access and physical device acceptance."
read_when: ["Android parity or native client feature availability", "Android auth or reconnect handling", "Determine whether to use browser instead"]
related_tools: []
dependencies: ["browser-auth", "chat-delivery", "session-history", "client-surfaces", "server-operations"]
related_docs: ["docs/architecture/ATOMIC_CHAT_REGENERATION.md", "docs/architecture/TASK_RUN_STORAGE_CONTRACT.md", "docs/agent/capabilities/browser-auth.md", "docs/agent/capabilities/chat-delivery.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/workspace-terminal.md", "docs/agent/capabilities/chatgpt-plan.md", "docs/agent/capabilities/client-surfaces.md"]
---

# Native Android remote client (separate project)

## Source evidence (separate repository; no release action)

Authorized GitHub connector read at exact Phonezzzz/SlavikAI-Android commit b471cb53c5353568be539d793582355a6101cf2e. External source refs (not paths in web repo): app/build.gradle.kts confirms 0.5.2-dev, versionCode 8, SDK 36 target/compile, min 26; app/src/main/AndroidManifest.xml declares HTTPS-only network, no backup, custom Access callback online.slavikai.android://access/callback. app/src/main/kotlin/ai/slavik/remote/MainActivity.kt defines CHAT, SETTINGS, COMPUTER, WORKSPACE, ARTIFACTS, TRACE and binds scoped transport; Conversation.kt implements Owner state gating, freshness, folders, chat create/delete, cancellation, regeneration, recovery evidence, recheck, decision responses, and foreground/network lifecycle. contract/src/main/kotlin/ai/slavik/contract/SessionHttp.kt uses no redirects and no connection retries, one-shot body; EventFeed.kt implements SSE transport. README.md, docs/INTEGRATION_DEPENDENCIES.md, docs/API_CONTRACT.md, docs/TEST_STRATEGY.md describe candidate and synthetic tests, not live proof.

## Feature selection

Native is a remote controller over the server's closed routes, not an on-phone model or tool runner. Confirm Access browser identity before reading history; no provider credentials on phone. README documents system browser Managed OAuth PKCE and a short in-memory session; native callback and actual Access identity transmission/revocation require device/staging proof. For Member, read-only; Owner writes require verified current scope/foreground and actual target. Settings/memory, speech, attachments, model selection, workflow/decisions, STOP, Computer, files/Git/terminal/index, artifacts are candidate features, not unconditional parity. Connecting a new ChatGPT plan account is host-loopback on server PC, not phone.

Native SSE uses Last-Event-ID and heartbeat; show stale read-only snapshot and reconcile after loss/foreground without POST. A missing ACK requires canonical Run lookup by original key and authoritative history. Atomic replacement only ordinary Ask with exact parent, history revision, original content and idempotency key (server #690). Candidate 0.5.2 adds dependence on #691 canonical_run_id + live Ask waiting source/decision ID, not interchangeable with Auto durable_run_id; old server or lost live agent cannot permit continuation. A received typed submission receipt may support manual acknowledgement of delivery only, not verified effects.

For Git write/index/terminal use exact qualified expected_target with appropriate root or Git snapshot digest from server. Unknown/absent/unqualified target disables action. Readiness from healthz startup alone cannot prove execution. If unsupported, use authenticated Web where it actually exposes a compatible function, not an invented mobile fallback.

## Verification

Android README build command ./gradlew :contract:test :app:testDebugUnitTest :app:assembleDebug :app:lintDebug requires JDK 17 and Android SDK 36. Separate synthetic source tests do not establish device smoke or signed release. The external README described an earlier deploy snapshot; do not treat it as current deployment status. The separately delivered 0.5.2-dev release was verified historically at `b471cb53` with server `735bc579`; this docs batch did not check current production or deploy the newer `7c509d2f`. Check actual running server identity and client compatibility before a real scenario. A later real-device check should establish exact server SHA, APK provenance/signature, two authorized accounts, Access browser return/code exchange, expiry/revocation, SSE proxy, reconnect without replay and gated effects in isolated scope. No APK downloaded/installed/built or real accounts accessed.


## Evidence at source baseline

Code:
- `server/http/routes.py`
- `server/http/handlers/auth.py:handle_ui_auth_status`
- `server/http/handlers/ui_chat.py:handle_ui_chat_send`
- `server/http/handlers/sessions.py:handle_ui_session_history_get`
- `docs/architecture/ATOMIC_CHAT_REGENERATION.md`
- `docs/architecture/TASK_RUN_STORAGE_CONTRACT.md`

Regression tests (source references, not an execution claim):
- `tests/ui_api/test_atomic_regeneration.py`
- `tests/ui_api/test_run_request_correlation.py`
- `tests/ui_api/test_initial_snapshot_generation.py`
- `tests/ui_api/test_workspace_expected_target.py`

Limitations:
- Separate private Android source observed at b471cb53c5353568be539d793582355a6101cf2e, version 0.5.2-dev; no new deployment or release verification in this docs batch.
- Native Owner write capability is gated by freshness and actual server capability, Member read-only; no local agent execution.
- Actual device browser-return, test accounts, revoke, live SSE proxy, provider calls, execution backend effects and release APK acceptance not verified in this work.

## Актуализация после смены main

`7c509d2f8bbb9562d67e65b8ffaa9cd0a2cc9a70` сохранил статический registry/routes и дополнил settlement: и decision/respond, и chat/cancel для durable Auto pause теперь используют общий finish_auto_rejection (exact scope, unclaimed pause, ABORTED + terminal cancelled, recheck workflow/incarnation). Claimed/unsettled STOP/invalid durable identity остаются typed 409; новое доказанное Auto rejection может быть завершено без Agent после restart; Ask resume — нет, но exact ранее записанного Ask rejection receipt можно распознать. Ask rejection сохраняет conservative state_changing=true и verification unknown (предыдущие approved effects могли произойти); точный retry ранее записанного false receipt распознаётся, но не доказывает отсутствия эффектов. 81 целевой синтетический тест на новом main прошёл, без live provider/host.
