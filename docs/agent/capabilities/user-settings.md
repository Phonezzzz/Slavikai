---
id: user-settings
title: "Personal preferences and installation settings"
summary: "Read and update principal preferences with CAS; separate Owner installation settings and privileged security configuration."
read_when: ["Theme/language or appearance preferences", "Change settings on behalf of a user", "Diagnose conflicting settings save"]
related_tools: []
dependencies: ["browser-auth", "model-routes", "speech-io"]
related_docs: ["docs/agent/capabilities/tool-gateway.md", "docs/agent/capabilities/model-routes.md", "docs/agent/capabilities/desktop-approvals.md", "docs/agent/capabilities/memory-embeddings.md", "docs/agent/capabilities/speech-io.md"]
---

# Personal preferences and installation settings

## Selection and constraints

GET /ui/api/settings includes scoped personal preferences with preferences_etag and preferences_subject. Owner receives installation config, model/route and tool-default information as allowed; Member does not get installation management or provider secrets. POST only personal fields with exact If-Match from the current subject. Missing precondition returns 428; stale etag 409 preferences_conflict; obtain current settings and ask before overwriting conflicting values. Mixed personal and installation payload is refused; do not combine them.

Installation changes require owner role (not verified-owner identity; loopback local bypass carries owner role and passes) and can have broad effects; read the actual supported fields and separately confirm the intended global change. User-plane mutable fields do not grant arbitrary security policy modification. /slavik/admin/settings/security requires admin Bearer; missing token can return 503, wrong token 401. Never expose or obtain an admin token just to get past a refusal. Configured safe mode, execution authority, session security and verified-owner checks remain separate.

## Example

For a personal theme change read settings, validate subject, submit one personal field with If-Match, then inspect returned/read-back preference. A failed settings read is unknown, not a default policy or permission to write.


## Evidence at source baseline

Code:
- `server/http/handlers/settings.py:_settings_response`
- `server/http/handlers/settings.py:handle_ui_settings_update`
- `server/http/handlers/settings.py:handle_admin_security_settings_update`
- `server/preferences_store.py`
- `ui/src/app/components/Settings.tsx`

Regression tests (source references, not an execution claim):
- `tests/ui_api/test_personal_preferences.py`
- `tests/ui_api/test_settings_and_import_export.py:test_ui_settings_no_api_key_leak`
- `tests/ui_api/test_settings_and_import_export.py:test_control_plane_security_settings_applies_tools_live`
- `tests/test_bounded_ui_settings_read.py`
- `tests/test_ui_settings_unreadable_refusal.py`
- `ui/src/app/__tests__/settings-access.test.tsx`

Limitations:
- Only supported fields may be mutated; server subject and policy govern regardless of UI toggles.
- Provider probe/creation, model selection, speech and memory each have their own contracts and are not implicit permission from a settings screen.
