---
id: browser-auth
title: "Browser identity and automation authentication"
summary: "Choose the correct identity lane: verified Cloudflare Access browser, legacy token cookie, or Bearer automation. Never interchange the credentials or principals."
read_when: ["Sign-in or 401/403", "Owner versus Member access", "Choose UI API or automation API"]
related_tools: []
dependencies: []
related_docs: ["docs/agent/capabilities/public-api.md", "docs/agent/capabilities/client-surfaces.md", "docs/agent/capabilities/android-client.md"]
---

# Browser identity and automation authentication

## Selection and operation

- Browser UI uses same-origin /ui/api with an identity resolved by middleware. In Cloudflare mode the origin validates Cf-Access-Jwt-Assertion; the configured owner email is Owner, other validated identities Member. Use the actual Access sign-in. Do not copy an Access credential into a Bearer request.
- In token-cookie mode the login endpoint validates the configured token, sets HttpOnly, SameSite=Strict cookie (Secure under effective HTTPS); status and logout are local token-mode operations. Cloudflare-managed login/logout are refused with 409 when reached under valid Access. Status includes browser_subject, is no-store and varies with cookie/assertion. Browser local hints are not authority.
- /v1 and /slavik are separate automation paths: valid Bearer yields automation role/principal; it cannot unlock browser-only identity/Owner routes. Admin security setting writes require separately configured admin token, not just ordinary API access.
- Browser origin and rebinding gates run even before token-mode public auth routes; UI cross-site reads are also blocked. Do not disable auth or use fabricated identity headers.

## Failure and verification

On 401, reauthenticate in the correct lane; on 403 inspect role and method (including verified identity requirement); do not retry mutations with another subject. Check /ui/api/auth/status from the authorized browser, comparing browser_subject before loading scoped history. A fresh subject invalidates old client state. Example: browser Owner needs authenticated /ui/api/diagnostics; a Bearer client must not use that endpoint to validate deployment.



## Evidence at source baseline

Code:
- `server/http/handlers/auth.py:handle_ui_auth_status`
- `server/http/handlers/auth.py:handle_ui_auth_login`
- `server/http/common/auth.py:_resolve_ui_request_identity`
- `server/http/common/auth.py:_resolve_automation_request_identity`
- `server/http/common/auth.py:auth_gate_middleware`
- `server/http/common/auth.py:_require_verified_owner`
- `config/http_server_config.py:ensure_http_auth_boot_config`
- `ui/src/app/AuthGate.tsx:AuthGate`

Regression tests (source references, not an execution claim):
- `tests/test_cloudflare_access.py`
- `tests/ui_api/test_auth_and_session.py:test_ui_api_requires_browser_identity_by_default`
- `tests/ui_api/test_auth_and_session.py:test_ui_login_cookie_authenticates_browser_without_exposing_token`
- `tests/ui_api/test_browser_subject.py`
- `tests/test_client_intent_contract.py`

Limitations:
- Cloudflare deployment provisioning and live session validity are deployment facts; not established by code.
- Local unauthenticated mode is explicit loopback development mode only and does not qualify as verified Owner.
