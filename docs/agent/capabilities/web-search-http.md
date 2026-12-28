---
id: web-search-http
title: "Web search and bounded HTTP fetching"
summary: "The registered web tool performs search through Serper/SerpAPI or fetches a supplied HTTP(S) URL; internal HttpClient is not a general model HTTP tool."
read_when: ["Research public information", "Fetch exact public HTTP(S) source", "Diagnose missing key, network denial, truncated or upstream error"]
related_tools: ["web"]
dependencies: ["Runtime web enable flag", "Sandbox run policy and approval", "Serper or SerpAPI credentials for search", "requests HTTP client"]
related_docs: ["docs/agent/capabilities/desktop-browser.md", "docs/agent/capabilities/github-public-research.md", "docs/agent/capabilities/integrations-connectors.md"]
---

# Web search and bounded HTTP fetching

The registered web tool performs search through Serper/SerpAPI or fetches a supplied HTTP(S) URL; internal HttpClient is not a general model HTTP tool.

**Access:** Registered web in sandbox target and chat-exposed read set, subject to runtime flag, safe mode, network approvals, mode policy and provider-key gate. Settings/runtime enablement and authorized key delegation if needed; no native user-facing arbitrary HTTP console.

## Selection and verification

For keyword search `web {query:"official project documentation"}`; for known public page use `web {query:"https://example.org/docs"}`. Search results provide title, URL, snippet and deterministic score (not fact verification); follow primary source and compare date/version. URL fetch success only means a bounded body arrived; inspect status/content/truncation and identify actual source. The tool echoes the input URL, not the final redirected URL; 200 alone does not establish source identity, content completeness or authenticated access.

One retry on timeout/transport failure or 5xx for provider search; key is re-resolved/re-gated on both attempts. Missing/invalid key and denied delegation return failure instead of fallback. If page needs JS or login, Desktop browser is an alternative only if Owner Desktop access is available and authorized. If both routes unavailable report limitation, don't pretend to have opened source.

## Limits and failure handling
- Disabled by default, safe-mode blocked unless applicable runtime approval path allows; check actual published tool list and gateway decision. It is not a Desktop-target tool.
- Search requires provider-specific key and delegation for member use; cannot borrow owner key, switch provider silently, or make paid call without authorization. Known URL fetch avoids search-key resolution but still follows network policy.
- Fetch returns bounded raw text (often HTML), status and truncation metadata, not full browser-rendered DOM; no evidence of arbitrary connector APIs or authenticated session.
- HTTP client is internal helper GET/POST JSON/POST bytes; it preserves bounded error status/body, redacts URL logs/errors and rejects oversized JSON. No arbitrary model headers or HTTP methods through web. URL-only scheme validation is not a claim of comprehensive network destination isolation.

## Evidence at source revision 735bc579

Code:
- `core/agent.py:DEFAULT_TOOLS`
- `core/agent.py:SAFE_MODE_TOOLS_OFF`
- `core/agent.py:CHAT_EXPOSED_READ_TOOLS`
- `tools/web_search_tool.py:WebSearchTool`
- `tools/web_search_tool.py:_resolve_api_key_gated`
- `tools/web_search_tool.py:_request_with_retry`
- `tools/http_client.py:HttpClient`
- `config/web_search_config.py:WebSearchConfig`
- `core/approval_policy.py:detect_action_intents`

Tests (source evidence, not live qualification):
- `tests/test_web_search_tool.py:test_web_search_serper`
- `tests/test_web_search_tool.py:test_web_fetch`
- `tests/test_web_search_tool.py:test_web_search_serpapi_retries_once_on_timeout`
- `tests/test_key_delegation_tools.py:test_web_search_member_without_grant_refused_before_egress`
- `tests/test_key_delegation_tools.py:test_web_search_retry_regates_after_revocation`
- `tests/test_http_client_redaction.py:test_redact_url_drops_unknown_query_fragment_and_userinfo`
- `tests/test_http_client_truncate.py:test_http_client_payload_too_large`

Initial tool-lane preflight (before root installed pinned test dependencies):
- PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -q tests/test_web_search_tool.py tests/test_http_client.py tests/test_http_client_redaction.py tests/test_http_client_bytes.py tests/test_http_client_truncate.py tests/test_browser_effects.py tests/test_browser_postconditions.py -k "not real_browser" — blocked before tests: No module named pytest. No external calls.

The root synthetic suite in `docs/agent-audit/INVENTORY_REPORT.md` subsequently exercised web/HTTP regression fixtures (no live egress or key acceptance).
