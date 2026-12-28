---
id: server-operations
title: "Server startup, diagnostics and maintenance"
summary: "Identify HTTP process entry points, deployment pins, health versus current readiness, and backup/recovery boundaries."
read_when: ["Start or diagnose an authorized installation", "Verify deployed SHA and readiness", "Choose service versus backup tooling"]
related_tools: []
dependencies: ["browser-auth"]
related_docs: ["docs/for-humans/DEPLOYMENT.md", "docs/agent/capabilities/client-surfaces.md", "docs/agent/capabilities/tool-gateway.md", "docs/agent/capabilities/run-observability.md", "docs/agent/capabilities/workspace-python-processes.md", "docs/agent/capabilities/host-bridge-runtime.md"]
---

# Server startup, diagnostics and maintenance

## Entry points and components

Installed entry point slavikai and python -m server both dispatch server.http_api.main to server.http.app.main. It loads project dotenv without overriding process environment, resolves config/http_server.json plus SLAVIK_HTTP_HOST/PORT/MAX_REQUEST_BYTES (default loopback 127.0.0.1:8000, 1,000,000 bytes), strict boot auth and effects mode. Project root working directory matters. A shared state-operation lock refuses incomplete restores; the canonical Run DB lease/worker pool is scoped to the process, with normal restart marking unfinished runs for reconciliation. Never treat restart as auto-resume.

Production service example pins loopback, Cloudflare and local unauth=false in unit Environment, uses dedicated user, UMask 0077, NoNewPrivileges, PrivateTmp. Do not add EnvironmentFile which could override those pins. Host bridge separate python -m host_bridge service has qualified local socket/root registry, default-on confinement and broker (broker has no OS filesystem boundary of its own; explicit env opt-outs SLAVIK_HOST_BRIDGE_CONFINEMENT=disabled / SLAVIK_HOST_BRIDGE_BROKER=disabled remove the guarantee); fail-closed if required support unavailable and not opted out. The broker has its own example service (python -m host_bridge.broker_server). Configuration requires authorized install operator; do not modify active config or start services merely to inspect capability.

## Verify or recover

Public /healthz: inspect payload status and checks with workspace_execution.scope=startup; not_configured may be legitimate. No version/SHA. Verified Owner /ui/api/diagnostics: current and startup readiness separately, sanitized build SHA and version, stable probe result codes; unknown on missing/failed probe. Verified Owner /ui/api/target-state and /ui/api/metrics support scoped observation (metrics are process-local and reset at restart); not a replacement for target-specific effect qualification. When source and deployment differ, compare running build SHA and perform authorized non-destructive smoke on intended surface. No live credentials needed for static catalog.

Maintenance tooling scripts/state_backup.py has explicit backup/restore/rollback and state locks; consult deployment documentation, verified archive, empty destination and restore refusal before any action. Chat JSON import is not full installation backup. Effects-disabled verification boot accepts only literal true/false setting SLAVIK_EFFECTS_DISABLED, fails closed for invalid value; no normal effects or qualification claims.

Example: /healthz=200 degraded means process reachable but check payload; then verified Owner diagnostics if authorized, and inspect current component reason before enabling dependent actions.


## Evidence at source baseline

Code:
- `setup.py`
- `server/__main__.py`
- `server/http_api.py:main`
- `server/http/app.py:main`
- `server/http/app.py:run_server`
- `config/http_server_config.py:resolve_http_server_config`
- `config/http_server_config.py:resolve_effects_disabled`
- `host_bridge/__main__.py:main`
- `deploy/slavikai.service.example`
- `server/http/handlers/health.py:handle_health`
- `server/http/handlers/health.py:handle_ui_diagnostics`
- `server/http/handlers/health.py:handle_ui_target_state`
- `scripts/state_backup.py:main`

Regression tests (source references, not an execution claim):
- `tests/test_health_readiness.py`
- `tests/test_diagnostics.py`
- `tests/ui_api/test_target_state.py`
- `tests/ui_api/test_host_processes_diagnostics.py`
- `tests/test_run_state_restart_process.py`

Limitations:
- /healthz is unauthenticated liveness/startup qualification; 200 alone is not readiness, build identity or live host qualification.
- Effects-disabled verification boot is intentionally degraded and not normal traffic readiness.
- No operational commands run or deployment claims made from this catalog.
