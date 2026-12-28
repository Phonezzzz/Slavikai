---
id: run-observability
title: "Events, activity, traces and effects"
summary: "Observe correlated activity, tool outcomes and external effect evidence; recover UI state without guessing."
read_when: ["Need to see what the agent actually did", "Live activity disappears, events are missing, or a trace needs investigation"]
related_tools: []
dependencies: ["tool-gateway", "run-stop-recovery"]
related_docs: ["docs/WORKFLOW.md", "docs/USABLE.md", "docs/SOURCE_OF_TRUTH.md", "docs/agent/capabilities/run-stop-recovery.md", "docs/agent/capabilities/server-operations.md", "docs/agent/capabilities/tool-gateway.md"]
---

# Events, activity, traces and effects

Non-authoritative catalog; inspected source at `735bc579117fac7c52defbe2cf09e7da0e1535fa`. No live deployment or runtime test claimed.

## Route selection
Subscribe to GET /ui/api/chat/events/{session_id} for live session event stream. SSE subscription binds principal/incarnation, replay and initial workflow/status snapshot in a locked hub operation; Last-Event-ID can replay retained events, ambiguous/stale cursor needs resync. On disconnect use workflow state and correlated run projection instead of inventing progress. Gateway activity pre-call creates a call_id and monotonic start; post-call reports ok/error and duration when available, with known path/command details. Deterministic summary reflects captured events, not an LLM reconstruction.

For actual logs use GET /ui/api/trace/{trace_id} and /ui/api/tool-calls/{trace_id}; feedback is POST /ui/api/feedback. The /slavik equivalents have distinct automation/admin access, not an ordinary UI bypass. For external bridge effect evidence use GET /ui/api/bridge/effects, filter by run_id, outcome effect/no_effect/unknown, limit and cursor. Another principal's records are forbidden; gap detection is restricted to the owner on unfiltered reads. Treat unknown as unknown and preserve actual correlation identifiers.

## Failure and verification
If the event channel or trace is stale, inaccessible, or bounded, use owned current state plus recovery and actual tool observations. Don't equate an event start with completion, tool success with verified overall outcome, or missing effect rows with no effect. Report concrete output/exit/effect evidence and uncertainty. Feedback records feedback, not a repair or new authority.

Example: “Show the actual tool calls, errors and effects for this run; distinguish completed calls from unknown or still-running operations.”

## Evidence
Code:
- `core/computer_activity_log.py:ComputerActivityLog`
- `core/computer_activity_log.py:build_computer_activity_summary`
- `core/tracer.py:Tracer`
- `core/bridge_effect_recorder.py`
- `core/bridge_effect_store.py`
- `server/http/handlers/events.py:_handle_ui_events_stream`
- `server/http/handlers/effects.py:handle_bridge_effects`
- `server/http/handlers/slavik.py:handle_ui_trace`
- `server/http/handlers/slavik.py:handle_ui_tool_calls`
- `server/http/handlers/slavik.py:_trace_access`
- `server/http/handlers/slavik.py:handle_ui_feedback`

Existing tests to consult (not executed here):
- `tests/test_computer_activity_log.py`
- `tests/test_computer_activity_ux.py`
- `tests/test_stream_events.py`
- `tests/test_incarnation_events.py`
- `tests/test_bridge_effect_api.py`
- `tests/test_bridge_effect_store.py`
- `tests/test_trace_principal_attribution.py`
- `tests/test_bounded_trace_log_reads.py`
- `tests/test_bounded_computer_events.py`
- `tests/test_feedback_event_store.py`

## Limitations
- Activity events and summaries are not proof of all effects or successful postcondition verification.
- Filtered/limited or stale event slices are not global history; empty evidence cannot prove absence of effect.
