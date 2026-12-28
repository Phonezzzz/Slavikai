---
id: client-surfaces
title: "Web chat and workspace shell"
summary: "Select the browser chat view, workspace IDE and Desktop execution mode without confusing the visual shell with host execution authority."
read_when: ["Choose Chat or workspace IDE", "Find Computer, history, settings and file panels", "Determine whether native Desktop shell exists"]
related_tools: []
dependencies: ["browser-auth", "session-history", "chat-delivery", "artifact-delivery", "model-routes"]
related_docs: ["docs/agent/capabilities/browser-auth.md", "docs/agent/capabilities/android-client.md", "docs/agent/capabilities/workspace-files.md", "docs/agent/capabilities/server-operations.md", "docs/agent/capabilities/chat-delivery.md"]
---

# Web chat and workspace shell

## Practical selection and feature map

- Browser /ui/ or / opens ChatSessionScreen: chat history, composer, model, route/mode, pending decisions, STOP, citations/message rendering and read-aloud where available; use the chat delivery/session contracts.
- /workspace or /ui/workspace opens WorkspaceSessionScreen with workspace root, repository/file explorer, editor, Git and assistant controls. It is the same React application, not an independent local execution backend; root and target verification govern effects.
- Desktop is also a server execution mode, distinct from route/view. Its approvals panel, host bridge readiness, ownership, explicit grants and STOP contract determine allowed host operations. Never assume a toolbar or local-looking UI means arbitrary desktop control. There is no separate standalone desktop binary established by this tree.
- Settings exposes scoped appearance and eligible server controls. Computer/trace panels consume observed activity, not synthesized tool results. Artifact panel represents server records; downloads require current scoped authority. Browser navigation is not a switch in principal.

## Verify/recover

Read current auth subject, selected session, server mode, target readiness and activity. If root or mode changes reconcile the displayed target; never reuse an old approval or silently pick a new root. If mobile navigation hides a control check the relevant authenticated route/screen and feature prerequisites rather than promising layout parity. Example: opening /workspace is safe navigation; running a terminal command is a separate guarded action.


## Evidence at source baseline

Code:
- `ui/src/app/App.tsx`
- `ui/src/app/session-storage.ts:viewFromPathname`
- `ui/src/app/components/chat-session-screen.tsx:ChatSessionScreen`
- `ui/src/app/components/workspace-session-screen.tsx:WorkspaceSessionScreen`
- `ui/src/features/workspace/workspace-editor-pane.tsx`
- `ui/src/features/desktop/desktop-approvals-panel.tsx`
- `ui/package.json`
- `server/http/routes.py`

Regression tests (source references, not an execution claim):
- `ui/src/app/__tests__/mobile-navigation-panel.test.tsx`
- `ui/src/app/__tests__/workspace-ide-root-invalidation.test.tsx`
- `ui/src/app/__tests__/computer-activity-panel.test.tsx`
- `tests/ui_api/test_desktop_mode.py`

Limitations:
- Pinned web source is React/Vite; no standalone Electron build/package found in this main tree.
- Responsive browser tests are not device acceptance; native Android is a separate repository.
- UI visibility, mode, target readiness and authorization do not imply command capability.
