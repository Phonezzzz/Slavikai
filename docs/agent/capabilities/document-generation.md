---
id: document-generation
title: "Text document preparation and rich document gaps"
summary: "Generate plain text or named text artifacts; rich Office/PDF document generation is not a first-class tool."
read_when: ["User requests PDF, DOCX, XLSX, PPTX, report or downloadable documents", "Need to choose a reliable output format and verify actual file bytes"]
related_tools: ["workspace_create", "workspace_write", "workspace_run", "workspace_read"]
dependencies: ["text generation / named text artifacts", "optional authorized workspace execution and separately verified tooling"]
related_docs: ["docs/agent/capabilities/chat-attachments.md", "docs/agent/capabilities/artifact-delivery.md"]
---

# Text document preparation and rich document gaps

## Choose and verify
Prefer Markdown/TXT for reports, CSV for simple tabular data, HTML for self-contained text markup, or JSON for machine-readable output where suitable. Named text fences can become downloadable artifacts; do not label a text fence DOCX/PDF/XLSX/PPTX. Explain the format difference when the user explicitly requires a rich document.

If a qualified runtime and authorized workspace execution path actually has a compatible converter/library, a separate workflow could generate real bytes, but foundational source dependencies do not prove any such package installed. Check availability without network/spend, use existing approved tools, and verify signature, content and rendering before claiming result. Installation, provider service or browser uploads are different effects and need their own policy/approval. Browser can interact with an authorized online editor only under browser capability constraints; it is not an implicit document API or a guarantee of document output.

For unsupported binary input use an authorized extracted text sample or verified existing parser, not the binary-note attachment. If delivery is unavailable, provide the truthful text alternative and identify what is missing.

## Evidence

Code:
- `tools/tool_descriptors.py:TOOL_METADATA`
- `server/http/routes.py:register_routes`
- `requirements.in`
- `server/http/common/ui_artifacts.py:_ARTIFACT_FILE_EXTENSIONS`
- `ui/src/features/composer/attachment-utils.ts:readComposerAttachmentFromFile`
- `server/http/common/workspace_runtime.py:_read_workspace_file_bytes`

Existing tests (source inspected; not executed here):
- `tests/ui_api/test_auth_and_session.py:test_ui_chat_send_named_files_create_file_artifacts_and_canvas`
- `tests/test_download_filename_contract.py`

## Limitations

- No pinned python-docx, openpyxl, reportlab, python-pptx or declared LibreOffice/Pandoc dependency in requirements.in. System packages unknown.
- No dedicated PDF/Office input extraction, render, QA or conversion route.
- An extension, text fence or attachment card does not prove binary file validity.
- No native music/video generation or continuous audiovisual processing established.
