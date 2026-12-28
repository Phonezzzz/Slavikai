---
id: image-metadata
title: "Image metadata inspection"
summary: "Read dimensions, mode and format from image bytes; not semantic vision."
read_when: ["User asks about dimensions, format or image readability", "Need to validate image bytes before further processing"]
related_tools: ["image_analyze"]
dependencies: ["Pillow", "principal sandbox root or raw base64", "enabled registry policy"]
related_docs: ["docs/agent/capabilities/chat-attachments.md"]
---

# Image metadata inspection

## Selection and steps
Use only if the question is metadata. Supply either `{"path":"sample.png"}` relative to the configured tool sandbox or raw base64 bytes `{"base64":"..."}`. Base64 has precedence when both are present. Do not pass an arbitrary host path or the entire `data:image/...;base64,` prefix.

Successful result contains width, height, mode and format; meta.source is base64 or file. Example: ask to check a synthetic PNG's resolution, then report those observed fields, not that the image was visually understood.

## Constraints and recovery
No external provider/key is needed. The read is sandbox-normalized; outside/absolute paths and invalid bytes fail. If unavailable, check actual exposed tools; do not silently disable safe mode. If invalid base64, remove only the known data URL prefix and validate the supplied bytes. If PIL cannot open, obtain a valid input rather than hallucinating visual content. For semantic interpretation be explicit about the unsupported path.

## Evidence

Code:
- `tools/image_analyze_tool.py:ImageAnalyzeTool.handle`
- `tools/tool_descriptors.py:TOOL_METADATA`
- `core/agent.py:DEFAULT_TOOLS`
- `core/agent.py:_register_tools`
- `shared/sandbox.py:normalize_sandbox_path`

Existing tests (source inspected; not executed here):
- `tests/test_image_tools.py:test_image_analyze_valid_base64`
- `tests/test_image_tools.py:test_image_analyze_rejects_outside_sandbox`
- `tests/test_image_tools.py:test_image_analyze_allows_sandbox_png`

- `config/tools_config.py:ToolsConfig`
- `core/agent.py:update_tools_enabled`
- `ui/src/app/session-security.ts:SESSION_TOOL_KEYS`

## Limitations

- No scene description, OCR, object detection, semantic reasoning or provider vision call.
- No native conversion from a chat attachment data URL to a semantic model image.
- Persistent/UI configuration uses legacy img key, while actual registry enable/disable uses image_analyze/image_generate; normal toggle alone does not establish exposure.
