---
id: image-generation
title: "Image generation (xAI)"
summary: "Request image generation via configured xAI API and return first response image as base64 or URL."
read_when: ["User asks to synthesize an image", "Need to determine whether actual generated image bytes are available"]
related_tools: ["image_generate"]
dependencies: ["xAI image API", "authorized xAI purpose=image key", "network access", "enabled exec policy"]
related_docs: ["docs/agent/capabilities/image-metadata.md", "docs/agent/capabilities/artifact-delivery.md", "docs/architecture/decisions/ADR-0007-owner-provider-credential-delegation.md"]
---

# Image generation (xAI)

## Selection and steps
This is a provider call, not local drawing or browser automation. Example arguments: `{"prompt":"A small green ceramic cup on a white table","size":"512x512","n":1,"response_format":"b64_json"}`. Default width/height 1024, each dimension 1..2048, default model `grok-imagine-image`; optional aspect_ratio/model. The handler forwards POST JSON to the configured xAI image endpoint (default https://api.x.ai/v1/images/generations). Output is base64 or URL of first item only.

## Constraints and recovery
Use only when tool publication, mode and approval permit network/external spend. Agent's bounded provider key is resolved per call; don't ask for or reveal the key, switch endpoints, or refill it via an env fallback. Upstream charges/quota may apply; no current rates or provider readiness established. Missing key/permission, invalid size or prompt, failed network, invalid shape or missing first item are refusals/failures. Confirm configuration or report the exact failure rather than retrying a potentially billable call blindly.

## Verify and deliver
Decode authorized base64 and validate actual format/dimensions using permitted local tools if needed; URL is merely returned by upstream, not proof of safe/retrievable content. Separate actual file creation/publication from returned data; do not claim a download was created by this tool. Browser generation sites would be separate authorized tool/credential surfaces, not an automatic fallback.

## Evidence

Code:
- `tools/image_generate_tool.py:ImageGenerateTool.handle`
- `tools/image_generate_tool.py:_resolve_size`
- `tools/tool_descriptors.py:TOOL_METADATA`
- `core/agent.py:_register_tools`
- `tools/provider_key.py:resolve_tool_api_key`
- `tools/http_client.py:HttpConfig`

Existing tests (source inspected; not executed here):
- `tests/test_image_tools.py:test_image_generate_returns_base64`
- `tests/test_image_tools.py:test_image_generate_requires_api_key`

- `config/tools_config.py:ToolsConfig`
- `core/agent.py:update_tools_enabled`
- `ui/src/app/session-security.ts:SESSION_TOOL_KEYS`

## Limitations

- n accepts 1–10 but handler returns only data[0]; do not promise a gallery.
- Default HTTP cap 500000 bytes; real large result support unverified.
- PNG is declared for base64 without decoding/verifying its bytes; width/height metadata are requested values, not measured output.
- No first-class image artifact materialization or image-edit endpoint established.
- Persistent/UI configuration uses legacy img key, while actual registry enable/disable uses image_analyze/image_generate; normal toggle alone does not establish exposure.
