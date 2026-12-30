"""Model-facing result projection; execution receipts remain unchanged."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from llm.context_wiring import adapter_fixed_chars
from llm.prompt_budget import message_chars, tool_schemas_chars
from llm.types import ModelConfig, ToolSpec
from shared.models import JSONValue, LLMMessage, ToolResult


def _fit_prefix(build: Callable[[int], str], length: int, limit: int) -> str | None:
    """Return the largest nonempty valid page under an encoded character cap."""
    lo, hi = 0, min(length, limit)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(build(mid)) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return build(lo) if lo else None


def project_tool_result(
    result: ToolResult,
    *,
    budget_chars: int | None = None,
    tool_name: str | None = None,
    remaining_chars: int | None = None,
) -> str:
    """Bound model-visible JSON, not the underlying execution receipt.

    Use a budget fraction when known, and an unconditional ceiling otherwise.
    This is not a context-admission proof; the route transform remains
    responsible for the complete provider payload. Generic oversized data is
    explicitly incomplete; do not make a truncated preview look like a page
    with a valid continuation cursor or authorize repeating a mutation.
    """
    limit = min(8000, max(512, budget_chars // 5)) if budget_chars else 8000
    if remaining_chars is not None:
        limit = min(limit, max(512, remaining_chars))
    payload: dict[str, JSONValue] = {
        "trust": "untrusted_observation",
        "ok": result.ok,
        "data": result.data,
        "error": result.error,
        "meta": result.meta,
    }

    def encode(value: dict[str, JSONValue]) -> str:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        try:
            encoded.encode("utf-8")
        except UnicodeEncodeError:
            # Defensive for a misbehaving tool returning lone surrogates.
            return json.dumps(value, ensure_ascii=True, sort_keys=True)
        return encoded

    raw = encode(payload)
    # A real versioned read can be further paged at projection time
    # (e.g. control bytes expand on JSON encoding). Offset is recomputed
    # only from exactly the UTF-8 bytes visible to the model.
    data = result.data
    output = data.get("output")
    offset = data.get("offset")
    page_bytes = data.get("bytes_read")
    size = data.get("file_size_bytes")
    version = data.get("version")
    matches = data.get("matches")
    read_cap_needed = (
        tool_name == "workspace_read" and type(page_bytes) is int and page_bytes > 4096
    )
    search_cap_needed = (
        tool_name == "workspace_search" and isinstance(matches, list) and len(matches) > 20
    )
    if len(raw) <= limit and not read_cap_needed and not search_cap_needed:
        return raw
    output_bytes = b""
    if tool_name == "workspace_read" and isinstance(output, str):
        try:
            output_bytes = output.encode("utf-8")
        except UnicodeEncodeError:
            pass  # Invalid page structure falls back to incomplete generic preview.
    if (
        tool_name == "workspace_read"
        and result.ok
        and isinstance(output, str)
        and type(offset) is int
        and type(size) is int
        and type(page_bytes) is int
        and 0 <= offset <= size
        and page_bytes == len(output_bytes)
        and offset + page_bytes <= size
        and isinstance(version, str)
        and len(version) == 64
        and all(c in "0123456789abcdef" for c in version)
    ):

        def page_view(chars: int) -> str:
            prefix = output[:chars]
            delivered = len(prefix.encode("utf-8"))
            end = offset + delivered
            page: dict[str, JSONValue] = {
                **data,
                "output": prefix,
                "bytes_read": delivered,
                "truncated": end < size,
                "next_offset": end if end < size else None,
            }
            return encode(
                {
                    **payload,
                    "data": page,
                    "projection": {
                        "truncated": True,
                        "original_chars": len(raw),
                        "kind": "versioned_page",
                    },
                }
            )

        page_chars = len(output_bytes[:4096].decode("utf-8", errors="ignore"))
        page = _fit_prefix(page_view, page_chars, limit)
        # Avoid a non-progressing cursor (for an exceptionally small budget).
        if page is not None:
            return page
    if tool_name == "workspace_search" and result.ok and isinstance(matches, list):
        raw_reasons = data.get("truncated_reasons")
        reasons = raw_reasons if isinstance(raw_reasons, list) else []

        def match_view(count: int) -> str:
            page: dict[str, JSONValue] = {
                **data,
                "matches": matches[:count],
                "truncated": True,
                "model_omitted_matches": len(matches) - count,
                "truncated_reasons": [
                    *reasons,
                    "model_projection",
                ],
            }
            return encode(
                {
                    **payload,
                    "data": page,
                    "projection": {
                        "truncated": True,
                        "original_chars": len(raw),
                        "kind": "search_matches",
                    },
                }
            )

        match_page = _fit_prefix(match_view, min(20, len(matches)), limit)
        if match_page is not None:
            return match_page
    if tool_name == "workspace_list" and result.ok:
        # A backend cursor belongs to the complete returned directory page.
        # Passing it after hiding entries would make the model skip unseen
        # files. Even nested cursors are omitted from this shallow preview.
        tree_meta = data.get("tree_meta")
        page_limit = tree_meta.get("max_children_per_dir") if isinstance(tree_meta, dict) else None
        retry_limit = max(1, min(20, page_limit // 2)) if type(page_limit) is int else 10
        list_preview: dict[str, JSONValue] = {
            "trust": "untrusted_observation",
            "ok": result.ok,
            "data": {
                "tree": [],
                "truncated": True,
                "next_cursor": None,
                "retry_limit": retry_limit,
                "cursor_available": False,
            },
            "projection": {
                "kind": "list_page_omitted",
                "truncated": True,
                "original_chars": len(raw),
                "guidance": (
                    "Incomplete directory page, not EOF. Retry the same path and same input cursor "
                    "with lower limit and recursive=false. Do not advance to an unseen cursor."
                ),
            },
        }
        summary: list[JSONValue] = []
        tree = data.get("tree")
        if isinstance(tree, list):
            for node in tree:
                if isinstance(node, dict):
                    item = {
                        key: node[key]
                        for key in ("name", "path", "type")
                        if isinstance(node.get(key), str)
                    }
                    if item:
                        summary.append(item)

        preview_data = list_preview["data"]
        assert isinstance(preview_data, dict)

        def list_view(count: int) -> str:
            return encode({**list_preview, "data": {**preview_data, "tree": summary[:count]}})

        # Only a superficial list of names/paths may be visible here, never
        # the backend cursor. The explicit retry contract applies to all of it.
        return _fit_prefix(list_view, len(summary), limit) or encode(list_preview)
    reference_text = data.get("text")
    if (
        tool_name == "capability_lookup"
        and result.ok
        and isinstance(reference_text, str)
        and type(offset) is int
        and offset >= 0
        and isinstance(data.get("capability_id"), str)
        and isinstance(data.get("sha256"), str)
    ):

        def reference_view(chars: int) -> str:
            prefix = reference_text[:chars]
            page: dict[str, JSONValue] = {
                **data,
                "text": prefix,
                "next_offset": offset + chars
                if chars < len(reference_text)
                else data.get("next_offset"),
            }
            return encode(
                {
                    **payload,
                    "data": page,
                    "projection": {
                        "truncated": True,
                        "original_chars": len(raw),
                        "kind": "reference_page",
                    },
                }
            )

        reference = _fit_prefix(reference_view, len(reference_text), limit)
        if reference is not None:
            return reference
    clipped: dict[str, JSONValue] = {
        "trust": "untrusted_observation",
        "ok": result.ok,
        "data": {},
        "error": None,
        "meta": None,
        "projection": {
            "truncated": True,
            "original_chars": len(raw),
            "guidance": (
                "Incomplete model preview. Use narrower read-only retrieval "
                "or existing process log offsets. Do not repeat effects."
            ),
        },
    }
    # Expose stable retrieval identifiers separately from the opaque
    # preview; never advance a cursor past bytes the model did not see.
    references: dict[str, JSONValue] = {}
    for key in (
        "process_id",
        "stream",
        "path",
        "version",
        "offset",
        "state",
        "capability_id",
        "sha256",
        "exit_code",
        "publication",
        "result_id",
        "operation_id",
        "artifact_id",
    ):
        value = result.data.get(key)
        if isinstance(value, (str, int)) and len(encode({key: value})) <= limit // 12:
            references[key] = value
    capture = result.data.get("capture")
    if isinstance(capture, dict):
        capture_ref: dict[str, JSONValue] = {}
        for key in ("result_id", "operation_id", "tool_attempt_id"):
            value = capture.get(key)
            if isinstance(value, str) and len(encode({key: value})) <= limit // 8:
                capture_ref[key] = value
        if capture_ref:
            references["capture"] = capture_ref
    if references and len(encode(references)) <= limit // 3:
        clipped["reference"] = references
    if result.error is not None and len(encode({"error": result.error})) <= limit // 8:
        clipped["error"] = result.error
    if result.meta is not None:
        if len(encode({"meta": result.meta})) <= limit // 4:
            clipped["meta"] = result.meta
        else:
            # Important outcome flags are not interchangeable with stdout.
            # Preserve a bounded subset, with explicit omission of other meta.
            flags: dict[str, JSONValue] = {}
            for key in (
                "execution_started",
                "execution_review_required",
                "reason_code",
                "policy_reason",
                "publication",
                "cleanup_warning",
            ):
                value = result.meta.get(key)
                if (
                    key in result.meta
                    and (value is None or isinstance(value, (bool, int, str)))
                    and len(encode({key: value})) <= limit // 8
                ):
                    flags[key] = value
            if len(encode(flags)) <= limit // 3:
                clipped["meta"] = flags
            clipped["meta_truncated"] = True

    # Preview is intentionally not an authoritative structured result.
    def preview_view(chars: int) -> str:
        return encode({**clipped, "data": {"preview": raw[:chars]}})

    projected = _fit_prefix(preview_view, len(raw), limit)
    if projected is not None:
        return projected
    if len(encode(clipped)) <= limit:
        return encode(clipped)
    return encode(
        {
            "trust": "untrusted_observation",
            "ok": result.ok,
            "projection": {
                "truncated": True,
                "original_chars": len(raw),
                "guidance": "Incomplete result; do not repeat effects.",
            },
        }
    )


def project_result_for_generation(
    result: ToolResult,
    *,
    history: Sequence[LLMMessage],
    tools: Sequence[ToolSpec] | None,
    config: ModelConfig | None,
    tool_name: str | None = None,
    budget_chars: int | None = None,
) -> str:
    """Limit a new result by the known route's remaining protected headroom.

    Count all user/system messages, the latest assistant+tool batch, existing
    adapter fixed prompt and published schemas. For uncompactable Responses
    histories, count all history plus items. This is a conservative inner
    result-size estimate, not the actual provider payload admission check.
    A minimum 512-char projection stays informative; K-9 must still fail
    closed if even that cannot fit. Unknown route budget stays unknown.
    """
    budget = budget_chars or (config.input_budget_chars if config is not None else None)
    if budget is None:
        return project_tool_result(result, tool_name=tool_name)
    last_assistant = next(
        (i for i in range(len(history) - 1, -1, -1) if history[i].role == "assistant"),
        len(history),
    )
    native_responses = any(message.responses_items for message in history)
    protected_chars = sum(
        message_chars(message)
        + (
            len(json.dumps(message.responses_items, ensure_ascii=False))
            if message.responses_items
            else 0
        )
        for i, message in enumerate(history)
        if native_responses or message.role in {"system", "user"} or i >= last_assistant
    )
    remaining = budget - (
        adapter_fixed_chars(config) + tool_schemas_chars(tools) + protected_chars + 256
    )
    return project_tool_result(
        result,
        budget_chars=budget,
        remaining_chars=remaining,
        tool_name=tool_name,
    )
