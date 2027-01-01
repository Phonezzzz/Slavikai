"""Read-only, model-initiated access to the already maintained #693 catalog."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from llm.capability_catalog import (
    MAX_DOC_BYTES,
    CapabilityCatalogError,
    CapabilityEntry,
    load_catalog_cached,
    select_capabilities,
)
from shared.models import ToolRequest, ToolResult

MAX_LOOKUP_CHARS = 5000
MAX_LOOKUP_QUERY_CHARS = 256


class CapabilityLookupTool:
    """Page a catalog reference for an already published tool mid-task.

    The catalog root comes from the trusted Python composition root and the
    exact published model-batch snapshot arrives server-only on the request
    (``published_tool_names``, set by core/tool_loop dispatch from its
    ``allowed_tool_names``); neither is supplied by a model. Without that
    exact snapshot the lookup refuses instead of falling back to a general
    registry listing. A document is
    served only when it names no related tools (general reference) or at
    least one related tool is in the current published snapshot; an exact
    id whose related tools are all unpublished is refused honestly instead
    of describing a tool this run cannot call. No model-selected
    filesystem path, installation, execution, permission mutation or
    claim of current tool availability beyond that snapshot check.
    """

    def __init__(self, *, catalog_root: Path | None = None) -> None:
        self._catalog_root = catalog_root

    @staticmethod
    def _snapshot_sha256(published: frozenset[str]) -> str:
        return hashlib.sha256("\n".join(sorted(published)).encode()).hexdigest()

    @staticmethod
    def _allowed(entry: CapabilityEntry, published: frozenset[str]) -> bool:
        return not entry.related_tools or bool(set(entry.related_tools) & published)

    def handle(self, request: ToolRequest) -> ToolResult:
        args = request.args
        if set(args) - {
            "query",
            "offset",
            "max_chars",
            "expected_sha256",
            "expected_snapshot_sha256",
        }:
            return ToolResult.failure("Unknown capability lookup argument.")
        query = args.get("query")
        offset = args.get("offset", 0)
        limit = args.get("max_chars", MAX_LOOKUP_CHARS)
        expected = args.get("expected_sha256")
        expected_snapshot = args.get("expected_snapshot_sha256")
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > MAX_LOOKUP_QUERY_CHARS
            or type(offset) is not int
            or offset < 0
            or type(limit) is not int
            or not 1 <= limit <= MAX_LOOKUP_CHARS
        ):
            return ToolResult.failure("Invalid bounded capability lookup.")
        query = query.strip()
        for value in (expected, expected_snapshot):
            if value is not None and (
                not isinstance(value, str)
                or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)
            ):
                return ToolResult.failure("Invalid expected SHA256.")
        published = request.published_tool_names
        if published is None or "capability_lookup" not in published:
            # No exact current model-batch snapshot proven: fail closed
            # rather than serving documentation from a general catalog.
            return ToolResult.failure(
                "No exact published tool snapshot for this batch; capability lookup refused.",
                data={"state": "no_snapshot"},
            )
        snapshot_sha256 = self._snapshot_sha256(published)
        if expected_snapshot is not None and expected_snapshot != snapshot_sha256:
            return ToolResult.failure(
                "Published tool snapshot changed; look it up again from offset zero.",
                data={"state": "snapshot_changed"},
                meta={"reason_code": "capability_snapshot_changed"},
            )
        try:
            catalog = load_catalog_cached(self._catalog_root)
            exact = catalog.by_id.get(query)
            if offset and (exact is None or expected is None or expected_snapshot is None):
                return ToolResult.failure(
                    "Continue using the exact capability_id, next_offset, "
                    "expected_sha256 and expected_snapshot_sha256."
                )
            if exact is not None and not self._allowed(exact, published):
                return ToolResult.failure(
                    "That capability's tools are not published in this run; "
                    "its reference is not served and no tool is granted.",
                    data={
                        "state": "not_published",
                        "capability_id": exact.id,
                        "related_tools": list(exact.related_tools),
                    },
                )
            if exact is not None:
                # An exact continuation must not silently switch to a related document.
                catalog = replace(catalog, entries=(exact,))
            else:
                # Discovery never surfaces documentation for unpublished tools.
                catalog = replace(
                    catalog,
                    entries=tuple(
                        entry for entry in catalog.entries if self._allowed(entry, published)
                    ),
                )
            selection = select_capabilities(
                query,
                catalog=catalog,
                available_tools=published,
                max_docs=1,
                max_chars=MAX_DOC_BYTES + 2048,
            )
        except (CapabilityCatalogError, OSError):
            return ToolResult.failure(
                "Capability catalog unavailable or invalid.",
                data={"state": "error"},
            )
        if not selection.documents:
            return ToolResult.failure(
                "No current matching capability reference. Refine the query or check availability.",
                data={"state": selection.state, "excluded_stale": list(selection.excluded_stale)},
            )
        document = selection.documents[0]
        if expected is not None and document.sha256 != expected:
            return ToolResult.failure(
                "Capability reference changed; look it up again from offset zero.",
                meta={"reason_code": "capability_version_changed"},
            )
        if offset > len(document.text):
            return ToolResult.failure("Capability reference offset outside document.")
        end = min(offset + limit, len(document.text))
        return ToolResult.success(
            {
                "capability_id": document.entry.id,
                "sha256": document.sha256,
                "snapshot_sha256": snapshot_sha256,
                "inspected_main": selection.inspected_main,
                "authority": "reference_only",
                "availability": (
                    "Check the actual published tool list and runtime policy; no grant."
                ),
                "related_tools": list(document.entry.related_tools),
                "published_related_tools": [
                    tool for tool in document.entry.related_tools if tool in published
                ],
                "offset": offset,
                "next_offset": end if end < len(document.text) else None,
                "text": document.text[offset:end],
            }
        )
