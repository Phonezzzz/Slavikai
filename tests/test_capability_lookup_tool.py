"""Synthetic next-call tests for the published capability_lookup tool.

No network, no real accounts: a temporary catalog root with two documents,
one whose related tool is published and one whose is not.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared.models import ToolRequest
from tools.capability_lookup_tool import CapabilityLookupTool
from tools.tool_descriptors import TOOL_METADATA


def _catalog_root(tmp_path: Path) -> Path:
    docs = tmp_path / "capabilities"
    docs.mkdir(parents=True)
    (docs / "workspace-files.md").write_text(
        "---\nid: workspace-files\n---\n\n# Workspace files\n\n" + "Read in bounded parts. " * 400,
        encoding="utf-8",
    )
    (docs / "desktop-browser.md").write_text(
        "---\nid: desktop-browser\n---\n\n# Desktop browser\n\nBrowser reference.\n",
        encoding="utf-8",
    )
    inventory = {
        "schema_version": 1,
        "inspected_main": "synthetic",
        "capabilities": [
            {
                "id": "workspace-files",
                "title": "Workspace files",
                "summary": "Read workspace files in bounded parts.",
                "read_when": ["reading a workspace file"],
                "dependencies": [],
                "related_tools": ["workspace_read"],
                "domain": "workspace",
                "doc": "docs/agent/capabilities/workspace-files.md",
                "evidence": {"code": [], "tests": []},
            },
            {
                "id": "desktop-browser",
                "title": "Desktop browser",
                "summary": "Drive the desktop browser.",
                "read_when": ["browsing on the desktop"],
                "dependencies": [],
                "related_tools": ["desktop_browser"],
                "domain": "desktop",
                "doc": "docs/agent/capabilities/desktop-browser.md",
                "evidence": {"code": [], "tests": []},
            },
        ],
        "skill_document_map": {},
        "source_fingerprints_sha256": {},
    }
    (tmp_path / "inventory.json").write_text(json.dumps(inventory), encoding="utf-8")
    return tmp_path


def _tool(tmp_path: Path) -> CapabilityLookupTool:
    return CapabilityLookupTool(
        catalog_root=_catalog_root(tmp_path),
        published_tools=lambda: frozenset({"capability_lookup", "workspace_read"}),
    )


def test_exact_published_reference_is_bounded_and_paginates(tmp_path: Path) -> None:
    tool = _tool(tmp_path)
    first = tool.handle(
        ToolRequest(name="capability_lookup", args={"query": "workspace-files", "max_chars": 500})
    )
    assert first.ok, first.error
    assert first.data["capability_id"] == "workspace-files"
    assert first.data["authority"] == "reference_only"
    assert first.data["published_related_tools"] == ["workspace_read"]
    assert len(first.data["text"]) == 500
    assert first.data["next_offset"] == 500

    second = tool.handle(
        ToolRequest(
            name="capability_lookup",
            args={
                "query": "workspace-files",
                "offset": 500,
                "max_chars": 500,
                "expected_sha256": first.data["sha256"],
            },
        )
    )
    assert second.ok, second.error
    assert second.data["offset"] == 500
    assert second.data["text"] != first.data["text"]


def test_unpublished_exact_id_is_refused_honestly(tmp_path: Path) -> None:
    result = _tool(tmp_path).handle(
        ToolRequest(name="capability_lookup", args={"query": "desktop-browser"})
    )
    assert not result.ok
    assert result.data["state"] == "not_published"
    assert "text" not in result.data


def test_discovery_never_surfaces_unpublished_capability(tmp_path: Path) -> None:
    result = _tool(tmp_path).handle(
        ToolRequest(name="capability_lookup", args={"query": "desktop browser"})
    )
    assert not result.ok or result.data["capability_id"] != "desktop-browser"


def test_unknown_id_and_bad_arguments_fail_closed(tmp_path: Path) -> None:
    tool = _tool(tmp_path)
    unknown = tool.handle(ToolRequest(name="capability_lookup", args={"query": "no-such-id"}))
    assert not unknown.ok
    for args in (
        {"query": "workspace-files", "path": "/etc/passwd"},
        {"query": "workspace-files", "max_chars": 5001},
        {"query": "workspace-files", "offset": 10},
        {"query": ""},
    ):
        assert not tool.handle(ToolRequest(name="capability_lookup", args=args)).ok


def test_unwired_snapshot_fails_closed(tmp_path: Path) -> None:
    tool = CapabilityLookupTool(catalog_root=_catalog_root(tmp_path))
    result = tool.handle(ToolRequest(name="capability_lookup", args={"query": "workspace-files"}))
    assert not result.ok
    assert result.data["state"] == "error"


def test_metadata_declares_read_only_bounded_schema() -> None:
    metadata = TOOL_METADATA["capability_lookup"]
    assert metadata.capability == "read"
    properties = metadata.parameters_schema["properties"]
    assert properties["max_chars"]["maximum"] == 5000
    assert metadata.parameters_schema["additionalProperties"] is False
