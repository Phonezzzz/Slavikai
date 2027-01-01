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


PUBLISHED = frozenset({"capability_lookup", "workspace_read"})


def _tool(tmp_path: Path) -> CapabilityLookupTool:
    return CapabilityLookupTool(catalog_root=_catalog_root(tmp_path))


def _request(args: dict, published=PUBLISHED) -> ToolRequest:
    return ToolRequest(name="capability_lookup", args=args, published_tool_names=published)


def test_exact_published_reference_is_bounded_and_paginates(tmp_path: Path) -> None:
    tool = _tool(tmp_path)
    first = tool.handle(_request({"query": "workspace-files", "max_chars": 500}))
    assert first.ok, first.error
    assert first.data["capability_id"] == "workspace-files"
    assert first.data["authority"] == "reference_only"
    assert first.data["published_related_tools"] == ["workspace_read"]
    assert len(first.data["text"]) == 500
    assert first.data["next_offset"] == 500

    second = tool.handle(
        _request(
            {
                "query": "workspace-files",
                "offset": 500,
                "max_chars": 500,
                "expected_sha256": first.data["sha256"],
                "expected_snapshot_sha256": first.data["snapshot_sha256"],
            }
        )
    )
    assert second.ok, second.error
    assert second.data["offset"] == 500
    assert second.data["text"] != first.data["text"]


def test_unpublished_exact_id_is_refused_honestly(tmp_path: Path) -> None:
    result = _tool(tmp_path).handle(_request({"query": "desktop-browser"}))
    assert not result.ok
    assert result.data["state"] == "not_published"
    assert "text" not in result.data


def test_discovery_never_surfaces_unpublished_capability(tmp_path: Path) -> None:
    result = _tool(tmp_path).handle(_request({"query": "desktop browser"}))
    assert not result.ok or result.data["capability_id"] != "desktop-browser"


def test_unknown_id_and_bad_arguments_fail_closed(tmp_path: Path) -> None:
    tool = _tool(tmp_path)
    unknown = tool.handle(_request({"query": "no-such-id"}))
    assert not unknown.ok
    for args in (
        {"query": "workspace-files", "path": "/etc/passwd"},
        {"query": "workspace-files", "max_chars": 5001},
        {"query": "workspace-files", "offset": 10},
        {"query": ""},
    ):
        assert not tool.handle(_request(args)).ok


def test_missing_exact_snapshot_fails_closed(tmp_path: Path) -> None:
    tool = _tool(tmp_path)
    for published in (None, frozenset({"workspace_read"})):
        result = tool.handle(_request({"query": "workspace-files"}, published=published))
        assert not result.ok
        assert result.data["state"] == "no_snapshot"
        assert "text" not in result.data


def test_changed_snapshot_between_pages_is_refused(tmp_path: Path) -> None:
    tool = _tool(tmp_path)
    first = tool.handle(_request({"query": "workspace-files", "max_chars": 500}))
    assert first.ok, first.error
    changed = frozenset({"capability_lookup", "workspace_read", "desktop_browser"})
    second = tool.handle(
        _request(
            {
                "query": "workspace-files",
                "offset": 500,
                "max_chars": 500,
                "expected_sha256": first.data["sha256"],
                "expected_snapshot_sha256": first.data["snapshot_sha256"],
            },
            published=changed,
        )
    )
    assert not second.ok
    assert second.data["state"] == "snapshot_changed"


def test_metadata_declares_read_only_bounded_schema() -> None:
    metadata = TOOL_METADATA["capability_lookup"]
    assert metadata.capability == "read"
    properties = metadata.parameters_schema["properties"]
    assert properties["max_chars"]["maximum"] == 5000
    assert metadata.parameters_schema["additionalProperties"] is False


def _loop_result(root: Path, published_names: list[str], query: str):
    """Synthetic Agent loop: registry holds every toy tool, but only
    ``published_names`` are in the model-batch snapshot passed to the loop."""
    from core.tool_gateway import ToolGateway
    from core.tool_loop import AgentToolLoop
    from llm.types import LLMResult, ToolCall
    from shared.models import LLMMessage, ToolResult
    from tools.tool_registry import ToolRegistry

    class Brain:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages, config=None, tools=None):
            del config, tools
            self.calls += 1
            if self.calls == 1:
                return LLMResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id="lookup-1",
                            name="capability_lookup",
                            arguments={"query": query},
                        )
                    ],
                )
            return LLMResult(text="done")

    registry = ToolRegistry()
    lookup = CapabilityLookupTool(catalog_root=root)
    registry.register("capability_lookup", lookup.handle, capability="read")
    for name in ("workspace_read", "desktop_browser"):
        registry.register(name, lambda _r: ToolResult.success({}), capability="read")
    registry.set_execution_policy(mode="auto")
    specs = [s for s in registry.list_tool_specs() if s.name in published_names]
    return AgentToolLoop(max_iterations=3).run(
        brain=Brain(),  # type: ignore[arg-type]
        gateway=ToolGateway(registry),
        messages=[LLMMessage(role="user", content="synthetic")],
        tools=specs,
    )


def test_loop_uses_published_batch_not_registry_listing(tmp_path: Path) -> None:
    # desktop_browser is registered but NOT published in this batch:
    # its reference must be refused despite the unscoped registry.
    root = _catalog_root(tmp_path)
    result = _loop_result(root, ["capability_lookup", "workspace_read"], "desktop-browser")
    tool_result = result.tool_calls[0].result
    assert not tool_result.ok
    assert tool_result.data["state"] == "not_published"

    # Same registry, batch that does publish desktop_browser: served.
    result = _loop_result(root, ["capability_lookup", "desktop_browser"], "desktop-browser")
    tool_result = result.tool_calls[0].result
    assert tool_result.ok, tool_result.error
    assert tool_result.data["published_related_tools"] == ["desktop_browser"]
