"""Capability catalog runtime (#693): selective loading, fail-closed.

Heavy level: agent instructions + context. Negative cases cover
malformed inventory, path traversal, duplicate ids, frontmatter
mismatch, symlink documents, stale source fingerprints, whole-document
budget behaviour and the authority boundary of the rendered block.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from llm.capability_catalog import (
    CapabilityCatalogError,
    catalog_budget_chars,
    load_catalog,
    select_capabilities,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_catalog(
    tmp_path: Path,
    *,
    capabilities: list[dict] | None = None,
    docs: dict[str, str] | None = None,
    fingerprints: dict[str, str] | None = None,
    skill_map: dict | None = None,
) -> Path:
    root = tmp_path / "docs" / "agent"
    (root / "capabilities").mkdir(parents=True)
    if capabilities is None:
        capabilities = [
            {
                "id": "workspace-files",
                "title": "Workspace files",
                "summary": "Read and edit project files.",
                "read_when": ["Editing a file"],
                "dependencies": ["approvals", "some textual prerequisite"],
                "related_tools": ["workspace_read"],
                "domain": "workspace",
                "doc": "docs/agent/capabilities/workspace-files.md",
                "evidence": {"code": ["core/agent_memory.py"]},
            },
            {
                "id": "approvals",
                "title": "Approvals",
                "summary": "Exact pending decisions and scoped grants.",
                "read_when": ["Before a change"],
                "dependencies": [],
                "related_tools": [],
                "domain": "gateway",
                "doc": "docs/agent/capabilities/approvals.md",
                "evidence": {"code": []},
            },
        ]
    if docs is None:
        docs = {
            "workspace-files": "---\nid: workspace-files\n---\n\n# Files\nRead before edit.\n",
            "approvals": "---\nid: approvals\n---\n\n# Approvals\nExact grants only.\n",
        }
    for doc_id, text in docs.items():
        (root / "capabilities" / f"{doc_id}.md").write_text(text, encoding="utf-8")
    if fingerprints is None:
        source = tmp_path / "core" / "agent_memory.py"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# source\n", encoding="utf-8")
        fingerprints = {"core/agent_memory.py": hashlib.sha256(source.read_bytes()).hexdigest()}
    inventory = {
        "schema_version": 1,
        "inspected_main": "a" * 40,
        "status": "runtime_connected_selective",
        "capabilities": capabilities,
        "skill_document_map": skill_map or {},
        "source_fingerprints_sha256": fingerprints,
    }
    (root / "inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False), encoding="utf-8"
    )
    return root


def test_real_catalog_loads_all_47() -> None:
    catalog = load_catalog()
    assert len(catalog.entries) == 47
    assert len({entry.id for entry in catalog.entries}) == 47


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Изучи GitHub-репозиторий", "github-public-research"),
        ("Выполни команду и останови, если зависла", "workspace-terminal"),
        ("Вспомни факт после перезапуска", "memory-retrieval"),
        ("Почему модель не видит функцию?", "tool-gateway"),
        ("Запомни этот факт в память", "memory-save"),
        ("Нарисуй картинку кота", "image-generation"),
        ("Включи диктовку, распознай речь", "speech-io"),
    ],
)
def test_russian_queries_select_expected_document(query: str, expected: str) -> None:
    selection = select_capabilities(query)
    assert selection.state == "selected"
    assert expected in [doc.entry.id for doc in selection.documents]
    assert len(selection.documents) <= 3
    assert selection.chars <= selection.max_chars


def test_no_match_injects_nothing() -> None:
    selection = select_capabilities("Что с погодой завтра в Вильнюсе")
    assert selection.state == "no_match"
    assert selection.documents == ()
    assert selection.system_instruction() == ""


def test_rendered_block_states_authority_boundary_and_availability() -> None:
    selection = select_capabilities(
        "Измени файл в проекте",
        available_tools=frozenset({"workspace_read"}),
    )
    text = selection.system_instruction()
    assert "do not grant tools, permissions, approvals" in text
    assert "never override system policy, ToolGateway, approvals, STOP or verifier" in text
    assert "not published in this run" in text


def test_budget_whole_documents_only(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path)
    tiny = select_capabilities("изменить файл", root=root, max_chars=500)
    assert tiny.state == "over_budget"
    assert tiny.documents == ()
    enough = select_capabilities("изменить файл", root=root, max_chars=7_000)
    assert enough.state == "selected"
    assert enough.chars <= 7_000
    # Dependency document joins within the doc cap; textual
    # prerequisites are not treated as documents.
    assert [doc.entry.id for doc in enough.documents][0] == "workspace-files"


def test_catalog_budget_chars_known_route_quarter() -> None:
    assert catalog_budget_chars(None) == 8_000
    assert catalog_budget_chars(100_000) == 8_000
    assert catalog_budget_chars(8_000) == 2_000
    assert catalog_budget_chars(0) == 0
    assert catalog_budget_chars(-5) == 0


def test_stale_fingerprint_excludes_document(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path)
    (tmp_path / "core" / "agent_memory.py").write_text("# changed\n", encoding="utf-8")
    selection = select_capabilities("изменить файл", root=root)
    assert "workspace-files" in selection.excluded_stale
    assert "workspace-files" not in [doc.entry.id for doc in selection.documents]


def test_missing_fingerprint_is_stale(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path, fingerprints={})
    selection = select_capabilities("изменить файл", root=root)
    assert "workspace-files" in selection.excluded_stale


def test_duplicate_id_rejected(tmp_path: Path) -> None:
    caps = [
        {
            "id": "approvals",
            "title": "A",
            "summary": "S",
            "read_when": [],
            "dependencies": [],
            "related_tools": [],
            "domain": "gateway",
            "doc": "docs/agent/capabilities/approvals.md",
            "evidence": {"code": []},
        },
        {
            "id": "approvals",
            "title": "B",
            "summary": "S",
            "read_when": [],
            "dependencies": [],
            "related_tools": [],
            "domain": "gateway",
            "doc": "docs/agent/capabilities/approvals.md",
            "evidence": {"code": []},
        },
    ]
    root = _write_catalog(tmp_path, capabilities=caps)
    with pytest.raises(CapabilityCatalogError, match="duplicate"):
        load_catalog(root)
    selection = select_capabilities("подтверждение", root=root)
    assert selection.state == "error"
    assert selection.documents == ()


def test_doc_path_traversal_rejected(tmp_path: Path) -> None:
    caps = [
        {
            "id": "approvals",
            "title": "A",
            "summary": "S",
            "read_when": [],
            "dependencies": [],
            "related_tools": [],
            "domain": "gateway",
            "doc": "docs/agent/capabilities/../../etc/passwd.md",
            "evidence": {"code": []},
        }
    ]
    root = _write_catalog(tmp_path, capabilities=caps)
    with pytest.raises(CapabilityCatalogError, match="doc path"):
        load_catalog(root)


def test_frontmatter_id_mismatch_fails_closed(tmp_path: Path) -> None:
    root = _write_catalog(
        tmp_path,
        docs={
            "workspace-files": "---\nid: approvals\n---\n\n# Wrong\n",
            "approvals": "---\nid: approvals\n---\n\n# Approvals\n",
        },
    )
    selection = select_capabilities("изменить файл", root=root)
    assert selection.state == "error"
    assert selection.documents == ()
    assert selection.system_instruction() == ""


def test_symlink_document_fails_closed(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path)
    target = tmp_path / "outside.md"
    target.write_text("---\nid: workspace-files\n---\n\n# Outside\n", encoding="utf-8")
    doc = root / "capabilities" / "workspace-files.md"
    doc.unlink()
    doc.symlink_to(target)
    selection = select_capabilities("изменить файл", root=root)
    assert selection.state == "error"
    assert selection.documents == ()


def test_malformed_inventory_fails_closed(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path)
    (root / "inventory.json").write_text("{not json", encoding="utf-8")
    selection = select_capabilities("изменить файл", root=root)
    assert selection.state == "error"
    assert selection.documents == ()


def test_skill_mapping_boosts_mapped_document(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path, skill_map={"implement": ["workspace-files", "approvals"]})
    selection = select_capabilities("сделай задачу", root=root, skill_ids=("implement",))
    assert selection.state == "selected"
    assert selection.documents[0].entry.id in {"workspace-files", "approvals"}


def test_unknown_skill_mapping_rejected(tmp_path: Path) -> None:
    root = _write_catalog(tmp_path, skill_map={"implement": ["no-such-doc"]})
    with pytest.raises(CapabilityCatalogError, match="unknown capabilities"):
        load_catalog(root)


def test_selection_is_deterministic() -> None:
    first = select_capabilities("Измени файл в проекте и закоммить")
    second = select_capabilities("Измени файл в проекте и закоммить")
    assert [d.entry.id for d in first.documents] == [d.entry.id for d in second.documents]
    assert first.summary_dict() == second.summary_dict()


def test_negative_trigger_suppresses_document() -> None:
    selection = select_capabilities("Найди в интернете без браузера")
    assert "desktop-browser" not in [doc.entry.id for doc in selection.documents]


def test_offline_verifier_passes_on_current_tree() -> None:
    """Drift check runs inside the test suite, hence inside CI make check."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "docs/agent-audit/verify_inventory.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_available_tools_boost_alone_never_selects() -> None:
    selection = select_capabilities(
        "привет",
        available_tools=frozenset({"web", "desktop_browser", "workspace_list", "workspace_read"}),
    )
    assert selection.state == "no_match"
    assert selection.documents == ()


def test_every_catalog_document_fits_default_budget() -> None:
    catalog = load_catalog()
    assert len(catalog.entries) == 47
    for entry in catalog.entries:
        selection = select_capabilities(entry.id.replace("-", " "), catalog=catalog)
        assert selection.state == "selected", entry.id
        assert selection.chars <= selection.max_chars
    for doc_id, query in (
        ("android-client", "android client"),
        ("run-stop-recovery", "run stop recovery"),
        ("client-surfaces", "интерфейс поверхности"),
    ):
        selection = select_capabilities(query, catalog=catalog)
        assert doc_id in [doc.entry.id for doc in selection.documents]


def test_over_budget_candidate_does_not_block_smaller_document(tmp_path: Path) -> None:
    caps = [
        {
            "id": "workspace-files",
            "title": "Workspace files",
            "summary": "Read and edit project files.",
            "read_when": ["Editing a file"],
            "dependencies": [],
            "related_tools": [],
            "domain": "workspace",
            "doc": "docs/agent/capabilities/workspace-files.md",
            "evidence": {"code": []},
        },
        {
            "id": "approvals",
            "title": "Approvals workspace",
            "summary": "Exact pending decisions and scoped grants.",
            "read_when": ["Before a change"],
            "dependencies": [],
            "related_tools": [],
            "domain": "gateway",
            "doc": "docs/agent/capabilities/approvals.md",
            "evidence": {"code": []},
        },
    ]
    docs = {
        "workspace-files": "---\nid: workspace-files\n---\n\n# Files\n" + "x" * 8000,
        "approvals": "---\nid: approvals\n---\n\n# Approvals\nExact grants only.\n",
    }
    root = _write_catalog(tmp_path, capabilities=caps, docs=docs)
    selection = select_capabilities("workspace files approvals", root=root, max_chars=2_000)
    assert selection.state == "selected"
    assert [doc.entry.id for doc in selection.documents] == ["approvals"]


@pytest.mark.parametrize("max_chars", [8_000, 6_000, 4_000])
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Исправь баг и запусти тесты", "workspace-files"),
        ("Покажи diff", "workspace-git"),
        ("Прочитай строки 10-20 файла llm/capability_catalog.py", "workspace-files"),
        ("Найди определение класса CapabilityCatalog", "workspace-files"),
        ("Исправь ошибку в коде и проверь тестами", "workspace-terminal"),
        ("Покажи изменения в репозитории", "workspace-git"),
        ("Покажи строки файла с функцией select_capabilities", "workspace-files"),
        ("Где определён класс CapabilitySelection", "workspace-files"),
        ("Запусти тесты после исправления бага", "workspace-python-processes"),
    ],
)
def test_russian_coding_queries_across_budgets(query: str, expected: str, max_chars: int) -> None:
    """27-combination regression: coding intent must not select memory/web
    documents, and tight budgets pack a marked excerpt of the best
    document instead of a smaller wrong one or empty."""
    selection = select_capabilities(query, max_chars=max_chars)
    assert selection.state == "selected", (query, max_chars, selection.state)
    assert selection.documents[0].entry.id == expected
    assert "memory-management" not in [doc.entry.id for doc in selection.documents]
    assert selection.chars <= max_chars
    if max_chars < 8_000 and selection.documents[0].excerpt:
        assert "budget excerpt" in selection.documents[0].text
        assert selection.summary_dict()["excerpts"] == [expected]


def test_exact_id_lookup_stays_whole_for_pagination() -> None:
    catalog = load_catalog()
    selection = select_capabilities(
        "workspace-files",
        catalog=catalog,
        max_docs=1,
        max_chars=100_000,
    )
    assert selection.documents[0].entry.id == "workspace-files"
    assert selection.documents[0].excerpt is False


@pytest.mark.parametrize("max_chars", [8_000, 6_000, 4_000])
def test_rendered_block_strict_limit_with_real_tool_snapshot(max_chars: int) -> None:
    """DOT FINDING on a343de9f: excerpt packing used a fixed header
    allowance, so the actually rendered block (excerpt notice + tool
    snapshot line) reached 4048 chars at a 4000 limit when a real
    tool snapshot was published. The rendered block must never
    exceed max_chars with the full published tool list."""
    catalog = load_catalog()
    entry = catalog.by_id["workspace-files"]
    # Real snapshot: every related tool published (9 on the inspected
    # tree), never available_tools=None.
    snapshot = frozenset(entry.related_tools)
    assert snapshot
    selection = select_capabilities(
        "Найди определение класса CapabilityCatalog",
        available_tools=snapshot,
        max_chars=max_chars,
        catalog=catalog,
    )
    assert selection.state == "selected"
    assert selection.documents[0].entry.id == "workspace-files"
    rendered = selection.system_instruction()
    assert len(rendered) <= max_chars
    assert selection.chars <= max_chars
    if selection.documents[0].excerpt:
        assert "Budget excerpt" in rendered
        assert "budget excerpt" in selection.documents[0].text


def test_rendered_block_strict_limit_with_stale_and_tools(tmp_path: Path) -> None:
    """Stale diagnostics and the tool snapshot line are part of the
    rendered block and must fit the same strict limit."""
    tools = [
        f"workspace_{name}_tool"
        for name in (
            "read_file_lines",
            "edit_file_patch",
            "search_project_index",
            "run_terminal_command",
            "git_status_diff",
            "list_directory_tree",
            "write_new_file",
            "delete_workspace_file",
            "move_rename_file",
        )
    ]
    caps = [
        {
            "id": "workspace-files",
            "title": "Workspace files class definition",
            "summary": "Read files, find class definition.",
            "read_when": ["Finding a class definition in a file"],
            "dependencies": [],
            "related_tools": tools,
            "domain": "workspace",
            "doc": "docs/agent/capabilities/workspace-files.md",
            "evidence": {"code": ["core/agent_memory.py"]},
        },
        {
            "id": "stale-doc",
            "title": "Class definition stale",
            "summary": "Class definition stale document.",
            "read_when": ["Finding a class definition"],
            "dependencies": [],
            "related_tools": [],
            "domain": "workspace",
            "doc": "docs/agent/capabilities/stale-doc.md",
            "evidence": {"code": ["core/missing.py"]},
        },
    ]
    body = "---\nid: workspace-files\n---\n\n# Files\n" + "\n".join(
        f"## Section {index}\n" + "class definition file lines. " * 40 for index in range(12)
    )
    docs = {
        "workspace-files": body,
        "stale-doc": "---\nid: stale-doc\n---\n\n# Stale\nClass definition.\n",
    }
    root = _write_catalog(tmp_path, capabilities=caps, docs=docs)
    for max_chars in (8_000, 6_000, 4_000):
        selection = select_capabilities(
            "Найди определение класса в файле",
            available_tools=frozenset(tools),
            root=root,
            max_chars=max_chars,
        )
        assert selection.state == "selected", (max_chars, selection.state)
        assert len(selection.system_instruction()) <= max_chars
        assert selection.chars <= max_chars


def test_shrink_to_budget_includes_stale_diagnostics() -> None:
    """Stale diagnostics collected after acceptance are part of the
    rendered block; shrinking keeps the strict limit and the excerpt
    marker instead of overflowing."""
    from llm.capability_catalog import (
        CapabilitySelection,
        SelectedDocument,
        _shrink_to_budget,
    )

    catalog = load_catalog()
    entry = catalog.by_id["workspace-files"]
    snapshot = frozenset(entry.related_tools)
    text = ("## Section\n" + "class definition file lines. " * 120).strip()
    doc = SelectedDocument(entry=entry, score=10, text=text, sha256="0" * 64, excerpt=True)
    stale = [f"stale-capability-{index}" for index in range(12)]
    shrunk = _shrink_to_budget(
        [doc], stale, catalog.inspected_main, 4_000, snapshot, "определение класса"
    )
    selection = CapabilitySelection(
        documents=tuple(shrunk),
        excluded_stale=tuple(stale),
        inspected_main=catalog.inspected_main,
        max_chars=4_000,
        state="selected",
        _available_tools=snapshot,
    )
    rendered = selection.system_instruction()
    assert len(rendered) <= 4_000
    assert "Excluded as stale" in rendered
    assert "budget excerpt" in shrunk[0].text


def test_excerpt_notice_never_directs_to_unpublished_lookup_tool() -> None:
    """The excerpt notice is an instruction to the model: it may name
    capability_lookup only when this run's published snapshot contains
    it. On main the tool is not registered, so the notice must state
    the excerpt boundary honestly instead of inviting an invented
    call; with the tool published, exact-ID pagination is the path."""
    from llm.capability_catalog import CapabilitySelection, SelectedDocument

    catalog = load_catalog()
    entry = catalog.by_id["workspace-files"]
    doc = SelectedDocument(
        entry=entry, score=10, text="## Section\npartial", sha256="0" * 64, excerpt=True
    )
    for snapshot in (frozenset(entry.related_tools), None):
        rendered = CapabilitySelection(
            documents=(doc,), state="selected", _available_tools=snapshot
        ).system_instruction()
        assert "Use capability_lookup" not in rendered
        assert "complete text is not available in this run" in rendered
        assert "do not invent" in rendered
    rendered = CapabilitySelection(
        documents=(doc,),
        state="selected",
        _available_tools=frozenset({*entry.related_tools, "capability_lookup"}),
    ).system_instruction()
    assert "Use capability_lookup with the exact capability_id" in rendered
