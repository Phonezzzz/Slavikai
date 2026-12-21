from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from core.skills.yaml_loader import load_yaml_unique
from skills.tools.build_manifest import build_manifest
from skills.tools.lint_skills import lint_skills
from skills.tools.skill_utils import parse_front_matter, parse_instructions


def _write_skill(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """---
"""
        "id: example\n"
        "version: 1.0.0\n"
        "title: Example\n"
        "entrypoints:\n"
        "  - tool\n"
        "patterns:\n"
        "  - example\n"
        "requires: []\n"
        "dependencies: []\n"
        "supporting: false\n"
        "risk: low\n"
        "tests: []\n"
        "---\n\n"
        "# Example skill\n",
        encoding="utf-8",
    )


def test_build_manifest_and_lint(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    skills_root = tmp_path / "skills"
    schema_src = repo_root / "skills" / "_schema" / "skill.schema.json"
    schema_dst = skills_root / "_schema" / "skill.schema.json"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(schema_src, schema_dst)

    _write_skill(skills_root / "example" / "skill.md")

    manifest = build_manifest(skills_root=skills_root, schema_path=schema_dst)
    assert manifest["skills"][0]["id"] == "example"
    assert manifest["skills"][0]["instructions"] == "# Example skill"

    errors = lint_skills(skills_root, schema_dst)
    assert errors == []


def test_lint_rejects_duplicate_front_matter_keys(tmp_path: Path) -> None:
    # PyYAML keeps the last duplicate silently; a second risk: line
    # must fail lint instead of shipping whichever value came last.
    repo_root = Path(__file__).resolve().parents[1]
    skills_root = tmp_path / "skills"
    schema_src = repo_root / "skills" / "_schema" / "skill.schema.json"
    schema_dst = skills_root / "_schema" / "skill.schema.json"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(schema_src, schema_dst)
    skill_path = skills_root / "example" / "skill.md"
    _write_skill(skill_path)
    skill_path.write_text(
        skill_path.read_text(encoding="utf-8").replace("risk: low\n", "risk: low\nrisk: high\n"),
        encoding="utf-8",
    )

    errors = lint_skills(skills_root, schema_dst)

    assert any("duplicate key" in error for error in errors)


def test_lint_rejects_missing_runtime_contract_fields(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    skills_root = tmp_path / "skills"
    schema_src = repo_root / "skills" / "_schema" / "skill.schema.json"
    schema_dst = skills_root / "_schema" / "skill.schema.json"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(schema_src, schema_dst)
    skill_path = skills_root / "example" / "skill.md"
    _write_skill(skill_path)
    skill_path.write_text(
        skill_path.read_text(encoding="utf-8").replace("dependencies: []\n", ""),
        encoding="utf-8",
    )

    errors = lint_skills(skills_root, schema_dst)

    assert any("dependencies must be a list" in error for error in errors)


def test_lint_rejects_empty_instruction_body(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    skills_root = tmp_path / "skills"
    schema_src = repo_root / "skills" / "_schema" / "skill.schema.json"
    schema_dst = skills_root / "_schema" / "skill.schema.json"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(schema_src, schema_dst)
    skill_path = skills_root / "example" / "skill.md"
    _write_skill(skill_path)
    content = skill_path.read_text(encoding="utf-8")
    skill_path.write_text(content[: content.rfind("---") + 3], encoding="utf-8")

    errors = lint_skills(skills_root, schema_dst)

    assert any("instructions body must be non-empty" in error for error in errors)


def _skills_root(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[1]
    skills_root = tmp_path / "skills"
    schema_dst = skills_root / "_schema" / "skill.schema.json"
    schema_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(repo_root / "skills" / "_schema" / "skill.schema.json", schema_dst)
    return skills_root, schema_dst


def _write_named_skill(
    skills_root: Path,
    skill_id: str,
    *,
    supporting: bool = False,
    dependencies: str = "[]",
    patterns: str | None = None,
    extra: str = "",
) -> Path:
    path = skills_root / skill_id / "skill.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if patterns is None:
        patterns = "[]" if supporting else f"[{skill_id} pattern]"
    entrypoints = "[]" if supporting else "[tool]"
    path.write_text(
        "---\n"
        f"id: {skill_id}\n"
        "version: 1.0.0\n"
        f"title: {skill_id}\n"
        f"entrypoints: {entrypoints}\n"
        f"patterns: {patterns}\n"
        "requires: []\n"
        f"dependencies: {dependencies}\n"
        f"supporting: {str(supporting).lower()}\n"
        "risk: low\n"
        "tests: []\n"
        f"{extra}"
        "---\n\n"
        f"# {skill_id}\n",
        encoding="utf-8",
    )
    return path


def test_lint_rejects_unknown_front_matter_key(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(skills_root, "example", extra="dependecies: []\n")

    errors = lint_skills(skills_root, schema)

    assert any("Unknown front matter keys" in error for error in errors)


def test_lint_rejects_id_directory_mismatch(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    path = _write_named_skill(skills_root, "example")
    moved = skills_root / "renamed" / "skill.md"
    moved.parent.mkdir(parents=True)
    path.rename(moved)

    errors = lint_skills(skills_root, schema)

    assert any("does not match directory" in error for error in errors)


def test_lint_rejects_missing_and_non_supporting_dependencies(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(skills_root, "helper")
    _write_named_skill(skills_root, "example", dependencies="[helper, ghost]")

    errors = lint_skills(skills_root, schema)

    assert any("dependency helper is not supporting" in error for error in errors)
    assert any("depends on missing skill ghost" in error for error in errors)


def test_lint_rejects_dependency_cycle(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(skills_root, "alpha", supporting=True, dependencies="[beta]")
    _write_named_skill(skills_root, "beta", supporting=True, dependencies="[alpha]")

    errors = lint_skills(skills_root, schema)

    assert any("dependency cycle" in error for error in errors)


def test_lint_rejects_dangling_replaced_by(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(
        skills_root,
        "old",
        extra="deprecated: true\nreplaced_by: ghost\n",
    )

    errors = lint_skills(skills_root, schema)

    assert any("replaced_by missing skill ghost" in error for error in errors)


def test_lint_rejects_pattern_collision_between_workflow_skills(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(skills_root, "alpha", patterns="[shared pattern]")
    _write_named_skill(skills_root, "beta", patterns="[Shared Pattern]")

    errors = lint_skills(skills_root, schema)

    assert any("claimed by both alpha and beta" in error for error in errors)


def test_lint_allows_deprecated_pattern_overlap(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(skills_root, "alpha", patterns="[shared pattern]")
    _write_named_skill(
        skills_root,
        "old",
        patterns="[shared pattern]",
        extra="deprecated: true\nreplaced_by: alpha\n",
    )

    assert lint_skills(skills_root, schema) == []


def test_lint_rejects_test_path_escaping_repository(tmp_path: Path) -> None:
    skills_root, schema = _skills_root(tmp_path)
    path = _write_named_skill(skills_root, "example")
    path.write_text(
        path.read_text(encoding="utf-8").replace("tests: []", "tests: [../outside.py]"),
        encoding="utf-8",
    )

    errors = lint_skills(skills_root, schema)

    assert any("escapes repository" in error for error in errors)


def test_manifest_drift_names_added_removed_and_changed_skills(tmp_path: Path) -> None:
    import json

    from skills.tools.build_manifest import manifest_drift, write_manifest

    skills_root, schema = _skills_root(tmp_path)
    _write_named_skill(skills_root, "alpha")
    _write_named_skill(skills_root, "beta")
    manifest = build_manifest(skills_root=skills_root, schema_path=schema)
    manifest_path = skills_root / "_generated" / "skills.manifest.json"
    write_manifest(manifest_path, manifest)
    assert manifest_drift(manifest_path, manifest) == []

    committed = json.loads(manifest_path.read_text(encoding="utf-8"))
    committed["skills"] = [s for s in committed["skills"] if s["id"] != "beta"]
    committed["skills"][0]["title"] = "Stale title"
    committed["skills"].append({**committed["skills"][0], "id": "ghost"})
    manifest_path.write_text(json.dumps(committed), encoding="utf-8")

    drift = manifest_drift(manifest_path, manifest)

    assert any("missing from manifest: beta" in line for line in drift)
    assert any("missing from source: ghost" in line for line in drift)
    assert any("skill changed: alpha (title)" in line for line in drift)


def test_manifest_drift_reports_missing_and_unreadable(tmp_path: Path) -> None:
    from skills.tools.build_manifest import manifest_drift

    missing = tmp_path / "nope.json"
    assert manifest_drift(missing, {"manifest_version": 2, "skills": []})

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    drift = manifest_drift(broken, {"manifest_version": 2, "skills": []})
    assert any("unreadable" in line for line in drift)


def test_runtime_manifest_rejects_duplicate_ids_and_empty_list_items(
    tmp_path: Path,
) -> None:
    import json

    import pytest

    from core.skills.manifest import SkillManifestError, load_manifest

    entry = {
        "id": "alpha",
        "version": "1.0.0",
        "title": "Alpha",
        "entrypoints": ["tool"],
        "patterns": ["alpha"],
        "requires": [],
        "dependencies": [],
        "supporting": False,
        "risk": "low",
        "tests": [],
        "path": "skills/alpha/skill.md",
        "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "instructions": "Do alpha.",
    }
    path = tmp_path / "skills.manifest.json"
    path.write_text(
        json.dumps({"manifest_version": 2, "skills": [entry, entry]}),
        encoding="utf-8",
    )
    with pytest.raises(SkillManifestError, match="duplicate skill id"):
        load_manifest(path, dev_mode=False)

    path.write_text(
        json.dumps({"manifest_version": 2, "skills": [{**entry, "patterns": ["alpha", ""]}]}),
        encoding="utf-8",
    )
    with pytest.raises(SkillManifestError, match="non-empty strings"):
        load_manifest(path, dev_mode=False)


def test_manifest_duplicate_json_keys_rejected(tmp_path: Path) -> None:
    import json

    import pytest

    from core.skills.manifest import SkillManifestError, load_manifest
    from skills.tools.build_manifest import manifest_drift

    entry = {
        "id": "alpha",
        "version": "1.0.0",
        "title": "Alpha",
        "entrypoints": ["tool"],
        "patterns": ["alpha"],
        "requires": [],
        "dependencies": [],
        "supporting": False,
        "risk": "low",
        "tests": [],
        "path": "skills/alpha/skill.md",
        "content_hash": "a" * 64,
        "instructions": "Do alpha.",
    }
    raw = json.dumps({"manifest_version": 2, "skills": [entry]})
    # A second "instructions" must not silently replace the first.
    dup = raw.replace(
        '"instructions": "Do alpha."',
        '"instructions": "Do alpha.", "instructions": "INJECTED"',
    )
    assert dup != raw
    path = tmp_path / "skills.manifest.json"
    path.write_text(dup, encoding="utf-8")
    with pytest.raises(SkillManifestError, match="duplicate manifest key"):
        load_manifest(path, dev_mode=False)
    drift = manifest_drift(path, {"manifest_version": 2, "skills": [entry]})
    assert any("unreadable" in line and "duplicate" in line for line in drift)

    # Duplicate top-level key is rejected too; valid manifest still loads.
    path.write_text(
        '{"manifest_version": 2, "manifest_version": 2, "skills": []}',
        encoding="utf-8",
    )
    with pytest.raises(SkillManifestError, match="duplicate manifest key"):
        load_manifest(path, dev_mode=False)
    path.write_text(raw, encoding="utf-8")
    assert load_manifest(path, dev_mode=False).skills[0].instructions == "Do alpha."


def test_yaml_unique_loader_merge_key_semantics() -> None:
    # Merge keys fill defaults; explicit keys override merged ones;
    # in a merge sequence earlier sources win.
    assert load_yaml_unique(
        "defaults: &d {risk: low, supporting: false}\nskill: {<<: *d, risk: high}\n"
    ) == {
        "defaults": {"risk": "low", "supporting": False},
        "skill": {"risk": "high", "supporting": False},
    }
    assert load_yaml_unique("a: &a {x: 1}\nb: &b {x: 2, y: 3}\nc: {<<: [*a, *b]}\n")["c"] == {
        "x": 1,
        "y": 3,
    }


def test_yaml_unique_loader_rejects_duplicates_and_unhashable() -> None:
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_yaml_unique("risk: low\nrisk: high\n")
    # A duplicate explicit key stays a duplicate next to a merge key.
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_yaml_unique("d: &d {risk: low}\ns: {<<: *d, risk: high, risk: low}\n")
    with pytest.raises(yaml.YAMLError, match="unhashable key"):
        load_yaml_unique("? [a, b]: 1\n")
    with pytest.raises(yaml.YAMLError, match="for merging"):
        load_yaml_unique("s: {<<: 5}\n")
    # A nested merge sequence is not a sequence of mappings.
    with pytest.raises(yaml.YAMLError, match="for merging"):
        load_yaml_unique("a: &a {x: 1}\ns: {<<: [[*a]]}\n")
    # A second merge key is a duplicate key.
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_yaml_unique("a: &a {x: 1}\nb: &b {x: 2}\ns: {<<: *a, <<: *b}\n")
    # Duplicates inside an inline merge source are rejected too.
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_yaml_unique("s: {<<: {x: 1, x: 2}}\n")


def test_yaml_unique_loader_recursive_merge_from_ancestor() -> None:
    # Merging an ancestor mapping that is still being constructed
    # must not silently drop its pairs.
    loaded = load_yaml_unique("a: &a\n  x: 1\n  b: {<<: *a, y: 2}\n")
    assert loaded["a"]["x"] == 1
    assert loaded["a"]["b"]["x"] == 1
    assert loaded["a"]["b"]["y"] == 2
    assert loaded["a"]["b"]["b"] is loaded["a"]["b"]


def test_yaml_unique_loader_cyclic_merge_and_aliased_key() -> None:
    # A mapping merging itself resolves instead of recursing forever;
    # this is the fingerprint path, where RecursionError would escape
    # the YAMLError fail-closed handling.
    assert load_yaml_unique("a: &a {<<: *a, fingerprint: abc123}\n") == {
        "a": {"fingerprint": "abc123"}
    }
    assert load_yaml_unique("s: {<<: &m {<<: *m, x: 1}}\n") == {"s": {"x": 1}}
    # An explicit key aliasing the merged key node still overrides.
    assert load_yaml_unique("d: &d\n  ? &k x\n  : 1\ns:\n  <<: *d\n  ? *k\n  : 2\n") == {
        "d": {"x": 1},
        "s": {"x": 2},
    }
    # A !!set merge source keeps its set type at its anchor.
    loaded = load_yaml_unique("s: {<<: &m !!set {x: null}, t: *m}\n")
    assert loaded["s"]["t"] == {"x"}


def test_yaml_unique_loader_rejects_alias_bomb_and_bounds() -> None:
    # Anchors share objects at construction; the expanded graph is
    # what a consumer would materialize, so it is what is bounded.
    lines = ["a: &a [" + ", ".join('"xxxxxxxxxx"' for _ in range(10)) + "]"]
    prev = "a"
    for i in range(1, 7):
        lines.append(f"b{i}: &b{i} [" + ", ".join([f"*{prev}"] * 10) + "]")
        prev = f"b{i}"
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")
    # Modest alias reuse stays legitimate.
    assert load_yaml_unique("a: &a [1, 2]\nb: [*a, *a]\n") == {
        "a": [1, 2],
        "b": [[1, 2], [1, 2]],
    }


def test_yaml_unique_loader_rejects_deep_surrogate_nonfinite_huge_int() -> None:
    with pytest.raises(yaml.YAMLError, match="nesting too deep"):
        load_yaml_unique("a: " + "[" * 5000 + "]" * 5000 + "\n")
    with pytest.raises(yaml.YAMLError, match="lone surrogate"):
        load_yaml_unique('a: "\\ud800"\n')
    with pytest.raises(yaml.YAMLError, match="non-finite"):
        load_yaml_unique("a: .nan\n")
    with pytest.raises(yaml.YAMLError, match="non-finite"):
        load_yaml_unique("a: -.inf\n")
    # Bare ValueError from the int digit limit becomes YAMLError, so
    # the candidate fingerprint fail-closed catch keeps working.
    with pytest.raises(yaml.YAMLError, match="invalid YAML scalar"):
        load_yaml_unique("a: " + "1" * 5000 + "\n")
    assert load_yaml_unique("a: 1.5\nb: ok\n") == {"a": 1.5, "b": "ok"}


def test_yaml_unique_loader_rejects_merge_binary_and_huge_hex_bombs() -> None:
    # Merge bomb: flatten_mapping copies merged pairs during
    # construction, keys collapse afterwards — bound before flatten.
    lines = ["a: &a {" + ", ".join(f"k{i}: {i}" for i in range(10)) + "}"]
    prev = "a"
    for i in range(1, 8):
        lines.append(f"b{i}: &b{i} {{<<: [" + ", ".join([f"*{prev}"] * 10) + "]}")
        prev = f"b{i}"
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")
    # !!binary counts toward the expanded budget like a string.
    import base64

    blob = base64.b64encode(b"x" * 200_000).decode()
    lines = [f"a: &a !!binary {blob}"]
    prev = "a"
    for i in range(1, 5):
        lines.append(f"b{i}: &b{i} [" + ", ".join([f"*{prev}"] * 10) + "]")
        prev = f"b{i}"
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")
    # Huge hex int bypasses the decimal digit limit.
    with pytest.raises(yaml.YAMLError, match="integer too large"):
        load_yaml_unique("a: 0x" + "f" * 100_000 + "\n")
    assert load_yaml_unique("a: 0xff\n") == {"a": 255}


def test_yaml_unique_loader_rejects_set_value_and_cumulative_merge_bombs() -> None:
    # !!set as a value reaches flatten_mapping through
    # SafeConstructor, not the plain mapping constructor.
    lines = ["a: &a {" + ", ".join(f"k{i}: {i}" for i in range(10)) + "}"]
    prev = "a"
    for i in range(1, 8):
        lines.append(f"b{i}: &b{i} !!set {{<<: [" + ", ".join([f"*{prev}"] * 10) + "]}")
        prev = f"b{i}"
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")
    # Cumulative flatten work across siblings is bounded, not only
    # per mapping: each sibling below flattens ~10k pairs.
    lines = ["a: &a {" + ", ".join(f"k{i}: {i}" for i in range(10)) + "}"]
    prev = "a"
    for i in range(1, 4):
        lines.append(f"b{i}: &b{i} {{<<: [" + ", ".join([f"*{prev}"] * 10) + "]}")
        prev = f"b{i}"
    lines += [f"s{i}: {{<<: *b3}}" for i in range(30)]
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")
    # A modest merge still works.
    assert load_yaml_unique("a: &a {x: 1}\nb: {<<: *a, y: 2}\n") == {
        "a": {"x": 1},
        "b": {"x": 1, "y": 2},
    }


def test_yaml_unique_loader_rejects_reentrant_set_self_merge_bomb() -> None:
    # Deferred !!set nodes merging themselves then their predecessor:
    # flatten re-entry doubles the pair list per level, which a
    # cycle-aware estimate cannot see; actual copies are counted.
    lines = ["items:"]
    for i in range(20):
        prev = f"*b{i - 1}" if i else "{k0: 0, k1: 1}"
        lines.append(f"  - &b{i} !!set {{<<: *b{i}, <<: {prev}, x{i}: {i}}}")
    lines.append("final: {<<: *b19}")
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")


def test_yaml_unique_loader_malformed_scalars_are_yaml_errors() -> None:
    for text in (
        "a: !!bool maybe\n",
        'a: !!int ""\n',
        'a: !!float ""\n',
        "a: !!timestamp not-a-date\n",
        "a: !!map [1]\n",
        'a: !!binary "!!!"\n',
    ):
        with pytest.raises(yaml.YAMLError):
            load_yaml_unique(text)
    assert load_yaml_unique("a: !!binary aGk=\n") == {"a": b"hi"}


def test_yaml_unique_loader_sequence_merge_alias_scan_is_bounded() -> None:
    # Repeated aliases of a flattened source in one merge sequence:
    # spend must happen per subnode, not after scanning all of them.
    lines = ["a: &a {" + ", ".join(f"k{i}: {i}" for i in range(10)) + "}"]
    prev = "a"
    for i in range(1, 4):
        lines.append(f"b{i}: &b{i} {{<<: [" + ", ".join([f"*{prev}"] * 10) + "]}")
        prev = f"b{i}"
    lines.append("z: {<<: [" + ", ".join(["*b3"] * 2000) + "]}")
    with pytest.raises(yaml.YAMLError, match="expanded size"):
        load_yaml_unique("\n".join(lines) + "\n")


def test_yaml_unique_loader_rejects_sexagesimal_and_bad_null() -> None:
    for text in ("a: 1:30\n", "a: !!float 1:30.5\n", "a: !!null garbage\n"):
        with pytest.raises(yaml.YAMLError):
            load_yaml_unique(text)
    assert load_yaml_unique("a: ~\nb: 42\nc: 1.5\n") == {"a": None, "b": 42, "c": 1.5}


def test_yaml_unique_loader_unhashable_alias_bomb_key_error_is_small() -> None:
    # Anchors inside the key itself: repr(key) in the error would
    # expand the shared graph exponentially.
    parts = ['&a ["xxxxxxxxxx"' + ', "xxxxxxxxxx"' * 9 + "]"]
    for i in range(1, 7):
        parts.append(f"&b{i} [" + ", ".join([f"*{'a' if i == 1 else f'b{i - 1}'}"] * 10) + "]")
    text = "? [" + ", ".join(parts) + "]\n: 1\n"
    with pytest.raises(yaml.YAMLError, match="unhashable key") as exc_info:
        load_yaml_unique(text)
    assert len(str(exc_info.value)) < 200


def test_front_matter_block_scalar_indented_delimiter_is_content(tmp_path: Path) -> None:
    # An indented --- inside a YAML block scalar is content, not the
    # closing delimiter: treating it as the delimiter truncated front
    # matter and leaked the rest into the skill instructions.
    path = tmp_path / "skill.md"
    path.write_text(
        "---\n"
        "id: example\n"
        "version: 1.0.0\n"
        "title: |\n"
        "  first line\n"
        "  ---\n"
        "  second line\n"
        "entrypoints: [chat]\n"
        "patterns: [example]\n"
        "requires: []\n"
        "dependencies: []\n"
        "supporting: false\n"
        "risk: low\n"
        "tests: []\n"
        "---\n\n"
        "# Example skill\n",
        encoding="utf-8",
    )
    front = parse_front_matter(path)
    assert front.title == "first line\n---\nsecond line\n"
    assert parse_instructions(path) == "# Example skill"


def test_front_matter_tolerates_utf8_bom(tmp_path: Path) -> None:
    # A BOM from a Windows editor is not front matter content: with
    # plain utf-8 decoding the opening delimiter never matched and
    # lint/build rejected an otherwise valid skill.md.
    path = tmp_path / "skill.md"
    body = (
        "---\n"
        "id: example\n"
        "version: 1.0.0\n"
        "title: Example\n"
        "entrypoints: [chat]\n"
        "patterns: [example]\n"
        "requires: []\n"
        "dependencies: []\n"
        "supporting: false\n"
        "risk: low\n"
        "tests: []\n"
        "---\n\n"
        "# Example skill\n"
    )
    path.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    assert parse_front_matter(path).id == "example"
    assert parse_instructions(path) == "# Example skill"
