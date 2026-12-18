from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.skills.index import SkillIndex
from core.skills.manifest import SkillManifestError, load_manifest


def _write_manifest(path: Path, skills: list[dict[str, object]]) -> None:
    for skill in skills:
        skill.setdefault("dependencies", [])
        skill.setdefault("supporting", False)
        skill.setdefault("instructions", f"Instructions for {skill.get('id', 'skill')}")
    payload = {
        "manifest_version": 2,
        "skills": skills,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_manifest_rejects_unsupported_version(tmp_path: Path) -> None:
    path = tmp_path / "skills.manifest.json"
    path.write_text(json.dumps({"manifest_version": 1, "skills": []}), encoding="utf-8")

    with pytest.raises(SkillManifestError, match="Unsupported skills manifest version"):
        load_manifest(path, dev_mode=False)


def test_skill_index_match(tmp_path: Path) -> None:
    manifest_path = tmp_path / "skills.manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "alpha",
                "version": "1.0.0",
                "title": "Alpha",
                "entrypoints": ["tool_a"],
                "patterns": ["alpha"],
                "requires": [],
                "risk": "low",
                "tests": [],
                "path": "skills/alpha/skill.md",
                "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            },
            {
                "id": "beta",
                "version": "1.0.0",
                "title": "Beta",
                "entrypoints": ["tool_b"],
                "patterns": ["beta"],
                "requires": [],
                "risk": "medium",
                "tests": [],
                "path": "skills/beta/skill.md",
                "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            },
        ],
    )
    manifest = load_manifest(path=manifest_path, dev_mode=False)
    index = SkillIndex(manifest)

    decision = index.match_decision("Use ALPHA skill")
    assert decision.status == "matched"
    assert decision.match is not None
    assert decision.match.entry.id == "alpha"
    assert decision.match.pattern == "alpha"

    no_match = index.match_decision("unknown request")
    assert no_match.status == "no_match"
    assert no_match.match is None


def test_skill_index_ambiguous_same_score(tmp_path: Path) -> None:
    manifest_path = tmp_path / "skills.manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "alpha",
                "version": "1.0.0",
                "title": "Alpha",
                "entrypoints": ["tool_a"],
                "patterns": ["build"],
                "requires": [],
                "risk": "low",
                "tests": [],
                "path": "skills/alpha/skill.md",
                "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            },
            {
                "id": "beta",
                "version": "1.0.0",
                "title": "Beta",
                "entrypoints": ["tool_b"],
                "patterns": ["pipel"],
                "requires": [],
                "risk": "medium",
                "tests": [],
                "path": "skills/beta/skill.md",
                "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            },
        ],
    )
    manifest = load_manifest(path=manifest_path, dev_mode=False)
    index = SkillIndex(manifest)

    decision = index.match_decision("build pipeline")
    assert decision.status == "ambiguous"
    ids = {match.entry.id for match in decision.alternatives}
    assert ids == {"alpha", "beta"}


def test_skill_index_deprecated(tmp_path: Path) -> None:
    manifest_path = tmp_path / "skills.manifest.json"
    _write_manifest(
        manifest_path,
        [
            {
                "id": "legacy",
                "version": "1.0.0",
                "title": "Legacy",
                "entrypoints": ["tool_a"],
                "patterns": ["deploy"],
                "requires": [],
                "risk": "low",
                "tests": [],
                "path": "skills/legacy/skill.md",
                "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "deprecated": True,
                "replaced_by": "modern",
            },
            {
                "id": "modern",
                "version": "1.0.0",
                "title": "Modern",
                "entrypoints": ["tool_a"],
                "patterns": ["deploy modern"],
                "requires": [],
                "risk": "low",
                "tests": [],
                "path": "skills/modern/skill.md",
                "content_hash": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            },
        ],
    )
    manifest = load_manifest(path=manifest_path, dev_mode=False)
    index = SkillIndex(manifest)

    decision = index.match_decision("deploy service")
    assert decision.status == "deprecated"
    assert decision.match is not None
    assert decision.match.entry.id == "legacy"
    assert decision.replaced_by == "modern"


def _valid_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "alpha",
        "version": "1.0.0",
        "title": "Alpha",
        "entrypoints": ["tool_a"],
        "patterns": ["alpha"],
        "requires": [],
        "risk": "low",
        "tests": [],
        "path": "skills/alpha/skill.md",
        "content_hash": "a" * 64,
    }
    entry.update(overrides)
    return entry


@pytest.mark.parametrize(
    "overrides",
    [
        {"version": "latest"},
        {"entrypoints": []},
        {"patterns": []},
        {"path": "../../etc/passwd"},
        {"path": "/etc/passwd"},
        {"content_hash": "bogus"},
        {"deprecated": True},
        {"replaced_by": "beta"},
        {"unknown_key": 1},
        {"id": "Alpha!"},
        {"dependencies": ["beta", "beta"]},
    ],
)
def test_manifest_rejects_schema_violations(tmp_path: Path, overrides: dict[str, object]) -> None:
    path = tmp_path / "skills.manifest.json"
    _write_manifest(path, [_valid_entry(**overrides)])
    with pytest.raises(SkillManifestError):
        load_manifest(path, dev_mode=False)


def test_manifest_rejects_dangling_replaced_by(tmp_path: Path) -> None:
    path = tmp_path / "skills.manifest.json"
    _write_manifest(path, [_valid_entry(deprecated=True, replaced_by="ghost")])
    with pytest.raises(SkillManifestError, match="replaced_by missing"):
        load_manifest(path, dev_mode=False)


def test_manifest_rejects_supporting_replaced_by(tmp_path: Path) -> None:
    path = tmp_path / "skills.manifest.json"
    _write_manifest(
        path,
        [
            _valid_entry(deprecated=True, replaced_by="helper"),
            _valid_entry(id="helper", supporting=True, patterns=[], path="skills/helper/skill.md"),
        ],
    )
    with pytest.raises(SkillManifestError, match="replaced_by supporting"):
        load_manifest(path, dev_mode=False)


def test_deprecated_supporting_dependency_is_not_injected(tmp_path: Path) -> None:
    path = tmp_path / "skills.manifest.json"
    _write_manifest(
        path,
        [
            _valid_entry(dependencies=["helper"]),
            _valid_entry(
                id="helper",
                supporting=True,
                entrypoints=[],
                patterns=[],
                deprecated=True,
                replaced_by="alpha",
                path="skills/helper/skill.md",
            ),
        ],
    )
    manifest = load_manifest(path, dev_mode=False)
    with pytest.raises(Exception, match="deprecated"):
        SkillIndex(manifest)


def _entry(skill_id: str, **overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": skill_id,
        "version": "1.0.0",
        "title": skill_id.title(),
        "entrypoints": ["tool_a"],
        "patterns": [skill_id],
        "requires": [],
        "risk": "low",
        "tests": [],
        "path": f"skills/{skill_id}/skill.md",
        "content_hash": "a" * 64,
    }
    entry.update(overrides)
    return entry


def test_manifest_rejects_lint_invalid_entries(tmp_path: Path) -> None:
    """Slice 45: runtime-парсер не слабее lint."""
    cases = [
        [_entry("alpha", patterns=[" "])],
        [_entry("alpha", entrypoints=["tool_a", "tool_a"])],
        [_entry("alpha", patterns=["Deploy"]), _entry("beta", patterns=[" deploy "])],
        [_entry("alpha", path="skills/other/skill.md")],
        [_entry("alpha", tests=["../outside.py"])],
    ]
    for skills in cases:
        path = tmp_path / "skills.manifest.json"
        _write_manifest(path, skills)
        with pytest.raises(SkillManifestError):
            load_manifest(path, dev_mode=False)


def test_deprecated_longer_pattern_does_not_shadow_active(tmp_path: Path) -> None:
    manifest_path = tmp_path / "skills.manifest.json"
    _write_manifest(
        manifest_path,
        [
            _valid_entry(id="aa", patterns=["deploy"], path="skills/aa/skill.md"),
            _valid_entry(
                id="zz",
                patterns=["deploy service"],
                path="skills/zz/skill.md",
                deprecated=True,
                replaced_by="aa",
            ),
        ],
    )
    index = SkillIndex(load_manifest(path=manifest_path, dev_mode=False))
    decision = index.match_decision("deploy service please")
    assert decision.status == "matched"
    assert decision.match is not None and decision.match.entry.id == "aa"


def test_normalize_skill_text() -> None:
    from core.skills.manifest import normalize_skill_text

    assert normalize_skill_text("Сгенерируй\n  ОТЧЁТ") == "сгенерируй отчет"
