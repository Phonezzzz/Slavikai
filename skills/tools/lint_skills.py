from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from core.skills.manifest import normalize_skill_text
from skills.tools.skill_utils import (
    SkillFrontMatter,
    iter_skill_files,
    load_schema,
    parse_front_matter,
    parse_instructions,
    validate_front_matter,
)

DEFAULT_SKILLS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = DEFAULT_SKILLS_ROOT / "_schema" / "skill.schema.json"

_LIST_FIELDS = ("entrypoints", "patterns", "requires", "dependencies", "tests")


def lint_skills(skills_root: Path, schema_path: Path) -> list[str]:
    schema = load_schema(schema_path)
    errors: list[str] = []
    repo_root = skills_root.parent

    candidate_skill_files = list((skills_root / "_candidates").rglob("skill.md"))
    if candidate_skill_files:
        for path in candidate_skill_files:
            errors.append(f"Candidate contains active skill.md: {path}")

    fronts: dict[str, SkillFrontMatter] = {}
    for path in iter_skill_files(skills_root):
        try:
            front = parse_front_matter(path)
            validate_front_matter(front, schema, path)
            parse_instructions(path)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {exc}")
            continue
        if front.id in fronts:
            errors.append(f"Duplicate id: {front.id}")
            continue
        fronts[front.id] = front
        if front.id != path.parent.name:
            errors.append(
                f"Skill id {front.id} does not match directory {path.parent.name}: {path}"
            )
        for field in _LIST_FIELDS:
            values: list[str] = getattr(front, field)
            seen: set[str] = set()
            for value in values:
                normalized = normalize_skill_text(value) if field == "patterns" else value
                if normalized in seen:
                    errors.append(f"Duplicate {field} entry for {front.id}: {value}")
                seen.add(normalized)
        for test_path in front.tests:
            resolved = (repo_root / test_path).resolve()
            if not resolved.is_relative_to(repo_root.resolve()):
                errors.append(f"Test path escapes repository for {front.id}: {test_path}")
            elif not resolved.exists():
                errors.append(f"Missing test path for {front.id}: {test_path}")

    errors.extend(_lint_skill_graph(fronts))
    errors.extend(_lint_pattern_collisions(fronts))
    return errors


def _lint_skill_graph(fronts: dict[str, SkillFrontMatter]) -> list[str]:
    """Cross-skill references the per-file schema cannot see.

    Runtime ``SkillIndex.resolve`` already refuses missing/non-supporting
    dependencies and cycles, but only when the manifest is loaded; catching
    them in ``skills-check`` keeps a broken graph out of the generated
    manifest in the first place. ``replaced_by`` is checked the same way:
    a dangling or deprecated replacement would strand deprecated-skill
    routing on a skill that cannot serve the request.
    """
    errors: list[str] = []
    for front in fronts.values():
        for dependency_id in front.dependencies:
            if dependency_id == front.id:
                errors.append(f"Skill {front.id} depends on itself")
                continue
            dependency = fronts.get(dependency_id)
            if dependency is None:
                errors.append(f"Skill {front.id} depends on missing skill {dependency_id}")
            elif not dependency.supporting:
                errors.append(f"Skill {front.id} dependency {dependency_id} is not supporting")
            elif dependency.deprecated:
                errors.append(f"Skill {front.id} dependency {dependency_id} is deprecated")
        if front.replaced_by is not None:
            if not front.deprecated:
                errors.append(f"Skill {front.id} sets replaced_by but is not deprecated")
            if front.replaced_by == front.id:
                errors.append(f"Skill {front.id} replaces itself")
            else:
                replacement = fronts.get(front.replaced_by)
                if replacement is None:
                    errors.append(f"Skill {front.id} replaced_by missing skill {front.replaced_by}")
                elif replacement.deprecated:
                    errors.append(
                        f"Skill {front.id} replaced_by deprecated skill {front.replaced_by}"
                    )
                elif replacement.supporting:
                    errors.append(
                        f"Skill {front.id} replaced_by supporting skill {front.replaced_by}"
                    )
    errors.extend(_lint_dependency_cycles(fronts))
    return errors


def _lint_dependency_cycles(fronts: dict[str, SkillFrontMatter]) -> list[str]:
    errors: list[str] = []
    resolved: set[str] = set()
    visiting: list[str] = []

    def visit(skill_id: str) -> None:
        if skill_id in resolved:
            return
        if skill_id in visiting:
            cycle = " -> ".join([*visiting[visiting.index(skill_id) :], skill_id])
            errors.append(f"Skill dependency cycle: {cycle}")
            return
        front = fronts.get(skill_id)
        if front is None:
            return
        visiting.append(skill_id)
        for dependency_id in front.dependencies:
            visit(dependency_id)
        visiting.pop()
        resolved.add(skill_id)

    for skill_id in sorted(fronts):
        visit(skill_id)
    return errors


def _lint_pattern_collisions(fronts: dict[str, SkillFrontMatter]) -> list[str]:
    """Identical normalized patterns on two workflow skills always tie.

    ``SkillIndex.match_decision`` scores by pattern length, so the same
    pattern on two active workflow skills can never resolve to a single
    match; it is a source error, not a runtime ambiguity to discover.
    Supporting skills never match directly and deprecated skills only
    match when no active skill does, so neither collides.
    """
    errors: list[str] = []
    owners: dict[str, str] = {}
    for front in fronts.values():
        if front.supporting or front.deprecated:
            continue
        for pattern in front.patterns:
            normalized = normalize_skill_text(pattern)
            owner = owners.setdefault(normalized, front.id)
            if owner != front.id:
                errors.append(f"Pattern {pattern!r} claimed by both {owner} and {front.id}")
    return errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lint skills")
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    errors = lint_skills(args.skills_root, args.schema)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
