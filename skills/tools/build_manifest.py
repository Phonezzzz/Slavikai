from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__ is None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from skills.tools.skill_utils import (
    SchemaData,
    SkillFrontMatter,
    iter_skill_files,
    load_schema,
    parse_front_matter,
    parse_instructions,
    validate_front_matter,
)

DEFAULT_SKILLS_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = DEFAULT_SKILLS_ROOT / "_schema" / "skill.schema.json"
DEFAULT_OUTPUT_PATH = DEFAULT_SKILLS_ROOT / "_generated" / "skills.manifest.json"
MANIFEST_VERSION = 2


def build_manifest(
    *,
    skills_root: Path,
    schema_path: Path,
) -> dict[str, object]:
    schema = load_schema(schema_path)
    entries: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    repo_root = skills_root.parent
    for skill_path in iter_skill_files(skills_root):
        front = _load_front_matter(skill_path, schema)
        if front.id in seen_ids:
            raise ValueError(f"Duplicate skill id: {front.id}")
        seen_ids.add(front.id)
        entry: dict[str, object] = {
            "id": front.id,
            "version": front.version,
            "title": front.title,
            "entrypoints": front.entrypoints,
            "patterns": front.patterns,
            "requires": front.requires,
            "dependencies": front.dependencies,
            "supporting": front.supporting,
            "risk": front.risk,
            "tests": front.tests,
            "deprecated": front.deprecated,
            "content_hash": _hash_file(skill_path),
            "instructions": parse_instructions(skill_path),
            "path": str(skill_path.relative_to(repo_root)),
        }
        if front.replaced_by is not None:
            entry["replaced_by"] = front.replaced_by
        entries.append(entry)
    entries.sort(key=lambda item: str(item.get("id", "")))
    return {
        "manifest_version": MANIFEST_VERSION,
        "skills": entries,
    }


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True)
    path.write_text(f"{payload}\n", encoding="utf-8")


def check_manifest(path: Path, manifest: dict[str, object]) -> bool:
    return not manifest_drift(path, manifest)


def manifest_drift(path: Path, manifest: dict[str, object]) -> list[str]:
    """Per-skill drift between the committed manifest and the source tree.

    ``--check`` used to report only "out of date"; naming the added,
    removed and changed skills (and which fields changed, never the
    instruction bodies) tells the author whether the fix is a rebuild
    or a source edit that was not meant to ship.
    """
    if not path.exists():
        return [f"manifest missing: {path}"]
    try:
        existing = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicates,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return [f"manifest unreadable: {exc}"]
    if not isinstance(existing, dict):
        return ["manifest payload is not an object"]
    drift: list[str] = []
    if existing.get("manifest_version") != manifest.get("manifest_version"):
        drift.append(
            "manifest_version: "
            f"{existing.get('manifest_version')!r} != {manifest.get('manifest_version')!r}"
        )
    existing_skills = _skills_by_id(existing.get("skills"))
    if existing_skills is None:
        return [*drift, "manifest skills is not a list of entries with ids"]
    built_skills = _skills_by_id(manifest.get("skills")) or {}
    for skill_id in sorted(set(built_skills) - set(existing_skills)):
        drift.append(f"skill added in source, missing from manifest: {skill_id}")
    for skill_id in sorted(set(existing_skills) - set(built_skills)):
        drift.append(f"skill in manifest, missing from source: {skill_id}")
    for skill_id in sorted(set(existing_skills) & set(built_skills)):
        before, after = existing_skills[skill_id], built_skills[skill_id]
        changed = sorted(
            key for key in set(before) | set(after) if before.get(key) != after.get(key)
        )
        if changed:
            drift.append(f"skill changed: {skill_id} ({', '.join(changed)})")
    return drift


def _object_without_duplicates(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _skills_by_id(raw: object) -> dict[str, dict[str, object]] | None:
    if not isinstance(raw, list):
        return None
    by_id: dict[str, dict[str, object]] = {}
    for entry in raw:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return None
        if entry["id"] in by_id:
            return None
        by_id[entry["id"]] = entry
    return by_id


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_front_matter(path: Path, schema: SchemaData) -> SkillFrontMatter:
    front = parse_front_matter(path)
    validate_front_matter(front, schema, path)
    return front


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build skills manifest")
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = build_manifest(skills_root=args.skills_root, schema_path=args.schema)
    if args.check:
        drift = manifest_drift(args.output, manifest)
        if not drift:
            return 0
        print("skills.manifest.json is out of date:", file=sys.stderr)
        for line in drift:
            print(f"  {line}", file=sys.stderr)
        return 1
    write_manifest(args.output, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
