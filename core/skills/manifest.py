from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

from core.skills.models import SkillEntry, SkillManifest, SkillRisk

DEFAULT_SKILLS_ROOT = Path(__file__).resolve().parents[2] / "skills"
DEFAULT_MANIFEST_PATH = DEFAULT_SKILLS_ROOT / "_generated" / "skills.manifest.json"
DEFAULT_BUILD_SCRIPT = DEFAULT_SKILLS_ROOT / "tools" / "build_manifest.py"
SUPPORTED_MANIFEST_VERSION = 2

# Runtime-парсер обязан быть не слабее schema/lint (Slice 38): manifest
# генерируется из front matter, но повреждённый/подменённый manifest не
# должен инжектить skill, который lint бы отклонил.
_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{1,63}")
_VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
_CONTENT_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
_KNOWN_MANIFEST_KEYS = frozenset({"manifest_version", "skills"})
_KNOWN_ENTRY_KEYS = frozenset(
    {
        "id",
        "version",
        "title",
        "entrypoints",
        "patterns",
        "requires",
        "dependencies",
        "supporting",
        "risk",
        "tests",
        "deprecated",
        "replaced_by",
        "path",
        "content_hash",
        "instructions",
    }
)


class SkillManifestError(RuntimeError):
    pass


def normalize_skill_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).casefold().replace("ё", "е")
    return " ".join(normalized.split())


def load_manifest(
    path: Path | None = None,
    *,
    dev_mode: bool | None = None,
) -> SkillManifest:
    manifest_path = path or DEFAULT_MANIFEST_PATH
    if dev_mode is None:
        dev_mode = os.getenv("SKILLS_DEV_MODE", "").lower() in {"1", "true", "yes"}
    if dev_mode:
        _rebuild_manifest(manifest_path)
    if not manifest_path.exists():
        raise SkillManifestError(f"Skills manifest not found: {manifest_path}")
    try:
        data = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_object_without_duplicates,
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        # Duplicate keys are ambiguous: a second "instructions"/"risk"
        # must not silently replace the first (Slice 114, same class as
        # Slice 107/110/112/113 strict-JSON boundaries).
        raise SkillManifestError(f"Skills manifest is not valid JSON: {exc}") from exc
    return _parse_manifest(data)


def _object_without_duplicates(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _rebuild_manifest(manifest_path: Path) -> None:
    repo_root = manifest_path.parents[2]
    if not DEFAULT_BUILD_SCRIPT.exists():
        raise SkillManifestError("build_manifest.py not found")
    result = subprocess.run(
        [sys.executable, str(DEFAULT_BUILD_SCRIPT)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise SkillManifestError(f"Failed to rebuild skills manifest: {message}")


def _parse_manifest(data: object) -> SkillManifest:
    if not isinstance(data, dict):
        raise SkillManifestError("Manifest payload must be an object")
    unknown = sorted(set(data) - _KNOWN_MANIFEST_KEYS)
    if unknown:
        raise SkillManifestError(f"unknown manifest keys: {unknown}")
    manifest_version = data.get("manifest_version")
    if not isinstance(manifest_version, int):
        raise SkillManifestError("manifest_version must be an integer")
    if manifest_version != SUPPORTED_MANIFEST_VERSION:
        raise SkillManifestError(
            f"Unsupported skills manifest version: {manifest_version}; "
            f"expected {SUPPORTED_MANIFEST_VERSION}"
        )
    raw_skills = data.get("skills")
    if not isinstance(raw_skills, list):
        raise SkillManifestError("skills must be a list")
    skills: list[SkillEntry] = []
    seen_ids: set[str] = set()
    for raw in raw_skills:
        if not isinstance(raw, dict):
            raise SkillManifestError("skill entry must be an object")
        entry = _parse_entry(raw)
        if entry.id in seen_ids:
            raise SkillManifestError(f"duplicate skill id in manifest: {entry.id}")
        seen_ids.add(entry.id)
        skills.append(entry)
    pattern_owners: dict[str, str] = {}
    for entry in skills:
        if entry.supporting or entry.deprecated:
            continue
        for pattern in entry.patterns:
            normalized = normalize_skill_text(pattern)
            owner = pattern_owners.setdefault(normalized, entry.id)
            if owner != entry.id:
                raise SkillManifestError(
                    f"pattern {normalized!r} claimed by both {owner} and {entry.id}"
                )
    by_id = {entry.id: entry for entry in skills}
    for entry in skills:
        if entry.replaced_by is None:
            continue
        replacement = by_id.get(entry.replaced_by)
        if replacement is None:
            raise SkillManifestError(
                f"skill {entry.id} replaced_by missing skill {entry.replaced_by}"
            )
        if replacement.deprecated:
            raise SkillManifestError(
                f"skill {entry.id} replaced_by deprecated skill {entry.replaced_by}"
            )
        if replacement.supporting:
            raise SkillManifestError(
                f"skill {entry.id} replaced_by supporting skill {entry.replaced_by}"
            )
    return SkillManifest(manifest_version=manifest_version, skills=skills)


def _parse_entry(raw: dict[str, object]) -> SkillEntry:
    unknown = sorted(set(raw) - _KNOWN_ENTRY_KEYS)
    if unknown:
        raise SkillManifestError(f"unknown skill entry keys: {unknown}")
    skill_id = _require_str(raw, "id")
    if _ID_PATTERN.fullmatch(skill_id) is None:
        raise SkillManifestError(f"skill id does not match schema pattern: {skill_id}")
    version = _require_str(raw, "version")
    title = _require_str(raw, "title")
    entrypoints = _require_str_list(raw, "entrypoints")
    patterns = _require_str_list(raw, "patterns")
    requires = _require_str_list(raw, "requires")
    dependencies = _require_str_list(raw, "dependencies")
    supporting = _require_bool(raw, "supporting")
    risk = _require_risk(raw, "risk")
    tests = _require_str_list(raw, "tests")
    path = _require_str(raw, "path")
    content_hash = _require_str(raw, "content_hash")
    instructions = _require_str(raw, "instructions")
    if not instructions.strip():
        raise SkillManifestError("instructions must be a non-empty string")
    deprecated = _optional_bool(raw, "deprecated", False)
    replaced_by = _optional_str(raw, "replaced_by")
    if _VERSION_PATTERN.fullmatch(version) is None:
        raise SkillManifestError(f"skill {skill_id} version is not semver: {version}")
    if not supporting and (not entrypoints or not patterns):
        raise SkillManifestError(
            f"workflow skill {skill_id} requires non-empty entrypoints and patterns"
        )
    if len(set(dependencies)) != len(dependencies) or any(
        _ID_PATTERN.fullmatch(dep) is None for dep in dependencies
    ):
        raise SkillManifestError(f"skill {skill_id} dependencies are invalid")
    if deprecated and replaced_by is None:
        raise SkillManifestError(f"deprecated skill {skill_id} requires replaced_by")
    if replaced_by is not None and not deprecated:
        raise SkillManifestError(f"skill {skill_id} sets replaced_by but is not deprecated")
    if replaced_by == skill_id:
        raise SkillManifestError(f"skill {skill_id} replaces itself")
    if _CONTENT_HASH_PATTERN.fullmatch(content_hash) is None:
        raise SkillManifestError(f"skill {skill_id} content_hash is not a sha256 hex digest")
    path_parts = Path(path).parts
    if (
        Path(path).is_absolute()
        or ".." in path_parts
        or not path.startswith("skills/")
        or not path.endswith("/skill.md")
    ):
        raise SkillManifestError(f"skill {skill_id} path escapes skills root: {path}")
    if path_parts[-2] != skill_id:
        raise SkillManifestError(f"skill {skill_id} path directory does not match id: {path}")
    for field, values in (
        ("entrypoints", entrypoints),
        ("patterns", patterns),
        ("requires", requires),
        ("tests", tests),
    ):
        normalized_values = [
            normalize_skill_text(value) if field == "patterns" else value for value in values
        ]
        if len(set(normalized_values)) != len(values):
            raise SkillManifestError(f"skill {skill_id} {field} has duplicates")
    for test_path in tests:
        parts = Path(test_path).parts
        if Path(test_path).is_absolute() or ".." in parts:
            raise SkillManifestError(f"skill {skill_id} tests path escapes repo: {test_path}")
    return SkillEntry(
        id=skill_id,
        version=version,
        title=title,
        entrypoints=entrypoints,
        patterns=patterns,
        requires=requires,
        dependencies=dependencies,
        supporting=supporting,
        risk=risk,
        tests=tests,
        path=path,
        content_hash=content_hash,
        instructions=instructions,
        deprecated=deprecated,
        replaced_by=replaced_by,
    )


def _require_str(raw: dict[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SkillManifestError(f"{key} must be a non-empty string")
    return value


def _require_str_list(raw: dict[str, object], key: str) -> list[str]:
    value = raw.get(key)
    if not isinstance(value, list):
        raise SkillManifestError(f"{key} must be a list")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise SkillManifestError(f"{key} must be a list of non-empty strings")
    return list(value)


def _require_risk(raw: dict[str, object], key: str) -> SkillRisk:
    value = raw.get(key)
    if value == "low":
        return "low"
    if value == "medium":
        return "medium"
    if value == "high":
        return "high"
    raise SkillManifestError("risk must be low, medium, or high")


def _optional_bool(raw: dict[str, object], key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise SkillManifestError(f"{key} must be boolean")
    return value


def _require_bool(raw: dict[str, object], key: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise SkillManifestError(f"{key} must be a boolean")
    return value


def _optional_str(raw: dict[str, object], key: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SkillManifestError(f"{key} must be a non-empty string")
    return value
