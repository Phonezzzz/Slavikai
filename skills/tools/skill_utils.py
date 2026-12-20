from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jsonschema
import yaml

SchemaData = dict[str, object]

#: Front-matter keys defined by ``skills/_schema/skill.schema.json``
#: (``additionalProperties: false``). Unknown keys must be rejected here:
#: ``validate_front_matter`` builds its payload from known fields only, so
#: without this check a typo'd key (e.g. ``dependecies``) would be silently
#: dropped and the skill would ship without the intended metadata.
KNOWN_FRONT_MATTER_KEYS = frozenset(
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
    }
)


@dataclass(frozen=True)
class SkillFrontMatter:
    id: str
    version: str
    title: str
    entrypoints: list[str]
    patterns: list[str]
    requires: list[str]
    dependencies: list[str]
    supporting: bool
    risk: str
    tests: list[str]
    deprecated: bool
    replaced_by: str | None


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys.

    PyYAML silently keeps the last value, so a duplicated front-matter
    key (e.g. two ``risk:`` lines) would ship whichever came last
    instead of failing lint.
    """


def _construct_unique_mapping(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise yaml.YAMLError(f"duplicate key in mapping: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _load_yaml_unique(text: str) -> object:
    return yaml.load(text, Loader=_UniqueKeyLoader)


def iter_skill_files(skills_root: Path) -> list[Path]:
    skill_paths: list[Path] = []
    for path in skills_root.rglob("skill.md"):
        if _is_ignored_path(path):
            continue
        skill_paths.append(path)
    return sorted(skill_paths)


def load_schema(schema_path: Path) -> SchemaData:
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    data = schema_path.read_text(encoding="utf-8")
    raw_schema = yaml.safe_load(data)
    if not isinstance(raw_schema, dict):
        raise ValueError("Schema must be a JSON object")
    return _normalize_keys(raw_schema, schema_path)


def parse_front_matter(path: Path) -> SkillFrontMatter:
    raw = path.read_text(encoding="utf-8")
    front_text = _extract_front_matter(raw, path)
    front = _load_yaml_unique(front_text)
    if not isinstance(front, dict):
        raise ValueError(f"Front matter must be a mapping: {path}")
    normalized = _normalize_keys(front, path)
    return _coerce_front_matter(normalized, path)


def parse_instructions(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Front matter must start at top of file: {path}")
    for idx in range(1, len(lines)):
        if lines[idx].strip() != "---":
            continue
        instructions = "\n".join(lines[idx + 1 :]).strip()
        if not instructions:
            raise ValueError(f"Skill instructions body must be non-empty: {path}")
        return instructions
    raise ValueError(f"Front matter closing marker not found: {path}")


def validate_front_matter(front: SkillFrontMatter, schema: SchemaData, path: Path) -> None:
    payload: dict[str, object] = {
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
    }
    if front.replaced_by is not None:
        payload["replaced_by"] = front.replaced_by
    jsonschema.validate(instance=payload, schema=schema)


def _extract_front_matter(text: str, path: Path) -> str:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Front matter must start at top of file: {path}")
    end_index = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_index = idx
            break
    if end_index is None:
        raise ValueError(f"Front matter closing marker not found: {path}")
    return "\n".join(lines[1:end_index])


def _normalize_keys(raw: dict[object, object], path: Path) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError(f"Front matter keys must be strings: {path}")
        normalized[key] = value
    return normalized


def _coerce_front_matter(front: dict[str, object], path: Path) -> SkillFrontMatter:
    unknown = sorted(set(front) - KNOWN_FRONT_MATTER_KEYS)
    if unknown:
        raise ValueError(f"Unknown front matter keys {unknown}: {path}")
    return SkillFrontMatter(
        id=_require_str(front, "id", path),
        version=_require_str(front, "version", path),
        title=_require_str(front, "title", path),
        entrypoints=_require_str_list_field(front, "entrypoints", path),
        patterns=_require_str_list_field(front, "patterns", path),
        requires=_require_str_list_field(front, "requires", path),
        dependencies=_require_str_list_field(front, "dependencies", path),
        supporting=_require_bool(front, "supporting", path),
        risk=_require_str(front, "risk", path),
        tests=_require_str_list_field(front, "tests", path),
        deprecated=_optional_bool(front, "deprecated", path, False),
        replaced_by=_optional_str(front, "replaced_by", path),
    )


def _require_str(front: dict[str, object], key: str, path: Path) -> str:
    value = front.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string: {path}")
    return value


def _require_str_list_field(
    front: dict[str, object],
    key: str,
    path: Path,
) -> list[str]:
    value = front.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list: {path}")
    items = [item for item in value if isinstance(item, str) and item]
    if len(items) != len(value):
        raise ValueError(f"{key} must contain only strings: {path}")
    return items


def _require_bool(front: dict[str, object], key: str, path: Path) -> bool:
    value = front.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be boolean: {path}")
    return value


def _optional_bool(front: dict[str, object], key: str, path: Path, default: bool) -> bool:
    value = front.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be boolean: {path}")
    return value


def _optional_str(front: dict[str, object], key: str, path: Path) -> str | None:
    value = front.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string: {path}")
    return value


def _is_ignored_path(path: Path) -> bool:
    parts = set(path.parts)
    if "_candidates" in parts or "_generated" in parts:
        return True
    if "tools" in parts or "_schema" in parts:
        return True
    return False
