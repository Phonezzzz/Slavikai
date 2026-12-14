from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping

from shared.models import JSONValue

# Retention for system output artifacts, per session. Artifacts carry their
# full content (file artifacts twice: content + file_content), so an
# unbounded list grows the persisted snapshot and every state payload
# without limit. The newest records win; trimming is published to
# subscribers as artifacts.removed by the hub, never silent.
MAX_ARTIFACTS_PER_SESSION = 100

_DIGEST_FIELDS = (
    "artifact_kind",
    "title",
    "content",
    "file_name",
    "file_ext",
    "language",
    "file_content",
    "display_target",
)


def artifact_content_digest(record: Mapping[str, JSONValue]) -> str:
    """Digest of the deliverable payload, recomputed server-side.

    A supplied digest is never trusted (import/restore input is untrusted):
    identity is the artifact id, sameness of a redelivery is this digest.
    """
    canonical = {field: record.get(field) for field in _DIGEST_FIELDS}
    encoded = json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _optional_string(value: JSONValue) -> str | None:
    return value if isinstance(value, str) and value else None


def normalize_artifact(raw: object) -> dict[str, JSONValue] | None:
    """One canonical artifact record, or None when it has no identity.

    Whitelisted fields only: import/restore input must not smuggle
    arbitrary nested payloads into the persisted snapshot. Legacy records
    without version/digest are adopted as version 1 with a recomputed
    digest; a malformed version likewise falls back to 1 rather than
    inventing authority.
    """
    if not isinstance(raw, Mapping):
        return None
    artifact_id = raw.get("id")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        return None
    if raw.get("kind") != "output":
        return None
    content = raw.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    title_raw = raw.get("title")
    title = (
        title_raw.strip()
        if isinstance(title_raw, str) and title_raw.strip()
        else next((line.strip() for line in content.splitlines() if line.strip()), "Result")[:80]
    )
    version_raw = raw.get("version")
    version = (
        version_raw
        if isinstance(version_raw, int) and not isinstance(version_raw, bool) and version_raw >= 1
        else 1
    )
    created_at = raw.get("created_at")
    record: dict[str, JSONValue] = {
        "id": artifact_id.strip(),
        "kind": "output",
        "artifact_kind": "file" if raw.get("artifact_kind") == "file" else "text",
        "title": title,
        "content": content,
        "file_name": _optional_string(raw.get("file_name")),
        "file_ext": _optional_string(raw.get("file_ext")),
        "language": _optional_string(raw.get("language")),
        "file_content": _optional_string(raw.get("file_content")),
        "created_at": created_at if isinstance(created_at, str) and created_at.strip() else None,
        "display_target": "canvas" if raw.get("display_target") == "canvas" else "chat",
        "version": version,
    }
    record["content_digest"] = artifact_content_digest(record)
    return record


def merge_artifact(
    existing: dict[str, JSONValue],
    incoming: dict[str, JSONValue],
) -> tuple[dict[str, JSONValue], bool]:
    """Merge a redelivery of the same artifact id.

    Returns (record, changed). Same digest is the same delivery: the
    stored record wins unchanged (idempotent replay). A lower version
    with different content is a stale replay of a superseded delivery
    and must not roll the artifact back. Equal version with different
    content is a new delivery under the same identity: the hub assigns
    the next version so versions stay monotonic per id. A higher
    supplied version is adopted as-is.
    """
    if incoming["content_digest"] == existing["content_digest"]:
        return existing, False
    existing_version = existing["version"]
    incoming_version = incoming["version"]
    assert isinstance(existing_version, int) and isinstance(incoming_version, int)
    if incoming_version < existing_version:
        return existing, False
    merged = dict(incoming)
    if incoming_version == existing_version:
        merged["version"] = existing_version + 1
    return merged, True


def normalize_artifacts(
    raw_items: Iterable[object],
) -> list[dict[str, JSONValue]]:
    """Canonical artifact list: unique ids, monotonic versions, bounded.

    List order is chronological delivery order. Duplicates merge by id
    (see merge_artifact); a changed redelivery moves to the newest
    position so retention keeps what was delivered last. Retention
    keeps the newest MAX_ARTIFACTS_PER_SESSION records.
    """
    records: list[dict[str, JSONValue]] = []
    positions: dict[str, int] = {}
    for raw in raw_items:
        record = normalize_artifact(raw)
        if record is None:
            continue
        artifact_id = str(record["id"])
        position = positions.get(artifact_id)
        if position is None:
            positions[artifact_id] = len(records)
            records.append(record)
            continue
        merged, changed = merge_artifact(records[position], record)
        if not changed:
            continue
        records.pop(position)
        records.append(merged)
        positions = {str(item["id"]): index for index, item in enumerate(records)}
    return records[-MAX_ARTIFACTS_PER_SESSION:]
