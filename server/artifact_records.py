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

# Bounded memory of evicted artifacts, per session. Retention alone
# forgets an id the moment it is trimmed, so a replay/retry of the
# evicted delivery would be stored as new and evict a live record.
# A tombstone keeps only id + version + content digest (no content),
# so the dedup decision survives eviction; the bound is larger than
# retention because a tombstone is three short fields, and once it
# falls out of this window the id is honestly forgotten again.
MAX_ARTIFACT_TOMBSTONES_PER_SESSION = 500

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


def artifact_tombstone(record: Mapping[str, JSONValue]) -> dict[str, JSONValue]:
    """The bounded residue of an evicted artifact: identity only."""
    return {
        "id": record["id"],
        "version": record["version"],
        "content_digest": record["content_digest"],
    }


def normalize_artifact_tombstone(raw: object) -> dict[str, JSONValue] | None:
    """One canonical tombstone, or None when it has no identity.

    Whitelisted fields only, like normalize_artifact: restore/import
    input is untrusted. The digest cannot be recomputed (the content
    is gone), so it is kept only when it has the shape this server
    issues (64 lowercase hex); a malformed digest degrades to None
    and the version alone still suppresses stale replays. A malformed
    version falls back to 1 rather than inventing authority.
    """
    if not isinstance(raw, Mapping):
        return None
    artifact_id = raw.get("id")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        return None
    version_raw = raw.get("version")
    version = (
        version_raw
        if isinstance(version_raw, int) and not isinstance(version_raw, bool) and version_raw >= 1
        else 1
    )
    digest_raw = raw.get("content_digest")
    digest = (
        digest_raw
        if isinstance(digest_raw, str)
        and len(digest_raw) == 64
        and all(char in "0123456789abcdef" for char in digest_raw)
        else None
    )
    return {"id": artifact_id.strip(), "version": version, "content_digest": digest}


def normalize_artifact_tombstones(
    raw_items: Iterable[object],
) -> list[dict[str, JSONValue]]:
    """Canonical tombstone list: unique ids, bounded, eviction order.

    A repeated id keeps the highest version seen (a lower-version
    duplicate must not weaken suppression) at its latest position, so
    the bound drops the longest-forgotten ids first.
    """
    by_id: dict[str, dict[str, JSONValue]] = {}
    order: list[str] = []
    for raw in raw_items:
        tombstone = normalize_artifact_tombstone(raw)
        if tombstone is None:
            continue
        artifact_id = str(tombstone["id"])
        existing = by_id.get(artifact_id)
        if existing is not None:
            order.remove(artifact_id)
            existing_version = existing["version"]
            tombstone_version = tombstone["version"]
            assert isinstance(existing_version, int) and isinstance(tombstone_version, int)
            if tombstone_version < existing_version:
                tombstone = existing
        by_id[artifact_id] = tombstone
        order.append(artifact_id)
    kept = order[-MAX_ARTIFACT_TOMBSTONES_PER_SESSION:]
    return [by_id[artifact_id] for artifact_id in kept]


def merge_artifact_tombstones(
    existing: Iterable[object],
    evicted: Iterable[Mapping[str, JSONValue]],
) -> list[dict[str, JSONValue]]:
    """Tombstones after evicting more records, bounded as a whole."""
    return normalize_artifact_tombstones(
        [*existing, *(artifact_tombstone(record) for record in evicted)]
    )


def merge_against_tombstone(
    tombstone: dict[str, JSONValue],
    incoming: dict[str, JSONValue],
) -> tuple[dict[str, JSONValue] | None, bool]:
    """Decide a delivery whose id was already evicted.

    Mirrors merge_artifact against the live record, so eviction does
    not change the semantics of the same delivery: same digest is the
    same (already removed) delivery and a lower version is a stale
    replay -- both suppressed, (None, False). New content at an equal
    version is a new delivery under the same identity and is adopted
    at the next version; a higher version is adopted as-is. An
    accepted delivery retires the tombstone (the caller removes it);
    if retention evicts it again a fresh tombstone is recorded.
    """
    if tombstone["content_digest"] is not None and (
        incoming["content_digest"] == tombstone["content_digest"]
    ):
        return None, False
    tombstone_version = tombstone["version"]
    incoming_version = incoming["version"]
    assert isinstance(tombstone_version, int) and isinstance(incoming_version, int)
    if incoming_version < tombstone_version:
        return None, False
    merged = dict(incoming)
    if incoming_version == tombstone_version:
        merged["version"] = tombstone_version + 1
    return merged, True


def normalize_artifact_state(
    raw_items: Iterable[object],
    raw_tombstones: Iterable[object] = (),
) -> tuple[list[dict[str, JSONValue]], list[dict[str, JSONValue]]]:
    """Canonical (artifacts, tombstones) for one session.

    List order is chronological delivery order. Duplicates merge by
    id (see merge_artifact); a changed redelivery moves to the newest
    position so retention keeps what was delivered last. A record
    whose id is tombstoned is decided by merge_against_tombstone: a
    replay of the evicted delivery is dropped instead of resurrecting
    it, a genuinely newer delivery retires the tombstone. Retention
    keeps the newest MAX_ARTIFACTS_PER_SESSION records; records it
    trims here become tombstones rather than being forgotten, and
    the tombstone list itself is bounded.
    """
    tombstones = normalize_artifact_tombstones(raw_tombstones)
    tombstone_by_id = {str(item["id"]): item for item in tombstones}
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
    live: list[dict[str, JSONValue]] = []
    for record in records:
        tombstone = tombstone_by_id.get(str(record["id"]))
        if tombstone is None:
            live.append(record)
            continue
        accepted_record, accepted = merge_against_tombstone(tombstone, record)
        if not accepted or accepted_record is None:
            continue
        del tombstone_by_id[str(record["id"])]
        live.append(accepted_record)
    trimmed = live[:-MAX_ARTIFACTS_PER_SESSION] if len(live) > MAX_ARTIFACTS_PER_SESSION else []
    kept = live[-MAX_ARTIFACTS_PER_SESSION:]
    remaining = [item for item in tombstones if str(item["id"]) in tombstone_by_id]
    return kept, merge_artifact_tombstones(remaining, trimmed)


def normalize_artifacts(
    raw_items: Iterable[object],
) -> list[dict[str, JSONValue]]:
    """Canonical artifact list only (see normalize_artifact_state)."""
    return normalize_artifact_state(raw_items)[0]
