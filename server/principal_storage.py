from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PrincipalStoragePaths:
    memory_db: Path
    vectors_db: Path
    memory_companion_db: Path
    memory_categories_db: Path
    canonical_atoms_db: Path


def _normalized_principal_pair(principal_id: str, owner_principal_id: str) -> tuple[str, str]:
    normalized_principal = principal_id.strip()
    normalized_owner = owner_principal_id.strip()
    if not normalized_principal:
        raise ValueError("principal_id must be non-empty")
    if not normalized_owner:
        raise ValueError("owner_principal_id must be non-empty")
    return normalized_principal, normalized_owner


def principal_hash(principal_id: str) -> str:
    return hashlib.sha256(principal_id.strip().encode("utf-8")).hexdigest()


def principal_workspace_root(
    *,
    principal_id: str,
    owner_principal_id: str,
    legacy_workspace_root: Path,
) -> Path:
    """Fallback sandbox workspace root for one principal.

    The owner keeps the legacy ``sandbox/project`` root; every other
    principal gets ``sandbox/principals/<sha256(principal)>/project``
    next to it, mirroring :func:`principal_storage_paths` for memory.
    Without a managed workspace pool this is the only separation
    between principals' sandbox files, so it must never fall back to
    the shared legacy root for a non-owner.
    """
    normalized_principal, normalized_owner = _normalized_principal_pair(
        principal_id, owner_principal_id
    )
    if normalized_principal == normalized_owner:
        return legacy_workspace_root
    return (
        legacy_workspace_root.parent
        / "principals"
        / principal_hash(normalized_principal)
        / legacy_workspace_root.name
    )


def principal_storage_paths(
    *,
    principal_id: str,
    owner_principal_id: str,
    memory_root: Path,
) -> PrincipalStoragePaths:
    normalized_principal, normalized_owner = _normalized_principal_pair(
        principal_id, owner_principal_id
    )

    root = memory_root
    if normalized_principal != normalized_owner:
        root = memory_root / "principals" / principal_hash(normalized_principal)

    return PrincipalStoragePaths(
        memory_db=root / "memory.db",
        vectors_db=root / "vectors.db",
        memory_companion_db=root / "memory_companion.db",
        memory_categories_db=root / "memory_categories.db",
        canonical_atoms_db=root / "canonical_atoms.db",
    )
