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


#: Directory holding non-owner fallback workspaces, next to (never
#: inside) the owner's legacy ``sandbox/`` area. The owner's fs/image
#: tool root is the whole ``sandbox/`` tree, so member trees under it
#: would be readable/writable by the owner's ordinary tools; admin
#: role alone is not a delegation grant over member files.
PRINCIPAL_WORKSPACES_DIRNAME = "sandbox-principals"


def principal_workspaces_root(legacy_workspace_root: Path) -> Path:
    """Root of all non-owner fallback workspaces.

    For the legacy owner root ``<project>/sandbox/project`` this is
    ``<project>/sandbox-principals``: a sibling of ``sandbox/``, so no
    member tree is inside the owner's tool root and no member's own
    area (``sandbox-principals/<hash>/``) contains a sibling member.
    """
    return legacy_workspace_root.parent.parent / PRINCIPAL_WORKSPACES_DIRNAME


def principal_workspace_root(
    *,
    principal_id: str,
    owner_principal_id: str,
    legacy_workspace_root: Path,
) -> Path:
    """Fallback sandbox workspace root for one principal.

    The owner keeps the legacy ``sandbox/project`` root; every other
    principal gets ``sandbox-principals/<sha256(principal)>/project``
    outside the owner's ``sandbox/`` tool area. Without a managed
    workspace pool this is the only separation between principals'
    sandbox files, so it must never fall back to the shared legacy
    root for a non-owner, nor place member files where the owner's
    ordinary fs tool can reach them.
    """
    normalized_principal, normalized_owner = _normalized_principal_pair(
        principal_id, owner_principal_id
    )
    if normalized_principal == normalized_owner:
        return legacy_workspace_root
    return (
        principal_workspaces_root(legacy_workspace_root)
        / principal_hash(normalized_principal)
        / legacy_workspace_root.name
    )


def is_foreign_principal_workspace(
    candidate: Path,
    *,
    principal_id: str,
    owner_principal_id: str,
    legacy_workspace_root: Path,
) -> bool:
    """True when ``candidate`` is another principal's sandbox tree.

    Covers both directions: a member pointing at the owner's legacy
    ``sandbox/`` tree, and anyone (owner included) pointing at a
    member tree under ``sandbox-principals/`` that is not their own
    root. The pre-separation ``sandbox/principals/`` location counts
    as foreign too, so a persisted root from that layout is replaced
    instead of re-granting the tree. Roots outside both sandbox trees
    keep index/yolo semantics and are not foreign.
    """
    normalized_principal, normalized_owner = _normalized_principal_pair(
        principal_id, owner_principal_id
    )
    resolved = candidate.expanduser().resolve()
    own_root = principal_workspace_root(
        principal_id=normalized_principal,
        owner_principal_id=normalized_owner,
        legacy_workspace_root=legacy_workspace_root,
    ).resolve()
    if resolved.is_relative_to(own_root):
        return False
    legacy_sandbox = legacy_workspace_root.parent.resolve()
    if resolved.is_relative_to(principal_workspaces_root(legacy_workspace_root).resolve()):
        return True
    if resolved.is_relative_to(legacy_sandbox / "principals"):
        return True
    return normalized_principal != normalized_owner and resolved.is_relative_to(legacy_sandbox)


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
