from __future__ import annotations

import hashlib
import json
import math
from array import array
from dataclasses import dataclass

from memory.canonical_atom_store import CanonicalAtomStore
from memory.vector_index import VectorIndex, VectorRecord
from shared.canonical_atom_models import AtomStatus, CanonicalAtom


@dataclass(frozen=True)
class VectorRebuildReport:
    """Outcome of a full derived-index rebuild or a verify-only pass.

    ``digest`` covers the actual persisted rows (path, content, embedding,
    meta revision), so deleting the namespace and rebuilding from the
    canonical atoms must reproduce the same digest with a deterministic
    embedding model; that equality is the rebuild proof. ``problems``
    names every way the persisted index disagrees with the canonical
    atoms instead of collapsing disagreement into a boolean.
    """

    requested: int
    synced: int
    skipped_stale: tuple[str, ...]
    removed_stale: tuple[str, ...]
    indexed: tuple[str, ...]
    problems: tuple[str, ...]
    digest: str

    @property
    def verified(self) -> bool:
        return not self.problems and not self.skipped_stale


class AtomEmbeddingIndex:
    def __init__(self, vector_index: VectorIndex, store: CanonicalAtomStore) -> None:
        self._vector_index = vector_index
        self._store = store
        store.bind_vectors(vector_index.db_path)

    @property
    def namespace(self) -> str:
        return "atoms"

    def sync_atom(self, atom: CanonicalAtom) -> bool:
        # Encoding never holds a database transaction; publication revalidates revision.
        embedding = (
            b""
            if atom.status is AtomStatus.DEPRECATED
            else self._vector_index.encode_text(self._embedding_text(atom))
        )
        return self._store.publish_vector(
            atom,
            embedding,
            content=self._embedding_text(atom),
            namespace="atoms",
            max_records=self._vector_index.max_records,
            max_total_records=self._vector_index.max_total_records,
        )

    def rebuild(self, atoms: list[CanonicalAtom]) -> VectorRebuildReport:
        """Rebuild the whole ``atoms`` namespace from the canonical atoms.

        The caller must pass the complete atom set: rows whose stable_key
        is absent (deleted atoms, deprecated atoms, leftovers of an older
        index) are removed, so the namespace afterwards contains exactly
        the non-deprecated atoms given. Atoms whose revision no longer
        matches the store are reported in ``skipped_stale`` and surface
        as verify problems, never silently indexed from stale content.
        """
        unique = _unique_atoms(atoms)
        synced = 0
        skipped: list[str] = []
        for atom in unique:
            if self.sync_atom(atom):
                synced += 1
            else:
                skipped.append(atom.stable_key)
        expected = {atom.stable_key for atom in unique if atom.status is not AtomStatus.DEPRECATED}
        removed: list[str] = []
        for record in self._vector_index.list_namespace(self.namespace):
            if record.path in expected or record.path in removed:
                continue
            # Only delete when canonical state agrees the row is stale;
            # an atom created/reactivated after the input snapshot keeps
            # its vector and verify reports it as unexpected.
            if self._store.clear_vector_if_stale(record.path):
                removed.append(record.path)
        report = self._verify(unique)
        return VectorRebuildReport(
            requested=len(unique),
            synced=synced,
            skipped_stale=tuple(sorted(skipped)),
            removed_stale=tuple(sorted(removed)),
            indexed=report.indexed,
            problems=report.problems,
            digest=report.digest,
        )

    def verify(self, atoms: list[CanonicalAtom]) -> VectorRebuildReport:
        """Verify-only pass: does the persisted index match these atoms?"""
        return self._verify(_unique_atoms(atoms))

    def _verify(self, atoms: list[CanonicalAtom]) -> VectorRebuildReport:
        expected = {
            atom.stable_key: atom for atom in atoms if atom.status is not AtomStatus.DEPRECATED
        }
        problems: list[str] = []
        try:
            records = self._vector_index.list_namespace(self.namespace)
        except ValueError as exc:
            records = []
            problems.append(str(exc))
        by_path: dict[str, list[VectorRecord]] = {}
        for record in records:
            by_path.setdefault(record.path, []).append(record)
        for path in sorted(set(expected) - set(by_path)):
            problems.append(f"missing vector for {path}")
        for path in sorted(set(by_path) - set(expected)):
            problems.append(f"unexpected vector for {path}")
        dimensions: set[int] = set()
        for path, rows in sorted(by_path.items()):
            if len(rows) > 1:
                problems.append(f"duplicate vectors for {path}: {len(rows)}")
            atom = expected.get(path)
            for record in rows:
                if not record.embedding:
                    problems.append(f"empty embedding for {path}")
                elif len(record.embedding) % 4 or not _finite_float32(record.embedding):
                    problems.append(f"malformed embedding for {path}")
                dimensions.add(len(record.embedding))
                if atom is None:
                    continue
                if record.content != self._embedding_text(atom)[:5000]:
                    problems.append(f"stale content for {path}")
                if record.meta.get("stable_key") != path:
                    problems.append(f"meta stable_key mismatch for {path}")
                if record.meta.get("revision") != atom.revision:
                    problems.append(f"meta revision mismatch for {path}")
        if len(dimensions) > 1:
            problems.append(f"inconsistent embedding sizes: {sorted(dimensions)}")
        return VectorRebuildReport(
            requested=len(atoms),
            synced=0,
            skipped_stale=(),
            removed_stale=(),
            indexed=tuple(sorted(by_path)),
            problems=tuple(problems),
            digest=_records_digest(records),
        )

    def _embedding_text(self, atom: CanonicalAtom) -> str:
        value_preview = json.dumps(atom.value_json, ensure_ascii=False, sort_keys=True)
        if len(value_preview) > 400:
            value_preview = value_preview[:400]
        parts = [
            f"key: {atom.stable_key}",
            f"type: {atom.claim_type.value}",
            f"summary: {atom.summary_text}",
            f"value: {value_preview}",
        ]
        return "\n".join(parts)


def _unique_atoms(atoms: list[CanonicalAtom]) -> list[CanonicalAtom]:
    by_key: dict[str, CanonicalAtom] = {}
    for atom in atoms:
        existing = by_key.get(atom.stable_key)
        if existing is not None and existing != atom:
            raise ValueError(f"conflicting atoms for stable_key {atom.stable_key} in rebuild input")
        by_key[atom.stable_key] = atom
    return [by_key[key] for key in sorted(by_key)]


def _records_digest(records: list[VectorRecord]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item.path):
        digest.update(record.path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(record.content.encode("utf-8")).digest())
        digest.update(hashlib.sha256(record.embedding).digest())
        revision = record.meta.get("revision")
        digest.update(str(revision).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _finite_float32(embedding: bytes) -> bool:
    values = array("f")
    values.frombytes(embedding)
    return all(math.isfinite(value) for value in values)
