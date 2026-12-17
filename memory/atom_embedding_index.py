from __future__ import annotations

import hashlib
import json
import math
from array import array
from dataclasses import dataclass, replace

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

    ``snapshot_digest`` names the canonical atom set (stable_key,
    revision, status) the report was computed against.
    ``snapshot_stale`` is set by the ``*_from_store`` paths when the
    canonical store changed between reading that snapshot and
    finishing the pass: the report then describes the named snapshot,
    not the current index, and ``verified`` is False even if the
    snapshot itself was consistent. Direct ``rebuild``/``verify``
    report on the caller-supplied set and do not claim store freshness.
    """

    requested: int
    synced: int
    skipped_stale: tuple[str, ...]
    removed_stale: tuple[str, ...]
    indexed: tuple[str, ...]
    problems: tuple[str, ...]
    digest: str
    snapshot_digest: str = ""
    snapshot_stale: bool = False

    @property
    def verified(self) -> bool:
        return not self.problems and not self.skipped_stale and not self.snapshot_stale


class VectorRebuildEgressError(RuntimeError):
    """Rebuild would send atom texts to a remote embeddings provider.

    Recovery must not become silent mass egress: the caller has to opt
    in explicitly (``allow_remote_egress=True``) on top of whatever
    credential delegation the provider already requires.
    """

    code = "vector_rebuild_remote_egress_not_allowed"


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

    def rebuild(
        self, atoms: list[CanonicalAtom], *, allow_remote_egress: bool = False
    ) -> VectorRebuildReport:
        """Rebuild the whole ``atoms`` namespace from the canonical atoms.

        The caller must pass the complete atom set: rows whose stable_key
        is absent (deleted atoms, deprecated atoms, leftovers of an older
        index) are removed, so the namespace afterwards contains exactly
        the non-deprecated atoms given. Atoms whose revision no longer
        matches the store are reported in ``skipped_stale`` and surface
        as verify problems, never silently indexed from stale content.
        """
        unique = _unique_atoms(atoms)
        if (
            self._vector_index.provider != "local"
            and allow_remote_egress is not True
            and any(atom.status is not AtomStatus.DEPRECATED for atom in unique)
        ):
            raise VectorRebuildEgressError(
                "vector rebuild with remote embeddings provider "
                f"{self._vector_index.provider!r} requires explicit "
                "allow_remote_egress=True"
            )
        synced = 0
        skipped: list[str] = []
        failures: list[str] = []
        for atom in unique:
            try:
                published = self.sync_atom(atom)
            except Exception as exc:  # noqa: BLE001 - report, never silent partial
                failures.append(
                    f"sync failed for {atom.stable_key}: {type(exc).__name__}: {str(exc)[:120]}"
                )
                continue
            if published:
                synced += 1
            else:
                skipped.append(atom.stable_key)
        expected = {atom.stable_key for atom in unique if atom.status is not AtomStatus.DEPRECATED}
        removed: list[str] = []
        # Raw paths: cleanup must remove corrupt-meta / NULL-path rows
        # that the strict list_namespace refuses to parse, otherwise
        # recovery cannot repair exactly the damage it exists for.
        for path in self._vector_index.list_namespace_paths(self.namespace):
            if path in expected or path in removed:
                continue
            # Only delete when canonical state agrees the row is stale;
            # an atom created/reactivated after the input snapshot keeps
            # its vector and verify reports it as unexpected.
            if self._store.clear_vector_if_stale(path):
                removed.append(path)
        report = self._verify(unique)
        return VectorRebuildReport(
            requested=len(unique),
            synced=synced,
            skipped_stale=tuple(sorted(skipped)),
            removed_stale=tuple(sorted(removed)),
            indexed=report.indexed,
            problems=tuple(failures) + report.problems,
            digest=report.digest,
            snapshot_digest=_canonical_snapshot_digest(unique),
        )

    def rebuild_from_store(self, *, allow_remote_egress: bool = False) -> VectorRebuildReport:
        """Recover the ``atoms`` namespace from this principal's store.

        The complete atom set is read from the canonical store with
        cursor pagination (no silent ``list_atoms`` limit), so recovery
        cannot quietly drop atoms beyond the first page. With a remote
        embeddings provider every atom text would leave the machine:
        that requires explicit ``allow_remote_egress=True`` and is
        refused before the first encode otherwise. Other namespaces
        (code/docs) are untouched; the store/vector paths are already
        principal-scoped by construction.
        """
        atoms = self._all_atoms()
        report = self.rebuild(atoms, allow_remote_egress=allow_remote_egress is True)
        return self._mark_snapshot_stale(report, atoms, operation="rebuild")

    def verify_from_store(self) -> VectorRebuildReport:
        """Verify-only recovery check over the complete principal store."""
        atoms = self._all_atoms()
        report = self.verify(atoms)
        return self._mark_snapshot_stale(report, atoms, operation="verify")

    def _mark_snapshot_stale(
        self,
        report: VectorRebuildReport,
        snapshot_atoms: list[CanonicalAtom],
        *,
        operation: str,
    ) -> VectorRebuildReport:
        """Назвать устаревание снимка, а не выдавать его за текущий индекс.

        Транзакция снимка не держится на время embedding; вместо этого
        канон перечитывается после прохода. Если набор атомов изменился,
        отчёт честно относится к названному snapshot_digest, а не к
        текущему состоянию, и verified становится False.
        """
        snapshot_digest = _canonical_snapshot_digest(snapshot_atoms)
        current_digest = _canonical_snapshot_digest(self._all_atoms())
        if current_digest == snapshot_digest:
            return replace(report, snapshot_digest=snapshot_digest)
        return replace(
            report,
            snapshot_digest=snapshot_digest,
            snapshot_stale=True,
            problems=report.problems
            + (
                f"canonical snapshot changed during {operation}: "
                f"report covers snapshot {snapshot_digest}, "
                f"current canonical set is {current_digest}",
            ),
        )

    def _all_atoms(self) -> list[CanonicalAtom]:
        # One immediate transaction = one snapshot: a concurrent
        # insert behind the cursor or an atom_id-changing update must
        # not produce a verified report over a silently partial set.
        atoms: list[CanonicalAtom] = []
        after: str | None = None
        with self._store.transaction():
            while True:
                page, after = self._store.list_page(after=after, limit=100)
                atoms.extend(page)
                if after is None:
                    return atoms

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
                elif len(record.embedding) % 4 or not _usable_float32(record.embedding):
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
                if record.meta.get("atom_id") not in (None, atom.atom_id):
                    problems.append(f"meta atom_id mismatch for {path}")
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
            snapshot_digest=_canonical_snapshot_digest(atoms),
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


def _canonical_snapshot_digest(atoms: list[CanonicalAtom]) -> str:
    """Digest набора канона, против которого посчитан отчёт.

    Только идентичность и ревизия (stable_key, revision, status):
    добавление, удаление, deprecate или любая правка атома меняют
    digest, порядок входного списка — нет.
    """
    digest = hashlib.sha256()
    for atom in sorted(atoms, key=lambda item: item.stable_key):
        digest.update(atom.stable_key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(atom.revision.encode("utf-8"))
        digest.update(b"\0")
        digest.update(atom.status.value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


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


def _usable_float32(embedding: bytes) -> bool:
    values = array("f")
    values.frombytes(embedding)
    return all(math.isfinite(value) for value in values) and any(values)
