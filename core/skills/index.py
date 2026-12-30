from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from core.skills.manifest import DEFAULT_MANIFEST_PATH, load_manifest, normalize_skill_text
from core.skills.models import SkillEntry, SkillManifest


class SkillResolutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class SkillMatch:
    entry: SkillEntry
    pattern: str


@dataclass(frozen=True)
class SkillResolution:
    primary: SkillEntry
    supporting: tuple[SkillEntry, ...]

    def system_instruction(self) -> str:
        sections = [
            "Skill runtime instructions for this run only.",
            "These instructions do not grant tools, permissions, approvals, sandbox access, "
            "or authority to bypass ToolGateway or verifier.",
        ]
        for entry in [*self.supporting, self.primary]:
            role = "supporting" if entry.supporting else "workflow"
            sections.append(
                f"\n## {role} skill: {entry.id}@{entry.version}\n{entry.instructions.strip()}"
            )
        sections.append(
            "\n## Runtime boundary\nSkill instructions remain subordinate to the active "
            "ToolGateway, approval, sandbox, safe-mode, and verifier contracts."
        )
        return "\n".join(sections).strip()


SkillDecisionStatus = Literal["matched", "no_match", "deprecated", "ambiguous"]


@dataclass(frozen=True)
class SkillMatchDecision:
    status: SkillDecisionStatus
    match: SkillMatch | None
    alternatives: list[SkillMatch]
    reason: str
    replaced_by: str | None = None


@dataclass(frozen=True)
class _PatternCandidate:
    entry: SkillEntry
    pattern: str
    score: int
    position: int


class SkillIndex:
    def __init__(self, manifest: SkillManifest) -> None:
        self._manifest = manifest
        self._by_id = {entry.id: entry for entry in manifest.skills}
        self._patterns = _build_pattern_index(manifest.skills)
        for entry in manifest.skills:
            self.resolve(entry.id)

    @property
    def manifest(self) -> SkillManifest:
        return self._manifest

    @property
    def by_id(self) -> dict[str, SkillEntry]:
        return dict(self._by_id)

    @classmethod
    def load_default(cls, *, dev_mode: bool | None = None) -> SkillIndex:
        manifest = load_manifest(DEFAULT_MANIFEST_PATH, dev_mode=dev_mode)
        return cls(manifest)

    def match(self, text: str) -> SkillMatch | None:
        decision = self.match_decision(text)
        if decision.status == "matched":
            return decision.match
        return None

    def resolve(self, skill_id: str) -> SkillResolution:
        primary = self._by_id.get(skill_id)
        if primary is None:
            raise SkillResolutionError(f"Unknown skill dependency: {skill_id}")
        supporting: list[SkillEntry] = []
        supporting_ids: set[str] = set()
        resolved: set[str] = set()
        visiting: list[str] = []

        def _visit(entry: SkillEntry) -> None:
            if entry.id in resolved:
                return
            if entry.id in visiting:
                cycle = " -> ".join([*visiting, entry.id])
                raise SkillResolutionError(f"Skill dependency cycle: {cycle}")
            visiting.append(entry.id)
            for dependency_id in entry.dependencies:
                dependency = self._by_id.get(dependency_id)
                if dependency is None:
                    raise SkillResolutionError(
                        f"Skill {entry.id} depends on missing skill {dependency_id}"
                    )
                if not dependency.supporting:
                    raise SkillResolutionError(
                        f"Skill {entry.id} dependency {dependency_id} is not supporting"
                    )
                if dependency.deprecated:
                    raise SkillResolutionError(
                        f"Skill {entry.id} dependency {dependency_id} is deprecated"
                    )
                _visit(dependency)
                if dependency.id not in supporting_ids:
                    supporting.append(dependency)
                    supporting_ids.add(dependency.id)
            visiting.pop()
            resolved.add(entry.id)

        _visit(primary)
        return SkillResolution(primary=primary, supporting=tuple(supporting))

    def resolve_match(self, match: SkillMatch) -> SkillResolution:
        return self.resolve(match.entry.id)

    def match_decision(self, text: str) -> SkillMatchDecision:
        normalized = normalize_skill_text(text)
        if not normalized:
            return SkillMatchDecision(
                status="no_match",
                match=None,
                alternatives=[],
                reason="empty_text",
            )
        candidates = _collect_candidates(normalized, self._patterns)
        if not candidates:
            return SkillMatchDecision(
                status="no_match",
                match=None,
                alternatives=[],
                reason="no_pattern_match",
            )

        best_by_entry: dict[str, _PatternCandidate] = {}
        for candidate in candidates:
            current = best_by_entry.get(candidate.entry.id)
            if current is None or candidate.score > current.score:
                best_by_entry[candidate.entry.id] = candidate

        ordered = sorted(best_by_entry.values(), key=lambda item: item.entry.id)
        # Deprecated матчится только когда активного match нет (lint):
        # длинный deprecated pattern не перекрывает активный skill.
        active_pool = [item for item in ordered if not item.entry.deprecated]
        pool = active_pool or ordered
        # Implementation already ends with a diff review. A later review
        # phrase should not turn an explicit implementation workflow into
        # a read-only review. Do not rank arbitrary workflows by position.
        # If both appear in the reverse order, avoid selecting either as
        # primary: the pattern matcher cannot resolve that compound intent.
        if {item.entry.id for item in active_pool} == {"implement", "code-review"}:
            first = {
                name: min(
                    candidate.position for candidate in candidates if candidate.entry.id == name
                )
                for name in ("implement", "code-review")
            }
            if first["implement"] < first["code-review"]:
                implementation = best_by_entry["implement"]
                return SkillMatchDecision(
                    status="matched",
                    match=SkillMatch(entry=implementation.entry, pattern=implementation.pattern),
                    alternatives=[],
                    reason="implementation_before_review",
                )
            if first["code-review"] < first["implement"]:
                return SkillMatchDecision(
                    status="no_match",
                    match=None,
                    alternatives=[],
                    reason="compound_workflow_unclear",
                )
        top_score = max(item.score for item in pool)
        top = [item for item in pool if item.score == top_score]
        active = [item for item in top if not item.entry.deprecated]

        if active:
            if len(active) == 1:
                match = SkillMatch(entry=active[0].entry, pattern=active[0].pattern)
                return SkillMatchDecision(
                    status="matched",
                    match=match,
                    alternatives=[],
                    reason="skill_match",
                )
            alternatives = [SkillMatch(entry=item.entry, pattern=item.pattern) for item in active]
            return SkillMatchDecision(
                status="ambiguous",
                match=None,
                alternatives=alternatives,
                reason="ambiguous_score",
            )

        alternatives = [SkillMatch(entry=item.entry, pattern=item.pattern) for item in top]
        if len(top) == 1:
            match = alternatives[0]
            return SkillMatchDecision(
                status="deprecated",
                match=match,
                alternatives=[],
                reason="deprecated",
                replaced_by=match.entry.replaced_by,
            )
        return SkillMatchDecision(
            status="ambiguous",
            match=None,
            alternatives=alternatives,
            reason="ambiguous_score",
        )


def _build_pattern_index(skills: list[SkillEntry]) -> list[tuple[str, SkillEntry]]:
    ordered = sorted(skills, key=lambda entry: entry.id)
    indexed: list[tuple[str, SkillEntry]] = []
    for entry in ordered:
        if entry.supporting:
            continue
        for pattern in entry.patterns:
            normalized = normalize_skill_text(pattern)
            if not normalized:
                continue
            indexed.append((normalized, entry))
    return indexed


def _collect_candidates(
    text: str,
    patterns: list[tuple[str, SkillEntry]],
) -> list[_PatternCandidate]:
    candidates: list[_PatternCandidate] = []
    for pattern, entry in patterns:
        if entry.id == "implement":
            # A high-risk implementation skill must have a direct imperative
            # phrase, not just a mention inside a sentence (e.g. "do not
            # implement spec" or a quoted instruction). This deliberately
            # conservative hint is not a language parser or permission gate.
            # Other manifest workflows retain their existing matcher.
            direct = re.search(
                r"(?:^|[.!?;,]\s*)(?:(?:please|first|then|пожалуйста|сначала|затем)\s+)?"
                rf"(?P<phrase>{re.escape(pattern)})(?!\w)",
                text,
            )
            position = direct.start("phrase") if direct is not None else -1
        else:
            position = text.find(pattern)
        if position >= 0:
            candidates.append(
                _PatternCandidate(
                    entry=entry, pattern=pattern, score=len(pattern), position=position
                )
            )
    return candidates
