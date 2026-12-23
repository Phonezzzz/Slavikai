from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from config.skills_config import SkillCandidateConfig, load_skill_candidate_config
from core.skills.models import SkillRisk
from core.skills.yaml_loader import load_yaml_unique
from llm.strict_json import read_bounded_text_file

DEFAULT_CANDIDATES_DIR = Path(__file__).resolve().parents[2] / "skills" / "_candidates"
ENV_CANDIDATES_DIR = "SKILLS_CANDIDATES_DIR"
_MAX_TEXT_LENGTH = 200
_ARCHIVE_DIR_NAME = "_archive"
_FRONT_MATTER_DELIM = "---"
# Writer-shaped draft name (stable since the writer was introduced):
# timestamp_slug_uuid8_fingerprint8.md, plus the 6-hex collision
# suffix _archive_candidate may append. Only files with this shape
# are the writer's own retention/cooldown domain; any other *.md in
# the directory is foreign and must not be counted, archived,
# pruned, or read.
_CANDIDATE_NAME_RE = re.compile(
    r"^\d{8}_\d{6}_[a-z0-9-]+_[0-9a-f]{8}_([0-9a-f]{8})(?:_[0-9a-f]{6})?\.md$"
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://\S+")
_LONG_NUMBER_RE = re.compile(r"\b\d{5,}\b")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class CandidateDraft:
    title: str
    reason: str
    requests: list[str]
    patterns: list[str]
    entrypoints: list[str]
    expected_behavior: list[str]
    risk: SkillRisk
    notes: list[str] | None = None


class SkillCandidateWriter:
    def __init__(
        self,
        candidates_dir: Path | None = None,
        *,
        now: Callable[[], datetime] | None = None,
        config: SkillCandidateConfig | None = None,
        max_candidates: int | None = None,
        ttl_days: int | None = None,
        cooldown_seconds: int | None = None,
    ) -> None:
        if candidates_dir is None:
            override = os.getenv(ENV_CANDIDATES_DIR, "")
            candidates_dir = Path(override) if override else DEFAULT_CANDIDATES_DIR
        self._candidates_dir = candidates_dir
        # Retention windows, not process-lifetime registries: the
        # writer lives as long as the Agent, so unbounded registries
        # grow with every distinct candidate ever suggested even
        # though the files themselves are capped. Keys keep at most
        # max_candidates entries (FIFO); an evicted key may be
        # suggested again, still subject to the fingerprint cooldown.
        # Fingerprints are bounded by time instead of count: evicting
        # a still-active fingerprint by count would silently disable
        # the cooldown once its file left the live directory.
        self._created_keys: OrderedDict[str, None] = OrderedDict()
        self._recent_fingerprints: OrderedDict[str, datetime] = OrderedDict()
        self._now = now or _utc_now
        resolved = config or load_skill_candidate_config()
        resolved_max = max_candidates if max_candidates is not None else resolved.max_candidates
        resolved_ttl = ttl_days if ttl_days is not None else resolved.ttl_days
        resolved_cooldown = (
            cooldown_seconds if cooldown_seconds is not None else resolved.cooldown_seconds
        )
        self._max_candidates = max(1, resolved_max)
        self._ttl = timedelta(days=max(1, resolved_ttl))
        self._cooldown_seconds = max(1, resolved_cooldown)

    def write_once(self, key: str, draft: CandidateDraft) -> Path | None:
        if key in self._created_keys:
            return None
        fingerprint = _fingerprint(draft)
        if self._is_in_cooldown(fingerprint):
            return None
        self._cleanup_candidates()
        path = self._write(draft, fingerprint)
        self._created_keys[key] = None
        self._trim_registry(self._created_keys)
        self._remember_fingerprint(fingerprint, self._now())
        return path

    def _trim_registry(self, registry: OrderedDict[str, Any]) -> None:
        while len(registry) > self._max_candidates:
            registry.popitem(last=False)

    def _remember_fingerprint(self, fingerprint: str, when: datetime) -> None:
        # No count cap here: entries expire with the cooldown window
        # in _is_in_cooldown, and a count eviction of an active entry
        # would break the cooldown guarantee.
        self._recent_fingerprints[fingerprint] = when
        self._recent_fingerprints.move_to_end(fingerprint)

    def _write(self, draft: CandidateDraft, fingerprint: str) -> Path:
        self._candidates_dir.mkdir(parents=True, exist_ok=True)
        timestamp = self._now().strftime("%Y%m%d_%H%M%S")
        slug = _slugify(draft.title) or "candidate"
        suffix = uuid.uuid4().hex[:8]
        filename = f"{timestamp}_{slug}_{suffix}_{fingerprint[:8]}.md"
        path = self._candidates_dir / filename
        body = _render_candidate(draft, timestamp, fingerprint)
        path.write_text(body, encoding="utf-8")
        return path

    def _cleanup_candidates(self) -> None:
        self._candidates_dir.mkdir(parents=True, exist_ok=True)
        archive_dir = self._candidates_dir / _ARCHIVE_DIR_NAME
        archive_dir.mkdir(parents=True, exist_ok=True)
        now = self._now()
        cutoff = now - self._ttl
        candidates = sorted(_candidate_files(self._candidates_dir), key=_file_mtime)
        for path in candidates:
            if _file_datetime(path) < cutoff:
                _archive_candidate(path, archive_dir)
        candidates = sorted(_candidate_files(self._candidates_dir), key=_file_mtime)
        # Cleanup runs before the incoming write, so keep one slot free:
        # otherwise the directory settles at max_candidates + 1.
        keep = self._max_candidates - 1
        if len(candidates) > keep:
            overflow = len(candidates) - keep
            for path in candidates[:overflow]:
                _archive_candidate(path, archive_dir)
        self._prune_archive(archive_dir, now)

    def _prune_archive(self, archive_dir: Path, now: datetime) -> None:
        # The archive is retention, not a second unbounded store:
        # overflow/TTL moves used to accumulate there forever, so the
        # max_candidates cap limited the live directory while disk use
        # grew without bound. Keep the newest max_candidates archived
        # drafts, but never delete a draft still inside its cooldown
        # window: the archived file is the on-disk cooldown evidence
        # after a restart, so those expire by time before count.
        archived = sorted(
            _candidate_files(archive_dir), key=lambda path: (_file_mtime(path), path.name)
        )
        excess = len(archived) - self._max_candidates
        if excess <= 0:
            return
        for path in archived:
            if excess <= 0:
                break
            if (now - _file_datetime(path)).total_seconds() < self._cooldown_seconds:
                continue
            try:
                path.unlink()
            except OSError:
                continue
            excess -= 1

    def _is_in_cooldown(self, fingerprint: str) -> bool:
        now = self._now()
        # Fingerprint entries are only useful inside the cooldown
        # window; drop expired ones instead of retaining every
        # fingerprint the process has ever seen.
        expired = [
            known
            for known, when in self._recent_fingerprints.items()
            if (now - when).total_seconds() >= self._cooldown_seconds
        ]
        for known in expired:
            del self._recent_fingerprints[known]
        recent = self._recent_fingerprints.get(fingerprint)
        if recent and (now - recent).total_seconds() < self._cooldown_seconds:
            return True
        # Live and archived drafts both carry cooldown evidence: a
        # candidate archived by overflow is still in cooldown, and
        # after a restart the archive may be the only record of it.
        # The scan is bounded before any file is read: foreign names
        # are skipped streaming, the fingerprint prefix embedded in
        # the writer-shaped name prefilters, expired evidence is
        # dropped by mtime unread, and at most the newest
        # 2 * max_candidates matches (the live + archive retention
        # bound) are opened. The full fingerprint is still verified
        # against the front matter, so a name alone never claims
        # the cooldown.
        cap = 2 * self._max_candidates
        newest: list[tuple[float, int, Path]] = []
        seen = 0
        for directory in (
            self._candidates_dir,
            self._candidates_dir / _ARCHIVE_DIR_NAME,
        ):
            for path in _candidate_files(directory):
                match = _CANDIDATE_NAME_RE.match(path.name)
                if match is None or match.group(1) != fingerprint[:8]:
                    continue
                mtime = _file_mtime(path)
                if (now - datetime.fromtimestamp(mtime, UTC)).total_seconds() >= (
                    self._cooldown_seconds
                ):
                    continue
                seen += 1
                heapq.heappush(newest, (mtime, seen, path))
                if len(newest) > cap:
                    heapq.heappop(newest)
        for mtime, _seen, path in sorted(newest, reverse=True):
            if _read_fingerprint(path) != fingerprint:
                continue
            # Anchor to the file time: recording `now` would extend
            # the cooldown on every check and block the candidate
            # for as long as it keeps being suggested.
            self._remember_fingerprint(fingerprint, datetime.fromtimestamp(mtime, UTC))
            return True
        return False


def sanitize_text(text: str, *, max_length: int = _MAX_TEXT_LENGTH) -> str:
    if max_length < 0:
        raise ValueError("max_length must be >= 0")
    cleaned = _URL_RE.sub("[redacted_url]", text)
    cleaned = _EMAIL_RE.sub("[redacted_email]", cleaned)
    cleaned = _LONG_NUMBER_RE.sub("[redacted_number]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip() + "..."
    return cleaned


def suggest_patterns(text: str, *, limit: int = 3) -> list[str]:
    if limit <= 0:
        return []
    tokens = re.findall(r"[A-Za-z0-9_-]{3,}", text.lower())
    filtered = [token for token in tokens if token not in _STOPWORDS]
    seen: list[str] = []
    for token in filtered:
        if token not in seen:
            seen.append(token)
        if len(seen) >= limit:
            break
    if seen:
        return seen
    fallback = sanitize_text(text).lower()
    return [fallback] if fallback else []


def _render_candidate(draft: CandidateDraft, timestamp: str, fingerprint: str) -> str:
    notes = draft.notes or []
    notes_lines = [f"- {line}" for line in notes] if notes else ["- none"]
    # Front matter через настоящий YAML-дамп: production title всегда
    # содержит ": " ("Unknown request: ..."), а plain scalar с ": "
    # не парсится — fingerprint/cooldown после рестарта не читался.
    front_matter = yaml.safe_dump(
        {
            "id": f"candidate-{timestamp}",
            "version": "0.0.0",
            "title": draft.title,
            "risk": draft.risk,
            "created_at": timestamp,
            "fingerprint": fingerprint,
            "entrypoints": draft.entrypoints,
            "patterns": draft.patterns,
            "requires": [],
            "tests": [],
            "status": "candidate",
        },
        allow_unicode=True,
        sort_keys=False,
    ).rstrip("\n")
    return "\n".join(
        [
            "---",
            front_matter,
            "---",
            "",
            "# Candidate Skill Draft",
            "",
            f"Reason: {draft.reason}",
            "",
            "## Observed Requests",
            *_format_list(draft.requests),
            "",
            "## Expected Behavior",
            *_format_list(draft.expected_behavior),
            "",
            "## Notes",
            *notes_lines,
            "",
        ]
    )


def _format_list(items: list[str]) -> list[str]:
    if not items:
        return ["- none"]
    return [f"- {item}" for item in items]


def _slugify(text: str) -> str:
    lowered = text.strip().lower()
    slug = _NON_SLUG_RE.sub("-", lowered).strip("-")
    return slug


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fingerprint(draft: CandidateDraft) -> str:
    payload = {
        "title": draft.title,
        "reason": draft.reason,
        "requests": draft.requests,
        "patterns": draft.patterns,
        "entrypoints": draft.entrypoints,
        "expected_behavior": draft.expected_behavior,
        "risk": draft.risk,
        "notes": draft.notes or [],
    }
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _candidate_files(directory: Path) -> list[Path]:
    # Streaming scandir: foreign entries are filtered by name as
    # they arrive instead of materializing every *.md path first.
    # Only the writer's own drafts are collected.
    own: list[Path] = []
    try:
        entries = os.scandir(directory)
    except OSError:
        return own
    with entries:
        for entry in entries:
            if _CANDIDATE_NAME_RE.match(entry.name) is None:
                continue
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            own.append(Path(entry.path))
    return own


def _file_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _file_datetime(path: Path) -> datetime:
    return datetime.fromtimestamp(_file_mtime(path), UTC)


def _archive_candidate(path: Path, archive_dir: Path) -> None:
    target = archive_dir / path.name
    if target.exists():
        suffix = uuid.uuid4().hex[:6]
        target = archive_dir / f"{path.stem}_{suffix}{path.suffix}"
    try:
        path.rename(target)
    except OSError:
        return


def _read_fingerprint(path: Path) -> str | None:
    try:
        # utf-8-sig: tolerate a BOM so the fingerprint/cooldown survives
        # an editor round-trip; plain utf-8 decodes identically.
        # Bounded: cooldown checks read every candidate file, an
        # oversize/substituted file must not materialize whole just
        # to look up a front-matter fingerprint.
        raw = read_bounded_text_file(path, encoding="utf-8-sig")
    except (OSError, ValueError):
        return None
    front = _extract_front_matter(raw)
    if front is None:
        return None
    try:
        data = load_yaml_unique(front)
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("fingerprint")
    if not isinstance(value, str) or not value:
        return None
    return value


def _extract_front_matter(text: str) -> str | None:
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FRONT_MATTER_DELIM:
        return None
    for idx in range(1, len(lines)):
        # Column-0 only: an indented --- is block-scalar content,
        # not the closing delimiter.
        if lines[idx].rstrip() == _FRONT_MATTER_DELIM:
            return "\n".join(lines[1:idx])
    return None


_STOPWORDS = {
    "about",
    "after",
    "again",
    "all",
    "also",
    "and",
    "any",
    "are",
    "before",
    "because",
    "between",
    "but",
    "can",
    "could",
    "did",
    "does",
    "for",
    "from",
    "have",
    "how",
    "into",
    "just",
    "like",
    "make",
    "more",
    "most",
    "need",
    "not",
    "only",
    "other",
    "please",
    "some",
    "that",
    "then",
    "this",
    "those",
    "what",
    "when",
    "where",
    "which",
    "with",
    "would",
    "your",
}
