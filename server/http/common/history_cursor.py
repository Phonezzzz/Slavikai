"""Strict, non-authoritative continuation for the durable transcript read."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass

_PATTERN = re.compile(
    r"v1\.([0-9a-f]{64})\.([0-9a-f]{32})\.((?:[0-9a-f]{2}){1,36}|-)\."
    r"(chat|workspace)\.([1-9][0-9]{0,18})\.([0-9a-f]{32})\Z",
    re.ASCII,
)
# Revision values are encoded rather than inserted into the delimiter grammar.
# Accept the prefixed opaque token and old unprefixed TEXT/INTEGER/REAL readbacks
# from SQLite's legacy metadata column; never echo other malformed metadata.
_REVISION_PATTERN = re.compile(
    r"(?:(?:rev:)?[0-9a-f]{32}|[0-9]+(?:\.[0-9]+)?(?:e[+-][0-9]+)?)\Z", re.ASCII
)
_MAX_CURSOR_CHARS = 240
_MAX_SEQ = 2**63 - 1
# Cursors are process-lifetime, as is the captured UIHub incarnation.
# HMAC prevents accidental or deliberate skipping within an accepted chain.
_SIGNING_KEY = secrets.token_bytes(32)


class HistoryCursorStaleError(ValueError):
    """The token is for a prior incarnation of the owned session."""


def _tag(payload: str) -> str:
    return hmac.digest(_SIGNING_KEY, payload.encode("ascii"), "sha256")[:16].hex()


@dataclass(frozen=True)
class HistoryCursor:
    incarnation: str
    revision: str | None
    after_seq: int


def _scope(principal_id: str, session_id: str) -> str:
    raw = json.dumps([principal_id, session_id], ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def encode_history_cursor(
    *, principal_id: str, session_id: str, lane: str, cursor: HistoryCursor
) -> str:
    revision = "-"
    if cursor.revision is not None:
        if len(cursor.revision) > 36 or _REVISION_PATTERN.fullmatch(cursor.revision) is None:
            raise ValueError("Invalid history cursor")
        revision = cursor.revision.encode("ascii").hex()
    payload = (
        f"v1.{_scope(principal_id, session_id)}.{cursor.incarnation}."
        f"{revision}.{lane}.{cursor.after_seq}"
    )
    try:
        raw = f"{payload}.{_tag(payload)}"
    except UnicodeEncodeError as exc:
        raise ValueError("Invalid history cursor") from exc
    if (
        len(raw) > _MAX_CURSOR_CHARS
        or _PATTERN.fullmatch(raw) is None
        or not 1 <= cursor.after_seq <= _MAX_SEQ
    ):
        raise ValueError("Invalid history cursor")
    return raw


def decode_history_cursor(
    raw: str, *, principal_id: str, session_id: str, lane: str, expected_incarnation: str
) -> HistoryCursor:
    if len(raw) > _MAX_CURSOR_CHARS:
        raise ValueError("Invalid history cursor")
    match = _PATTERN.fullmatch(raw)
    if match is None:
        raise ValueError("Invalid history cursor")
    scope, incarnation, revision, token_lane, seq, tag = match.groups()
    if scope != _scope(principal_id, session_id) or lane != token_lane:
        raise ValueError("Invalid history cursor scope")
    # A prior incarnation is stale even across a process restart,
    # where its signing key is deliberately no longer available.
    if incarnation != expected_incarnation:
        raise HistoryCursorStaleError("History incarnation changed")
    if not hmac.compare_digest(_tag(raw.rsplit(".", 1)[0]), tag):
        raise ValueError("Invalid history cursor integrity")
    after_seq = int(seq)
    if after_seq > _MAX_SEQ:
        raise ValueError("Invalid history cursor")
    decoded_revision = None
    if revision != "-":
        try:
            decoded_revision = bytes.fromhex(revision).decode("ascii")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError("Invalid history cursor") from exc
        if _REVISION_PATTERN.fullmatch(decoded_revision) is None:
            raise ValueError("Invalid history cursor")
    return HistoryCursor(incarnation, decoded_revision, after_seq)
