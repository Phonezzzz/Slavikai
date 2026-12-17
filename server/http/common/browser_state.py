"""Server-side reader of the browser session/lease fact.

The projection itself lives with the resource owner
(``core.browser_service.browser_state_snapshot``): live
``BrowserService`` instances register there, and the snapshot merges
them scoped to the caller's principal profile. This module is the
HTTP-facing reader, under the same rules as
``server/http/common/desktop_health.py``:

- the read is pure observation: it creates no session, takes and
  releases no lease and launches no browser, so reading the fact
  never creates the state it reports;
- the fact is scoped to the caller's own profile; a foreign session
  is indistinguishable from an absent one and no counter reveals
  other principals;
- an unreadable projection is ``unknown`` with unknown session/lease,
  never a clean absent state;
- ``absent``/``not_held`` claim only this process state: the profile
  flock is never probed, so another process holding the lease is
  neither confirmed nor denied here.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from core.browser_service import (
    LEASE_UNKNOWN,
    SESSION_UNKNOWN,
    browser_state_snapshot,
)
from server.observability import log_event
from shared.models import JSONValue

logger = logging.getLogger("SlavikAI.HttpAPI")

STATE_KNOWN = "known"
STATE_UNKNOWN = "unknown"

REASON_OK = "ok"
REASON_UNREADABLE = "projection_unreadable"
REASON_UNAVAILABLE = "projection_unavailable"

_PROFILE_CLASSES = frozenset({"owner", "member", "automation"})


def unknown_browser_state(*, profile_class: str, reason: str) -> dict[str, JSONValue]:
    """The browser fact when no projection answer exists: explicit unknown."""
    return {
        "state": STATE_UNKNOWN,
        "session": SESSION_UNKNOWN,
        "lease": LEASE_UNKNOWN,
        "profile_class": profile_class if profile_class in _PROFILE_CLASSES else "unknown",
        "reason": reason,
        "read_at": datetime.now(UTC).isoformat(),
    }


class BrowserStateReader:
    """Reads the merged browser session/lease projection for one principal."""

    def read(self, *, principal_id: str, profile_class: str) -> dict[str, JSONValue]:
        """Read the caller's browser fact; never raises.

        Stamped with the server read time so the UI can show freshness
        and mark the fact stale instead of presenting an old answer as
        current (same rule as the bridge fact).
        """
        try:
            snapshot = browser_state_snapshot(principal_id)
        except Exception:  # noqa: BLE001 - target state must fail closed, not 500
            log_event(
                logger,
                logging.WARNING,
                "browser_state.projection_failed",
                "Browser state projection read failed",
                component="browser_state",
                state="unknown",
                reason_code=REASON_UNREADABLE,
                exc_info=True,
            )
            return unknown_browser_state(profile_class=profile_class, reason=REASON_UNREADABLE)
        if snapshot.session == SESSION_UNKNOWN:
            return unknown_browser_state(profile_class=profile_class, reason=REASON_UNREADABLE)
        return {
            "state": STATE_KNOWN,
            "session": snapshot.session,
            "lease": snapshot.lease,
            "profile_class": profile_class if profile_class in _PROFILE_CLASSES else "unknown",
            "reason": REASON_OK,
            "read_at": datetime.now(UTC).isoformat(),
        }
