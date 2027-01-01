from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class DesktopCleanupReceipt:
    """Volatile local cleanup proof, not a generic Run or Host Bridge STOP receipt.

    Resources means the runtime-owned browser/GUI close operation; rollback
    covers only tracked unverified launches, not deliberately committed work.
    Unknown is sticky for this lease; another no-op close is not evidence.
    """

    resources: Literal["confirmed", "unknown", "not_attempted"] = "not_attempted"
    rollback: Literal["confirmed", "unknown", "not_applicable"] = "not_applicable"

    @property
    def confirmed(self) -> bool:
        return self.resources == "confirmed" and self.rollback != "unknown"


@dataclass(frozen=True, slots=True)
class DesktopLocalSettlement:
    task_run_id: str
    attempt_id: str
    run_version: int
    session_incarnation: str
    state: Literal["pending", "confirmed", "unknown", "not_started"]
    receipt: DesktopCleanupReceipt
    decision_identity: str | None
    decision_version: int
