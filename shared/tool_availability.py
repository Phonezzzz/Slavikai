"""Typed availability of an executable tool (E04-T04).

The model tool list is a claim about what the run can actually do. A tool whose
backend cannot prove itself is not published, and the same value is what the
backend answers if the tool is called anyway (fail-closed).

Three values, no fourth:

- ``AVAILABLE`` — the backend proved it can execute right now;
- ``UNAVAILABLE`` — the backend proved it cannot (no engine, stale profile);
- ``UNKNOWN`` — the probe failed or gave nothing usable. This is not
  availability: an unknown health never publishes a tool.
"""

from __future__ import annotations

from enum import StrEnum


class ToolAvailability(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"

    @property
    def publishes(self) -> bool:
        """Only a proven backend may list the tool for the model."""
        return self is ToolAvailability.AVAILABLE


def availability_of(value: object) -> ToolAvailability:
    """Coerce a probe answer; anything but a real value is ``UNKNOWN``."""
    if isinstance(value, ToolAvailability):
        return value
    return ToolAvailability.UNKNOWN
