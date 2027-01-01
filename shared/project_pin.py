"""Server-issued identity of a project's immutable executor binding."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ProjectPin:
    project_id: str
    binding_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not re.fullmatch(
            r"[A-Za-z0-9._-]{1,128}", self.project_id
        ):
            raise ValueError("Invalid project identity")
        if not isinstance(self.binding_id, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.binding_id
        ):
            raise ValueError("Invalid executor binding identity")

    def to_payload(self) -> dict[str, str]:
        return {"project_id": self.project_id, "binding_id": self.binding_id}

    def encode(self) -> str:
        return json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def decode(cls, value: object) -> ProjectPin | None:
        if value is None:
            return None
        if not isinstance(value, str) or len(value) > 256:
            raise ValueError("Invalid stored executor binding")
        obj = json.loads(value)
        if not isinstance(obj, dict) or set(obj) != {"project_id", "binding_id"}:
            raise ValueError("Invalid stored executor binding")
        return cls(obj["project_id"], obj["binding_id"])
