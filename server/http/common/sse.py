"""Shared SSE wire encoding for Interaction event streams.

One encoder for every SSE surface (chat events, terminal stream) so the
replay/live boundary contract cannot drift between handlers: the
``data:`` payload is JSON, and the ``id:`` line is emitted only for a
cursor-safe id. An id carrying CR/LF (or any character outside the
cursor alphabet) would inject extra SSE fields into the wire; such an
event is still delivered, but without an ``id:`` line, so the client
cursor honestly does not advance on it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from shared.models import JSONValue

_SAFE_EVENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$")


def encode_sse_event(event: Mapping[str, JSONValue]) -> bytes:
    payload = json.dumps(event, ensure_ascii=False)
    event_id_raw = event.get("id")
    event_id = event_id_raw.strip() if isinstance(event_id_raw, str) else ""
    if event_id and _SAFE_EVENT_ID.match(event_id):
        return f"id: {event_id}\ndata: {payload}\n\n".encode()
    return f"data: {payload}\n\n".encode()
