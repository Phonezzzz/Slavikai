"""Private, atomic JSON persistence for config files.

Config payloads in this package can carry secrets (a persisted model
``api_key``, provider API keys) or security posture (policy profile,
tools shell/safe_mode, shell allowlist), so they share one write
boundary instead of per-module ``write_text``:

- the payload is serialized before the target is touched, so a
  serialization failure leaves the previous file intact;
- the new content is written to a same-directory temp file that is
  ``0600`` before any payload lands in it, regardless of umask;
- the temp file is fsynced and published with ``os.replace``, so a
  reader sees the old file or the new file, never a truncated one,
  and a symlink planted at the target is replaced itself instead of
  followed to a foreign path;
- rewriting an existing wide-mode file tightens it, because the
  replacement is a new ``0600`` inode (a hardlink alias keeps the old
  content under its own name).

The guarantee covers files this code creates or rewrites. A file that
already exists with a wide mode and is never rewritten keeps its mode
until the next save. This is not a transaction for read-modify-write
callers (concurrent savers can still lose each other's update), the
parent directory is not qualified, and directory-entry durability
across power loss is not claimed.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from llm.strict_json import MAX_JSON_FILE_BYTES, dumps_strict


def write_private_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    sort_keys: bool = False,
) -> None:
    """Atomically write ``payload`` as private (``0600``) JSON at ``path``."""
    text = dumps_strict(payload, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n"
    if len(text.encode("utf-8")) > MAX_JSON_FILE_BYTES:
        # The loaders read these files under the same bound; saving
        # past it would create a config its own loader then rejects.
        # Reject before touching the target, previous file intact.
        raise ValueError(f"config payload too large: {path} exceeds {MAX_JSON_FILE_BYTES} bytes")
    # 0o700 for a newly created parent: state dirs (.run) must not be
    # group-writable (PreferencesStore refuses such a parent).
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            os.fchmod(handle.fileno(), 0o600)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        replaced = True
    finally:
        if not replaced and temp_path is not None:
            temp_path.unlink(missing_ok=True)
