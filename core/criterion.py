"""Trusted criterion read (the canonical-check Makefile).

Shared by the Auto preset (``core/auto_preset.py``) and the plan
postcondition reader (``tools/postcondition_readers.py``): both fix
the criterion hash *before* the loop starts, and both must read the
same bytes through the same TOCTOU-safe scheme — one copy, or the
two readers drift apart and a planted Makefile slips between them.

Moved verbatim from ``core/auto_preset.py`` (E05-T02 round 3);
``auto_preset`` re-exports the private names for its tests.
"""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

# Верхний предел критерия (Makefile) при безопасном чтении: хэш считается
# только по фактически прочитанным байтам, файл большего размера отклоняется.
CRITERION_MAX_BYTES = 1_048_576


@dataclass(frozen=True)
class CriterionRead:
    """Исход безопасного чтения критерия (Makefile) доверенным кодом.

    ``ok`` — обычный файл прочитан целиком, ``sha256`` задан.
    ``absent`` — файла нет: критерий не задан.
    ``rejected`` — файл есть, но читать его как критерий нельзя
    (symlink, FIFO, каталог, hardlink, переполнение лимита, изменение
    во время чтения): ``reason`` называет причину отказа.
    """

    status: str
    sha256: str | None = None
    reason: str | None = None


def criterion_fingerprint(info: os.stat_result) -> tuple[int, ...]:
    """Идентичность иноды для сверки до/после чтения (схема bounded capture)."""
    return (
        info.st_dev,
        info.st_ino,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
    )


def read_criterion(run_root: Path) -> CriterionRead:
    """Безопасно прочитать критерий проверки (Makefile) до запуска агента.

    Та же схема, что у bounded capture в ``core.managed_workspace``:
    открытие через ``O_NOFOLLOW | O_NONBLOCK`` (FIFO не блокирует,
    symlink не следует), сверка идентичности иноды через ``fstat``
    до и после чтения, лимит фактически прочитанных байтов. Проверка
    типа делается по ``lstat`` до открытия, поэтому TOCTOU между
    проверкой и открытием закрыт сверкой fingerprint, а не надеждой
    на неизменность пути.
    """
    path = run_root / "Makefile"
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return CriterionRead(status="absent")
    except OSError:
        return CriterionRead(status="rejected", reason="criterion_unreadable")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return CriterionRead(status="rejected", reason="criterion_not_regular_file")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError:
        return CriterionRead(status="rejected", reason="criterion_unreadable")
    try:
        if criterion_fingerprint(os.fstat(fd)) != criterion_fingerprint(info):
            return CriterionRead(status="rejected", reason="criterion_changed")
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, min(65536, CRITERION_MAX_BYTES + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > CRITERION_MAX_BYTES:
                return CriterionRead(status="rejected", reason="criterion_too_large")
            digest.update(chunk)
        if criterion_fingerprint(os.fstat(fd)) != criterion_fingerprint(info):
            return CriterionRead(status="rejected", reason="criterion_changed")
        return CriterionRead(status="ok", sha256=digest.hexdigest())
    except OSError:
        return CriterionRead(status="rejected", reason="criterion_unreadable")
    finally:
        os.close(fd)


__all__ = [
    "CRITERION_MAX_BYTES",
    "CriterionRead",
    "criterion_fingerprint",
    "read_criterion",
]
