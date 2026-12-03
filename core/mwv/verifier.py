"""Live verifier helpers: the unavailable-result factory.

VerifierRunner (the dead pseudo-verifier that never executed scripts/check.sh)
was removed in E05-T03 T-A. The canonical check runs only through the
qualified executor via VerifierRuntime.
"""

from __future__ import annotations

from core.mwv.models import VerificationResult, VerificationStatus
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE, SandboxExecutionReason

MAX_OUTPUT_CHARS = 8000
TRUNCATION_SUFFIX = "\n[truncated]"


def sandbox_verification_unavailable(command: list[str]) -> VerificationResult:
    return VerificationResult(
        status=VerificationStatus.ERROR,
        command=command,
        exit_code=None,
        stdout="",
        stderr=SANDBOX_EXECUTION_MESSAGE,
        duration_seconds=0.0,
        error=SandboxExecutionReason.UNAVAILABLE.value,
        fail_type="execution_unavailable",
        excerpt=SANDBOX_EXECUTION_MESSAGE,
        verifier_profile="unavailable",
    )
