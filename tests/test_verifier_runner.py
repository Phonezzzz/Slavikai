"""Regression: VerifierRunner was removed in E05-T03 T-A (dead pseudo-verifier).

The class never executed anything: its run() returned ERROR without spawning.
The canonical check now runs only through the qualified executor via
VerifierRuntime. These tests pin the removal: the name stays unimportable and
VerifierRuntime takes no runner argument.

The behavioral guarantee — with no executor the command is not executed and
`sandbox_execution_unavailable` is returned — is pinned by
test_verifier_without_executor_unchanged
(tests/test_verifier_command_execution.py) and
test_verifier_explicit_and_fallback_refuse_without_executor
(tests/test_verifier_runtime.py).
"""

import pytest

from core.mwv.verifier_runtime import VerifierRuntime


def test_verifier_runner_import_is_removed():
    with pytest.raises(ImportError):
        from core.mwv.verifier import VerifierRunner  # noqa: F401


def test_verifier_runtime_rejects_runner_argument():
    with pytest.raises(TypeError):
        VerifierRuntime(runner=object())


def test_verifier_runtime_has_no_runner_attribute():
    assert not hasattr(VerifierRuntime(), "runner")
