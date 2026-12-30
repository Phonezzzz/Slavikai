"""Optional, fail-closed rootless process lane for the first device.

Uses the existing qualified immutable runtime and kernel-bounded staged
snapshot. Only exact approved argv are recognized, outputs are bounded while
running, no network/host shell, and no staged change is published. A retained
stage/uncertain cleanup is not a successful receipt.
"""

from __future__ import annotations

import hashlib
import shlex
import uuid
from pathlib import Path

from core.git_publication_guard import validate_git_snapshot
from core.managed_workspace import ManagedWorkspace, WorkspaceLimits, WorkspaceSnapshot
from core.rootless_podman import (
    CANONICAL_CHECK_COMMAND,
    PreparedContainer,
    QualifiedProcessProfile,
    RootlessPodmanProfile,
)
from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits
from core.workspace_python_execution import WorkspacePythonOutcome, _IsolatedRunner
from executor.files import root_identity
from host_bridge.fs import CancelToken
from shared.executor_protocol import Operation, refused, unknown
from shared.models import JSONValue, ToolResult
from shared.sandbox import crosses_nested_mount, read_mount_bindings
from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable

COMMANDS = {
    ("python", "-m", "unittest", "discover"): "unittest",
    ("python", "-m", "compileall", "-q", "."): "compileall",
    ("git", "status"): "git-observe",
    ("git", "diff"): "git-observe",
}
PYTHON_COMMANDS = QualifiedProcessProfile(
    "connected-s1-checks", tuple(argv for argv, kind in COMMANDS.items() if kind != "git-observe")
)


def classify_command(command: str) -> str | None:
    if len(command) > 1024:
        return None
    try:
        return COMMANDS.get(tuple(shlex.split(command)))
    except ValueError:
        return None


class QualifiedRunner:
    def __init__(
        self,
        root: Path,
        principal_id: str,
        profile: RootlessPodmanProfile,
        staging_pool: RootlessStagePool,
        limits: WorkspaceLimits,
        max_output_bytes: int,
    ) -> None:
        self.root = root
        self.principal_id = principal_id
        self.profile = profile
        self.staging_pool = staging_pool
        if not 1024 <= max_output_bytes <= 128 * 1024:
            raise ValueError("unsafe executor output limit")
        identity = root_identity(root)
        parent = root_identity(root.parent)
        self.workspace = ManagedWorkspace(
            root, principal_id=principal_id, identity=identity, parent_identity=parent
        )
        self.runner = _IsolatedRunner(
            profile=profile,
            workspace=self.workspace,
            limits=limits,
            max_output_bytes=max_output_bytes,
            staging_pool=staging_pool,
        )

    @classmethod
    def open(
        cls,
        root: Path,
        principal_id: str,
        state: Path,
        *,
        limits: WorkspaceLimits,
        staging_limits: StagingLimits,
        max_output_bytes: int,
    ) -> QualifiedRunner:
        if root.is_relative_to(state) or state.is_relative_to(root):
            raise ValueError("execution state overlaps project root")
        profile = RootlessPodmanProfile.qualify(state)
        pool = RootlessStagePool.open(profile, staging_limits)
        try:
            return cls(root, principal_id, profile, pool, limits, max_output_bytes)
        except BaseException:
            pool.close()
            raise

    def available(self) -> bool:
        try:
            self.profile.check_current()
            self.staging_pool.check_current()
            return True
        except (OSError, ValueError):
            return False

    def capabilities(self) -> frozenset[str]:
        if not self.available():
            return frozenset()
        caps = {"workspace_terminal_run"}
        if self.profile.command_revision is not None:
            caps.add("executor_verify")
        return frozenset(caps)

    def execute(self, op: Operation, token: CancelToken) -> ToolResult:
        if op.binding.principal_id != self.principal_id or not self.available():
            return refused("executor_process_unavailable")
        command = op.args.get("command")
        kind: str | None = None
        criterion: str | None = None
        argv: tuple[str, ...] = ()
        if op.name == "executor_verify":
            supplied = op.args.get("criterion_sha256")
            if (
                set(op.args) != {"criterion_sha256"}
                or not isinstance(supplied, str)
                or len(supplied) != 64
                or any(c not in "0123456789abcdef" for c in supplied)
            ):
                return refused("executor_verifier_criterion_required")
            criterion = supplied
            kind = "verify"
        elif op.name == "workspace_terminal_run":
            if (
                set(op.args) - {"command", "cwd_mode"}
                or not isinstance(command, str)
                or op.args.get("cwd_mode", "session_root") != "session_root"
            ):
                return refused("invalid_executor_arguments")
            kind = classify_command(command)
            if kind is not None:
                argv = tuple(shlex.split(command))
        if kind is None:
            return refused("executor_command_not_allowlisted")
        if kind in {"git-observe", "verify"} and self.profile.command_revision is None:
            return refused("executor_command_profile_unavailable")
        try:
            mounts = read_mount_bindings()
            if not mounts or crosses_nested_mount(self.root, mounts):
                return refused("executor_mount_topology_unavailable")
            from core.managed_workspace import WorkspaceAccess

            binding = WorkspaceAccess(
                self.workspace, self.principal_id, op.run_id, self.staging_pool.execution_revision
            ).bind()

            def validate(snapshot: WorkspaceSnapshot) -> None:
                if crosses_nested_mount(self.root, read_mount_bindings()):
                    raise WorkspaceUnavailable("nested mount in isolated project")
                for item in snapshot.files:
                    p = Path(item.path)
                    # No obvious credential store can be staged into a model-authored test.
                    if (
                        any(
                            part
                            in {
                                ".ssh",
                                ".aws",
                                ".gnupg",
                                ".config",
                                ".kube",
                                ".venv",
                                "node_modules",
                            }
                            for part in p.parts
                        )
                        or p.name == ".env"
                        or p.name.startswith(".env.")
                        and p.name != ".env.example"
                        or p.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}
                        or (
                            item.path == ".git/config"
                            and b"://" in item.content
                            and b"@" in item.content
                        )
                    ):
                        raise WorkspaceUnavailable(
                            "project contains credential-like or unqualified local state"
                        )
                if kind == "git-observe":
                    validate_git_snapshot(snapshot)
                if criterion is not None:
                    makefile = next((f for f in snapshot.files if f.path == "Makefile"), None)
                    if (
                        makefile is None
                        or hashlib.sha256(makefile.content).hexdigest() != criterion
                    ):
                        raise WorkspaceConflict("verified Makefile differs from admitted criterion")

            def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
                if kind == "git-observe":
                    return self.profile.create_git_observation_container(bounded)
                if kind == "verify":
                    return self.profile.create_command_container(
                        bounded, list(CANONICAL_CHECK_COMMAND)
                    )
                return self.profile.create_process_container(
                    bounded,
                    argv,
                    cwd=".",
                    process_profile=PYTHON_COMMANDS,
                    process_id=uuid.uuid4().hex,
                )

            outcome = self.runner._execute_isolated(
                binding,
                timeout=20,
                capture=None,
                admit=admit,
                publish=False,
                validate=validate,
                cancelled=lambda: token.cancelled,
            )
        except (ValueError, OSError):
            # Never misreport an exception outside the runner as a successful execution.
            return unknown()
        return self._result(outcome, kind)

    @staticmethod
    def _result(outcome: WorkspacePythonOutcome, kind: str) -> ToolResult:
        if (
            outcome.state == "unknown"
            or outcome.publication == "retained"
            or outcome.cleanup_warning
            or outcome.execution_started is None
        ):
            return unknown()
        if outcome.execution_started is False:
            return refused(outcome.reason_code or "executor_process_unavailable")
        # Terminal return is digestible; process is no longer active and stage discarded.
        data: dict[str, JSONValue] = {
            "stdout": outcome.stdout.decode("utf-8", errors="replace")[:4096],
            "stderr": outcome.stderr.decode("utf-8", errors="replace")[:4096],
            "exit_code": outcome.exit_code,
            "publication": "none",
            "output_truncated": len(outcome.stdout) > 4096 or len(outcome.stderr) > 4096,
        }
        if kind == "git-observe" and outcome.exit_code == 0:
            from server.http.common.workspace_git import _parse_observation

            try:
                parsed = _parse_observation(outcome.stdout)
            except (ValueError, TypeError):
                return refused("executor_git_observation_invalid")
            # Limit rendered diffs without altering structured provenance.
            diff = parsed.get("diff")
            if isinstance(diff, str) and len(diff) > 4096:
                parsed["diff"] = diff[:4096]
                parsed["diff_truncated"] = True
            for key in ("staged", "unstaged", "untracked", "conflicted"):
                entries = parsed.get(key)
                if isinstance(entries, list) and len(entries) > 100:
                    parsed[key] = entries[:100]
                    parsed[f"{key}_truncated"] = True
            data["git"] = parsed
        if outcome.exit_code == 0 and outcome.reason_code is None:
            return ToolResult.success(
                data, meta={"execution_started": True, "workspace_changed_paths": []}
            )
        return ToolResult.failure(
            outcome.reason_code or "executor_process_nonzero",
            data=data,
            meta={"execution_started": True, "workspace_changed_paths": []},
        )

    def close(self) -> None:
        self.staging_pool.close()
