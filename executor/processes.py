"""Optional, fail-closed rootless process lane for the first device.

Uses the existing qualified immutable runtime and kernel-bounded staged
snapshot. Only exact approved argv are recognized, outputs are bounded while
running, no network/host shell, and no staged change is published. A retained
stage/uncertain cleanup is not a successful receipt.
"""

from __future__ import annotations

import hashlib
import re
import shlex
import uuid
from dataclasses import replace
from pathlib import Path

from core.git_publication_guard import validate_git_snapshot
from core.managed_workspace import (
    ManagedWorkspace,
    WorkspaceLimits,
    WorkspaceSnapshot,
    WorkspaceStage,
)
from core.rootless_podman import (
    CANONICAL_CHECK_COMMAND,
    PreparedContainer,
    QualifiedProcessProfile,
    RootlessPodmanProfile,
)
from core.rootless_staging import BoundedStage, RootlessStagePool, StagingLimits
from core.workspace_python_execution import WorkspacePythonOutcome, _IsolatedRunner
from executor.artifact import ArtifactScriptProfile, ArtifactWorkspace
from executor.diagnostics import diagnostic_argv, qualify_project_diagnostic
from executor.files import protected_project_path, root_identity
from executor.git_mutation import GitMutationIntent, GitPublicationWorkspace, snapshot_git_metadata
from host_bridge.fs import CancelToken
from shared.executor_protocol import Operation, refused, unknown
from shared.models import JSONValue, ToolResult
from shared.sandbox import crosses_nested_mount, read_mount_bindings
from shared.workspace_binding import WorkspaceConflict, WorkspaceUnavailable

CONNECTED_ENGINE_TIMEOUT_SECONDS = 20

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


def _git_path(path: str) -> bool:
    return path == ".git" or path.startswith(".git/")


def validate_stage_snapshot(
    snapshot: WorkspaceSnapshot, *, for_git: bool, declared_output: str | None = None
) -> None:
    """Never stage unqualified private names into code controlled by the model.

    The no-publish test lane projects Git's private graph out entirely. Only
    fixed observation code may receive it, and even there credential-bearing
    config/unsupported Git state are refused before staging.
    """
    if declared_output in snapshot.directories:
        raise WorkspaceUnavailable("declared artifact must be a file")
    for path in (*snapshot.directories, *(item.path for item in snapshot.files)):
        if _git_path(path) or path == declared_output:
            continue
        if protected_project_path(Path(path)):
            raise WorkspaceUnavailable(
                "project contains credential-like or unqualified local state"
            )
    if for_git:
        validate_git_snapshot(snapshot)
        for item in snapshot.files:
            if _git_path(item.path) and Path(item.path).name.casefold() in {
                "credentials",
                "credentials.json",
                "config.worktree",
                ".npmrc",
            }:
                raise WorkspaceUnavailable("Git contains unqualified private state")
            if item.path == ".git/config" and re.search(rb"://[^/\s]+@", item.content):
                raise WorkspaceUnavailable("Git config contains URL credentials")


class ProjectedWorkspace(ManagedWorkspace):
    def __init__(
        self,
        root: Path,
        *,
        principal_id: str,
        identity: tuple[int, int],
        parent_identity: tuple[int, int],
        for_git: bool,
        declared_output: str | None = None,
    ) -> None:
        super().__init__(
            root, principal_id=principal_id, identity=identity, parent_identity=parent_identity
        )
        self.for_git = for_git
        self.declared_output = declared_output

    def stage(self, snapshot: WorkspaceSnapshot, *, storage: Path | None = None) -> WorkspaceStage:
        validate_stage_snapshot(
            snapshot, for_git=self.for_git, declared_output=self.declared_output
        )
        if not self.for_git:
            snapshot = replace(
                snapshot,
                files=tuple(
                    item
                    for item in snapshot.files
                    if not _git_path(item.path) and item.path != self.declared_output
                ),
                directories=tuple(path for path in snapshot.directories if not _git_path(path)),
            )
        return super().stage(snapshot, storage=storage)


class QualifiedRunner:
    def __init__(
        self,
        root: Path,
        principal_id: str,
        profile: RootlessPodmanProfile,
        staging_pool: RootlessStagePool,
        limits: WorkspaceLimits,
        max_output_bytes: int,
        artifact: ArtifactScriptProfile | None = None,
    ) -> None:
        self.root = root
        self.artifact = artifact
        self.declared_output = artifact.output_path if artifact else None
        self.principal_id = principal_id
        self.profile = profile
        self.staging_pool = staging_pool
        if not 1024 <= max_output_bytes <= 128 * 1024:
            raise ValueError("unsafe executor output limit")
        identity = root_identity(root)
        parent = root_identity(root.parent)
        self.root_inode = identity
        self.parent_inode = parent
        self.workspace = ProjectedWorkspace(
            root,
            principal_id=principal_id,
            identity=identity,
            parent_identity=parent,
            for_git=False,
            declared_output=self.declared_output,
        )
        self.git_workspace = ProjectedWorkspace(
            root,
            principal_id=principal_id,
            identity=identity,
            parent_identity=parent,
            for_git=True,
            declared_output=self.declared_output,
        )
        self.limits = limits
        self.max_output_bytes = max_output_bytes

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
        artifact: ArtifactScriptProfile | None = None,
    ) -> QualifiedRunner:
        if root.is_relative_to(state) or state.is_relative_to(root):
            raise ValueError("execution state overlaps project root")
        profile = RootlessPodmanProfile.qualify(state)
        pool = RootlessStagePool.open(profile, staging_limits)
        try:
            return cls(root, principal_id, profile, pool, limits, max_output_bytes, artifact)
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
        if self.artifact is not None:
            caps.update({"executor_artifact_observe", "executor_artifact_run"})
        if self.profile.command_revision is not None:
            caps.update({"executor_verify", "workspace_git_stage", "workspace_git_commit"})
        return frozenset(caps)

    def execute(self, op: Operation, token: CancelToken) -> ToolResult:
        if op.binding.principal_id != self.principal_id or not self.available():
            return refused("executor_process_unavailable")
        try:
            if (
                root_identity(self.root) != self.root_inode
                or root_identity(self.root.parent) != self.parent_inode
            ):
                return refused("workspace_conflict")
        except (OSError, ValueError):
            return refused("workspace_conflict")
        if op.name in {"executor_artifact_observe", "executor_artifact_run"}:
            return self._execute_artifact(op, token)
        if op.name in {"workspace_git_stage", "workspace_git_commit"}:
            return self._execute_git_mutation(op, token)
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
            else:
                diagnostic = diagnostic_argv(command)
                if diagnostic is not None:
                    kind, argv = "project-diagnostic", diagnostic
        if kind is None:
            return refused("executor_command_not_allowlisted")
        if kind in {"git-observe", "verify"} and self.profile.command_revision is None:
            return refused("executor_command_profile_unavailable")
        try:
            mounts = read_mount_bindings()
            if not mounts or crosses_nested_mount(self.root, mounts):
                return refused("executor_mount_topology_unavailable")
            from core.managed_workspace import WorkspaceAccess

            for_git = kind == "git-observe"
            observed_metadata: dict[str, JSONValue] = {}
            process_profile = PYTHON_COMMANDS
            workspace = self.git_workspace if for_git else self.workspace
            binding = WorkspaceAccess(
                workspace, self.principal_id, op.run_id, self.staging_pool.execution_revision
            ).bind()
            runner = _IsolatedRunner(
                profile=self.profile,
                workspace=workspace,
                limits=self.limits,
                max_output_bytes=self.max_output_bytes,
                staging_pool=self.staging_pool,
            )

            def validate(snapshot: WorkspaceSnapshot) -> None:
                nonlocal process_profile
                mounts = read_mount_bindings()
                if not mounts or crosses_nested_mount(self.root, mounts):
                    raise WorkspaceUnavailable("nested mount in isolated project")
                validate_stage_snapshot(
                    snapshot, for_git=for_git, declared_output=self.declared_output
                )
                if kind == "project-diagnostic":
                    process_profile = qualify_project_diagnostic(
                        snapshot,
                        argv,
                        reserved_script=self.artifact.script if self.artifact else None,
                    )
                if for_git:
                    observed_metadata.update(snapshot_git_metadata(snapshot))
                if criterion is not None:
                    makefile = next((f for f in snapshot.files if f.path == "Makefile"), None)
                    if (
                        makefile is None
                        or hashlib.sha256(makefile.content).hexdigest() != criterion
                    ):
                        raise WorkspaceConflict("verified Makefile differs from admitted criterion")

            def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
                if kind == "git-observe":
                    return self.profile.create_git_observation_container(
                        bounded, engine_timeout_seconds=CONNECTED_ENGINE_TIMEOUT_SECONDS
                    )
                if kind == "verify":
                    return self.profile.create_command_container(
                        bounded,
                        list(CANONICAL_CHECK_COMMAND),
                        engine_timeout_seconds=CONNECTED_ENGINE_TIMEOUT_SECONDS,
                    )
                return self.profile.create_process_container(
                    bounded,
                    argv,
                    cwd=".",
                    process_profile=process_profile,
                    process_id=uuid.uuid4().hex,
                    engine_timeout_seconds=CONNECTED_ENGINE_TIMEOUT_SECONDS,
                )

            outcome = runner._execute_isolated(
                binding,
                timeout=CONNECTED_ENGINE_TIMEOUT_SECONDS,
                capture=None,
                admit=admit,
                publish=False,
                validate=validate,
                cancelled=lambda: token.cancelled,
            )
        except (ValueError, OSError):
            # Never misreport an exception outside the runner as a successful execution.
            return unknown()
        result = self._result(outcome, kind)
        if kind == "git-observe" and result.ok:
            observation = result.data.get("git")
            if not isinstance(observation, dict) or not observed_metadata:
                return ToolResult.failure(
                    "executor_git_observation_invalid", meta={"execution_started": True}
                )
            observation.update(observed_metadata)
        return result

    def _execute_artifact(self, op: Operation, token: CancelToken) -> ToolResult:
        artifact = self.artifact
        if artifact is None:
            return refused("executor_artifact_unqualified")
        try:
            from core.managed_workspace import WorkspaceAccess

            workspace = ArtifactWorkspace(
                self.root,
                principal_id=self.principal_id,
                identity=self.root_inode,
                parent_identity=self.parent_inode,
                artifact=artifact,
                mounts=read_mount_bindings,
            )
            binding = WorkspaceAccess(
                workspace, self.principal_id, op.run_id, self.staging_pool.execution_revision
            ).bind()

            def validate(snapshot: WorkspaceSnapshot) -> None:
                mounts = read_mount_bindings()
                if not mounts or crosses_nested_mount(self.root, mounts):
                    raise WorkspaceUnavailable("artifact mount topology unavailable")
                artifact.check_intent(snapshot, op.args)

            if op.name == "executor_artifact_observe":
                if op.args:
                    return refused("invalid_executor_arguments")
                if token.cancelled:
                    return refused("executor_run_stopped")
                try:
                    observation = artifact.observe(workspace.capture(binding, limits=self.limits))
                except (OSError, ValueError):
                    return refused("executor_artifact_observation_unavailable")
                return ToolResult.success(
                    observation, meta={"execution_started": True, "workspace_changed_paths": []}
                )
            runner = _IsolatedRunner(
                profile=self.profile,
                workspace=workspace,
                limits=self.limits,
                max_output_bytes=self.max_output_bytes,
                staging_pool=self.staging_pool,
            )
            outcome = runner._execute_isolated(
                binding,
                timeout=artifact.timeout_seconds,
                capture=None,
                admit=lambda snapshot, bounded: self.profile.create_process_container(
                    bounded,
                    artifact.argv,
                    cwd=".",
                    process_profile=artifact.process_profile(),
                    process_id=uuid.uuid4().hex,
                    engine_timeout_seconds=artifact.timeout_seconds,
                ),
                publish=True,
                validate=validate,
                cancelled=lambda: token.cancelled,
                publish_on_success_only=True,
            )
            if (
                outcome.publication == "retained"
                or outcome.cleanup_warning
                or outcome.state == "unknown"
            ):
                return unknown()
            if outcome.execution_started is False:
                return refused(outcome.reason_code or "executor_artifact_refused")
            if outcome.execution_started is None:
                return unknown()
            if outcome.publication != "published" or outcome.exit_code != 0:
                return ToolResult.failure(
                    outcome.reason_code or "executor_artifact_not_published",
                    meta={"execution_started": True, "workspace_changed_paths": []},
                )
            observation = artifact.observe(workspace.capture(binding, limits=self.limits))
            if outcome.snapshot_sha256 != observation[
                "output_sha256"
            ] or outcome.changed_paths != frozenset({artifact.output_path}):
                return unknown()
            return ToolResult.success(
                {**observation, "publication": "artifact_only"},
                meta={"execution_started": True, "workspace_changed_paths": [artifact.output_path]},
            )
        except (OSError, ValueError):
            return unknown()

    def _execute_git_mutation(self, op: Operation, token: CancelToken) -> ToolResult:
        if self.profile.command_revision is None:
            return refused("executor_command_profile_unavailable")
        try:
            intent = GitMutationIntent.parse(op.name, op.args)
        except (ValueError, TypeError):
            return refused("executor_git_intent_invalid")
        if token.cancelled:
            return refused("executor_run_stopped")
        # Commit all staged paths only when the exact captured staged set equals
        # the approved set. This independent fixed observation cannot execute a
        # model command, and the digest is checked again by the mutation itself.
        if intent.operation == "commit":
            previous = self.execute(
                Operation(
                    op.binding,
                    op.run_id,
                    op.operation_id,
                    "workspace_terminal_run",
                    {"command": "git status"},
                ),
                token,
            )
            observation = previous.data.get("git")
            if not previous.ok or not isinstance(observation, dict):
                if (previous.meta or {}).get("execution_started", True) is None:
                    return unknown()
                return refused("executor_git_observation_required")
            if observation.get("snapshot_sha256") != intent.expected_snapshot_sha256:
                return refused("workspace_conflict")
            staged = observation.get("staged")
            if (
                not isinstance(staged, list)
                or observation.get("staged_truncated")
                or observation.get("conflicted")
                or observation.get("conflicted_truncated")
                or not all(
                    isinstance(item, dict) and isinstance(item.get("path"), str) for item in staged
                )
                or {str(item["path"]) for item in staged if isinstance(item, dict)}
                != set(intent.paths)
                or len(staged) != len(intent.paths)
            ):
                return refused("executor_git_staged_set_mismatch")
        try:
            mounts = read_mount_bindings()
            if not mounts or crosses_nested_mount(self.root, mounts):
                return refused("executor_mount_topology_unavailable")
            from core.managed_workspace import WorkspaceAccess, _snapshot_sha256

            workspace = GitPublicationWorkspace(
                self.root,
                principal_id=self.principal_id,
                identity=self.root_inode,
                parent_identity=self.parent_inode,
                intent=intent,
                declared_output=self.declared_output,
            )
            binding = WorkspaceAccess(
                workspace, self.principal_id, op.run_id, self.staging_pool.execution_revision
            ).bind()
            runner = _IsolatedRunner(
                profile=self.profile,
                workspace=workspace,
                limits=self.limits,
                max_output_bytes=self.max_output_bytes,
                staging_pool=self.staging_pool,
            )
            prior: dict[str, JSONValue] = {}

            def validate(snapshot: WorkspaceSnapshot) -> None:
                validate_stage_snapshot(
                    snapshot, for_git=True, declared_output=self.declared_output
                )
                if _snapshot_sha256(snapshot) != intent.expected_snapshot_sha256:
                    raise WorkspaceConflict("approved Git snapshot changed")
                if not set(intent.paths).issubset({item.path for item in snapshot.files}):
                    raise WorkspaceUnavailable("approved Git paths must be existing exact files")
                prior.update(snapshot_git_metadata(snapshot))

            def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
                return self.profile.create_git_mutation_container(
                    bounded,
                    intent.command(),
                    engine_timeout_seconds=CONNECTED_ENGINE_TIMEOUT_SECONDS,
                )

            outcome = runner._execute_isolated(
                binding,
                timeout=CONNECTED_ENGINE_TIMEOUT_SECONDS,
                capture=None,
                admit=admit,
                publish=True,
                validate=validate,
                cancelled=lambda: token.cancelled,
                publish_on_success_only=True,
            )
            if (
                outcome.state == "unknown"
                or outcome.publication == "retained"
                or outcome.cleanup_warning
                or outcome.execution_started is None
            ):
                return unknown()
            if outcome.execution_started is False:
                return refused(outcome.reason_code or "executor_git_mutation_unavailable")
            if outcome.exit_code != 0 or outcome.reason_code is not None:
                if outcome.publication != "none":
                    return unknown()
                return ToolResult.failure(
                    outcome.reason_code or "executor_git_mutation_failed",
                    meta={"execution_started": True, "workspace_changed_paths": []},
                )
            # Independently re-read the actual pinned project after the metadata
            # swap. Never return stdout of the staged Git command as proof.
            current = workspace.capture(
                workspace.bind(principal_id=self.principal_id, session_id=op.run_id),
                limits=self.limits,
            )
            after = snapshot_git_metadata(current)
            if outcome.publication == "published":
                if (
                    not outcome.changed_paths
                    or any(not path.startswith(".git/") for path in outcome.changed_paths)
                    or outcome.snapshot_sha256 != after["snapshot_sha256"]
                ):
                    return unknown()
                publication = "git_metadata_only"
            elif outcome.publication == "none" and intent.operation == "stage" and after == prior:
                publication = "none"
            else:
                return unknown()
            if (intent.operation == "stage" and after["head_oid"] != prior.get("head_oid")) or (
                intent.operation == "commit" and after["head_oid"] == prior.get("head_oid")
            ):
                return unknown()
            return ToolResult.success(
                {
                    "operation": intent.operation,
                    "paths": list(intent.paths),
                    "publication": publication,
                    "git": after,
                    "output": "Git metadata verified",
                },
                meta={"execution_started": True, "workspace_changed_paths": []},
            )
        except (OSError, ValueError):
            return unknown()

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
        if kind == "git-observe":
            # Raw encoded diff or diagnostics must never escape, even on failure.
            data["stdout"] = ""
            data["stderr"] = ""
        if kind == "git-observe" and outcome.exit_code == 0:
            from server.http.common.workspace_git import _parse_observation

            try:
                parsed = _parse_observation(outcome.stdout)
            except (ValueError, TypeError):
                return ToolResult.failure(
                    "executor_git_observation_invalid", meta={"execution_started": True}
                )
            # Limit rendered diffs without altering structured provenance.
            # A removed tracked credential can appear in diff though absent on disk.
            # Refuse the full Git projection (including raw encoded output) if so.
            for key in ("staged", "unstaged", "untracked", "conflicted"):
                entries = parsed.get(key)
                if not isinstance(entries, list):
                    return ToolResult.failure(
                        "executor_git_observation_invalid", meta={"execution_started": True}
                    )
                for entry in entries:
                    if (
                        not isinstance(entry, dict)
                        or not isinstance(entry.get("path"), str)
                        or protected_project_path(Path(str(entry["path"])))
                    ):
                        return ToolResult.failure(
                            "executor_git_observation_private_path",
                            meta={"execution_started": True},
                        )
            data["stdout"] = ""
            data["stderr"] = ""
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
