from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from core.managed_workspace import WorkspaceLimits
from executor.artifact import ArtifactScriptProfile, ArtifactWorkspace
from executor.files import PinnedFiles, root_identity
from executor.processes import validate_stage_snapshot
from shared.workspace_binding import WorkspaceConflict, WorkspacePublicationScopeExceeded

LIMITS = WorkspaceLimits(8192, 65536, 100, 8)


def _setup(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir(mode=0o700)
    (root / "tools").mkdir()
    script = b"print('inert test')\n"
    (root / "tools" / "record.py").write_bytes(script)
    (root / "report.json").write_text("{}")
    p = ArtifactScriptProfile(
        "tools/record.py",
        hashlib.sha256(script).hexdigest(),
        ("python", "tools/record.py", "--artifact", "report.json"),
        "report.json",
        ".release.jsonl",
        40,
    )
    w = ArtifactWorkspace(
        root,
        principal_id="alice",
        identity=root_identity(root),
        parent_identity=root_identity(tmp_path),
        artifact=p,
    )
    return root, p, w


def _intent(p, observed):
    return {
        "profile_sha256": p.digest,
        "command": list(p.argv),
        "input_path": p.input_path,
        "output_path": p.output_path,
        "expected_input_sha256": observed["input_sha256"],
        "expected_output_sha256": None,
    }


def _stage(w, snap, artifact):
    stage = w.stage(snap)
    (stage.root / artifact.output_path).write_text('{"synthetic":true}\n')
    stage.begin_process()
    stage.mark_settled()
    return stage


def test_artifact_single_no_clobber_publication_and_observation(tmp_path):
    root, profile, workspace = _setup(tmp_path)
    (root / ".secret.txt").write_text("never stage")
    binding = workspace.bind(principal_id="alice", session_id="run")
    before = workspace.capture(binding, limits=LIMITS)
    intent = _intent(profile, profile.observe(before))
    profile.check_intent(before, intent)
    stage = _stage(workspace, before, profile)
    assert not (stage.root / ".secret.txt").exists()
    receipt = workspace.publish_bounded(
        before, stage, limits=LIMITS, pre_exchange_guard=lambda: None, preserve_owner_modes=True
    )
    observed = profile.observe(workspace.capture(binding, limits=LIMITS))
    assert receipt.snapshot_sha256 == observed["output_sha256"]
    assert receipt.changed_paths == {profile.output_path}
    assert observed["output"] == '{"synthetic":true}\n'
    assert stage._state == "published"
    assert (root / ".secret.txt").read_text() == "never stage"
    with pytest.raises(WorkspaceConflict):
        profile.check_intent(workspace.capture(binding, limits=LIMITS), intent)
    assert (
        PinnedFiles(root, root_identity(root), writable=True)._classify(
            root / profile.output_path, mutation=True
        )
        == "deny"
    )


@pytest.mark.parametrize(
    "kind", ["changed_input", "extra_output", "changed_script", "racing_output"]
)
def test_artifact_rejects_stale_or_extra_changes(tmp_path, kind):
    root, profile, workspace = _setup(tmp_path)
    binding = workspace.bind(principal_id="alice", session_id="run")
    before = workspace.capture(binding, limits=LIMITS)
    stage = _stage(workspace, before, profile)
    if kind == "changed_input":
        (root / "report.json").write_text('{"changed":1}')
    elif kind == "extra_output":
        (stage.root / "other.json").write_text("{}")
    elif kind == "changed_script":
        (stage.root / "tools" / "record.py").write_text("print('tampered')")
    else:
        (root / profile.output_path).write_text("racing effect")
    with pytest.raises((WorkspaceConflict, WorkspacePublicationScopeExceeded)):
        workspace.publish_bounded(
            before, stage, limits=LIMITS, pre_exchange_guard=lambda: None, preserve_owner_modes=True
        )
    if kind == "racing_output":
        assert (root / profile.output_path).read_text() == "racing effect"
    else:
        assert not (root / profile.output_path).exists()
    assert not list(root.glob(".artifact-stage-*"))


def test_artifact_declared_output_only_stage_exception(tmp_path):
    root, profile, workspace = _setup(tmp_path)
    (root / profile.output_path).write_text("synthetic")
    binding = workspace.bind(principal_id="alice", session_id="run")
    snap = workspace.capture(binding, limits=LIMITS)
    validate_stage_snapshot(snap, for_git=False, declared_output=profile.output_path)
    with pytest.raises(ValueError):
        validate_stage_snapshot(snap, for_git=False)
    (root / ".other.json").write_text("{}")
    with pytest.raises(ValueError):
        validate_stage_snapshot(
            workspace.capture(binding, limits=LIMITS),
            for_git=False,
            declared_output=profile.output_path,
        )
