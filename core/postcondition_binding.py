"""Effect→postcondition binding (E05-T02).

Derives typed postconditions from what state-changing tools actually
did — the check side of the tool→effect→check mapping (T01 Q7).
Derivation lives in one place, in trusted code: the binder re-derives
a suggestion from ``(tool name, call args, result)`` and never reads
model text, a tool's ``ok`` flag, or a ``verified: true`` field. A
suggestion is never proof: it is evaluated by the typed checker
against real state, exactly like any declared check.

Two mechanisms (schema ``slavikai-e05-t02``, §2):

- **Suggested** — :func:`suggest_postconditions` offers a candidate
  check for one successful state-changing call, per the derivation
  table below.
- **Expected** — :func:`bind_step_postconditions` /
  :func:`bind_run_postconditions` union the step/run caller's declared
  conditions with the suggestions. Expected wins per subject
  (``(kind, check_identity)``); a suggestion for a subject the caller
  already declared is dropped and recorded as superseded, never
  verified, never failed.

Fail-closed rules enforced here (schema §2.5, Q13):

- no suggestion from a failed call or a cancelled loop;
- no suggestion from a read tool (``capability == "read"``), even if
  the tool name is in the table;
- no suggestion for a path the reader cannot describe (Q13): a
  check known to be INCONCLUSIVE is never suggested — write/patch
  gate on ``_describe_safely`` (F1, Codex round 6), transfer
  already did (F1, round 5), delete gates the same way (F4, round
  7). The gate has one exception: a path
  outside the reader's own workspace keeps its checks, so the
  evaluation reports INCONCLUSIVE ("path denied") — the containment
  signal for a foreign effect; only an undescribable path inside
  the workspace (credential names) drops the candidate. A path
  the reader CAN describe but that is absent at bind time still
  suggests ``file_exists``: its FAIL is an honest verdict, not an
  INCONCLUSIVE one;
- empty content IS suggested as an exact ``''`` match — the file
  must be empty, which is a real bar (exact equality), not an
  INCONCLUSIVE check; only content exceeding the reader cap
  suppresses the content check;
- minted identities are validated, never trusted blindly (a pid must
  be a positive int; a dead process at bind time still suggests its
  check with the original create_time — the fresh evaluation FAILEDs
  it, F1 round 11);
- an overwrite-transfer suggests nothing ONLY for a real replacement
  (F1, round 11, reworked round 12): the destination pre-existed —
  a trusted ``destination_existed`` fact in the result, fixed at
  effect time — so existence alone is vacuous. For a fresh
  destination the transfer keeps its existence check (existence IS
  the effect there). The overwrite flag is only a permission: it
  proves nothing about the prior state, and a missing fact fails
  closed. The transfer still replaces the destination, so the
  replacement eviction runs on the transfer event itself, not on
  its suggestion;
- every "did it replace / was it fresh / what type was it" decision
  rests on a trusted fact carried in the tool result and fixed at
  effect time (F1-F3, round 12): writes report ``existed``,
  transfers report ``destination_existed`` and
  ``destination_is_dir``. The binder never infers these from the
  args (the overwrite flag is a permission, not a fact) or from
  mutable bind-time state (a substituted object would adapt the
  criterion to itself). A missing fact fails closed — no
  suggestion — never a guess from the flag or the current state;
- every returned postcondition is bound via ``with_revision()`` by
  this module — the binder is the trusted declarer.
- a dropped candidate is REPORTED, not just absent (F1, Codex round
  13): :func:`suggest_postconditions` records every drop of an
  effect the binder cannot check — a real replacement, an over-cap
  write to a pre-existing file, a malformed result, an unreadable
  launch probe — in ``StepPostconditionBinding.dropped``, and the
  runners turn it into an explicit UNKNOWN typed result
  (:func:`core.run_outcome.unverified_effects_verification`) instead
  of an empty suggestion list. Rounds 11–12 treated the drop as an
  honestly ABSENT check; wave 13 proved that wrong at the runner
  level: an absent typed check is "no objection", and the legacy
  channel still passes, so the step got DONE. An explicit UNKNOWN
  outcome is not a suggested check (Q13) — it is the absence of
  proof, reported as such, and it must BLOCK done, not pass
  silently. The describe-gate drops (credential names, F1 round 6)
  are deliberately NOT reported: the gate exists so the canonical
  verifier's PASSED verdict can stand for a correct run, and
  reporting the drop would veto it and reintroduce the exact
  problem round 6 fixed. Dry runs, failed calls, read-capability
  calls and calls with no check kind report nothing either: no
  effect happened, or the table has no kind for the operation.

Deviations from the schema's §1.3/§2.2 table, verified against the
code on ``origin/main`` (the schema was written on an older base):

- ``workspace_rename`` args are ``old_path``/``new_path`` and
  ``workspace_move`` args are ``from_path``/``to_path`` (the schema
  says ``path``/``source`` + ``destination``); the binder reads the
  result data first (same keys), then the call args.
- ``desktop_process`` launch result data *does* carry ``create_time``
  (the schema says it does not), and the binder binds exactly that
  original value: the live process is checked against it at bind
  time (within ``PROCESS_CREATE_TIME_TOLERANCE_S``), and a pid whose
  live ``create_time`` differs — a reused pid — suggests nothing
  (F4, Codex round 3). The earlier deviation (ignore the result's
  value, re-read live) proved wrong: re-reading binds the identity
  of whatever process holds the pid now, bypassing the verifier's
  pid-reuse guard.
- ``workspace_rename``/``workspace_move``/``desktop_file_transfer``
  may move a *directory*; ``file_exists`` is regular-file-only, so a
  suggested ``file_exists(destination)`` would FAIL a good directory
  move. The destination's type comes from the result's trusted
  ``destination_is_dir``, fixed at effect time by the tool (F1,
  round 12) — NOT from a bind-time stat: a directory replaced by a
  regular file after the move would otherwise adapt the criterion
  to itself and certify DONE without the transferred directory. A
  missing type fact drops the whole candidate (Q13). A path the
  reader cannot describe suppresses that check too — a check known
  to be INCONCLUSIVE is never suggested — and for a move/rename an
  undescribable destination drops the whole candidate (F1, Codex
  round 5): ``file_absent(source)`` alone would certify the move
  without the destination ever being checked (a rename to
  ``credentials.json`` is allowed by the workspace tool, but the
  reader keeps the credential-file ban). The mirror case drops the
  candidate too (F1, round 7): an undescribable SOURCE means
  ``file_absent(source)`` is skipped, and the destination check
  alone would then certify the move — a move from
  ``credentials.json`` followed by recreating it leaves the source
  present again while the destination check passes. A copy has no
  source check, so it is unaffected.
- expected checks declared with a bare relative file path (``x.txt``)
  are normalized against the reader's workspace root at bind time
  (F1, Codex round 2): the tool resolves the same path against the
  managed workspace, so the check must read the same file. Absolute
  and explicit ``~/`` paths are left alone. A relative path with no
  workspace root on the reader is a broken bar — binding raises
  instead of silently checking the home directory.
- the schema's §2.2 says empty content suggests ``file_exists``
  only; the implementation deliberately suggests an exact ``''``
  content check instead (deviation 7 in the PR): an empty file is a
  real bar the checker evaluates by exact equality, and a write of
  ``""`` that leaves stale content behind must fail the check.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from core.mwv.verifier_runtime import VerifierRuntime
from core.postconditions import (
    FILE_STATE_CONTRADICTIONS,
    MAX_EXPECTED_POSTCONDITIONS_PER_STEP,
    PLAN_VERIFICATION_TIME_BUDGET_SECONDS,
    PROCESS_CREATE_TIME_TOLERANCE_S,
    CheckOutcome,
    DirExistsParams,
    FileAbsentParams,
    FileContentMatchesParams,
    FileExistsParams,
    PathDeniedError,
    Postcondition,
    PostconditionEvaluation,
    PostconditionKind,
    PostconditionReader,
    ProcessRunningParams,
    ServiceStateParams,
    _is_descendant,
    browser_state_params_from_declaration,
    check_identity,
    check_name,
    collect_browser_state_facts,
    file_state_paths_conflict,
    normalize_expected_file_path,
    validate_expected_bar_after_normalization,
)
from core.run_outcome import (
    Verification,
    combine_verifications,
    unverified_effects_verification,
    verification_from_evaluations,
)
from core.tool_loop import AgentToolLoopResult
from shared.models import JSONValue, ToolResult
from tools.desktop_system_tools import UNIT_RE
from tools.desktop_tools import MAX_DESKTOP_READ_BYTES
from tools.tool_registry import ToolCapability

GetCapability = Callable[[str], ToolCapability | None]
"""How the binder learns a tool's capability (``ToolRegistry.get_capability``)."""


@dataclass(frozen=True)
class StepPostconditionBinding:
    """Bound postconditions for one step, with the superseded record.

    ``bound`` is what the step is verified against (expected first,
    then browser-declared, then suggested). ``superseded`` are
    suggestions dropped because an expected condition covers the same
    subject or contradicts it on the same path, or because a later
    suggestion for the same subject replaced them, or because a
    later effect on the same path contradicted them (final-state
    semantics: only the last effect's state is bound); ``notes``
    names each drop in human-readable form for the step result text.
    ``dropped`` (F1, Codex round 13) names the effects the binder
    could not check at all — a real replacement, an over-cap write,
    a malformed result, an unreadable probe — one human-readable
    reason per effect. The runners turn a non-empty ``dropped``
    into an explicit UNKNOWN typed result: the effect stays
    UNVERIFIED, never silently DONE. (F1, Codex round 14) a dropped
    record carries its subject and ordinal, and a later effect on
    the same subject evicts it — the same final-state rule
    suggestions get: the delete's file_absent evicts the over-cap
    write's drop, so the final absence, not the stale drop, decides
    the verdict. A record no later effect touches stays UNKNOWN.
    """

    bound: tuple[Postcondition, ...]
    superseded: tuple[Postcondition, ...]
    notes: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()


class _DroppedEffect(str):
    """A reported dropped effect: the reason string plus its subject.

    F1 (Codex round 14): a dropped record needs a subject and an
    ordinal so a later effect on the same subject can evict it — the
    same final-state eviction suggestions already get. The reason IS
    the string value (``StepPostconditionBinding.dropped`` stays
    ``tuple[str, ...]`` and every existing string assertion keeps
    passing); ``kind``/``identity`` name the subject — the check the
    effect WOULD have needed (``file_content_matches`` for a
    write/patch/transfer whose content cannot be proven,
    ``process_running``/``service_state`` where the identity is
    known) — and ``ordinal`` counts the suggestions collected before
    the dropping call (stamped by :func:`_collect_calls`; the suggest
    functions do not know it). ``None`` kind/identity means a
    malformed result no subject can be named for: such a record is
    never evicted — no later check can speak for an effect that
    cannot even be identified. A record with no ordinal (a direct
    binder call, a hand-built list) is never evicted either: fail
    closed, round-13 behaviour.
    """

    kind: PostconditionKind | None
    identity: str | None
    ordinal: int | None

    def __new__(
        cls,
        reason: str,
        *,
        kind: PostconditionKind | None = None,
        identity: str | None = None,
        ordinal: int | None = None,
    ) -> _DroppedEffect:
        self = super().__new__(cls, reason)
        self.kind = kind
        self.identity = identity
        self.ordinal = ordinal
        return self


def _record_dropped(
    dropped: list[str] | None,
    reason: str,
    *,
    kind: PostconditionKind | None = None,
    identity: str | None = None,
) -> None:
    """Record one dropped candidate (F1, Codex round 13).

    ``dropped`` is the caller's collector, or ``None`` for direct
    callers of :func:`suggest_postconditions` that only want the
    checks: the drop is still a drop (``[]``), just not reported.
    ``kind``/``identity`` name the dropped effect's subject (round
    14); a call site that cannot name one leaves the defaults — the
    record is then never evicted.
    """
    if dropped is not None:
        dropped.append(_DroppedEffect(reason, kind=kind, identity=identity))


def _str_arg(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _normalized_operation(value: object) -> str | None:
    """An operation as the handler reads it: stripped + lowercased.

    Desktop tools read ``operation`` through ``_operation()``
    (``tools/desktop_system_tools.py``) — " Start " IS "start".
    The binder must not compare the raw model value.
    """
    if isinstance(value, str) and value.strip():
        return value.strip().lower()
    return None


def _path_from(result: ToolResult, args: dict[str, JSONValue], *keys: str) -> str | None:
    """Canonical path for a check: result data first, then call args."""
    data = result.data if isinstance(result.data, dict) else {}
    for key in keys:
        value = _str_arg(data.get(key))
        if value is not None:
            return value
    for key in keys:
        value = _str_arg(args.get(key))
        if value is not None:
            return value
    return None


def _describe_safely(reader: PostconditionReader | None, path: str) -> tuple[bool, bool] | None:
    """``(exists, is_regular_file)`` for ``path`` or ``None`` if unknowable.

    ``None`` covers a denied/unreadable path: the checker would call
    it INCONCLUSIVE, so the binder must not suggest a check on it (Q13).
    Only the reader's own failure modes are swallowed; anything else
    is a bug and must surface.
    """
    if reader is None:
        return None
    try:
        info = reader.describe_file(path)
    except (PathDeniedError, OSError, ValueError):
        return None
    return (info.exists, info.is_regular_file)


def _path_outside_reader_workspace(reader: PostconditionReader | None, path: str) -> bool:
    """True when ``path`` is lexically outside the reader's workspace root.

    Only scoped readers expose a root (``workspace_root``); a plain
    desktop reader has no workspace, so nothing is "outside" it.
    Relative paths resolve against the root by construction (the
    tool resolves them the same way), so they are never outside.
    Used by the write/patch gate (F1, Codex round 6): a path the
    reader cannot describe AND that lies outside the agent's own
    workspace is a foreign effect — its checks are kept, so the
    evaluation reports INCONCLUSIVE ("path denied"), the containment
    signal; a path inside the workspace that the reader cannot
    describe (credential names) drops the candidate instead.
    """
    root = getattr(reader, "workspace_root", None)
    if root is None:
        return False
    root_n = os.path.normpath(str(root))
    candidate = path if os.path.isabs(path) else os.path.join(root_n, path)
    candidate_n = os.path.normpath(candidate)
    return candidate_n != root_n and not candidate_n.startswith(root_n.rstrip(os.sep) + os.sep)


def _suggest_file_write(
    *,
    tool_name: str,
    args: dict[str, JSONValue],
    result: ToolResult,
    reader: PostconditionReader | None,
    dropped: list[str] | None = None,
) -> list[Postcondition]:
    path = _path_from(result, args, "path")
    content = args.get("content")
    if content is None and tool_name in {"workspace_create", "workspace_write"}:
        # F6 (Codex): both tools default a missing content to "" —
        # the tool writes an empty file, so the empty content is a
        # real bar (exact ""), not "no suggestion".
        # desktop_file_write REQUIRES string content, so a missing
        # one there means the call failed and no suggestion is
        # correct — it is not in the set above.
        content = ""
    if path is None or not isinstance(content, str):
        _record_dropped(
            dropped,
            f"{tool_name}: the result carries no usable path or content, "
            "so no check can describe the effect",
        )
        return []
    managed_write = (
        tool_name in {"workspace_write", "workspace_create"}
        and getattr(reader, "managed_workspace", False) is True
    )
    if managed_write and (
        not os.path.isabs(path)
        or result.data.get("path") != path
        or _path_outside_reader_workspace(reader, path)
    ):
        _record_dropped(
            dropped,
            f"{tool_name}: managed file effect is outside the bound workspace or unreadable",
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            identity=path,
        )
        return []
    if _describe_safely(reader, path) is None and not _path_outside_reader_workspace(reader, path):
        if managed_write:
            _record_dropped(
                dropped,
                f"{tool_name}: managed file effect cannot be read in the bound workspace",
                kind=PostconditionKind.FILE_CONTENT_MATCHES,
                identity=path,
            )
            return []
        # F1 (Codex round 6): the reader cannot describe the path —
        # e.g. credentials.json / secrets.json, banned by Desktop
        # security — so both checks would be INCONCLUSIVE and poison
        # the merged verdict: a passed canonical verifier plus an
        # INCONCLUSIVE file check merges to UNKNOWN, and a correct
        # Auto/plan run stays UNVERIFIED. Drop the candidate
        # instead, same as transfer (F1, round 5): never suggest a
        # check known to be un-evaluable (Q13). The same gate
        # covers workspace_create and desktop_file_write — they
        # share this function, and the reader bans the names for
        # them too. Exception: a path outside the reader's own
        # workspace keeps its checks — the evaluation reports
        # INCONCLUSIVE ("path denied"), the containment signal for
        # a foreign effect; only an undescribable path inside the
        # workspace drops the candidate.
        return []
    # F1 (Codex round 9): when the exact content cannot be verified
    # (over the read cap), file_exists alone certifies nothing about
    # an overwrite-style write — the file may pre-exist with the old
    # content, so the check passes even with wrong or restored
    # content and the step gets full DONE for an unproven effect.
    # Drop the whole candidate instead (Q13), same as patch below.
    # Creation without overwrite is different: the tool fails when
    # the file exists, so file_exists IS the effect there and stays.
    # F1 (Codex round 10): overwrite means what the HANDLER does
    # with it — and the tools disagree. workspace_create
    # (CreateFileTool) reads bool(...): any truthy value (1,
    # "yes") IS overwrite permission, and the binder reading
    # `is True` certified an overwrite as a creation. desktop_file_write
    # (DesktopFileWriteTool) is strict `is True`, so a truthy
    # non-bool does NOT overwrite there. workspace_write always
    # writes. The binder follows the handler per tool — one rule
    # for all tools would be wrong in one direction or the other.
    overwrites = (
        tool_name == "workspace_write"
        or (tool_name == "workspace_create" and bool(args.get("overwrite", False)))
        or (tool_name == "desktop_file_write" and args.get("overwrite") is True)
    )
    # F1 (Codex round 12): the over-cap drop now rests on the
    # trusted `existed` fact in the result, fixed at effect time by
    # the tool — NOT on the overwrite flag. The flag is only a
    # permission (the handlers check it only when the path already
    # exists); for a fresh path the write created a new file and
    # file_exists is a non-vacuous proof of the effect, so it
    # stays. A missing fact fails closed (Q13): a non-production
    # result shape never gets a guess that the path was fresh.
    # `overwrites` still gates whether the construction argument
    # applies at all (round 10): without it the tool fails when
    # the file exists, so file_exists IS the effect.
    existed = result.data.get("existed")
    over_cap = len(content.encode("utf-8")) > MAX_DESKTOP_READ_BYTES
    if over_cap and (managed_write or (overwrites and existed is not False)):
        # F1 (Codex round 13): the drop is REPORTED — a write whose
        # exact content cannot be verified is an unverified effect,
        # not an empty suggestion the runner reads as "no objection".
        _record_dropped(
            dropped,
            f"{tool_name} to {path}: content is over the read cap and the "
            "file requires exact verification, so file_exists alone proves nothing "
            "about the write",
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            identity=path,
        )
        return []
    checks = [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path=path),
            source=f"suggested:{tool_name}",
        ).with_revision()
    ]
    if len(content.encode("utf-8")) <= MAX_DESKTOP_READ_BYTES:
        checks.append(
            Postcondition(
                kind=PostconditionKind.FILE_CONTENT_MATCHES,
                params=FileContentMatchesParams(path=path, expected=content, match="exact"),
                source=f"suggested:{tool_name}",
            ).with_revision()
        )
    return checks


def _suggest_patch(
    *,
    args: dict[str, JSONValue],
    result: ToolResult,
    reader: PostconditionReader | None,
    dropped: list[str] | None = None,
) -> list[Postcondition]:
    # F1 (Codex round 10, sweep): the handler reads dry_run with
    # bool(...) — a truthy non-bool IS a dry run. The result
    # backstops it (the handler reports the real bool in its data),
    # but the args side must read the handler's semantics too.
    if bool(args.get("dry_run", False)) or result.data.get("dry_run") is True:
        return []
    path = _path_from(result, args, "path")
    if path is None:
        _record_dropped(
            dropped,
            "workspace_patch: the result carries no usable path, "
            "so no check can describe the effect",
        )
        return []
    if _describe_safely(reader, path) is None and not _path_outside_reader_workspace(reader, path):
        # F1 (Codex round 6), same mechanism as _suggest_file_write:
        # a patch to a path the reader cannot describe (credential
        # names) would suggest two INCONCLUSIVE checks. A path
        # outside the reader's own workspace is the exception: its
        # checks are kept as the containment signal (see above).
        return []
    patched = result.data.get("content")
    if not isinstance(patched, str) or len(patched.encode("utf-8")) > MAX_DESKTOP_READ_BYTES:
        # F1 (Codex round 9): file_exists alone certifies nothing
        # about a patch — the tool requires the file to exist, so
        # the check passes even with wrong or restored content and
        # the step gets full DONE for an unproven effect. When the
        # exact content cannot be verified (over the read cap, or
        # the result carries no patched content to compare), drop
        # the whole candidate (Q13) instead of weakening to a
        # vacuous existence check. No digest path exists: the nine
        # check kinds carry no hash kind and the reader offers no
        # digest read, so a trusted-digest check would need a new
        # kind plus a new reader capability — out of scope for this
        # fix; the effect stays UNVERIFIED instead. Empty patched
        # content is still a real bar (the file must be empty) —
        # it is within the cap, so the check below applies.
        _record_dropped(
            dropped,
            f"workspace_patch to {path}: the patched content is missing or "
            "over the read cap, so file_exists alone proves nothing "
            "about the patch",
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            identity=path,
        )
        return []
    return [
        Postcondition(
            kind=PostconditionKind.FILE_EXISTS,
            params=FileExistsParams(path=path),
            source="suggested:workspace_patch",
        ).with_revision(),
        Postcondition(
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            params=FileContentMatchesParams(path=path, expected=patched, match="exact"),
            source="suggested:workspace_patch",
        ).with_revision(),
    ]


def _suggest_transfer(
    *,
    tool_name: str,
    args: dict[str, JSONValue],
    result: ToolResult,
    reader: PostconditionReader | None,
    dropped: list[str] | None = None,
) -> list[Postcondition]:
    if tool_name == "workspace_rename":
        source = _path_from(result, args, "old_path")
        destination = _path_from(result, args, "new_path")
        operation = "move"
    elif tool_name == "workspace_move":
        source = _path_from(result, args, "from_path")
        destination = _path_from(result, args, "to_path")
        operation = "move"
    else:  # desktop_file_transfer
        source = _path_from(result, args, "source")
        destination = _path_from(result, args, "destination")
        raw_operation = result.data.get("operation", args.get("operation", "move"))
        operation = raw_operation if isinstance(raw_operation, str) else "move"
        # Sweep (Codex round 10): the handler strips + lowercases
        # the operation — " move " IS a move. The result carries
        # the normalized value for real handler results; this pins
        # the args fallback.
        operation = operation.strip().lower()
    if source is None or destination is None or operation not in {"copy", "move", "rename"}:
        _record_dropped(
            dropped,
            f"{tool_name}: the result carries no usable source, "
            "destination or operation, so no check can describe the effect",
        )
        return []
    # F1/F2 (Codex round 12): whether the destination pre-existed is
    # a trusted fact in the result (`destination_existed`), fixed at
    # effect time by the tool — NOT the overwrite flag. The flag is
    # only a permission: DesktopFileTransferTool checks it only
    # inside `if destination.exists()`, so a successful transfer
    # with overwrite=true to a fresh destination created it, and
    # existence IS the effect there. A missing fact fails closed
    # (Q13) — a non-production result shape never gets a guess that
    # the destination was fresh. workspace_move/workspace_rename
    # have no overwrite at all: they fail when the destination
    # exists, so their destinations are always fresh, and the tools
    # report destination_existed=False for a uniform transfer
    # contract.
    destination_existed = result.data.get("destination_existed")
    if tool_name == "desktop_file_transfer":
        if destination_existed is True:
            # A REAL replacement (F1, Codex round 11): the
            # destination pre-existed, so file_exists/dir_exists
            # passes even when the transferred data was restored or
            # never landed — and the required Desktop path_exists
            # check passes the same way — giving full DONE while
            # confirming nothing about the transferred data. Drop
            # the WHOLE candidate (Q13), not just the destination
            # check: for a move, the file_absent(source) alone
            # would certify the transfer on source-absence without
            # any proof about the destination data. The content
            # stays UNVERIFIED — an honestly absent check, never a
            # vacuous pass. Binding the new content is not feasible
            # here: the result carries only
            # output/source/destination/operation (no hash, no
            # content); for a move the source is gone at bind time;
            # for a copy a bind-time read of the source would be
            # stale-prone — later calls in the same step may modify
            # the source after the copy — and over-cap or directory
            # sources cannot be expressed as an exact content check
            # anyway; the nine check kinds carry no hash kind and
            # the reader offers no digest read. A future tool change
            # reporting a content hash (or "replaced") could restore
            # a real check; until then the effect stays unverified.
            # The replacement eviction still runs for this transfer
            # (see _collect_calls/_bind): dropping the suggestion
            # must not leave stale checks on the replaced
            # destination bound. F1 (Codex round 13): the drop is
            # REPORTED — without a typed verdict the legacy channel
            # would pass the transfer on existence alone.
            _record_dropped(
                dropped,
                f"{tool_name} to {destination}: the destination "
                "pre-existed, so no typed check can prove the "
                "transferred content",
                kind=PostconditionKind.FILE_CONTENT_MATCHES,
                identity=destination,
            )
            return []
        if args.get("overwrite") is True and destination_existed is not False:
            # The flag is set but the tool did not report the prior
            # state: fail closed. A truthy non-bool (1, "yes") does
            # NOT overwrite in the handler — the tool fails when
            # the destination exists — so such a transfer landed on
            # a fresh destination; but without the trusted fact
            # the binder cannot tell that from a stale result
            # shape, so it drops rather than guessing.
            _record_dropped(
                dropped,
                f"{tool_name} to {destination}: overwrite is set but the "
                "tool did not report the prior state, so the "
                "destination may have been replaced",
                kind=PostconditionKind.FILE_CONTENT_MATCHES,
                identity=destination,
            )
            return []
    # workspace_move/workspace_rename (destination_existed is False
    # by construction — the tools fail when the target exists) and
    # desktop_file_transfer with destination_existed is False (a
    # fresh creation) keep their existence checks below.
    checks: list[Postcondition] = []
    # No reader-None branches here: suggest_postconditions returns []
    # before dispatch when the reader is None, so a None reader only
    # reaches this function through a direct call — and then both
    # describes below return None and no check is suggested
    # (fail-closed, same as the early return).
    # F1 (Codex round 12): the destination's type comes from the
    # result's trusted `destination_is_dir`, fixed at effect time
    # by the tool — NOT from a bind-time stat. A directory replaced
    # by a regular file after a successful move/copy would
    # otherwise adapt the criterion to itself: file_exists (and,
    # for a move, a passing file_absent(source)) would certify
    # DONE without the transferred directory; symmetrically a file
    # replaced by a directory would become dir_exists. A missing
    # type fact fails closed (Q13): the binder cannot know the
    # kind, so it drops the candidate rather than guessing from
    # mutable state. _describe_safely is still consulted, but only
    # as the credential-ban gate: a path the reader cannot
    # describe suppresses the check (F1, round 5) — its TYPE
    # verdict is discarded, so a substituted object can no longer
    # steer the kind.
    destination_is_dir = result.data.get("destination_is_dir")
    if not isinstance(destination_is_dir, bool):
        _record_dropped(
            dropped,
            f"{tool_name} to {destination}: the tool did not report the "
            "destination type, so the check kind cannot be chosen",
            kind=PostconditionKind.FILE_CONTENT_MATCHES,
            identity=destination,
        )
        return []
    if _describe_safely(reader, destination) is None:
        # F1 (Codex round 5): the reader cannot describe the
        # destination — the check would be INCONCLUSIVE, and a
        # known-INCONCLUSIVE check is never suggested (Q13). For a
        # move/rename the file_absent(source) below would still be
        # added, and on its own it can give the step full DONE
        # without the destination ever being checked: a rename to
        # credentials.json is allowed by the workspace tool, but the
        # reader keeps the credential-file ban, so the destination
        # is suppressed while the source's absence passes. Drop the
        # whole move candidate instead: an unverifiable effect is
        # UNVERIFIED, never DONE on the source's absence alone.
        # Option (b) from the finding — keep a deliberately
        # non-passing destination check — is rejected: it would
        # reintroduce a known-INCONCLUSIVE suggestion, which this
        # module forbids, and the verdict would hinge on an
        # evaluation the binder already knows cannot run. A copy
        # already suggests nothing here (it has no source check),
        # so move/rename now match it.
        return []
    # A directory destination: file_exists is regular-file-only
    # and would FAIL a good move — suggest dir_exists instead
    # (F2, Codex round 2). file_absent(source) alone proves
    # nothing about the destination.
    dest_kind = (
        PostconditionKind.DIR_EXISTS if destination_is_dir else PostconditionKind.FILE_EXISTS
    )
    params: DirExistsParams | FileExistsParams = (
        DirExistsParams(path=destination)
        if dest_kind is PostconditionKind.DIR_EXISTS
        else FileExistsParams(path=destination)
    )
    checks.append(
        Postcondition(
            kind=dest_kind,
            params=params,
            source=f"suggested:{tool_name}",
        ).with_revision()
    )
    if operation in {"move", "rename"}:
        source_described = _describe_safely(reader, source)
        if source_described is None:
            # F1 (Codex round 7): the mirror of the round-5
            # destination case — the reader cannot describe the
            # source (a credential name inside the workspace,
            # banned by Desktop security), so file_absent(source)
            # is skipped, but the destination check already
            # appended above would then certify the move on its
            # own: a move from credentials.json, followed by
            # recreating credentials.json, leaves the source
            # present again while the single
            # file_exists(destination) passes — DONE for a move
            # whose source was never checked. Drop the whole
            # candidate instead: an unverifiable effect is
            # UNVERIFIED, never DONE on the destination alone.
            # A copy has no source check, so it is unaffected.
            return []
        checks.append(
            Postcondition(
                kind=PostconditionKind.FILE_ABSENT,
                params=FileAbsentParams(path=source),
                source=f"suggested:{tool_name}",
            ).with_revision()
        )
    return checks


def _suggest_delete(
    *,
    tool_name: str,
    args: dict[str, JSONValue],
    result: ToolResult,
    reader: PostconditionReader | None,
    dropped: list[str] | None = None,
) -> list[Postcondition]:
    path = _path_from(result, args, "path")
    if path is None:
        _record_dropped(
            dropped,
            f"{tool_name}: the result carries no usable path, so no check can describe the effect",
        )
        return []
    if _describe_safely(reader, path) is None and not _path_outside_reader_workspace(reader, path):
        # F4 (Codex round 7): the same describe-gate as
        # write/patch (F1, round 6) and transfer (F1, round 5) —
        # the reader cannot describe the path (a credential name,
        # banned by Desktop security regardless of whether the file
        # exists), so file_absent would evaluate INCONCLUSIVE even
        # after a successful delete, and the typed check would
        # override a passed canonical verifier and leave a correct
        # plan/Auto run UNVERIFIED. Drop the candidate instead
        # (Q13). Exception, same as write/patch: a path outside
        # the reader's own workspace keeps its check — the
        # INCONCLUSIVE evaluation is the containment signal for a
        # foreign effect.
        return []
    return [
        Postcondition(
            kind=PostconditionKind.FILE_ABSENT,
            params=FileAbsentParams(path=path),
            source=f"suggested:{tool_name}",
        ).with_revision()
    ]


def _suggest_launch(
    *,
    args: dict[str, JSONValue],
    result: ToolResult,
    reader: PostconditionReader | None,
    dropped: list[str] | None = None,
) -> list[Postcondition]:
    operation = _normalized_operation(args.get("operation")) or _normalized_operation(
        result.data.get("operation")
    )
    if operation != "launch":
        return []
    pid_raw = result.data.get("pid")
    if isinstance(pid_raw, bool) or not isinstance(pid_raw, int) or pid_raw <= 0:
        _record_dropped(
            dropped,
            "desktop_process launch: the result carries no usable pid, "
            "so the process cannot be identified",
        )
        return []
    # F4 (Codex round 3): the bound identity is the result's ORIGINAL
    # create_time, not the live one. If the launched process exited
    # and its pid was reused before the loop ended, the live
    # create_time belongs to a different process — binding it would
    # verify that process and bypass the verifier's pid-reuse guard.
    # No original create_time (or a non-number) means no identity to
    # check against: fail closed, no suggestion (Q13).
    original_create_time = result.data.get("create_time")
    if isinstance(original_create_time, bool) or not isinstance(original_create_time, (int, float)):
        _record_dropped(
            dropped,
            f"desktop_process launch (pid {pid_raw}): the result carries "
            "no original create_time, so the process identity cannot "
            "be bound",
            kind=PostconditionKind.PROCESS_RUNNING,
            identity=f"pid:{pid_raw}",
        )
        return []
    if reader is None:
        return []
    check = Postcondition(
        kind=PostconditionKind.PROCESS_RUNNING,
        params=ProcessRunningParams(pid=pid_raw, create_time=float(original_create_time)),
        source="suggested:desktop_process",
    ).with_revision()
    try:
        alive, live_create_time = reader.os_process_running(pid_raw)
    except (PermissionError, OSError):
        # Cannot tell whether the process is alive: the fresh
        # evaluation would be INCONCLUSIVE too, so no suggestion
        # (Q13). The probe below gates only this unreadable case.
        # F1 (Codex round 13): the drop is REPORTED — an unreadable
        # launch is an unverified effect, not an absent check.
        _record_dropped(
            dropped,
            f"desktop_process launch (pid {pid_raw}): the process "
            "liveness probe is unreadable, so no check can tell "
            "whether it is running",
            kind=PostconditionKind.PROCESS_RUNNING,
            identity=f"pid:{pid_raw}",
        )
        return []
    if not alive or live_create_time is None:
        # F1 (Codex round 11): the process finished before binding
        # — keep the check with the ORIGINAL create_time instead of
        # dropping the candidate. The launch result carries
        # verified=True, so without a typed check the Desktop
        # observations pass and the run publishes DONE for a process
        # that is no longer running (and hides pid reuse the same
        # way). A fresh evaluation of this check gives FAILED
        # (pid_dead), which is the honest verdict.
        return [check]
    if abs(live_create_time - float(original_create_time)) > PROCESS_CREATE_TIME_TOLERANCE_S:
        # F1 (Codex round 11): live pid, different process (pid
        # reuse) — the original is gone, same fix. A fresh
        # evaluation of the check with the original create_time
        # gives FAILED (stale-pid create_time mismatch), so keeping
        # it can never verify the replacement process.
        return [check]
    return [check]


def _suggest_systemd(
    *, args: dict[str, JSONValue], result: ToolResult, dropped: list[str] | None = None
) -> list[Postcondition]:
    data = result.data if isinstance(result.data, dict) else {}
    # Sweep (Codex round 10): the operation comes from the args
    # first (normalized like the handler) with the result as a
    # backstop — the handler reports the normalized operation it
    # ran.
    operation = _normalized_operation(args.get("operation")) or _normalized_operation(
        data.get("operation")
    )
    if operation not in {"start", "stop", "restart"}:
        return []
    # Sweep (Codex round 12): the unit comes from the RESULT first
    # — the handler reports the stripped unit it actually ran
    # (DesktopSystemdTool._status) — then the call args. A
    # successful result implies the handler ran: with no unit in
    # the args, the old rule dropped the whole candidate and left
    # the run UNVERIFIED. The handler strips the unit
    # (_optional_string) — " app.service " IS app.service.
    unit = _str_arg(data.get("unit")) or _str_arg(args.get("unit"))
    unit = unit.strip() if unit is not None else None
    if not unit or UNIT_RE.fullmatch(unit) is None:
        _record_dropped(
            dropped,
            f"desktop_systemd {operation}: the result carries no usable "
            "unit, so the service cannot be identified",
        )
        return []
    # F1 (Codex round 10): scope comes from the RESULT first — the
    # handler reports the scope it actually used — then the call
    # args, then the handler's own default ("system"). A successful
    # result implies the handler ran: with no scope anywhere it ran
    # as system (DesktopSystemdTool: `_optional_string(...) or
    # "system"`), so defaulting describes what happened, it does
    # not guess. The old rule (scope must be explicit) left a
    # successful system operation without typed proof and the run
    # UNVERIFIED.
    scope = data.get("scope")
    if scope not in {"user", "system"}:
        scope = args.get("scope")
    if scope not in {"user", "system"}:
        scope = "system"
    # F2 (Codex round 6): the expected state is derived from the
    # ACTUAL state the tool result reports — the same principle as
    # the launch create_time (F4, round 3): bind what's in the
    # result, not a hardcoded guess. The production tool accepts
    # both "inactive" and "failed" after a stop
    # (tools/desktop_system_tools.py::_systemd_expected) and returns
    # ok, but the binder used to declare only "inactive" — a stop
    # ending in "failed" then read back as typed FAILED and
    # overrode the passed Desktop observation, so a correct stop
    # showed as UNVERIFIED. A result without a usable ActiveState
    # suggests nothing (fail closed): the tool always reports it,
    # so a missing value means a non-production result shape.
    actual = data.get("active_state")
    accepted = {"active"} if operation in {"start", "restart"} else {"inactive", "failed"}
    if not isinstance(actual, str) or actual not in accepted:
        _record_dropped(
            dropped,
            f"desktop_systemd {operation} {unit}: the result reports no "
            "usable active_state, so the service state cannot be checked",
            kind=PostconditionKind.SERVICE_STATE,
            identity=f"{scope}:{unit}",
        )
        return []
    return [
        Postcondition(
            kind=PostconditionKind.SERVICE_STATE,
            params=ServiceStateParams(unit=unit, scope=scope, expected_active_state=actual),
            source="suggested:desktop_systemd",
        ).with_revision()
    ]


def suggest_postconditions(
    *,
    tool_name: str,
    args: dict[str, JSONValue],
    result: ToolResult,
    get_capability: GetCapability | None = None,
    reader: PostconditionReader | None = None,
    dropped: list[str] | None = None,
) -> list[Postcondition]:
    """Derive candidate checks from one successful state-changing call.

    Returns ``[]`` unless ``result.ok`` and the ``(tool, operation)``
    is in the derivation table. Every returned postcondition is bound
    via ``with_revision()``. ``desktop_browser`` returns ``[]`` here:
    a click/submit declaration is an *expected* condition, collected
    by the binder from the call args (see :func:`_browser_expected`).
    With ``reader=None`` returns ``[]`` as well: no reader can
    evaluate any suggestion, so suggesting one would only ever
    evaluate BLOCKED and veto a run the caller never asked to verify
    (Q13 — never suggest a check known to be un-evaluable).
    """
    if not result.ok:
        return []
    if get_capability is not None and get_capability(tool_name) == "read":
        return []
    if reader is None:
        # No reader can evaluate any suggestion: every suggested
        # check reads real state (file/process/service), so with no
        # reader it could only ever evaluate BLOCKED — and a BLOCKED
        # typed check vetoes a run the caller never asked to verify
        # (regression caught by
        # tests/ui_api/test_desktop_mode.py::test_desktop_chat_approval_resumes_same_pipeline:
        # the UI desktop path runs without a reader, and the
        # suggested file_absent turned a verified delete into
        # UNVERIFIED). Expected conditions are unaffected — the
        # caller asked for those explicitly, and T01 evaluates them
        # BLOCKED with no reader. This is also Q13: never suggest a
        # check known to be un-evaluable.
        return []
    if tool_name in {"workspace_write", "workspace_create", "desktop_file_write"}:
        return _suggest_file_write(
            tool_name=tool_name, args=args, result=result, reader=reader, dropped=dropped
        )
    if tool_name == "workspace_patch":
        return _suggest_patch(args=args, result=result, reader=reader, dropped=dropped)
    if tool_name in {"workspace_rename", "workspace_move", "desktop_file_transfer"}:
        return _suggest_transfer(
            tool_name=tool_name, args=args, result=result, reader=reader, dropped=dropped
        )
    if tool_name in {"workspace_delete", "desktop_file_delete"}:
        return _suggest_delete(
            tool_name=tool_name, args=args, result=result, reader=reader, dropped=dropped
        )
    if tool_name == "desktop_process":
        return _suggest_launch(args=args, result=result, reader=reader, dropped=dropped)
    if tool_name == "desktop_systemd":
        return _suggest_systemd(args=args, result=result, dropped=dropped)
    return []


def _browser_expected(args: dict[str, JSONValue]) -> Postcondition | None:
    """The ``browser_state`` declaration as an expected condition.

    Declared before the effect (E02-T10 contract B), validated
    fail-closed by :func:`browser_state_params_from_declaration`;
    a malformed declaration is not a check at all.
    """
    declaration = args.get("browser_state")
    if not isinstance(declaration, dict):
        return None
    params = browser_state_params_from_declaration(declaration)
    if params is None:
        return None
    return Postcondition(
        kind=PostconditionKind.BROWSER_STATE,
        params=params,
        source="expected:browser_state",
    ).with_revision()


def _subject_key(postcondition: Postcondition) -> tuple[str, str]:
    return (postcondition.kind.value, check_identity(postcondition))


def _dropped_subject(
    record: str,
) -> tuple[PostconditionKind | None, str | None, int | None]:
    """(kind, identity, ordinal) of a dropped record, or Nones.

    F1 (Codex round 14): only :class:`_DroppedEffect` records carry
    a subject — a plain string (a direct binder call, a hand-built
    list) has none and is never evicted: fail closed, round-13
    behaviour.
    """
    kind = getattr(record, "kind", None)
    identity = getattr(record, "identity", None)
    ordinal = getattr(record, "ordinal", None)
    return (
        kind if isinstance(kind, PostconditionKind) else None,
        identity if isinstance(identity, str) else None,
        ordinal if isinstance(ordinal, int) else None,
    )


# File-state kinds that describe one path's state. A later effect on
# the same path evicts an earlier SUGGESTED check whose kind
# contradicts the new one (F4, Codex): e.g. a rename /a -> /b then
# /b -> /c must not leave both file_exists:/b and file_absent:/b
# bound — one of them fails in the final state by construction.
# Compatible pairs survive: file_exists + file_content_matches on
# one path are two views of the same state, not a contradiction.
# The map itself is shared with validation
# (core.postconditions.FILE_STATE_CONTRADICTIONS): the binder evicts
# with it, validators reject a contradictory EXPECTED bar with it —
# one truth, no drift.
_FILE_STATE_CONTRADICTIONS = FILE_STATE_CONTRADICTIONS


def _bind(
    *,
    expected: Sequence[Postcondition],
    browser_expected: Sequence[Postcondition],
    suggested: Sequence[Postcondition],
    replaced: Sequence[tuple[int, str, bool]] = (),
    dropped: Sequence[str] = (),
) -> StepPostconditionBinding:
    """Expected wins per subject; suggested fills undeclared subjects.

    Suggested conditions keep the LAST per subject (final-state
    semantics): a repeated effect on the same subject — a file
    rewritten, a service restarted — binds the check for the state
    the last call produced. A duplicate EXPECTED subject is a broken
    bar, not first-wins: the validators reject it, and the binder
    raises instead of silently keeping the first (F2, Codex round
    5 — a bar that claims two checks but evaluates one). A
    contradictory declared bar is rejected at validation, so it
    never reaches the binder; browser-declared conditions keep
    first-wins (two identical browser declarations are one check).

    Per-path eviction (F4): a later SUGGESTED file-state check
    evicts an earlier SUGGESTED check on the same path whose kind
    contradicts it — write-then-delete binds only file_absent, a
    rename chain keeps only the final states. A suggestion that
    contradicts an EXPECTED file-state check on the same path is
    dropped instead: expected wins per PATH for file state, not
    just per subject. Every eviction/drop is recorded in
    ``superseded`` with a note, never silently lost.

    Path-prefix eviction (F3, Codex round 6): the same rule extends
    across the path boundary for file_absent-vs-positive pairs
    only — a later file_absent on a parent evicts the positive
    suggested states of its descendants (deleting ``dir`` removes
    ``dir/a.txt``), and a later positive check on a descendant
    evicts an earlier file_absent on an ancestor (recreating
    ``dir/a.txt`` after deleting ``dir``). The comparison is
    separator-boundary aware (``dir2`` is not under ``dir``).

    Overwrite-transfer replacement (F1, Codex round 11, reworked
    round 12): a ``desktop_file_transfer`` whose trusted
    ``destination_existed`` fact is True replaces the destination
    wholesale but suggests no check of its own — the destination
    pre-existed, so existence alone is vacuous. (A fresh overwrite
    destination suggests its own existence check, which evicts
    stale checks via ``evict_transfer_replaced`` instead.) The
    transfer still arrives as a ``replaced`` event (see
    :func:`_collect_calls`): stale suggested checks on the replaced
    destination — and, for a directory, its subtree — are evicted
    exactly as the transfer's own existence check used to evict
    them, and a file_absent on the destination is evicted by the
    contradiction rule. The replacement only ever hits EARLIER
    suggestions (by ordinal): a later effect on the same path
    describes the final state and survives. Expected checks are
    never touched.

    Per-step limit (F2, Codex round 4): the EXPECTED bar is capped
    at ``MAX_EXPECTED_POSTCONDITIONS_PER_STEP`` here too, so a plan
    that bypassed every validator (or a direct run with a
    caller-passed bar) cannot make ``verify_postconditions``
    evaluate hundreds of checks sequentially. Suggested checks are
    NOT capped — they come from the binder itself, at most 2 per
    tool call, already bounded.
    """
    # F2 (Codex round 4): defense-in-depth cap on the declared bar.
    if len(expected) > MAX_EXPECTED_POSTCONDITIONS_PER_STEP:
        raise ValueError(
            f"expected_postconditions превышает лимит "
            f"{MAX_EXPECTED_POSTCONDITIONS_PER_STEP} проверок на шаг "
            f"(получено {len(expected)})."
        )
    # F1 (Codex round 14): dropped records carry their subject
    # and ordinal (see _DroppedEffect), so a later effect on the same
    # subject evicts them — the same final-state rule suggestions
    # already get. `live_dropped` is the working list; the public
    # type stays tuple[str, ...] (a _DroppedEffect IS a str).
    live_dropped: list[str] = list(dropped)
    # Dedupe by subject, keeping the latest: a repeated effect on one
    # subject leaves one dropped record (the latest), same as the
    # suggested rule keeps the last check per subject. Records with
    # no subject or no ordinal (a direct binder call, a hand-built
    # list) are never deduped — fail closed, round-13 behaviour.
    latest_by_key: dict[tuple[str, str], int] = {}
    deduped: list[str] = []
    for record in live_dropped:
        kind, identity, record_ordinal = _dropped_subject(record)
        if kind is None or identity is None or record_ordinal is None:
            deduped.append(record)
            continue
        key = (kind.value, identity)
        if key in latest_by_key:
            deduped[latest_by_key[key]] = record
        else:
            latest_by_key[key] = len(deduped)
            deduped.append(record)
    live_dropped = deduped
    bound: list[Postcondition | None] = []
    covering: dict[tuple[str, str], Postcondition] = {}
    for pc in expected:
        key = _subject_key(pc)
        if key in covering:
            # F2 (Codex round 5): a duplicate expected subject is a
            # broken bar — the validators reject it, and
            # _normalize_expected_paths re-checks after path
            # normalization. The binder never silently keeps the
            # first and loses the second: a bar that claims two
            # checks but evaluates one.
            raise ValueError(
                "expected_postconditions содержит повторяющийся subject: "
                f"{pc.kind.value}:{check_identity(pc)}."
            )
        covering[key] = pc
        bound.append(pc)
    for pc in browser_expected:
        key = _subject_key(pc)
        if key not in covering:
            covering[key] = pc
            bound.append(pc)
    superseded: list[Postcondition] = []
    notes: list[str] = []
    suggested_positions: dict[tuple[str, str], int] = {}

    def evict_transfer_replaced(pc: Postcondition) -> None:
        """Evict stale suggested checks replaced by a transfer.

        F1 (Codex round 10): a desktop_file_transfer replaces the
        destination wholesale, but the binder suggests only
        existence for it — and existence is compatible with
        content (a write suggests both), so the contradiction
        machinery never fires and a stale suggested
        file_content_matches on that path fails the final state by
        construction. Evict it; the transfer's own existence check
        is what remains (the effect's content is unverified, not
        wrongly certified). For a directory destination the whole
        subtree was replaced, so every suggested file-state check
        on the destination or strictly under it goes. Only
        desktop_file_transfer can do this: workspace_rename /
        workspace_move fail when the destination exists, so a
        successful move to an existing path is impossible — and a
        transfer to a fresh path evicts nothing, there is nothing
        stale on it. Expected checks are never touched: a declared
        bar the run did not meet fails the run by design. Binding
        the new destination content instead is not feasible: for a
        move the source is gone at bind time, and reading the
        destination and checking it against itself would be
        vacuous.
        """
        if pc.kind not in {PostconditionKind.FILE_EXISTS, PostconditionKind.DIR_EXISTS}:
            return
        if pc.source != "suggested:desktop_file_transfer":
            return
        dest = check_identity(pc)
        own_key = _subject_key(pc)
        for other_key in list(suggested_positions):
            if other_key == own_key:
                continue
            other = covering[other_key]
            if other.kind not in _FILE_PATH_KINDS:
                continue
            other_path = check_identity(other)
            same_path = os.path.normpath(other_path) == os.path.normpath(dest)
            if pc.kind is PostconditionKind.DIR_EXISTS:
                replaces = same_path or _is_descendant(other_path, dest)
            else:
                replaces = same_path and other.kind is PostconditionKind.FILE_CONTENT_MATCHES
            if replaces:
                index = suggested_positions.pop(other_key)
                del covering[other_key]
                superseded.append(other)
                notes.append(
                    "suggestion superseded by later suggestion: "
                    f"{check_name(other)} (replaced by {check_name(pc)})"
                )
                bound[index] = None

    def _evict_contradicted_by(pc: Postcondition) -> None:
        """Evict earlier suggested checks contradicted by ``pc``.

        The same rule the loop below applies when a new suggestion
        arrives: a later file-state check evicts an earlier
        suggested check on a conflicting path. Also used for
        overwrite-transfer replacements, which suggest no check of
        their own (F1, Codex round 11) but still replace the
        destination wholesale.
        """
        if pc.kind not in _FILE_STATE_CONTRADICTIONS:
            return
        path = check_identity(pc)
        for other_key in list(suggested_positions):
            other = covering[other_key]
            if other.kind in _FILE_STATE_CONTRADICTIONS[pc.kind] and (
                file_state_paths_conflict(
                    new_kind=pc.kind,
                    new_path=path,
                    old_kind=other.kind,
                    old_path=check_identity(other),
                )
            ):
                index = suggested_positions.pop(other_key)
                del covering[other_key]
                superseded.append(other)
                notes.append(
                    "suggestion superseded by later suggestion: "
                    f"{check_name(other)} (contradicted by {check_name(pc)})"
                )
                bound[index] = None

    def _evict_dropped_by_check(pc: Postcondition, *, ordinal: int | None) -> None:
        """Evict dropped records a later check supersedes or contradicts.

        F1 (Codex round 14): the same final-state rule suggestions
        get, applied to dropped records — a later check on the same
        subject (same kind + identity) or a file-state check
        contradicting the dropped record's subject evicts it: the
        later effect describes the final state, and the dropped
        effect is gone (a delete's file_absent) or verified by the
        new check (a later write's file_content_matches). ``ordinal``
        is the check's position in the suggested list: only records
        stamped at or before it count — a dropping call contributes
        no suggestions, so a check at the record's own ordinal is
        already a later call. ``None`` (expected checks) evicts
        regardless of ordinal: the declared bar is evaluated on the
        final state, whenever the effect happened.
        """
        key = _subject_key(pc)
        for record in list(live_dropped):
            kind, identity, record_ordinal = _dropped_subject(record)
            if kind is None or identity is None or record_ordinal is None:
                continue
            if ordinal is not None and record_ordinal > ordinal:
                continue
            same_key = (kind.value, identity) == key
            contradicts = kind in _FILE_STATE_CONTRADICTIONS.get(
                pc.kind, frozenset()
            ) and file_state_paths_conflict(
                new_kind=pc.kind,
                new_path=check_identity(pc),
                old_kind=kind,
                old_path=identity,
            )
            if not (same_key or contradicts):
                continue
            live_dropped.remove(record)
            notes.append(
                f"dropped effect superseded by later check: {record} (evicted by {check_name(pc)})"
            )

    def _apply_replacement(destination: str, is_dir: bool, ordinal: int | None = None) -> None:
        """Evict stale suggested checks replaced by an overwrite-transfer.

        F1 (Codex round 11): the transfer suggests no check of its
        own, but it still replaces the destination wholesale, so the
        round-10 eviction must still run — a stale suggested content
        check on the replaced path would otherwise fail the final
        state by construction, and a file_absent on the destination
        would fail a run that correctly replaced it. The synthetic
        existence check below is never bound: it only drives the
        same evictions the transfer's own suggestion used to drive.
        """
        synthetic = Postcondition(
            kind=PostconditionKind.DIR_EXISTS if is_dir else PostconditionKind.FILE_EXISTS,
            params=(
                DirExistsParams(path=destination) if is_dir else FileExistsParams(path=destination)
            ),
            source="suggested:desktop_file_transfer",
        ).with_revision()
        evict_transfer_replaced(synthetic)
        _evict_contradicted_by(synthetic)
        # Same-key supersede, the step the transfer's own suggestion
        # used to perform via the loop's same-key rule: the earlier
        # existence check on this exact subject describes the state
        # the write/transfer created, which the overwrite just
        # replaced wholesale. Without a later check to supersede
        # it, it would survive and certify the destination by
        # existence alone — the vacuous pass F1 forbids. The
        # synthetic itself is never bound: only the eviction runs.
        # An identical earlier check (an earlier transfer's own
        # existence check on the same path) is kept, exactly as the
        # loop keeps a duplicate suggestion.
        synthetic_key = _subject_key(synthetic)
        if synthetic_key in suggested_positions:
            index = suggested_positions[synthetic_key]
            old = covering[synthetic_key]
            assert bound[index] is not None  # a suggested position is never a hole
            if synthetic != old:
                del suggested_positions[synthetic_key]
                del covering[synthetic_key]
                superseded.append(old)
                notes.append(
                    "suggestion superseded by later suggestion: "
                    f"{check_name(old)} (replaced by {check_name(synthetic)})"
                )
                bound[index] = None
        # F1 (Codex round 14): the same wholesale replacement evicts
        # earlier dropped records on the destination — their effects
        # are gone, replaced by the transfer. The transfer-replaced
        # rule mirrors evict_transfer_replaced above: a file
        # destination evicts a dropped content check on the same
        # path, a directory destination evicts every dropped
        # file-state record on it or strictly under it. Only records
        # stamped strictly before this event count: the transfer's
        # own dropped record carries the event's own ordinal, and
        # its content is the current unverified state, not a stale
        # one.
        for record in list(live_dropped):
            kind, identity, record_ordinal = _dropped_subject(record)
            if kind is None or identity is None or record_ordinal is None:
                continue
            if ordinal is not None and record_ordinal >= ordinal:
                continue
            if kind not in _FILE_PATH_KINDS:
                continue
            same_path = os.path.normpath(identity) == os.path.normpath(destination)
            if is_dir:
                replaces = same_path or _is_descendant(identity, destination)
            else:
                replaces = same_path and kind is PostconditionKind.FILE_CONTENT_MATCHES
            if not replaces:
                continue
            live_dropped.remove(record)
            notes.append(
                "dropped effect superseded by replacement: "
                f"{record} (destination replaced by desktop_file_transfer)"
            )

    # F1 (Codex round 14): an expected check verifies the final
    # state fresh — it evicts a dropped record on the same subject
    # (or a contradicting file-state pair) before the suggested loop
    # runs. The declared bar decides the verdict: if it passes, the
    # dropped effect is verified by the bar; if it fails, the run
    # fails anyway. The ordinal does not gate it — the bar is
    # evaluated on the final state, whenever the effect happened.
    for pc in expected:
        _evict_dropped_by_check(pc, ordinal=None)

    pending: list[tuple[int, str, bool]] = sorted(replaced, key=lambda item: item[0])
    for index, pc in enumerate(suggested):
        while pending and pending[0][0] <= index:
            event_ordinal, dest, is_dir = pending.pop(0)
            _apply_replacement(dest, is_dir, event_ordinal)
        key = _subject_key(pc)
        if key in covering and key not in suggested_positions:
            superseded.append(pc)
            notes.append(
                "suggestion superseded by expected: "
                f"{check_name(pc)} (expected {check_name(covering[key])})"
            )
        elif key in suggested_positions:
            _evict_dropped_by_check(pc, ordinal=index)
            index = suggested_positions[key]
            old = bound[index]
            assert old is not None  # a suggested position is never a hole
            if pc == old:
                continue
            superseded.append(old)
            notes.append(
                "suggestion superseded by later suggestion: "
                f"{check_name(old)} ({old.params!r} -> {pc.params!r})"
            )
            bound[index] = pc
            covering[key] = pc
            evict_transfer_replaced(pc)
        else:
            if pc.kind in _FILE_STATE_CONTRADICTIONS:
                path = check_identity(pc)
                expected_block = next(
                    (
                        other
                        for other_key, other in covering.items()
                        if other_key not in suggested_positions
                        and other.kind in _FILE_STATE_CONTRADICTIONS[pc.kind]
                        and file_state_paths_conflict(
                            new_kind=pc.kind,
                            new_path=path,
                            old_kind=other.kind,
                            old_path=check_identity(other),
                        )
                    ),
                    None,
                )
                if expected_block is not None:
                    superseded.append(pc)
                    notes.append(
                        "suggestion superseded by expected: "
                        f"{check_name(pc)} (expected {check_name(expected_block)})"
                    )
                    continue
                _evict_contradicted_by(pc)
            evict_transfer_replaced(pc)
            _evict_dropped_by_check(pc, ordinal=index)
            suggested_positions[key] = len(bound)
            covering[key] = pc
            bound.append(pc)
    while pending:
        event_ordinal, dest, is_dir = pending.pop(0)
        _apply_replacement(dest, is_dir, event_ordinal)
    return StepPostconditionBinding(
        bound=tuple(pc for pc in bound if pc is not None),
        superseded=tuple(superseded),
        notes=tuple(notes),
        dropped=tuple(live_dropped),
    )


def _collect_calls(
    loop_result: AgentToolLoopResult,
    *,
    get_capability: GetCapability | None,
    reader: PostconditionReader | None,
) -> tuple[list[Postcondition], list[Postcondition], list[tuple[int, str, bool]], list[str]]:
    """Suggestions + browser-declared expectations from one loop result.

    Reads ``loop_result.tool_calls`` only — never model text, never a
    tool's ``verified`` flag.

    Also returns the overwrite-transfer replacements: ``(ordinal,
    destination, is_dir)`` per successful ``desktop_file_transfer``
    whose trusted ``destination_existed`` fact is True — a REAL
    replacement — where ``ordinal`` counts the suggestions
    collected before the transfer. Such a transfer suggests no
    check of its own (F1, Codex round 11 — existence alone is
    vacuous for a pre-existing destination), but it still replaces
    the destination wholesale, so :func:`_bind` must still evict
    the stale suggested checks on it. The event fires on the
    trusted fact, not on the overwrite flag (F1, round 12): the
    flag is only a permission, and a fresh overwrite destination
    suggests its own existence check, which drives eviction via
    ``evict_transfer_replaced`` instead.
    """
    suggested: list[Postcondition] = []
    browser_expected: list[Postcondition] = []
    replaced: list[tuple[int, str, bool]] = []
    dropped: list[str] = []
    for executed in loop_result.tool_calls:
        call = executed.call
        args = call.arguments if isinstance(call.arguments, dict) else {}
        # F1 (Codex round 12): the replacement event fires on the
        # trusted `destination_existed` fact in the result, fixed
        # at effect time — NOT on the overwrite flag, which is only
        # a permission. A fresh overwrite destination suggests its
        # own existence check, which drives eviction via
        # evict_transfer_replaced instead; the event is needed only
        # for a real replacement, which suggests nothing.
        if (
            call.name == "desktop_file_transfer"
            and executed.result.ok
            and executed.result.data.get("destination_existed") is True
        ):
            destination = _path_from(executed.result, args, "destination")
            if destination is not None:
                # The replacement's type comes from the trusted
                # `destination_is_dir` in the result when present;
                # the bind-time describe is only a fallback for
                # hand-built results without the fact — the event
                # evicts earlier suggestions on a path the transfer
                # just rewrote, so the fallback cannot certify
                # anything.
                destination_is_dir = executed.result.data.get("destination_is_dir")
                if isinstance(destination_is_dir, bool):
                    is_dir = destination_is_dir
                else:
                    described = _describe_safely(reader, destination)
                    is_dir = described == (True, False)
                replaced.append((len(suggested), destination, is_dir))
        suggested_before = len(suggested)
        dropped_before = len(dropped)
        suggested.extend(
            suggest_postconditions(
                tool_name=call.name,
                args=args,
                result=executed.result,
                get_capability=get_capability,
                reader=reader,
                dropped=dropped,
            )
        )
        # F1 (Codex round 14): stamp the ordinal on every record this
        # call dropped — the position its suggestions would have
        # taken (a dropping call contributes none, so a check at this
        # same position already comes from a later call). The suggest
        # functions do not know it; only this loop sees the running
        # suggestion count.
        for record in dropped[dropped_before:]:
            if isinstance(record, _DroppedEffect) and record.ordinal is None:
                record.ordinal = suggested_before
        if call.name == "desktop_browser" and executed.result.ok:
            operation = args.get("operation")
            if operation in {"click", "submit"}:
                expected = _browser_expected(args)
                if expected is not None:
                    browser_expected.append(expected)
    return suggested, browser_expected, replaced, dropped


# File-path kinds whose ``path`` param may be declared relative.
_FILE_PATH_KINDS = frozenset(
    {
        PostconditionKind.FILE_EXISTS,
        PostconditionKind.FILE_CONTENT_MATCHES,
        PostconditionKind.FILE_ABSENT,
        PostconditionKind.DIR_EXISTS,
    }
)


def _normalize_expected_paths(
    expected: Sequence[Postcondition], *, reader: PostconditionReader | None
) -> list[Postcondition]:
    """Resolve bare relative file paths in expected checks (F1, Codex round 2).

    A workspace step declares its bar with the same relative path
    the tool call used (``x.txt``). The tool resolves it against the
    managed workspace; the reader resolves it against the home
    directory — so an unnormalized expected check reads ``~/x.txt``
    and a correct step fails the bar. The binder normalizes relative
    paths against the reader's workspace root (the step's managed
    workspace, exposed by the scoped reader); absolute and explicit
    ``~/`` paths are left alone — the declarer said where to look.
    A relative path with no workspace root on the reader is a broken
    bar: binding raises instead of silently checking the home
    directory. Normalization happens here, in the trusted bind
    layer — never in ``submit_plan`` (Q9: the model never declares
    its own criteria, and it never re-bases them either).

    Re-validation after normalization (F2, Codex round 5): a
    relative alias (``x.txt``) and an absolute spelling
    (``<workspace>/x.txt``) of one file collide only after the join,
    so the pre-normalization validators — which see two different
    identities — pass them. The normalized bar is re-checked for
    duplicate subjects and contradictory file states here, fail
    closed: without it ``_bind`` would silently drop the second
    same-kind entry (DONE without checking part of the approved
    bar) or keep mutually exclusive kinds (a step that can never
    become DONE). This is the authoritative check — the workspace
    root is known only at bind time (the edit-time surfaces have
    no root, and an edit-time root could be narrowed later), so
    they cannot normalize; ``compile_plan_to_task_packet``
    re-checks early against the session root, and this layer
    backstops it. An explicit ``~/`` spelling against an absolute
    spelling of the same file is still not caught: the normalizer
    leaves ``~/`` alone by design.
    """
    normalized: list[Postcondition] = []
    for pc in expected:
        if pc.kind not in _FILE_PATH_KINDS:
            normalized.append(pc)
            continue
        params = pc.params
        if not isinstance(
            params,
            (FileExistsParams, FileContentMatchesParams, FileAbsentParams, DirExistsParams),
        ):
            # _FILE_PATH_KINDS gates on kind, so the params type
            # always matches; this is a guard, not a reachable branch.
            raise ValueError(f"expected {pc.kind.value} check has no file path")
        path = params.path
        if os.path.isabs(path) or path == "~" or path.startswith("~/"):
            normalized.append(pc)
            continue
        root = getattr(reader, "workspace_root", None)
        if root is None:
            raise ValueError(
                f"relative expected path {path!r} has no workspace root to resolve against"
            )
        joined = normalize_expected_file_path(path, workspace_root=str(root))
        normalized.append(replace(pc, params=replace(params, path=joined)).with_revision())
    validate_expected_bar_after_normalization(normalized)
    return normalized


def _bind_step_detailed(
    *,
    step: dict[str, JSONValue],
    loop_result: AgentToolLoopResult,
    get_capability: GetCapability | None,
    reader: PostconditionReader | None,
) -> StepPostconditionBinding:
    raw = step.get("expected_postconditions")
    expected: list[Postcondition] = []
    if raw is not None:
        if not isinstance(raw, list):
            raise ValueError("expected_postconditions must be a list")
        for entry in raw:
            # Fail-closed: a malformed entry is a broken acceptance
            # bar, never a silently dropped one. Plans that passed
            # validate_approved_plan cannot reach this (it parses the
            # same field first).
            expected.append(Postcondition.from_json(entry).with_revision())
    expected = _normalize_expected_paths(expected, reader=reader)
    suggested, browser_expected, replaced, dropped = _collect_calls(
        loop_result, get_capability=get_capability, reader=reader
    )
    return _bind(
        expected=expected,
        browser_expected=browser_expected,
        suggested=suggested,
        replaced=replaced,
        dropped=dropped,
    )


def bind_step_postconditions(
    *,
    step: dict[str, JSONValue],
    loop_result: AgentToolLoopResult,
    get_capability: GetCapability | None = None,
    reader: PostconditionReader | None = None,
) -> list[Postcondition]:
    """Expected (from the step) + suggested (from the step's calls).

    Precedence (§2.4): expected wins per subject; suggested fills
    subjects the step did not declare. Returns ``[]`` when the step
    has neither.
    """
    binding = _bind_step_detailed(
        step=step, loop_result=loop_result, get_capability=get_capability, reader=reader
    )
    return list(binding.bound)


def bind_run_postconditions(
    *,
    expected: Sequence[Postcondition] | None = None,
    loop_result: AgentToolLoopResult,
    get_capability: GetCapability | None = None,
    reader: PostconditionReader | None = None,
) -> list[Postcondition]:
    """Expected (caller-passed, trusted server code) + suggestions.

    The direct-run twin of :func:`bind_step_postconditions`: the
    caller-passed conditions are the acceptance bar (Q9 — the model
    never declares them for its own direct run); suggestions fill the
    undeclared subjects. Re-binds every condition (idempotent for
    already-bound ones).
    """
    return list(
        bind_run_postconditions_detailed(
            expected=expected,
            loop_result=loop_result,
            get_capability=get_capability,
            reader=reader,
        ).bound
    )


def bind_run_postconditions_detailed(
    *,
    expected: Sequence[Postcondition] | None = None,
    loop_result: AgentToolLoopResult,
    get_capability: GetCapability | None = None,
    reader: PostconditionReader | None = None,
) -> StepPostconditionBinding:
    """The full run binding: bound checks plus dropped effects.

    The direct-run twin of :func:`_bind_step_detailed`. Runners use
    this (not :func:`bind_run_postconditions`) so a dropped effect
    reaches them as ``binding.dropped`` and becomes an explicit
    UNKNOWN typed result instead of an empty suggestion list (F1,
    Codex round 13).
    """
    bound_expected = (
        _normalize_expected_paths([pc.with_revision() for pc in expected], reader=reader)
        if expected
        else []
    )
    suggested, browser_expected, replaced, dropped = _collect_calls(
        loop_result, get_capability=get_capability, reader=reader
    )
    return _bind(
        expected=bound_expected,
        browser_expected=browser_expected,
        suggested=suggested,
        replaced=replaced,
        dropped=dropped,
    )


class _StepVerificationHook:
    """The ``StepVerificationHook`` (E05-T01 seam) for plan steps.

    Binds the step's postconditions, evaluates them through
    ``VerifierRuntime.verify_postconditions``, returns the typed
    ``Verification`` — or ``None`` when the step has no checks
    (legacy UNVERIFIED behaviour kept). A step whose effect the
    binder dropped (F1, Codex round 13) returns an explicit UNKNOWN
    verification instead of ``None``: the absence of proof is a
    verdict, not an absence of checks. ``last_binding_notes``
    carries the superseded-suggestion record for the step result
    text; the executor reads it after the call.

    One hook instance serves the whole plan run, so it also owns the
    run's verification time budget (F2, Codex round 7): cumulative
    verification time is tracked across steps, and once
    ``PLAN_VERIFICATION_TIME_BUDGET_SECONDS`` is spent, further
    steps evaluate UNKNOWN instead of running more checks — a
    50-step plan with a ``custom_command`` per step can no longer
    occupy the runner for ~25 hours. A single in-flight check still
    runs to its own timeout (up to 1800 s); the budget is checked
    between checks. (F1, Codex round 14) the spent seconds survive
    a resume: the checkpoint carries them
    (``PlanLoopCheckpoint.verification_seconds_spent``) and the
    resumed hook is built with them — the budget is cumulative
    across the whole plan run, not per resume segment. The restored
    value is SPENT seconds, not remaining: the check compares spent
    against the budget, so restoring spent keeps the comparison
    absolute.
    """

    def __init__(
        self,
        *,
        reader: PostconditionReader | None,
        get_capability: GetCapability | None = None,
        verification_time_budget_seconds: float = PLAN_VERIFICATION_TIME_BUDGET_SECONDS,
        verification_seconds_spent: float = 0.0,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        self._reader = reader
        self._get_capability = get_capability
        self._verifier = VerifierRuntime()
        self._last_notes: tuple[str, ...] = ()
        self._time_budget_seconds = verification_time_budget_seconds
        self._verification_seconds = verification_seconds_spent
        self._cancelled = cancelled

    @property
    def last_binding_notes(self) -> tuple[str, ...]:
        return self._last_notes

    @property
    def captured_criterion_sha256(self) -> str | None:
        """Trusted criterion hash fixed at run start (F2, round 3).

        Delegated from the reader: the hash of the workspace
        Makefile as read before the loop, or the pin a resume
        checkpoint carried over. ``None`` when no criterion was
        pinned — a ``custom_command`` then stays UNKNOWN, never
        executes an unpinned Makefile. The runner reads this into
        the resume checkpoint, so the hash survives a pause.
        """
        return getattr(self._reader, "captured_criterion_sha256", None)

    @property
    def criterion_rejected(self) -> bool:
        """True when the run-start criterion read rejected the Makefile."""
        return bool(getattr(self._reader, "criterion_rejected", False))

    @property
    def verification_seconds_spent(self) -> float:
        """Seconds this hook (plus its resumed predecessors) spent verifying.

        F1 (Codex round 14): the runner reads this into the resume
        checkpoint, so the budget survives a pause — same pattern as
        ``captured_criterion_sha256`` (round 3). ``0.0`` for a fresh
        hook; plain-function hooks (T01) carry no budget.
        """
        return self._verification_seconds

    def __call__(
        self, step: dict[str, JSONValue], loop_result: AgentToolLoopResult
    ) -> Verification | None:
        binding = _bind_step_detailed(
            step=step,
            loop_result=loop_result,
            get_capability=self._get_capability,
            reader=self._reader,
        )
        self._last_notes = binding.notes + tuple(
            f"unverified effect: {reason}" for reason in binding.dropped
        )
        dropped_verification = (
            unverified_effects_verification(binding.dropped) if binding.dropped else None
        )
        if not binding.bound:
            # F1 (Codex round 13): the binder dropped an effect it
            # cannot check — an explicit UNKNOWN verification, never
            # None. None means "no checks apply"; here an effect DID
            # happen and its proof is missing, so the verdict must
            # carry the reason instead of leaving the step with no
            # verification at all. (Plan stays safe either way —
            # plan_execute maps None + state-changing to UNKNOWN —
            # but the evidence must be visible, not lost.)
            return dropped_verification
        if self._verification_seconds >= self._time_budget_seconds:
            # F2 (Codex round 7): the plan-run verification time
            # budget is exhausted — the remaining steps' typed
            # checks evaluate UNKNOWN (fail-closed: the plan can
            # no longer become DONE), never skipped silently. The
            # checks are still listed, with the budget reason, so
            # the step result shows WHY nothing was verified.
            now = time.monotonic()
            budget_verification = verification_from_evaluations(
                [
                    PostconditionEvaluation(
                        postcondition=pc,
                        outcome=CheckOutcome.INCONCLUSIVE,
                        detail=(
                            "typed verification skipped: the plan-run "
                            "verification time budget is exhausted"
                        ),
                        checker="",
                        checked_at=now,
                        evidence={"reason": "verification_budget_exceeded"},
                    )
                    for pc in binding.bound
                ]
            )
            if dropped_verification is not None:
                combined = combine_verifications([budget_verification, dropped_verification])
                return combined if combined is not None else budget_verification
            return budget_verification
        started = time.monotonic()
        verification = self._verifier.verify_postconditions(
            binding.bound,
            self._reader,
            browser_facts=collect_browser_state_facts(
                [executed.result for executed in loop_result.tool_calls]
            ),
            cancelled=self._cancelled,
        )
        self._verification_seconds += time.monotonic() - started
        if dropped_verification is not None:
            # F1 (Codex round 13): the bound checks evaluated, but a
            # sibling effect has no proof — the UNKNOWN joins them
            # (FAILED wins, then UNKNOWN), so the step cannot become
            # DONE on the bound checks alone.
            combined = combine_verifications([verification, dropped_verification])
            return combined if combined is not None else verification
        return verification


def make_step_verification_hook(
    *,
    reader: PostconditionReader | None,
    get_capability: GetCapability | None = None,
    verification_time_budget_seconds: float = PLAN_VERIFICATION_TIME_BUDGET_SECONDS,
    verification_seconds_spent: float = 0.0,
    cancelled: Callable[[], bool] | None = None,
) -> Callable[[dict[str, JSONValue], AgentToolLoopResult], Verification | None]:
    """Build the plan-step hook: bind + evaluate, ``None`` when no checks.

    ``cancelled`` (F1, Codex round 8) is forwarded to the verifier,
    which checks it before each evaluation: once the run is
    cancelled, no new check starts. A check already running cannot
    be interrupted — the executor offers no mid-flight cancellation —
    so the plan executor must still re-check its token after this
    hook returns (it does — see ``_execute_remaining_steps``).

    ``verification_seconds_spent`` (F1, Codex round 14) restores the
    seconds a pre-pause hook already spent (from the resume
    checkpoint): the budget is cumulative across the whole plan run,
    not per resume segment. ``0.0`` for a fresh hook.
    """
    return _StepVerificationHook(
        reader=reader,
        get_capability=get_capability,
        verification_time_budget_seconds=verification_time_budget_seconds,
        verification_seconds_spent=verification_seconds_spent,
        cancelled=cancelled,
    )
