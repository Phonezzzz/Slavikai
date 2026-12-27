from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

from core.mwv.models import RunContext, TaskPacket, VerificationResult, VerificationStatus
from core.mwv.verifier import (
    MAX_OUTPUT_CHARS,
    TRUNCATION_SUFFIX,
    sandbox_verification_unavailable,
)
from core.postconditions import (
    CheckOutcome,
    Postcondition,
    PostconditionEvaluation,
    PostconditionReader,
    browser_state_params_from_declaration,
    evaluate_browser_state,
    evaluate_postcondition,
)
from core.run_outcome import Verification, verification_from_evaluations
from shared.models import JSONValue, ToolResult
from shared.sandbox_execution import SANDBOX_EXECUTION_MESSAGE, SandboxExecutionReason
from shared.workspace_binding import WorkspaceUnavailable
from tools.tool_registry import CallEffect, classify_call_from_specs

if TYPE_CHECKING:
    from core.workspace_python_execution import WorkspacePythonOutcome
    from shared.workspace_binding import WorkspaceBinding
    from tools.tool_registry import ToolRegistry


class CommandExecutorProtocol(Protocol):
    """Квалифицированный исполнитель canonical check на staged snapshot.

    Реализация — RootlessCommandExecutor; протокол держит VerifierRuntime
    независимым от rootless-механизма и тестируемым с fake executor.
    """

    def is_available(self) -> bool: ...

    def execute_command(
        self,
        binding: WorkspaceBinding,
        argv: list[str],
        *,
        timeout: float,
        criterion_sha256: str | None = None,
    ) -> WorkspacePythonOutcome: ...


_DEFAULT_TIMEOUT_SECONDS = 60 * 30
CANONICAL_CHECK_COMMAND: tuple[str, ...] = ("make", "-B", "-r", "-f", "Makefile", "check")
CANONICAL_CHECK_VERSION: Final[int] = 1
"""Version of the canonical check criterion.

Stored postcondition records pin this version alongside the criterion hash.
Bump it whenever CANONICAL_CHECK_COMMAND changes: a record pinned to an
older version refuses at read time instead of silently pairing its hash
with the new command.
"""

NON_REPO_VERIFIER_REQUIRED_ERROR = "verifier_command_required_for_non_repo_workspace"


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _desktop_observation_result(
    *,
    status: VerificationStatus,
    reason: str,
    duration_seconds: float,
) -> VerificationResult:
    passed = status == VerificationStatus.PASSED
    return VerificationResult(
        status=status,
        command=[],
        exit_code=0 if passed else 1,
        stdout=reason if passed else "",
        stderr="" if passed else reason,
        duration_seconds=duration_seconds,
        error=None if passed else reason,
        fail_type=None if passed else "desktop_observation",
        excerpt=reason,
        verifier_profile="desktop_observation",
    )


def canonical_check_command() -> list[str]:
    return list(CANONICAL_CHECK_COMMAND)


def has_canonical_repo_verifier(project_root: Path) -> bool:
    return (project_root / "Makefile").is_file() and (
        shutil.which(CANONICAL_CHECK_COMMAND[0]) is not None
    )


def has_canonical_check_definition(project_root: Path) -> bool:
    """Makefile в workspace — критерий проверки для штатного verifier-пути.

    В отличие от has_canonical_repo_verifier, host make не проверяется:
    исполнение идёт только внутри квалифицированного контейнера.
    """
    return (project_root / "Makefile").is_file()


def _browser_observation_confirms(args: dict[str, JSONValue], result: ToolResult) -> bool:
    """Семантическая observation браузера, пригодная как подтверждение.

    ``find`` с ``total=0`` — успешный поиск, который ничего не нашёл:
    он не подтверждает ничего (E02-T06, дыра acceptance). Подтверждает
    только find с total>=1; read/snapshot/wait подтверждают факт
    наблюдения страницы.
    """
    operation = args.get("operation")
    if operation == "find":
        total = result.data.get("total")
        return isinstance(total, int) and not isinstance(total, bool) and total >= 1
    return operation in {"read", "snapshot", "wait"}


def _browser_state_confirms(args: dict[str, JSONValue], result: ToolResult) -> bool:
    """E02-T10: объявленное ``browser_state`` подтверждено захватом tool.

    Tool — свидетель: внутри вызова ``click``/``submit`` он захватывает
    факты состояния сущности ``entity_id`` до и после действия и кладёт
    их в ``result.data["browser_state"]`` (для ``text`` — только факты
    точного сравнения с объявленным ожиданием, без сырых строк; для
    ``count`` — числа). Verifier — судья: подтверждение только при
    точном совпадении объявления и фактов и при доказанном изменении
    (``before`` не совпадал с ``expect.after``). Всё остальное —
    неподтверждено (UNVERIFIED в канонической деривации), не failure.
    """
    # E05-T01: the contract now lives in core.postconditions as the
    # typed browser_state checker; this function is the thin legacy
    # wrapper (same verdicts — the E02-T10 tests are the regression
    # proof). The declaration is parsed to typed params; a malformed
    # declaration or absent facts is "not confirmed".
    declaration = args.get("browser_state")
    if not isinstance(declaration, dict):
        return False
    params = browser_state_params_from_declaration(declaration)
    if params is None:
        return False
    facts = result.data.get("browser_state")
    if not isinstance(facts, dict):
        return False
    return evaluate_browser_state(params, [facts]).outcome is CheckOutcome.PASSED


def _is_confirmed_no_effect(result: ToolResult) -> bool:
    """Успешный вызов, который сам сообщает об отсутствии изменения (E05-T03).

    ``already_closed`` — state-факт tool, а не заявление об изменении: целевое
    состояние (браузер не запущен) держалось до вызова и после него. Такой
    вызов подтверждает отсутствие эффекта и никогда не считается проверенным
    изменением (K-3: проверяется состояние, а не утверждение инструмента).
    ``changed`` важнее: явное изменение отменяет no-effect.
    """
    return result.data.get("already_closed") is True and result.data.get("changed") is not True


def _desktop_change_is_verified(
    name: str,
    args: dict[str, JSONValue],
    result: ToolResult,
    later: Sequence[tuple[str, dict[str, JSONValue], ToolResult]],
) -> bool:
    if _is_confirmed_no_effect(result):
        # Ничего не изменилось — подтверждать нечего (E05-T03).
        return False
    if result.data.get("verified") is True:
        return True
    verifications = [
        (verify_args, verify_result)
        for verify_name, verify_args, verify_result in later
        if verify_name == "desktop_verify" and verify_result.ok
    ]
    if name == "desktop_file_write":
        path = _result_string(result, "path")
        content = args.get("content")
        if path is None or not isinstance(content, str):
            return False
        if not content:
            return _has_path_check(verifications, path=path, check="path_exists")
        return any(
            verify_args.get("check") == "file_contains"
            and verify_result.data.get("path") == path
            and verify_args.get("expected") == content
            for verify_args, verify_result in verifications
        )
    if name == "desktop_file_transfer":
        destination = _result_string(result, "destination")
        source = _result_string(result, "source")
        operation = args.get("operation")
        if destination is None or not _has_path_check(
            verifications,
            path=destination,
            check="path_exists",
        ):
            return False
        if operation in {"move", "rename"}:
            return source is not None and _has_path_check(
                verifications,
                path=source,
                check="path_missing",
            )
        return True
    if name == "desktop_file_delete":
        path = _result_string(result, "path")
        return path is not None and _has_path_check(
            verifications,
            path=path,
            check="path_missing",
        )
    if name == "desktop_archive_extract":
        destination = _result_string(result, "destination")
        return destination is not None and _has_path_check(
            verifications,
            path=destination,
            check="path_exists",
        )
    if name in {"desktop_launch", "desktop_process"}:
        pid = result.data.get("pid")
        return isinstance(pid, int) and any(
            verify_args.get("check") == "process_running" and verify_args.get("pid") == pid
            for verify_args, _ in verifications
        )
    if name == "desktop_browser":
        if args.get("operation") == "start":
            # A browser session has no page_id at start. Observe a real page
            # in the same live session, before any operation that could
            # replace/close that session. A bare successful start is not proof.
            for later_name, later_args, later_result in later:
                if later_name != "desktop_browser":
                    continue
                operation = later_args.get("operation")
                if operation in ("close", "start", "login_handoff"):
                    break
                observed_page = later_result.data.get("page_id")
                if (
                    later_result.ok
                    and isinstance(observed_page, str)
                    and bool(observed_page)
                    and (
                        _browser_observation_confirms(later_args, later_result)
                        or (
                            operation in ("open", "new_tab", "navigate")
                            and later_result.data.get("verified") is True
                        )
                    )
                ):
                    return True
            return False
        page_id = result.data.get("page_id")
        if not isinstance(page_id, str):
            return False
        return any(
            later_name == "desktop_browser"
            and later_result.ok
            and _browser_observation_confirms(later_args, later_result)
            and later_result.data.get("page_id") == page_id
            for later_name, later_args, later_result in later
        )
    if name == "desktop_gui":
        observations = {"windows", "active_window", "observe", "screenshot"}
        return any(
            later_name == "desktop_gui"
            and later_result.ok
            and later_args.get("operation") in observations
            for later_name, later_args, later_result in later
        )
    return bool(verifications)


def classify_desktop_call(
    name: str,
    args: dict[str, JSONValue],
    *,
    registry: ToolRegistry | None = None,
) -> CallEffect:
    """Three-way effect classification of one tool call (E05-T03).

    The tool registry is the authority: a registered tool is classified
    from its descriptor, a tool absent from this registry instance from
    its spec (TOOL_METADATA carries the same data). Only a call proven
    read-only classifies as read-only; an unknown tool, an unknown
    operation, or a non-string operation is unknown and must fail closed
    at the call site — it is never treated as read-only.
    """
    if registry is not None:
        return registry.classify_call(name, args)
    return classify_call_from_specs(name, args)


def _desktop_call_may_change_state(
    name: str,
    args: dict[str, JSONValue],
    *,
    registry: ToolRegistry | None = None,
) -> bool:
    """True unless the call is proven read-only (fail-closed).

    Unknown classifications count as possibly state-changing: the
    callers of this predicate (canonical derivation, last-change
    bookkeeping) must never let an unclassified call reach a read-only
    outcome.
    """
    return classify_desktop_call(name, args, registry=registry) != "read_only"


def desktop_last_state_change_succeeded(
    calls: Sequence[tuple[str, dict[str, JSONValue], ToolResult]],
    *,
    registry: ToolRegistry | None = None,
) -> bool:
    """Последнее state-changing действие завершилось успешно.

    Критерий канонической деривации desktop-run (E02-T06): исчерпание
    final_gate нормализуется в UNVERIFIED только когда работа реально
    выполнена, но не подтверждена. Если последнее state-changing
    действие вернуло ошибку и не исправлено последующим успешным
    действием, выполнение завершилось отказом — исходная ошибка и
    FAILED сохраняются. Ошибка, исправленная последующими успешными
    действиями, run не проваливает. Неизвестный вызов считается
    возможным изменением состояния (fail-closed), а не отсутствием
    эффекта.
    """
    change_attempts = [
        result
        for name, args, result in calls
        if _desktop_call_may_change_state(name, args, registry=registry)
    ]
    return bool(change_attempts) and change_attempts[-1].ok


def _has_path_check(
    verifications: Sequence[tuple[dict[str, JSONValue], ToolResult]],
    *,
    path: str,
    check: str,
) -> bool:
    return any(
        verify_args.get("check") == check and verify_result.data.get("path") == path
        for verify_args, verify_result in verifications
    )


def _result_string(result: ToolResult, key: str) -> str | None:
    value = result.data.get(key)
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class VerifierRuntime:
    project_root: Path = field(default_factory=_default_project_root)
    # Штатный исполнитель canonical check. None — поведение без исполнителя:
    # run() возвращает sandbox_verification_unavailable, как раньше.
    executor: CommandExecutorProtocol | None = None
    binding: WorkspaceBinding | None = None
    # Хэш доверенного критерия (Makefile), зафиксированный до loop.
    # None — критерий не задан; executor его не сверяет.
    criterion_sha256: str | None = None
    # Реестр инструментов для трёхсторонней классификации вызовов
    # (E05-T03). None — классифицировать по tool specs (TOOL_METADATA):
    # те же данные, что реестр материализует при регистрации.
    registry: ToolRegistry | None = None

    def classify_call(self, name: str, args: dict[str, JSONValue]) -> CallEffect:
        """Classify one tool call against this runtime's registry (E05-T03)."""
        return classify_desktop_call(name, args, registry=self.registry)

    def verify_desktop_observations(
        self,
        calls: Sequence[tuple[str, dict[str, JSONValue], ToolResult]],
    ) -> VerificationResult | None:
        """Verify desktop observations against later re-observation.

        ``None`` means the channel does not apply: no state-changing
        call ran, so there is nothing to verify (E05-T03 Q1 variant A —
        the same semantics as ``verify_browser_postconditions`` when no
        browser call changes state). A read-only run must not receive
        PASSED from a channel that checked nothing.
        """
        start = time.monotonic()
        if not calls:
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason="desktop_no_observable_tool_action",
                duration_seconds=time.monotonic() - start,
            )
        unknown = [
            (name, args) for name, args, _ in calls if self.classify_call(name, args) == "unknown"
        ]
        if unknown:
            # An unclassified call is not proven read-only: the channel
            # cannot return None for it (DOT [FINDING] P1, E05-T03).
            # Fail closed instead of letting an unknown effect reach
            # full DONE without verification.
            name, args = unknown[0]
            operation = args.get("operation")
            detail = f":{operation}" if isinstance(operation, str) else ""
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason=f"desktop_unknown_tool_effect:{name}{detail}",
                duration_seconds=time.monotonic() - start,
            )
        change_attempts = [
            (index, name, args, result)
            for index, (name, args, result) in enumerate(calls)
            if self.classify_call(name, args) == "state_changing"
        ]
        successful_changes = [
            (index, name, args, result)
            for index, name, args, result in change_attempts
            if result.ok
        ]
        effective_attempts = [
            (index, name, args, result)
            for index, name, args, result in change_attempts
            if not (result.ok and _is_confirmed_no_effect(result))
        ]
        if effective_attempts and not effective_attempts[-1][3].ok:
            # Последнее state-changing действие упало и не исправлено
            # последующим успешным: успешный setup не скрывает отказ
            # выполнения (дефект E02-T08, фаза 3). Подтверждённый no-effect
            # («уже закрыто») ничего не исправляет, поэтому не скрывает
            # более ранний отказ (E05-T03).
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason=effective_attempts[-1][3].error or "desktop_state_change_failed",
                duration_seconds=time.monotonic() - start,
            )
        # A browser research path can navigate successfully and still fail
        # to read the requested information. Do not let setup verification
        # hide the final failed content observation. This is intentionally
        # limited to navigation/observation-only browser runs: a failed
        # optional read after a separately verified mutation is different.
        if all(
            name == "desktop_browser"
            and args.get("operation")
            in (
                "start",
                "open",
                "new_tab",
                "navigate",
                "read",
                "snapshot",
                "find",
                "wait",
                "tabs",
                "switch_tab",
                "close",
                "close_tab",
            )
            for name, args, _ in calls
        ):
            content_attempts = [
                result for _, args, result in calls if args.get("operation") in ("read", "snapshot")
            ]
            if content_attempts and not content_attempts[-1].ok:
                return _desktop_observation_result(
                    status=VerificationStatus.FAILED,
                    reason=content_attempts[-1].error or "browser_content_observation_failed",
                    duration_seconds=time.monotonic() - start,
                )
        if successful_changes:
            effective_changes = [
                (index, name, args, result)
                for index, name, args, result in successful_changes
                if not _is_confirmed_no_effect(result)
            ]
            for index, name, args, result in effective_changes:
                later = calls[index + 1 :]
                if not _desktop_change_is_verified(name, args, result, later):
                    return _desktop_observation_result(
                        status=VerificationStatus.FAILED,
                        reason=f"desktop_result_verification_required:{name}",
                        duration_seconds=time.monotonic() - start,
                    )
            if not effective_changes:
                # Только подтверждённые no-effect вызовы («уже закрыто»):
                # эффекта не было, проверять нечего — канал неприменим
                # вместо PASSED (E05-T03).
                return None
            return _desktop_observation_result(
                status=VerificationStatus.PASSED,
                reason=f"Verified {len(calls)} Desktop tool observation(s).",
                duration_seconds=time.monotonic() - start,
            )
        if change_attempts or not any(result.ok for _, _, result in calls):
            last_error = next(
                (result.error for _, _, result in reversed(calls) if result.error),
                "desktop_no_successful_observation",
            )
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason=last_error,
                duration_seconds=time.monotonic() - start,
            )
        # No state-changing call ran, so there is nothing to verify:
        # the channel does not apply instead of reporting PASSED for
        # an effect nobody checked (E05-T03).
        return None

    def verify_browser_postconditions(
        self,
        calls: Sequence[tuple[str, dict[str, JSONValue], ToolResult]],
    ) -> VerificationResult | None:
        """Каноническая проверка browser postconditions (E02-T06, семантика B).

        Отвечает на вопрос канонического outcome — «подтверждено ли
        целевое состояние», а не на вопрос desktop gate «была ли
        re-observation перед финишем» (это ``verify_desktop_observations``;
        семантика desktop-пути для изменяющих вызовов не меняется).

        Правила (решение владельца 2026-11-22):
        - self-verified операции (``verified=True`` в результате tool:
          navigate/input/select/download/close_tab/close — read-back
          значения, файл на диске, final_url) подтверждены самим tool.
        - ``click``/``submit`` без self-verification НЕ подтверждаются
          фактом повторной observation: snapshot/read доказывают факт
          наблюдения, find — факт наличия элемента, но не достижение
          целевого состояния конкретного действия.
        - ``click``/``submit`` с объявленным ``browser_state`` (E02-T10,
          контракт B): tool внутри того же вызова захватывает факты
          состояния сущности ``entity_id`` до и после действия;
          подтверждение — только по ``_browser_state_confirms``
          (точное совпадение объявления и фактов + доказанное
          изменение). Tool не ставит ``verified=True`` для
          click/submit; без объявления или без захвата click/submit
          остаются неподтверждёнными (FAILED -> UNVERIFIED в
          канонической деривации).
        - setup-операции без self-verification (open/new_tab пустой
          вкладки) подтверждаются последующей observation той же
          страницы — как в desktop-семантике.
        - упавшее последнее state-changing действие (не исправлено
          последующим успешным) — FAILED с исходной ошибкой: успешный
          setup не подтверждает целевое состояние вместо упавшего
          действия (дефект E02-T08, фаза 3).
        - нет state-changing browser-вызовов -> ``None``: browser
          postcondition неприменим и не блокирует DONE.
        """
        start = time.monotonic()
        unknown = [
            (name, args)
            for name, args, _ in calls
            if name == "desktop_browser" and self.classify_call(name, args) == "unknown"
        ]
        if unknown:
            # Same fail-closed rule as the desktop channel: an
            # unclassified browser call is not proven read-only, so the
            # channel must not return None for it.
            name, args = unknown[0]
            operation = args.get("operation")
            detail = f":{operation}" if isinstance(operation, str) else ""
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason=f"desktop_unknown_tool_effect:{name}{detail}",
                duration_seconds=time.monotonic() - start,
            )
        change_attempts = [
            (index, args, result)
            for index, (name, args, result) in enumerate(calls)
            if name == "desktop_browser" and self.classify_call(name, args) == "state_changing"
        ]
        if not change_attempts:
            return None
        successful_changes = [
            (index, args, result) for index, args, result in change_attempts if result.ok
        ]
        if not successful_changes:
            last_error = next(
                (result.error for _, _, result in reversed(change_attempts) if result.error),
                "browser_no_successful_change",
            )
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason=last_error,
                duration_seconds=time.monotonic() - start,
            )
        effective_attempts = [
            (index, args, result)
            for index, args, result in change_attempts
            if not (result.ok and _is_confirmed_no_effect(result))
        ]
        if effective_attempts and not effective_attempts[-1][2].ok:
            # Подтверждённый no-effect не исправляет более ранний отказ.
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason=effective_attempts[-1][2].error or "browser_state_change_failed",
                duration_seconds=time.monotonic() - start,
            )
        effective_changes = [
            (index, args, result)
            for index, args, result in successful_changes
            if not _is_confirmed_no_effect(result)
        ]
        if not effective_changes:
            # Все успешные изменения оказались подтверждённым no-effect
            # («уже закрыто»): изменять было нечего, поэтому канал
            # неприменим, а не PASSED (E05-T03).
            return None
        for index, args, result in effective_changes:
            if result.data.get("verified") is True:
                continue
            operation = args.get("operation")
            if operation in {"click", "submit"}:
                if _browser_state_confirms(args, result):
                    continue
                return _desktop_observation_result(
                    status=VerificationStatus.FAILED,
                    reason=f"browser_postcondition_unconfirmed:{operation}",
                    duration_seconds=time.monotonic() - start,
                )
            later = calls[index + 1 :]
            if _desktop_change_is_verified("desktop_browser", args, result, later):
                continue
            return _desktop_observation_result(
                status=VerificationStatus.FAILED,
                reason="browser_postcondition_unconfirmed:desktop_browser",
                duration_seconds=time.monotonic() - start,
            )
        return _desktop_observation_result(
            status=VerificationStatus.PASSED,
            reason=f"Verified {len(effective_changes)} browser postcondition(s).",
            duration_seconds=time.monotonic() - start,
        )

    def verify_postconditions(
        self,
        checks: Sequence[Postcondition],
        reader: PostconditionReader | None,
        *,
        browser_facts: Sequence[dict[str, JSONValue]] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Verification | None:
        """Evaluate typed postconditions against real state (E05-T01).

        Each check is evaluated by reading state through ``reader``
        (or the captured ``browser_facts`` for ``browser_state``);
        a tool's ``ok`` flag or ``verified`` field never counts. An
        empty check list yields ``None`` (the typed channel does not
        apply). The returned ``Verification`` is the typed channel
        for the N-channel combine — it never overrides the canonical
        verifier or the browser postcondition channel, it joins them.

        ``cancelled`` (F3, Codex round 7) is checked before each
        evaluation: once the run is cancelled, no new check starts —
        a ``custom_command`` started after the cancel would run up
        to 30 minutes and its result would be published anyway.
        Checks skipped this way are UNKNOWN, never passed or failed.
        A check already running cannot be interrupted — the executor
        offers no mid-flight cancellation — so the caller must still
        re-check its token after this returns (Auto does).
        """
        if not checks:
            return None
        now = time.monotonic()
        evaluations: list[PostconditionEvaluation] = []
        for check in checks:
            if cancelled is not None and cancelled():
                evaluations.append(
                    PostconditionEvaluation(
                        postcondition=check,
                        outcome=CheckOutcome.INCONCLUSIVE,
                        detail="typed verification cancelled before this check ran",
                        checker="",
                        checked_at=now,
                        evidence={"reason": "verification_cancelled"},
                    )
                )
                continue
            evaluations.append(
                evaluate_postcondition(check, reader, browser_facts=browser_facts, now=now)
            )
        return verification_from_evaluations(evaluations)

    def run(
        self, task: TaskPacket, context: RunContext, *, cancelled: Callable[[], bool] | None = None
    ) -> VerificationResult:
        start = time.monotonic()
        try:
            workspace_root = _resolve_workspace_root(context.workspace_root)
            command = _resolve_packet_command(task.verifier)
            timeout = _resolve_timeout(task.verifier)
            cwd = _resolve_cwd(task.verifier, workspace_root=workspace_root)
        except ValueError as exc:
            return VerificationResult(
                status=VerificationStatus.ERROR,
                command=[],
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=time.monotonic() - start,
                error=f"invalid_verifier_config: {exc}",
                fail_type="invalid_config",
                excerpt=str(exc),
                verifier_profile=(
                    "explicit"
                    if isinstance(task.verifier, dict) and task.verifier.get("command") is not None
                    else "fallback"
                ),
            )

        if cancelled is not None and cancelled():
            return VerificationResult(
                status=VerificationStatus.ERROR,
                command=command or [],
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=0.0,
                error="verifier_cancelled",
                fail_type="cancelled",
                verifier_profile="unavailable",
            )
        if self.executor is None:
            return sandbox_verification_unavailable(command or [])
        resolved_command = command if command is not None else list(CANONICAL_CHECK_COMMAND)
        if resolved_command != list(CANONICAL_CHECK_COMMAND):
            return VerificationResult(
                status=VerificationStatus.ERROR,
                command=resolved_command,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=time.monotonic() - start,
                error="invalid_verifier_config: verifier.command must be the canonical check.",
                fail_type="invalid_config",
                excerpt="verifier.command must be the canonical check",
                verifier_profile="explicit",
            )
        if cwd != workspace_root:
            return VerificationResult(
                status=VerificationStatus.ERROR,
                command=resolved_command,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=time.monotonic() - start,
                error="invalid_verifier_config: verifier.cwd must be the workspace root.",
                fail_type="invalid_config",
                excerpt="verifier.cwd must be the workspace root",
                verifier_profile="explicit",
            )
        if self.binding is None:
            return VerificationResult(
                status=VerificationStatus.ERROR,
                command=resolved_command,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=time.monotonic() - start,
                error="verifier_binding_required",
                fail_type="invalid_config",
                excerpt="verifier_binding_required",
                verifier_profile="unavailable",
            )
        try:
            outcome = self.executor.execute_command(
                self.binding,
                resolved_command,
                timeout=float(timeout),
                criterion_sha256=self.criterion_sha256,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            reason = (
                exc.reason_code
                if isinstance(exc, WorkspaceUnavailable)
                else "workspace_unavailable"
            )
            return VerificationResult(
                status=VerificationStatus.ERROR,
                command=resolved_command,
                exit_code=None,
                stdout="",
                stderr="",
                duration_seconds=time.monotonic() - start,
                error=reason,
                fail_type="execution_unavailable",
                excerpt=reason,
                verifier_profile="unavailable",
            )
        return _map_command_outcome(outcome, command=resolved_command, started=start)


def _truncate_command_text(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace")
    if len(text) > MAX_OUTPUT_CHARS:
        return text[:MAX_OUTPUT_CHARS] + TRUNCATION_SUFFIX
    return text


def _map_command_outcome(
    outcome: WorkspacePythonOutcome, *, command: list[str], started: float
) -> VerificationResult:
    """Исход изолированного make check → VerificationResult. Без фейкового PASSED.

    finished+0 → PASSED; finished+≠0 → FAILED; unavailable → ERROR зеркалом
    sandbox_verification_unavailable; unknown/conflict → ERROR, никогда FAILED.
    """
    duration = time.monotonic() - started
    stdout = _truncate_command_text(outcome.stdout)
    stderr = _truncate_command_text(outcome.stderr)
    excerpt = (stdout + stderr)[-500:]
    if outcome.state == "finished" and (
        outcome.cleanup_warning or outcome.retained_stage is not None
    ):
        # Settlement провалился после того, как проверка отработала:
        # exit code известен и сохраняется, но результат — ERROR, а не
        # тихий PASSED. Retained stage блокирует следующие запуски
        # principal и требует вмешательства оператора.
        return VerificationResult(
            status=VerificationStatus.ERROR,
            command=command,
            exit_code=outcome.exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            error="workspace_cleanup_failed",
            fail_type="settlement_failed",
            excerpt=excerpt,
            verifier_profile="canonical",
        )
    if outcome.state == "finished" and outcome.exit_code == 0:
        return VerificationResult(
            status=VerificationStatus.PASSED,
            command=command,
            exit_code=0,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            error=None,
            fail_type=None,
            excerpt=excerpt,
            verifier_profile="canonical",
        )
    if outcome.state == "finished":
        return VerificationResult(
            status=VerificationStatus.FAILED,
            command=command,
            exit_code=outcome.exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            error="canonical check failed",
            fail_type="check_failed",
            excerpt=excerpt,
            verifier_profile="canonical",
        )
    if outcome.state == "unavailable":
        return VerificationResult(
            status=VerificationStatus.ERROR,
            command=command,
            exit_code=None,
            stdout="",
            stderr=SANDBOX_EXECUTION_MESSAGE,
            duration_seconds=duration,
            error=SandboxExecutionReason.UNAVAILABLE.value,
            fail_type="execution_unavailable",
            excerpt=SANDBOX_EXECUTION_MESSAGE,
            verifier_profile="unavailable",
        )
    reason = outcome.reason_code or "workspace_unavailable"
    if outcome.reason_code == "verifier_criterion_changed":
        fail_type = "criterion_changed"
    elif outcome.state == "unknown":
        fail_type = "execution_unknown"
    else:
        fail_type = "execution_conflict"
    return VerificationResult(
        status=VerificationStatus.ERROR,
        command=command,
        exit_code=None,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=duration,
        error=reason,
        fail_type=fail_type,
        excerpt=excerpt,
        verifier_profile="canonical",
    )


def _resolve_packet_command(verifier: object) -> list[str] | None:
    if not isinstance(verifier, dict):
        return None
    command_raw = verifier.get("command")
    if command_raw is None:
        return None
    if isinstance(command_raw, str):
        stripped = command_raw.strip()
        if not stripped:
            return None
        parsed = shlex.split(stripped)
        if not parsed:
            raise ValueError("verifier.command пустой.")
        return parsed
    if isinstance(command_raw, list):
        command: list[str] = []
        for item in command_raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("verifier.command list должен содержать непустые строки.")
            command.append(item.strip())
        if not command:
            raise ValueError("verifier.command list пустой.")
        return command
    raise ValueError("verifier.command должен быть string или list[string].")


def _resolve_timeout(verifier: object) -> int:
    if not isinstance(verifier, dict):
        return _DEFAULT_TIMEOUT_SECONDS
    timeout_raw = verifier.get("timeout_seconds")
    if timeout_raw is None:
        return _DEFAULT_TIMEOUT_SECONDS
    if not isinstance(timeout_raw, int):
        raise ValueError("verifier.timeout_seconds должен быть int.")
    if timeout_raw <= 0:
        raise ValueError("verifier.timeout_seconds должен быть > 0.")
    return timeout_raw


def _resolve_workspace_root(workspace_root: str) -> Path:
    root = Path(workspace_root).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"workspace_root недоступен: {root}")
    return root


def _resolve_cwd(verifier: object, *, workspace_root: Path) -> Path:
    root = workspace_root
    if not isinstance(verifier, dict):
        return root
    cwd_raw = verifier.get("cwd")
    if cwd_raw is None:
        return root
    if not isinstance(cwd_raw, str) or not cwd_raw.strip():
        raise ValueError("verifier.cwd должен быть непустой строкой.")
    candidate_raw = Path(cwd_raw.strip()).expanduser()
    candidate = candidate_raw if candidate_raw.is_absolute() else (root / candidate_raw)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"verifier.cwd вне workspace_root: {resolved}") from exc
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"verifier.cwd недоступен: {resolved}")
    return resolved


def is_repo_workspace(root: Path) -> bool:
    """Marker корня repo/worktree без исполнения Git и repository config.

    Существующий критерий относится к самому workspace root, не его родителям.
    Положительный marker или неоднозначный Git env требуют repository verification.
    """
    ambiguous_git_context = any(
        name in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"} or name.startswith("GIT_CONFIG_")
        for name in os.environ
    )
    return ambiguous_git_context or (root.resolve() / ".git").exists()
