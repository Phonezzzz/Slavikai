from __future__ import annotations

import hashlib
import logging
import math
import os
import selectors
import subprocess
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from core.git_observation_command import git_mutation_command
from core.git_publication_guard import guard_git_publication, validate_git_snapshot
from core.managed_workspace import (
    ManagedWorkspace,
    WorkspaceLimits,
    WorkspaceSnapshot,
    WorkspaceStage,
    _snapshot_sha256,
)
from core.rootless_podman import (
    CANONICAL_CHECK_COMMAND,
    PreparedCommandContainer,
    PreparedContainer,
    PreparedProcessContainer,
    PreparedPythonContainer,
    QualifiedProcessProfile,
    RootlessPodmanProfile,
)
from core.rootless_staging import BoundedStage, RootlessStagePool
from shared.tool_capture import (
    RawProcessCapture,
    ToolCaptureContext,
    ToolCaptureFault,
    ToolCaptureReceipt,
    ToolOperation,
    WorkspacePublicationEvidence,
)
from shared.workspace_binding import (
    WorkspaceAdmissionUnconfirmed,
    WorkspaceBinding,
    WorkspaceConflict,
    WorkspaceCriterionChanged,
    WorkspaceFileBudgetExceeded,
    WorkspaceUnavailable,
)

logger = logging.getLogger(__name__)


class OwnerCommandCancelled(WorkspaceUnavailable):
    reason_code = "workspace_process_cancelled"


_OWNER_ABORT_REASONS = frozenset(
    {
        "workspace_process_cancelled",
        "workspace_process_timeout",
        "workspace_output_limit",
    }
)


@dataclass(frozen=True)
class WorkspacePythonOutcome:
    state: Literal["finished", "unavailable", "unknown", "conflict"]
    stdout: bytes
    stderr: bytes
    exit_code: int | None
    execution_started: bool | None
    reason_code: str | None
    publication: Literal["none", "published", "retained"]
    retained_stage: Path | None = None
    cleanup_warning: bool = False
    # Доверенная служебная привязка удержанного stage к контейнеру (DOT P2 на
    # #262): имя операции admission и подтверждённый engine идентификатор. Не
    # входит в model-facing ответ; нужна для сверки перед освобождением слота.
    container_id: str | None = None
    retained_operation: str | None = None
    capture_receipt: ToolCaptureReceipt | None = None
    changed_paths: frozenset[str] | None = None
    snapshot_sha256: str | None = None


@dataclass
class _CaptureAttempt:
    context: ToolCaptureContext
    script: str
    streams: RawProcessCapture = field(default_factory=RawProcessCapture)
    operation: ToolOperation | None = None
    observed_child_exit: int | None = None

    def begin(self) -> None:
        try:
            run = self.context.binding.run
            operation = self.context.binding.store.begin_tool_operation(
                run,
                model_call_id=self.context.model_call_id,
                request_path=self.script,
            )
        except Exception as exc:
            raise ToolCaptureFault("workspace_capture_intent_failed") from exc
        if not isinstance(operation, ToolOperation) or (
            operation.scope,
            operation.task_id,
            operation.task_revision,
            operation.task_run_id,
            operation.run_attempt_id,
            operation.run_version,
            operation.model_call_id,
            operation.request_path,
        ) != (
            run.scope,
            run.task_id,
            run.task_revision,
            run.task_run_id,
            run.attempt_id,
            run.version,
            self.context.model_call_id,
            self.script,
        ):
            raise ToolCaptureFault("workspace_capture_intent_invalid")
        self.operation = operation

    def finish(self, outcome: WorkspacePythonOutcome) -> WorkspacePythonOutcome:
        operation = self.operation
        if operation is None:
            if outcome.execution_started is not False:
                raise ToolCaptureFault("workspace_capture_intent_unavailable")
            return outcome
        observation = self.streams.observation(
            exit_code=self.observed_child_exit,
            timed_out=outcome.reason_code == "workspace_process_timeout",
            capture_error=(
                "output_limit"
                if outcome.reason_code == "workspace_output_limit"
                else "read_error"
                if outcome.reason_code == "workspace_transport_unknown"
                else "cleanup_incomplete"
                if outcome.reason_code == "workspace_settlement_unknown" or outcome.cleanup_warning
                else None
            ),
        )
        try:
            publication = (
                WorkspacePublicationEvidence(outcome.cleanup_warning, outcome.snapshot_sha256)
                if outcome.publication == "published"
                else None
            )
            result_id = self.context.binding.store.record_tool_observation(
                operation, observation, publication=publication
            )
        except Exception as exc:
            raise ToolCaptureFault("workspace_capture_store_failed", observation) from exc
        return replace(
            outcome, capture_receipt=ToolCaptureReceipt(operation, result_id, observation)
        )


def unavailable_python_execution() -> WorkspacePythonOutcome:
    return WorkspacePythonOutcome(
        "unavailable", b"", b"", None, False, "sandbox_execution_unavailable", "none"
    )


@dataclass(frozen=True)
class _AttachedCapture:
    stdout: bytes
    stderr: bytes
    returncode: int | None
    reason: str | None


def _collect(
    process: subprocess.Popen[bytes],
    *,
    timeout: float,
    limit: int,
    capture: RawProcessCapture | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> _AttachedCapture:
    output = bytearray()
    errors = bytearray()
    reason: str | None = None
    deadline = time.monotonic() + timeout
    try:
        if process.stdout is None or process.stderr is None:
            raise OSError("isolated process output pipes unavailable")
        buffers = {process.stdout.fileno(): output, process.stderr.fileno(): errors}
        streams: dict[int, Literal["stdout", "stderr"]] = {
            process.stdout.fileno(): "stdout",
            process.stderr.fileno(): "stderr",
        }
        with selectors.DefaultSelector() as selector:
            for fd in buffers:
                os.set_blocking(fd, False)
                selector.register(fd, selectors.EVENT_READ)
            while selector.get_map():
                if cancelled is not None and cancelled():
                    reason = "workspace_process_cancelled"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason = "workspace_process_timeout"
                    break
                for key, _ in selector.select(min(remaining, 0.05)):
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if capture is not None:
                        capture.feed(streams[key.fd], chunk)
                    if not chunk:
                        selector.unregister(key.fd)
                        continue
                    target = buffers[key.fd]
                    available = limit - len(target)
                    target.extend(chunk[:available])
                    if len(chunk) > available:
                        reason = "workspace_output_limit"
                        break
                if reason is not None:
                    break
        if reason is None:
            if cancelled is None:
                try:
                    process.wait(timeout=max(0.001, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    reason = "workspace_process_timeout"
            else:
                while process.poll() is None:
                    if cancelled():
                        reason = "workspace_process_cancelled"
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        reason = "workspace_process_timeout"
                        break
                    try:
                        process.wait(timeout=min(0.05, remaining))
                    except subprocess.TimeoutExpired:
                        pass
    except OSError:
        reason = "workspace_transport_unknown"
    finally:
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                reason = "workspace_transport_unknown"
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
    return _AttachedCapture(bytes(output), bytes(errors), process.returncode, reason)


@dataclass(frozen=True)
class _IsolatedRunner:
    """Один механизм изолированного запуска для Python- и command-путей.

    Различаются только admission (что допускается в staged snapshot),
    verify созданного контейнера и settlement: Python публикует результат
    обратно в workspace, command (verifier) — только наблюдает.
    """

    profile: RootlessPodmanProfile
    workspace: ManagedWorkspace
    limits: WorkspaceLimits
    max_output_bytes: int
    staging_pool: RootlessStagePool | None = None

    @property
    def environment_revision(self) -> str:
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            raise WorkspaceUnavailable("bounded staging environment unavailable")
        return pool.execution_revision

    def _release_unstarted_stage(self, bounded: BoundedStage) -> bool:
        """Освободить stage, в котором не запускалось ни одного процесса.

        E04-T03 §6: такой stage — копия среды, где ничего не происходило; его
        удержание занимает staging slot principal без механизма восстановления.
        Отказ может случиться и до ``begin_process`` (admission, verify
        контейнера), поэтому освобождение state-aware: ``fresh`` и ``running``
        без процесса урегулирует сам pool. Возвращает False, если освобождение
        не удалось — тогда вызывающий обязан сообщить retained, а не выдумывать
        «чисто».
        """
        try:
            pool = self.staging_pool
            if pool is None or pool.profile is not self.profile:
                return False
            pool.release_unstarted(bounded)
        except (OSError, WorkspaceUnavailable):
            logger.warning(
                "Staging slot release after an unstarted refusal did not complete for stage %s",
                bounded.stage.root,
                exc_info=True,
            )
            try:
                bounded.stage.mark_unknown()
            except WorkspaceUnavailable:
                pass
            return False
        return True

    def _record_retention(
        self,
        stage: WorkspaceStage,
        operation: str | None,
        container_id: str | None,
    ) -> None:
        """Единственная служебная запись удержания stage.

        Формат один для всех веток: stage, имя операции, известный ID контейнера
        (DOT FINDING на #263). ``None`` в identity означает, что контейнер уже
        удалён; слот при этом всё равно удержан, и без ссылки на stage его нельзя
        найти. Запись идёт только в служебный журнал, не в ответ модели.
        """
        logger.warning(
            "Retained workspace stage %s is bound to container %s (id=%s)",
            stage.root,
            operation,
            container_id,
        )

    def _execute_isolated(
        self,
        binding: WorkspaceBinding,
        *,
        timeout: float,
        capture: _CaptureAttempt | None,
        admit: Callable[[WorkspaceSnapshot, BoundedStage], PreparedContainer],
        publish: bool,
        validate: Callable[[WorkspaceSnapshot], None] | None = None,
        max_files_touched: int | None = None,
        already_touched: frozenset[str] = frozenset(),
        cancelled: Callable[[], bool] | None = None,
        output_guard: Callable[[WorkspaceSnapshot, WorkspaceSnapshot], None] | None = None,
        publish_on_success_only: bool = False,
    ) -> WorkspacePythonOutcome:
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("process timeout must be finite and positive")
        stage: WorkspaceStage | None = None
        bounded: BoundedStage | None = None
        try:
            if cancelled is not None and cancelled():
                raise OwnerCommandCancelled("Owner terminal command cancelled")
            snapshot = self.workspace.capture(binding, limits=self.limits)
            pool = self.staging_pool
            if pool is None or pool.profile is not self.profile:
                raise WorkspaceUnavailable("bounded staging environment unavailable")
            if binding.environment_revision != self.environment_revision:
                raise WorkspaceConflict("workspace staging environment binding changed")
            # Валидация — до pool.prepare: предзапусковой отказ не должен
            # занимать staging slot (иначе следующие запуски principal
            # блокируются retained stage без механизма восстановления).
            if validate is not None:
                validate(snapshot)
            if cancelled is not None and cancelled():
                raise OwnerCommandCancelled("Owner terminal command cancelled")
            bounded = pool.prepare(self.workspace, snapshot)
            stage = bounded.stage
            if cancelled is not None and cancelled():
                raise OwnerCommandCancelled("Owner terminal command cancelled")
            prepared = admit(snapshot, bounded)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            refusal_publication: Literal["none", "retained"] = "none"
            retained_stage: Path | None = None
            retained_operation: str | None = None
            retained_container: str | None = None
            if stage is not None and bounded is not None:
                if isinstance(exc, WorkspaceAdmissionUnconfirmed):
                    # E04-T03 §6: admission мог создать контейнер и не смог
                    # подтвердить его удаление — stage остаётся единственной
                    # связью с ним, поэтому он удерживается для review. Имя
                    # операции и подтверждённый ID сохраняются в записи: без
                    # них удержанный слот нечем сверить с engine.
                    try:
                        stage.mark_unknown()
                    except WorkspaceUnavailable:
                        pass
                    refusal_publication, retained_stage = "retained", stage.root
                    retained_operation = exc.operation
                    retained_container = exc.container_id
                    if retained_operation is not None or retained_container is not None:
                        self._record_retention(stage, retained_operation, retained_container)
                elif not self._release_unstarted_stage(bounded):
                    refusal_publication, retained_stage = "retained", stage.root
            return WorkspacePythonOutcome(
                "conflict" if isinstance(exc, WorkspaceConflict) else "unavailable",
                b"",
                b"",
                None,
                False,
                exc.reason_code
                if isinstance(exc, WorkspaceUnavailable)
                else "workspace_unavailable",
                refusal_publication,
                retained_stage,
                container_id=retained_container,
                retained_operation=retained_operation,
            )

        except Exception:
            # Предзапусковой контур — такая же внешняя граница, как публикация
            # после запуска: неожиданный сбой не должен уходить голым
            # исключением, оставляя занятый staging slot без записи. Если stage
            # уже выделен, освобождать его нельзя — неизвестно, успел ли
            # admission создать контейнер, — поэтому слот удерживается с
            # записью, а не выдаётся за «чистый» отказ.
            logger.exception("Unexpected isolated workspace pre-launch fault")
            unexpected_publication: Literal["none", "retained"] = "none"
            unexpected_stage: Path | None = None
            if stage is not None:
                unexpected_publication, unexpected_stage = "retained", stage.root
                try:
                    stage.mark_unknown()
                except WorkspaceUnavailable:
                    pass
                self._record_retention(stage, None, None)
            return WorkspacePythonOutcome(
                "unavailable",
                b"",
                b"",
                None,
                False,
                "workspace_transport_unknown",
                unexpected_publication,
                unexpected_stage,
            )

        attached = _AttachedCapture(b"", b"", None, "workspace_transport_unknown")
        fault: ToolCaptureFault | None = None
        child_exit: int | None = None
        reason: str | None = None
        start_attempted = False
        spawn_failed = False
        removed = False
        owner_stop_confirmed = False
        try:
            if self.workspace.capture(binding, limits=self.limits) != snapshot:
                raise WorkspaceConflict("workspace changed before process admission")
            if isinstance(prepared, PreparedPythonContainer):
                self.profile.verify_created(prepared)
            elif isinstance(prepared, PreparedCommandContainer):
                self.profile.verify_created_command(prepared)
            elif isinstance(prepared, PreparedProcessContainer):
                self.profile.verify_created_process(prepared)
            else:
                raise WorkspaceUnavailable("unsupported prepared container")
            stage.begin_process()
            pool.check_stage(bounded)
            self.profile.check_current()
            if capture is not None:
                capture.begin()
            if cancelled is not None and cancelled():
                raise OwnerCommandCancelled("Owner terminal command cancelled")
            start_attempted = True
            try:
                process = subprocess.Popen(
                    self.profile.argv() + ["start", "--attach", prepared.container_id],
                    env=self.profile.environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    close_fds=True,
                )
            except OSError as exc:
                # E04-T03 §6 spawn-fail: exec itself failed (engine binary
                # missing or unexecutable), so no process ever existed. That
                # is a definite refusal — reporting ``unknown`` here would
                # demand a review of an environment nothing ran in.
                spawn_failed = True
                raise WorkspaceUnavailable("isolated process spawn unavailable") from exc
            if cancelled is not None:
                attached = _collect(
                    process,
                    timeout=timeout,
                    limit=self.max_output_bytes,
                    cancelled=cancelled,
                )
            else:
                attached = _collect(
                    process,
                    timeout=timeout,
                    limit=self.max_output_bytes,
                    capture=capture.streams if capture is not None else None,
                )
            reason = attached.reason
            if reason is None and attached.returncode is not None:
                child_exit = self.profile.finished_exit(
                    prepared, cli_returncode=attached.returncode
                )
                if capture is not None:
                    capture.observed_child_exit = child_exit
            if child_exit is None and reason is None:
                reason = "workspace_transport_unknown"
        except ToolCaptureFault as exc:
            fault = exc
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            reason = (
                exc.reason_code
                if isinstance(exc, WorkspaceUnavailable)
                else "workspace_transport_unknown"
            )
        except Exception:
            logger.exception("Unexpected isolated workspace execution fault")
            reason = "workspace_transport_unknown"
        finally:
            if (
                cancelled is not None
                and reason in _OWNER_ABORT_REASONS
                and start_attempted
                and not spawn_failed
            ):
                try:
                    owner_stop_confirmed = self.profile.stop_owned(prepared)
                except Exception:
                    logger.exception("Owner terminal stop could not be confirmed")
            try:
                removed = self.profile.remove_owned(prepared)
            except Exception:
                logger.exception("Isolated workspace container settlement failed")
            # E04-T03 §6: a refusal that never ran a process — a failed spawn or
            # a pre-launch admission fault (verify/check_stage/check_current/
            # capture.begin) — leaves a staged snapshot of an environment
            # nothing ran in. It is released below instead of being marked
            # unknown: a retained allocation is exactly what the pre-prepare
            # validation above exists to avoid. That only holds once the
            # container removal is confirmed, otherwise the stage is the last
            # handle to a container that may still exist.
            # (Codex finding on 3bdf8663, P1.)
            release_unstarted = removed and (spawn_failed or not start_attempted)
            if (
                fault is None
                and not release_unstarted
                and (not removed or reason is not None or child_exit is None)
                and not (
                    cancelled is not None
                    and removed
                    and owner_stop_confirmed
                    and reason in _OWNER_ABORT_REASONS
                )
            ):
                self._record_retention(
                    stage,
                    None if removed else prepared.name,
                    None if removed else prepared.container_id,
                )
                try:
                    stage.mark_unknown()
                except WorkspaceUnavailable:
                    # Stage уже опубликован (сбой после публикации): помечать
                    # нечего, удержание записано выше. Settlement в finally не
                    # должен подменять классификацию сбоя — та же защита, что в
                    # ветке fault.
                    logger.warning(
                        "Workspace stage %s could not be marked unknown after publication",
                        stage.root,
                    )
        if fault is not None:
            # E04-T03 §6: исключение capture не описывается outcome, поэтому
            # stage никто не урегулирует, кроме этого места. Незапустившийся
            # stage освобождается (процесса не было, контейнер удалён), а
            # запущенный удерживается как started-unknown.
            if not (release_unstarted and self._release_unstarted_stage(bounded)):
                try:
                    stage.mark_unknown()
                except WorkspaceUnavailable:
                    pass
                self._record_retention(
                    stage,
                    None if removed else prepared.name,
                    None if removed else prepared.container_id,
                )
            raise fault
        if release_unstarted:
            # E04-T03 §6: the container is gone and no process ever ran, so
            # there is no environment for an operator to review. Retaining the
            # stage here blocked every later run of the principal
            # ('principal has active or retained staging',
            # core/rootless_staging.py:283) while the refusal named no way to
            # clear it.
            if self._release_unstarted_stage(bounded):
                reason_code = (
                    "sandbox_execution_unavailable"
                    if spawn_failed
                    else (reason or "workspace_unavailable")
                )
                return WorkspacePythonOutcome(
                    "conflict" if reason_code == "workspace_conflict" else "unavailable",
                    b"",
                    b"",
                    None,
                    False,
                    reason_code,
                    "none",
                    None,
                )
        if spawn_failed:
            # The spawn never produced a process, but the container removal was
            # not confirmed (or the release above did not complete), so the
            # stage stays retained together with the container identity.
            return WorkspacePythonOutcome(
                "unavailable",
                b"",
                b"",
                None,
                False,
                "sandbox_execution_unavailable",
                "retained",
                stage.root,
                container_id=None if removed else prepared.container_id,
                retained_operation=None if removed else prepared.name,
            )
        if (
            cancelled is not None
            and removed
            and (
                (owner_stop_confirmed and reason in _OWNER_ABORT_REASONS)
                or (reason is None and child_exit is not None and cancelled())
            )
        ):
            abort_reason = reason or OwnerCommandCancelled.reason_code
            try:
                stage.mark_settled()
                pool.check_stage(bounded)
                pool.release_unpublished(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(stage, None, None)
                return WorkspacePythonOutcome(
                    "unknown",
                    attached.stdout,
                    attached.stderr,
                    None,
                    True,
                    abort_reason,
                    "retained",
                    stage.root,
                    cleanup_warning=True,
                )
            return WorkspacePythonOutcome(
                "finished",
                attached.stdout,
                attached.stderr,
                None,
                True,
                abort_reason,
                "none",
            )
        if not removed or reason is not None or child_exit is None:
            if not start_attempted:
                return WorkspacePythonOutcome(
                    "conflict" if reason == "workspace_conflict" else "unavailable",
                    attached.stdout,
                    attached.stderr,
                    None,
                    False,
                    reason or "workspace_unavailable",
                    "retained",
                    stage.root,
                    container_id=None if removed else prepared.container_id,
                    retained_operation=None if removed else prepared.name,
                )
            return WorkspacePythonOutcome(
                "unknown",
                attached.stdout,
                attached.stderr,
                None,
                None,
                reason or "workspace_settlement_unknown",
                "retained",
                stage.root,
                container_id=None if removed else prepared.container_id,
                retained_operation=None if removed else prepared.name,
            )

        try:
            stage.mark_settled()
        except WorkspaceUnavailable:
            # E04-T03 fix-pass #1 (DOT FINDING 09:01): settlement runs
            # after the process started, so a failure here must not
            # escape as a bare refusal — the phase is "started, outcome
            # unknown", never "never started". The tool layer must not
            # infer the phase from the exception type.
            self._record_retention(
                stage,
                None if removed else prepared.name,
                None if removed else prepared.container_id,
            )
            return WorkspacePythonOutcome(
                "unknown",
                attached.stdout,
                attached.stderr,
                None,
                None,
                "workspace_settlement_unknown",
                "retained",
                stage.root,
                container_id=None if removed else prepared.container_id,
                retained_operation=None if removed else prepared.name,
            )
        if cancelled is not None and cancelled():
            try:
                pool.check_stage(bounded)
                pool.release_unpublished(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(stage, None, None)
                return WorkspacePythonOutcome(
                    "unknown",
                    attached.stdout,
                    attached.stderr,
                    None,
                    True,
                    OwnerCommandCancelled.reason_code,
                    "retained",
                    stage.root,
                    cleanup_warning=True,
                )
            return WorkspacePythonOutcome(
                "finished",
                attached.stdout,
                attached.stderr,
                None,
                True,
                OwnerCommandCancelled.reason_code,
                "none",
            )
        if not publish or (publish_on_success_only and (child_exit != 0 or bool(attached.stderr))):
            # Verifier только наблюдает: staged snapshot освобождается без
            # записи чего-либо обратно в workspace.
            try:
                pool.check_stage(bounded)
                pool.release_unpublished(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(
                    stage,
                    None if removed else prepared.name,
                    None if removed else prepared.container_id,
                )
                return WorkspacePythonOutcome(
                    "finished",
                    attached.stdout,
                    attached.stderr,
                    child_exit,
                    True,
                    None,
                    "none",
                    stage.root,
                    cleanup_warning=True,
                )
            # Freshness после исполнения: успешный результат обязан
            # относиться к актуальному workspace, а не к устаревшему
            # snapshot. Другая сессия того же principal может писать
            # напрямую, без staging slot, пока идёт проверка.
            try:
                fresh = self.workspace.capture(binding, limits=self.limits)
            except WorkspaceConflict as exc:
                return WorkspacePythonOutcome(
                    "conflict",
                    attached.stdout,
                    attached.stderr,
                    child_exit,
                    True,
                    exc.reason_code,
                    "none",
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                return WorkspacePythonOutcome(
                    "unavailable",
                    attached.stdout,
                    attached.stderr,
                    child_exit,
                    True,
                    "workspace_unavailable",
                    "none",
                )
            if fresh != snapshot:
                return WorkspacePythonOutcome(
                    "conflict",
                    attached.stdout,
                    attached.stderr,
                    child_exit,
                    True,
                    "workspace_conflict",
                    "none",
                )
            return WorkspacePythonOutcome(
                "finished",
                attached.stdout,
                attached.stderr,
                child_exit,
                True,
                None,
                "none",
            )
        try:
            pool.check_stage(bounded)
            if cancelled is not None:

                def pre_exchange_guard() -> None:
                    if cancelled():
                        raise OwnerCommandCancelled("Owner terminal command cancelled")

                publication = self.workspace.publish_bounded(
                    snapshot,
                    stage,
                    limits=self.limits,
                    pre_exchange_guard=pre_exchange_guard,
                    preserve_owner_modes=True,
                )
            elif output_guard is not None:
                publication = self.workspace.publish_bounded(
                    snapshot,
                    stage,
                    limits=self.limits,
                    max_files_touched=max_files_touched,
                    already_touched=already_touched,
                    publication_operation=capture.operation if capture is not None else None,
                    output_guard=output_guard,
                )
            else:
                publication = self.workspace.publish_bounded(
                    snapshot,
                    stage,
                    limits=self.limits,
                    max_files_touched=max_files_touched,
                    already_touched=already_touched,
                    publication_operation=capture.operation if capture is not None else None,
                )
        except OwnerCommandCancelled:
            # Final exchange did not commit, and the container was confirmed
            # removed above. The validated host stage is discarded by
            # publish_bounded; only the bounded unpublished slot remains.
            try:
                pool.release_unpublished(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(stage, None, None)
                return WorkspacePythonOutcome(
                    "unknown",
                    attached.stdout,
                    attached.stderr,
                    None,
                    True,
                    OwnerCommandCancelled.reason_code,
                    "retained",
                    stage.root,
                    cleanup_warning=True,
                )
            return WorkspacePythonOutcome(
                "finished",
                attached.stdout,
                attached.stderr,
                None,
                True,
                OwnerCommandCancelled.reason_code,
                "none",
            )
        except WorkspaceFileBudgetExceeded as exc:
            try:
                pool.discard_budget_rejected(bounded)
            except (OSError, WorkspaceUnavailable):
                self._record_retention(
                    stage,
                    None if removed else prepared.name,
                    None if removed else prepared.container_id,
                )
                return WorkspacePythonOutcome(
                    "unavailable",
                    attached.stdout,
                    attached.stderr,
                    child_exit,
                    True,
                    exc.reason_code,
                    "retained",
                    stage.root,
                    cleanup_warning=True,
                )
            return WorkspacePythonOutcome(
                "unavailable",
                attached.stdout,
                attached.stderr,
                child_exit,
                True,
                exc.reason_code,
                "none",
            )
        except (OSError, WorkspaceUnavailable) as exc:
            self._record_retention(
                stage,
                None if removed else prepared.name,
                None if removed else prepared.container_id,
            )
            return WorkspacePythonOutcome(
                "conflict" if isinstance(exc, WorkspaceConflict) else "unavailable",
                attached.stdout,
                attached.stderr,
                child_exit,
                True,
                exc.reason_code
                if isinstance(exc, WorkspaceUnavailable)
                else "workspace_publication_unavailable",
                "retained",
                stage.root,
            )
        except Exception:
            # Публикация — граница доверенного раздела: неожиданный сбой не
            # должен уходить наружу без outcome и без записи удержания, иначе
            # stage и слот остаются без владельца, а вызывающая сторона видит
            # голое исключение вместо типизированного «результат неизвестен».
            logger.exception("Unexpected isolated workspace publication fault")
            self._record_retention(
                stage,
                None if removed else prepared.name,
                None if removed else prepared.container_id,
            )
            return WorkspacePythonOutcome(
                "unavailable",
                attached.stdout,
                attached.stderr,
                child_exit,
                True,
                "workspace_publication_unavailable",
                "retained",
                stage.root,
            )
        release_fault = False
        try:
            if publication.retired_host is not None:
                raise WorkspaceUnavailable("retired host workspace cleanup unavailable")
            pool.release(bounded)
        except (OSError, WorkspaceUnavailable):
            release_fault = True
        except Exception:
            # Освобождение слота — последний шаг после состоявшейся публикации.
            # Любой сбой здесь, включая неожиданный, оставляет результат в силе
            # и удерживает слот с записью; голое исключение потеряло бы и
            # опубликованный результат, и ссылку на stage.
            logger.exception("Unexpected isolated workspace release fault")
            release_fault = True
        if release_fault:
            self._record_retention(
                stage,
                None if removed else prepared.name,
                None if removed else prepared.container_id,
            )
            return WorkspacePythonOutcome(
                "finished",
                attached.stdout,
                attached.stderr,
                child_exit,
                True,
                None,
                "published" if publication.published else "none",
                stage.root,
                cleanup_warning=True,
                changed_paths=publication.changed_paths,
                snapshot_sha256=publication.snapshot_sha256,
            )
        return WorkspacePythonOutcome(
            "finished",
            attached.stdout,
            attached.stderr,
            child_exit,
            True,
            None,
            "published" if publication.published else "none",
            changed_paths=publication.changed_paths,
            snapshot_sha256=publication.snapshot_sha256,
        )


@dataclass(frozen=True)
class RootlessPythonExecutor:
    """Byte primitive ниже ComputerBackend/Gateway, без собственного tool loop."""

    profile: RootlessPodmanProfile
    workspace: ManagedWorkspace
    limits: WorkspaceLimits
    max_output_bytes: int
    staging_pool: RootlessStagePool | None = None

    def __post_init__(self) -> None:
        if type(self.max_output_bytes) is not int or self.max_output_bytes <= 0:
            raise ValueError("output byte limit must be a positive integer")

    @property
    def environment_revision(self) -> str:
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            raise WorkspaceUnavailable("bounded staging environment unavailable")
        return pool.execution_revision

    def is_available(self) -> bool:
        """Квалификация backend без запуска процессов (E04-T03 §9).

        Проверяется только профиль (rootless identity и digests
        бинарей/конфига). Отсутствие staging pool — отдельный typed
        отказ раннера, не признак нездорового backend.
        """
        try:
            self.profile.check_current()
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return True

    def execute_python(
        self,
        binding: WorkspaceBinding,
        script: str,
        *,
        timeout: float,
        capture: ToolCaptureContext | None = None,
        max_files_touched: int | None = None,
        already_touched: frozenset[str] = frozenset(),
    ) -> WorkspacePythonOutcome:
        if capture is not None and (
            not isinstance(capture, ToolCaptureContext)
            or capture.binding.run.scope.principal_id != binding.principal_id
            or capture.binding.run.scope.session_id != binding.session_id
        ):
            raise ToolCaptureFault("workspace_capture_scope_mismatch")
        if not self.is_available():
            # E04-T03 §9 negative: unqualified backend answers before capture
            # admission, staging and the engine — the same typed answer the
            # command path gives (execute_command), not a post-spawn failure.
            return WorkspacePythonOutcome(
                "unavailable",
                b"",
                b"",
                None,
                False,
                "sandbox_execution_unavailable",
                "none",
            )
        attempt = _CaptureAttempt(capture, script) if capture is not None else None
        outcome = self._execute_python(
            binding,
            script,
            timeout=timeout,
            capture=attempt,
            max_files_touched=max_files_touched,
            already_touched=already_touched,
        )
        return attempt.finish(outcome) if attempt is not None else outcome

    def _execute_python(
        self,
        binding: WorkspaceBinding,
        script: str,
        *,
        timeout: float,
        capture: _CaptureAttempt | None,
        max_files_touched: int | None,
        already_touched: frozenset[str],
    ) -> WorkspacePythonOutcome:
        relative = Path(script)

        def validate(snapshot: WorkspaceSnapshot) -> None:
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".py":
                raise WorkspaceUnavailable("invalid workspace Python script")
            if relative.as_posix() in snapshot.directories:
                raise WorkspaceUnavailable("workspace Python script unavailable")
            if not any(file.path == relative.as_posix() for file in snapshot.files):
                raise WorkspaceUnavailable("workspace Python script unavailable")

        def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
            return self.profile.create_python_container(bounded, relative.as_posix())

        return self._runner()._execute_isolated(
            binding,
            timeout=timeout,
            capture=capture,
            admit=admit,
            publish=True,
            validate=validate,
            max_files_touched=max_files_touched,
            already_touched=already_touched,
        )

    def execute_owner_command(
        self,
        binding: WorkspaceBinding,
        argv: tuple[str, ...],
        *,
        timeout: float,
        cancelled: Callable[[], bool],
    ) -> WorkspacePythonOutcome:
        """Owner-only call below ToolGateway; no model-supplied profile.

        The trusted manual lane bounds the exact single argv, then the
        existing isolated runner validates the snapshot, re-verifies the
        stopped container and publishes via the existing atomic exchange.
        No host command fallback or interactive shell is introduced.
        """
        if not self.is_available() or self.staging_pool is None:
            return unavailable_python_execution()
        try:
            command_profile = QualifiedProcessProfile("owner-terminal-v1", (argv,))
        except ValueError:
            return WorkspacePythonOutcome(
                "unavailable",
                b"",
                b"",
                None,
                False,
                "process_command_not_allowlisted",
                "none",
            )

        def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
            del snapshot
            return self.profile.create_process_container(
                bounded,
                argv,
                cwd=".",
                process_profile=command_profile,
                process_id=uuid.uuid4().hex,
            )

        return self._runner()._execute_isolated(
            binding,
            timeout=timeout,
            capture=None,
            admit=admit,
            publish=True,
            cancelled=cancelled,
        )

    def _runner(self) -> _IsolatedRunner:
        return _IsolatedRunner(
            profile=self.profile,
            workspace=self.workspace,
            limits=self.limits,
            max_output_bytes=self.max_output_bytes,
            staging_pool=self.staging_pool,
        )


@dataclass(frozen=True)
class RootlessCommandExecutor:
    """No-publish executor штатного process verifier: только
    ["make", "-f", "Makefile", "check"].

    Исполняет canonical check на staged snapshot managed workspace; ничего
    не публикует обратно в workspace. Без квалифицированного command-профиля
    недоступен (is_available False; execute_command — WorkspaceUnavailable).
    """

    profile: RootlessPodmanProfile
    workspace: ManagedWorkspace
    limits: WorkspaceLimits
    max_output_bytes: int
    staging_pool: RootlessStagePool | None = None

    def __post_init__(self) -> None:
        if type(self.max_output_bytes) is not int or self.max_output_bytes <= 0:
            raise ValueError("output byte limit must be a positive integer")

    @property
    def environment_revision(self) -> str:
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            raise WorkspaceUnavailable("bounded staging environment unavailable")
        return pool.execution_revision

    @classmethod
    def from_python_executor(
        cls, executor: RootlessPythonExecutor | None
    ) -> RootlessCommandExecutor | None:
        """Вывести command executor из существующего Python executor.

        None — когда Python executor отсутствует или staging pool не задан:
        command-путь тогда недоступен, Python-путь это не затрагивает.
        """
        if executor is None or executor.staging_pool is None:
            return None
        return cls(
            profile=executor.profile,
            workspace=executor.workspace,
            limits=executor.limits,
            max_output_bytes=executor.max_output_bytes,
            staging_pool=executor.staging_pool,
        )

    def is_available(self) -> bool:
        """Живая проверка command-пути без запуска процессов."""
        if self.profile.command_revision is None:
            return False
        pool = self.staging_pool
        if pool is None or pool.profile is not self.profile:
            return False
        try:
            self.profile.check_current()
            pool.check_current()
        except (OSError, ValueError, subprocess.SubprocessError):
            return False
        return True

    def execute_command(
        self,
        binding: WorkspaceBinding,
        argv: list[str],
        *,
        timeout: float,
        criterion_sha256: str | None = None,
    ) -> WorkspacePythonOutcome:
        if list(argv) != list(CANONICAL_CHECK_COMMAND):
            raise WorkspaceUnavailable("isolated command is not allowlisted")
        if not self.is_available():
            # Fail-closed до capture/staging/engine: недоступный backend
            # никогда не запускает процесс.
            return WorkspacePythonOutcome(
                "unavailable",
                b"",
                b"",
                None,
                False,
                "sandbox_execution_unavailable",
                "none",
            )

        def validate(snapshot: WorkspaceSnapshot) -> None:
            # Хэш сверяется на том же snapshot, который пойдёт в контейнер:
            # Makefile из snapshot — это ровно те байты, которые make
            # прочитает по -f. Любое расхождение с доверенным критерием
            # (включая удаление файла) — verifier_criterion_changed.
            criterion = next((file for file in snapshot.files if file.path == "Makefile"), None)
            if criterion is None:
                raise WorkspaceCriterionChanged(
                    "canonical check definition unavailable in staged snapshot"
                )
            if criterion_sha256 is not None:
                actual = hashlib.sha256(criterion.content).hexdigest()
                if actual != criterion_sha256:
                    raise WorkspaceCriterionChanged(
                        "staged Makefile differs from the trusted criterion"
                    )

        def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
            return self.profile.create_command_container(bounded, list(argv))

        return self._runner()._execute_isolated(
            binding,
            timeout=timeout,
            capture=None,
            admit=admit,
            publish=False,
            validate=validate,
        )

    def observe_git(
        self,
        binding: WorkspaceBinding,
        *,
        timeout: float,
        expected_snapshot_sha256: str | None = None,
    ) -> WorkspacePythonOutcome:
        """Fixed read-only Git observation on the qualified command image.

        No verifier criterion is reused and no output is published. Linked
        worktrees, submodules, external object stores and nested repositories
        cannot be represented faithfully by a standalone bounded snapshot.
        """
        if not self.is_available():
            return unavailable_python_execution()

        def validate(snapshot: WorkspaceSnapshot) -> None:
            if (
                expected_snapshot_sha256 is not None
                and _snapshot_sha256(snapshot) != expected_snapshot_sha256
            ):
                raise WorkspaceConflict("observed Git snapshot changed")
            if ".git" not in snapshot.directories:
                raise WorkspaceUnavailable("standalone Git repository required")
            paths = set(snapshot.directories) | {item.path for item in snapshot.files}
            if any(
                path
                in {
                    ".git/commondir",
                    ".git/gitdir",
                    ".git/config.worktree",
                    ".git/objects/info/alternates",
                    ".git/objects/info/http-alternates",
                    ".gitmodules",
                }
                or (not path.startswith(".git/") and path.endswith("/.git"))
                for path in paths
            ):
                raise WorkspaceUnavailable("linked or nested Git repository unavailable")

        def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
            return self.profile.create_git_observation_container(bounded)

        return self._runner()._execute_isolated(
            binding,
            timeout=timeout,
            capture=None,
            admit=admit,
            publish=False,
            validate=validate,
        )

    def mutate_git(
        self,
        binding: WorkspaceBinding,
        *,
        operation: str,
        snapshot_sha256: str,
        paths: list[str] | None = None,
        all_files: bool = False,
        message: str | None = None,
        timeout: float = 15,
    ) -> WorkspacePythonOutcome:
        command = git_mutation_command(operation, paths=paths, all_files=all_files, message=message)
        if not self.is_available():
            return unavailable_python_execution()

        def validate(snapshot: WorkspaceSnapshot) -> None:
            validate_git_snapshot(snapshot)
            if _snapshot_sha256(snapshot) != snapshot_sha256:
                raise WorkspaceConflict("approved Git snapshot changed")

        def admit(snapshot: WorkspaceSnapshot, bounded: BoundedStage) -> PreparedContainer:
            return self.profile.create_git_mutation_container(bounded, command)

        def guard(before: WorkspaceSnapshot, after: WorkspaceSnapshot) -> None:
            guard_git_publication(
                before, after, operation=operation, branch=validate_git_snapshot(before)
            )

        return self._runner()._execute_isolated(
            binding,
            timeout=timeout,
            capture=None,
            admit=admit,
            publish=True,
            validate=validate,
            output_guard=guard,
            publish_on_success_only=True,
        )

    def _runner(self) -> _IsolatedRunner:
        return _IsolatedRunner(
            profile=self.profile,
            workspace=self.workspace,
            limits=self.limits,
            max_output_bytes=self.max_output_bytes,
            staging_pool=self.staging_pool,
        )
