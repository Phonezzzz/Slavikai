from dataclasses import dataclass
from typing import ClassVar


class WorkspaceUnavailable(ValueError):
    """Workspace не допускается к изолированному исполнению."""

    reason_code: ClassVar[str] = "workspace_unavailable"


class WorkspaceConflict(WorkspaceUnavailable):
    """Исходная привязка или содержимое workspace изменились."""

    reason_code: ClassVar[str] = "workspace_conflict"


class WorkspacePrincipalStageBusy(WorkspaceConflict):
    """У principal уже есть активный или удержанный stage.

    Отдельный код, чтобы отказ в `prepare` не смешивался со сменой
    environment binding и не читался как «изменения не опубликованы».
    """

    reason_code: ClassVar[str] = "workspace_principal_stage_busy"


class WorkspaceCriterionChanged(WorkspaceConflict):
    """Staged содержимое не совпадает с доверенным критерием проверки."""

    reason_code: ClassVar[str] = "verifier_criterion_changed"


class WorkspaceFileBudgetExceeded(WorkspaceUnavailable):
    """File-effect budget denied the staged output before publication."""

    reason_code: ClassVar[str] = "workspace_file_budget_exhausted"


class WorkspacePublicationScopeExceeded(WorkspaceFileBudgetExceeded):
    """The staged output exceeds the explicitly authorized publication scope."""

    reason_code: ClassVar[str] = "workspace_publication_scope_exceeded"


class WorkspaceAdmissionUnconfirmed(WorkspaceUnavailable):
    """Admission мог создать контейнер и не подтвердил его удаление.

    Отличает «engine ничего не создал» от «контейнер мог остаться»: только во
    втором случае staged snapshot — единственная связь с таким контейнером, и
    освобождать его нельзя.

    ``operation`` и ``container_id`` — доверенная служебная привязка для
    последующей сверки с engine (DOT P2 на #262): имя операции известно всегда,
    идентификатор — только когда ``create`` вернул его. Ни имя, ни ID не входят
    в model-facing аргументы или ответ инструмента.
    """

    reason_code: ClassVar[str] = "workspace_unavailable"

    def __init__(
        self,
        message: str,
        *,
        operation: str | None = None,
        container_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.container_id = container_id


@dataclass(frozen=True)
class WorkspaceBinding:
    """Доверенная привязка операции; не часть model tool arguments."""

    workspace_id: str
    principal_id: str
    session_id: str
    revision: str
    environment_revision: str | None = None


@dataclass(frozen=True)
class WorkspaceFileBudget:
    """Снимок бюджета, выданный шлюзом на один вызов."""

    limit: int
    touched_paths: frozenset[str]


class ProcessProfileNotAllowlisted(WorkspaceUnavailable):
    """Процессный профиль не входит в доверенный набор executor'а."""

    reason_code: ClassVar[str] = "process_profile_not_allowlisted"


class ProcessCommandNotAllowlisted(WorkspaceUnavailable):
    """argv не входит в allowlist доверенного процессного профиля."""

    reason_code: ClassVar[str] = "process_command_not_allowlisted"


class ProcessCwdInvalid(WorkspaceUnavailable):
    """cwd вне workspace или недопустимая форма cwd."""

    reason_code: ClassVar[str] = "process_cwd_invalid"
