from dataclasses import dataclass
from typing import ClassVar


class WorkspaceUnavailable(ValueError):
    """Workspace не допускается к изолированному исполнению."""

    reason_code: ClassVar[str] = "workspace_unavailable"


class WorkspaceConflict(WorkspaceUnavailable):
    """Исходная привязка или содержимое workspace изменились."""

    reason_code: ClassVar[str] = "workspace_conflict"


class WorkspaceCriterionChanged(WorkspaceConflict):
    """Staged содержимое не совпадает с доверенным критерием проверки."""

    reason_code: ClassVar[str] = "verifier_criterion_changed"


class WorkspaceFileBudgetExceeded(WorkspaceUnavailable):
    """File-effect budget denied the staged output before publication."""

    reason_code: ClassVar[str] = "workspace_file_budget_exhausted"


class WorkspaceAdmissionUnconfirmed(WorkspaceUnavailable):
    """Admission мог создать контейнер и не подтвердил его удаление.

    Отличает «engine ничего не создал» от «контейнер мог остаться»: только во
    втором случае staged snapshot — единственная связь с таким контейнером, и
    освобождать его нельзя.
    """

    reason_code: ClassVar[str] = "workspace_unavailable"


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
