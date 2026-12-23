from __future__ import annotations

import json
import logging
import os
import shlex
import threading
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from core.browser_effects import classify_browser_operation, superseded_effect_classes
from llm.strict_json import loads_strict, read_bounded_text_file
from shared.models import JSONValue, ToolRequest

PolicyEffect = Literal["allow", "ask", "deny"]
RuleSource = Literal["builtin", "once", "session", "persistent"]

DEFAULT_DESKTOP_POLICY_PATH = Path(".run/desktop_approvals.json")
logger = logging.getLogger("SlavikAI.DesktopPolicy")

# Bounded approval stores (E08 slice 72): grants are security
# state, so capacity refusal is explicit and never evicts a live
# grant. The caps are generous for a closed owner/member group
# (folder/session caps are 200/1000); a legacy store above the
# add cap still lists, updates and deletes, and only new grants
# refuse until deletions bring it back under the cap. The load
# bounds are a separate sanity ceiling: a planted or corrupt
# oversized file is an invalid store, never a partial load.
MAX_PERSISTENT_DESKTOP_RULES = 512
MAX_PERSISTENT_DESKTOP_RULES_PER_SUBJECT = 256
MAX_DESKTOP_POLICY_LOAD_RULES = 4096
MAX_DESKTOP_POLICY_LOAD_BYTES = 16 * 1024 * 1024
MAX_DESKTOP_RULE_DESCRIPTION_CHARS = 500
MAX_DESKTOP_SCOPE_FIELD_CHARS = 4096
MAX_DESKTOP_SCOPE_COMMAND_CHARS = 8192
MAX_DESKTOP_SCOPE_ACTIONS = 64
MAX_DESKTOP_SCOPE_ACTION_CHARS = 128


class DesktopApprovalCapacityError(ValueError):
    """A new persistent desktop grant would exceed its budget."""


def _validate_rule_text(rule: DesktopApprovalRule) -> None:
    """Bound the free-text fields of a newly written rule.

    Load deliberately does not apply this: a legacy rule with a
    longer description keeps working (the load size/count bounds
    cap the total), it just cannot be newly created or edited
    into that shape.
    """
    if len(rule.description) > MAX_DESKTOP_RULE_DESCRIPTION_CHARS:
        raise ValueError(
            f"description должен быть не длиннее {MAX_DESKTOP_RULE_DESCRIPTION_CHARS} символов"
        )
    scope = rule.scope
    fields = (
        scope.tool,
        scope.action,
        scope.target_pattern,
        scope.command_class,
        scope.risk_class,
        scope.execution_target,
        scope.origin_pattern,
        scope.run_id,
        rule.subject_principal_id,
    )
    if any(value is not None and len(value) > MAX_DESKTOP_SCOPE_FIELD_CHARS for value in fields):
        raise ValueError(
            f"scope fields должны быть не длиннее {MAX_DESKTOP_SCOPE_FIELD_CHARS} символов"
        )
    if (
        scope.command_exact is not None
        and len(scope.command_exact) > MAX_DESKTOP_SCOPE_COMMAND_CHARS
    ):
        raise ValueError(
            f"scope.command_exact должен быть не длиннее {MAX_DESKTOP_SCOPE_COMMAND_CHARS} символов"
        )
    if scope.actions is not None and (
        len(scope.actions) > MAX_DESKTOP_SCOPE_ACTIONS
        or any(len(item) > MAX_DESKTOP_SCOPE_ACTION_CHARS for item in scope.actions)
    ):
        raise ValueError(
            f"scope.actions должен содержать не более {MAX_DESKTOP_SCOPE_ACTIONS} операций"
        )


def same_desktop_grant(left: DesktopApprovalRule, right: DesktopApprovalRule) -> bool:
    return (
        left.effect == right.effect
        and left.scope == right.scope
        and left.source == right.source
        and left.description == right.description
        and left.subject_principal_id == right.subject_principal_id
    )


@dataclass(frozen=True, slots=True)
class DesktopAction:
    tool: str
    action: str
    target: str | None = None
    command_class: str | None = None
    command: str | None = None
    risk_class: str | None = None
    execution_target: str = "desktop"
    # E02-T09: фактический origin целевой страницы браузера (только из
    # доверенного провайдера, никогда из аргументов модели) и identity
    # текущего run. None = неизвестно/не применимо.
    origin: str | None = None
    run_id: str | None = None


@dataclass(frozen=True, slots=True)
class DesktopApprovalScope:
    tool: str
    action: str
    target_pattern: str | None = None
    command_class: str | None = None
    command_exact: str | None = None
    risk_class: str | None = None
    execution_target: str = "desktop"
    # E02-T09: editing-грант на точный origin (scheme+hostname+port, без
    # wildcard) для явно перечисленных операций в пределах одного run.
    # Все три поля опциональны: отсутствие = старое поведение.
    origin_pattern: str | None = None
    actions: tuple[str, ...] | None = None
    run_id: str | None = None

    def matches(self, action: DesktopAction) -> bool:
        if self.execution_target != action.execution_target:
            return False
        if self.tool != action.tool:
            return False
        if self.actions is not None:
            if action.action not in self.actions:
                return False
        elif self.action != action.action:
            return False
        if self.command_class is not None and self.command_class != action.command_class:
            return False
        if self.command_exact is not None and action.command != self.command_exact:
            return False
        if self.risk_class is not None and self.risk_class != action.risk_class:
            return False
        if self.origin_pattern is not None and action.origin != self.origin_pattern:
            return False
        if self.run_id is not None and action.run_id != self.run_id:
            return False
        if self.target_pattern is None:
            # Scope с origin_pattern и без target_pattern — грант на любой
            # selector этого origin (opt-in поведение E02-T09); без
            # origin_pattern None по-прежнему совпадает только с
            # действием без target.
            return self.origin_pattern is not None or action.target is None
        if action.target is None:
            return False
        if self.target_pattern.endswith("/**"):
            root = self.target_pattern[:-3].rstrip("/") or "/"
            descendant_prefix = "/" if root == "/" else f"{root}/"
            if action.target != root and not action.target.startswith(descendant_prefix):
                return False
            return True
        return action.target == self.target_pattern

    @property
    def specificity(self) -> int:
        score = 20
        if self.target_pattern is not None:
            score += len(self.target_pattern.replace("*", ""))
        if self.command_class is not None:
            score += 10
        if self.command_exact is not None:
            score += len(self.command_exact)
        if self.risk_class is not None:
            score += 5
        return score

    @property
    def supports_persistent_allow(self) -> bool:
        non_persistent_actions = {
            ("desktop_clipboard", "read"),
            ("desktop_clipboard", "write"),
            ("desktop_clipboard", "clear"),
            ("desktop_package", "install"),
            ("desktop_package", "remove"),
            ("desktop_package", "update_metadata"),
            ("desktop_systemd", "enable"),
            ("desktop_systemd", "disable"),
            ("desktop_session", "notify"),
            ("desktop_session", "lock"),
        }
        # matches() при заданном actions заменяет проверку action
        # списком: persistent allow допустим, только если КАЖДАЯ
        # реально покрываемая операция не запрещена для persistent
        # allow. Иначе scope с action="query" и actions=["install"]
        # разрешал бы установку пакетов без нового approval.
        covered_actions = {self.action}
        if self.actions is not None:
            covered_actions.update(self.actions)
        return (
            self.tool not in {"desktop_shell", "desktop_launch", "desktop_browser", "desktop_gui"}
            and all(
                (self.tool, covered) not in non_persistent_actions for covered in covered_actions
            )
            and self.command_class is None
            and self.command_exact is None
        )

    def to_dict(self) -> dict[str, JSONValue]:
        payload: dict[str, JSONValue] = {
            "tool": self.tool,
            "action": self.action,
            "target_pattern": self.target_pattern,
            "command_class": self.command_class,
            "command_exact": self.command_exact,
            "risk_class": self.risk_class,
            "execution_target": self.execution_target,
        }
        if self.origin_pattern is not None:
            payload["origin_pattern"] = self.origin_pattern
        if self.actions is not None:
            payload["actions"] = list(self.actions)
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        return payload

    @classmethod
    def from_dict(cls, raw: object) -> DesktopApprovalScope:
        if not isinstance(raw, dict):
            raise ValueError("scope должен быть JSON-объектом")
        if "command_pattern" in raw:
            raise ValueError(
                "scope.command_pattern больше не поддерживается; пересоздайте exact-command rule"
            )
        tool = raw.get("tool")
        action = raw.get("action")
        execution_target = raw.get("execution_target", "desktop")
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError("scope.tool должен быть непустой строкой")
        if not isinstance(action, str) or not action.strip():
            raise ValueError("scope.action должен быть непустой строкой")
        if execution_target != "desktop":
            raise ValueError("persistent scope разрешён только для desktop")
        return cls(
            tool=tool.strip(),
            action=action.strip(),
            target_pattern=_optional_string(raw.get("target_pattern")),
            command_class=_optional_string(raw.get("command_class")),
            command_exact=_optional_string(raw.get("command_exact")),
            risk_class=_optional_string(raw.get("risk_class")),
            origin_pattern=_optional_string(raw.get("origin_pattern")),
            actions=_optional_actions(raw.get("actions")),
            run_id=_optional_string(raw.get("run_id")),
        )


@dataclass(frozen=True, slots=True)
class DesktopApprovalRule:
    rule_id: str
    effect: PolicyEffect
    scope: DesktopApprovalScope
    source: RuleSource
    created_at: str
    description: str = ""
    subject_principal_id: str = "legacy"

    def to_dict(self) -> dict[str, JSONValue]:
        return {
            "rule_id": self.rule_id,
            "effect": self.effect,
            "scope": self.scope.to_dict(),
            "source": self.source,
            "created_at": self.created_at,
            "description": self.description,
            "subject_principal_id": self.subject_principal_id,
        }

    @classmethod
    def create(
        cls,
        *,
        effect: PolicyEffect,
        scope: DesktopApprovalScope,
        source: RuleSource,
        description: str = "",
        subject_principal_id: str = "legacy",
    ) -> DesktopApprovalRule:
        rule = cls(
            rule_id=f"desktop-rule-{uuid.uuid4().hex}",
            effect=effect,
            scope=scope,
            source=source,
            created_at=datetime.now(UTC).isoformat(),
            description=description.strip(),
            subject_principal_id=subject_principal_id.strip() or "legacy",
        )
        _validate_rule_text(rule)
        return rule

    @classmethod
    def from_dict(cls, raw: object) -> DesktopApprovalRule:
        if not isinstance(raw, dict):
            raise ValueError("rule должен быть JSON-объектом")
        rule_id = raw.get("rule_id")
        effect = raw.get("effect")
        source = raw.get("source")
        created_at = raw.get("created_at")
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ValueError("rule_id должен быть непустой строкой")
        if effect not in {"allow", "ask", "deny"}:
            raise ValueError("effect должен быть allow|ask|deny")
        if source not in {"builtin", "once", "session", "persistent"}:
            raise ValueError("source имеет неизвестное значение")
        if not isinstance(created_at, str) or not created_at.strip():
            raise ValueError("created_at должен быть непустой строкой")
        description_raw = raw.get("description")
        subject_raw = raw.get("subject_principal_id")
        return cls(
            rule_id=rule_id.strip(),
            effect=effect,
            scope=DesktopApprovalScope.from_dict(raw.get("scope")),
            source=source,
            created_at=created_at.strip(),
            description=description_raw.strip() if isinstance(description_raw, str) else "",
            subject_principal_id=(
                subject_raw.strip()
                if isinstance(subject_raw, str) and subject_raw.strip()
                else "legacy"
            ),
        )


@dataclass(frozen=True, slots=True)
class DesktopPolicyResolution:
    effect: PolicyEffect
    reason: str
    rule_id: str | None = None
    consumed_rule_id: str | None = None


def _covered_actions(scope: DesktopApprovalScope) -> set[str]:
    """Операции, реально покрываемые scope по семантике ``matches()``."""
    if scope.actions is not None:
        return set(scope.actions)
    return {scope.action}


def _ask_narrower_than_grant(
    ask_scope: DesktopApprovalScope, grant_scope: DesktopApprovalScope
) -> bool:
    """Конкретный ask уже широкого origin-гранта хотя бы в одном измерении.

    Грант — правило наименьшей специфичности: explicit ask сохраняет
    приоритет, если сужает грант по target (конкретный selector), по
    операциям (например, ask только на ``input`` при гранте на
    ``input``+``select``) или по risk/command-ограничениям, которых
    у гранта нет. Ask той же широты, что и грант, его не перехватывает.
    """
    if ask_scope.target_pattern is not None and grant_scope.target_pattern is None:
        return True
    if _covered_actions(ask_scope) < _covered_actions(grant_scope):
        return True
    if ask_scope.risk_class is not None and grant_scope.risk_class is None:
        return True
    if ask_scope.command_class is not None and grant_scope.command_class is None:
        return True
    if ask_scope.command_exact is not None and grant_scope.command_exact is None:
        return True
    return False


class DesktopPolicyRuntime:
    """Immutable policy snapshot with single-use rule consumption for one agent run."""

    def __init__(self, rules: list[DesktopApprovalRule] | None = None) -> None:
        self._rules = list(rules or [])
        self._consumed: list[str] = []
        self._lock = threading.Lock()

    def resolve(
        self,
        action: DesktopAction,
        *,
        default_effect: PolicyEffect,
        default_reason: str,
        consume_once: bool = True,
    ) -> DesktopPolicyResolution:
        with self._lock:
            matching = [rule for rule in self._rules if rule.scope.matches(action)]
            denies = [rule for rule in matching if rule.effect == "deny"]
            if denies:
                selected = max(denies, key=lambda item: item.scope.specificity)
                return DesktopPolicyResolution("deny", "explicit_deny", selected.rule_id)
            allows = [rule for rule in matching if rule.effect == "allow"]
            if allows:
                selected = max(allows, key=lambda item: item.scope.specificity)
                if (
                    selected.scope.origin_pattern is not None
                    and selected.scope.target_pattern is None
                ):
                    # E02-T09: широкий origin-грант — правило наименьшей
                    # специфичности. Конкретный explicit ask продолжает
                    # спрашивать внутри гранта: не только ask на
                    # selector, но и более узкие operation/risk scopes
                    # (например, ask на все input сайта при гранте на
                    # input+select). Исключение scoped только для
                    # гранта: глобальный порядок allow > ask для
                    # остальных правил не меняется. Точное allow на
                    # selector (подтверждённое действие) грантом не
                    # является и проходит.
                    concrete_asks = [
                        rule
                        for rule in matching
                        if rule.effect == "ask"
                        and _ask_narrower_than_grant(rule.scope, selected.scope)
                    ]
                    if concrete_asks:
                        ask_selected = max(concrete_asks, key=lambda item: item.scope.specificity)
                        return DesktopPolicyResolution("ask", "explicit_ask", ask_selected.rule_id)
                consumed: str | None = None
                if selected.source == "once" and consume_once:
                    self._rules = [item for item in self._rules if item.rule_id != selected.rule_id]
                    self._consumed.append(selected.rule_id)
                    consumed = selected.rule_id
                return DesktopPolicyResolution(
                    "allow",
                    "matching_allow",
                    selected.rule_id,
                    consumed,
                )
            asks = [rule for rule in matching if rule.effect == "ask"]
            if asks:
                selected = max(asks, key=lambda item: item.scope.specificity)
                return DesktopPolicyResolution("ask", "explicit_ask", selected.rule_id)
            return DesktopPolicyResolution(default_effect, default_reason)

    def consume_once_rule_ids(self, rule_ids: set[str]) -> None:
        if not rule_ids:
            return
        with self._lock:
            consumed = [
                rule.rule_id
                for rule in self._rules
                if rule.rule_id in rule_ids and rule.source == "once"
            ]
            if not consumed:
                return
            consumed_ids = set(consumed)
            self._rules = [rule for rule in self._rules if rule.rule_id not in consumed_ids]
            self._consumed.extend(consumed)

    def drain_consumed_rule_ids(self) -> list[str]:
        with self._lock:
            consumed = list(self._consumed)
            self._consumed.clear()
            return consumed


class DesktopPolicyStore:
    def __init__(
        self,
        path: Path | None = None,
        *,
        legacy_subject_principal_id: str = "legacy",
        read_only: bool = False,
        max_rules: int = MAX_PERSISTENT_DESKTOP_RULES,
        max_rules_per_subject: int = MAX_PERSISTENT_DESKTOP_RULES_PER_SUBJECT,
        max_load_bytes: int = MAX_DESKTOP_POLICY_LOAD_BYTES,
        max_load_rules: int = MAX_DESKTOP_POLICY_LOAD_RULES,
    ) -> None:
        self.path = (path or DEFAULT_DESKTOP_POLICY_PATH).expanduser().resolve()
        normalized_subject = legacy_subject_principal_id.strip()
        self._legacy_subject_principal_id = normalized_subject or "legacy"
        # E08 effects-disabled verification boot: reads map legacy
        # subjects in memory only and never rewrite the restored
        # approvals file; writes fail closed.
        self._read_only = read_only
        self._max_rules = max_rules if max_rules > 0 else MAX_PERSISTENT_DESKTOP_RULES
        self._max_rules_per_subject = (
            max_rules_per_subject
            if max_rules_per_subject > 0
            else MAX_PERSISTENT_DESKTOP_RULES_PER_SUBJECT
        )
        self._max_load_bytes = (
            max_load_bytes if max_load_bytes > 0 else MAX_DESKTOP_POLICY_LOAD_BYTES
        )
        self._max_load_rules = (
            max_load_rules if max_load_rules > 0 else MAX_DESKTOP_POLICY_LOAD_RULES
        )
        self._lock = threading.Lock()
        self._load_errors: list[str] = []

    @property
    def read_only(self) -> bool:
        return self._read_only

    @read_only.setter
    def read_only(self, value: bool) -> None:
        self._read_only = value

    def list_rules(
        self,
        *,
        subject_principal_id: str | None = None,
    ) -> list[DesktopApprovalRule]:
        with self._lock:
            rules = self._load_locked(persist_legacy_mapping=not self._read_only)
            if subject_principal_id is None:
                return rules
            normalized_subject = subject_principal_id.strip()
            return [rule for rule in rules if rule.subject_principal_id == normalized_subject]

    def inspect_rules(self, *, subject_principal_id: str) -> list[DesktopApprovalRule]:
        with self._lock:
            rules = self._load_locked(persist_legacy_mapping=False)
            subject = subject_principal_id.strip()
            return [rule for rule in rules if rule.subject_principal_id == subject]

    def list_load_errors(self) -> list[str]:
        with self._lock:
            return list(self._load_errors)

    def add_rule(self, rule: DesktopApprovalRule) -> DesktopApprovalRule:
        if rule.source != "persistent":
            raise ValueError("DesktopPolicyStore принимает только persistent rules")
        _validate_persistent_rule(rule)
        _validate_rule_text(rule)
        with self._lock:
            rules = self._load_locked()
            if any(item.rule_id == rule.rule_id for item in rules):
                raise ValueError("rule_id уже существует")
            for item in rules:
                if same_desktop_grant(item, rule):
                    return item
            subject_rules = sum(
                1 for item in rules if item.subject_principal_id == rule.subject_principal_id
            )
            if len(rules) >= self._max_rules or subject_rules >= self._max_rules_per_subject:
                raise DesktopApprovalCapacityError("desktop approval rule capacity exceeded")
            rules.append(rule)
            self._write_locked(rules)
        return rule

    def update_rule(
        self,
        rule_id: str,
        *,
        effect: PolicyEffect | None = None,
        scope: DesktopApprovalScope | None = None,
        description: str | None = None,
    ) -> DesktopApprovalRule | None:
        with self._lock:
            rules = self._load_locked()
            updated: DesktopApprovalRule | None = None
            next_rules: list[DesktopApprovalRule] = []
            for rule in rules:
                if rule.rule_id != rule_id:
                    next_rules.append(rule)
                    continue
                updated = replace(
                    rule,
                    effect=effect if effect is not None else rule.effect,
                    scope=scope if scope is not None else rule.scope,
                    description=(
                        description.strip() if description is not None else rule.description
                    ),
                )
                _validate_persistent_rule(updated)
                if description is not None or scope is not None:
                    _validate_rule_text(updated)
                next_rules.append(updated)
            if updated is not None:
                self._write_locked(next_rules)
            return updated

    def remove_rule(self, rule_id: str) -> bool:
        with self._lock:
            rules = self._load_locked()
            next_rules = [rule for rule in rules if rule.rule_id != rule_id]
            if len(next_rules) == len(rules):
                return False
            self._write_locked(next_rules)
            return True

    def reset_invalid_store(self) -> list[str]:
        """Явно очищает только повреждённое persistent-хранилище и возвращает причины."""
        with self._lock:
            try:
                self._load_locked()
            except (OSError, ValueError) as exc:
                errors = list(self._load_errors) or [str(exc)]
            else:
                raise ValueError("Desktop approval store валиден; reset запрещён")
            self._write_locked([])
            self._load_errors = []
            return errors

    def _load_locked(self, *, persist_legacy_mapping: bool = True) -> list[DesktopApprovalRule]:
        self._load_errors = []
        if not self.path.exists():
            return []
        try:
            # Bounded accumulation read, not stat-then-read: the
            # stat bound had a TOCTOU window where a swapped or
            # growing file materialized whole, and plain json.loads
            # kept the last of duplicate keys (a duplicated effect
            # deny->allow would silently widen a grant). Strict
            # parse mirrors the config loaders; oversize/duplicate/
            # non-finite is an invalid store, never a partial load.
            raw = loads_strict(
                read_bounded_text_file(self.path, encoding="utf-8-sig", limit=self._max_load_bytes),
                duplicate_key_prefix="duplicate key in desktop approval store: ",
            )
        except (OSError, ValueError) as exc:
            self._load_errors.append(f"store invalid: {exc}")
            raise
        if not isinstance(raw, list):
            self._load_errors.append("store invalid: expected JSON array")
            raise ValueError("Desktop approval store должен содержать JSON-массив")
        if len(raw) > self._max_load_rules:
            self._load_errors.append("store invalid: too many rules")
            raise ValueError("Desktop approval store contains too many rules")
        rules: list[DesktopApprovalRule] = []
        migrated = False
        for index, item in enumerate(raw):
            try:
                rule = DesktopApprovalRule.from_dict(item)
                if rule.subject_principal_id == "legacy":
                    rule = replace(
                        rule,
                        subject_principal_id=self._legacy_subject_principal_id,
                    )
                    migrated = True
                # E02-T05 rework (P1): переклассификация browser-эффектов
                # не должна молча отключать сохранённые запреты владельца.
                # Ограничительные правила (deny/ask) со старым risk class
                # той же операции мигрируют на текущий класс; allow-
                # правила не мигрируют (fail-closed: перестают совпадать,
                # прежнее разрешение не расширяется на новые операции).
                if (
                    rule.effect in {"deny", "ask"}
                    and rule.scope.tool == "desktop_browser"
                    and rule.scope.risk_class in superseded_effect_classes(rule.scope.action)
                ):
                    rule = replace(
                        rule,
                        scope=replace(
                            rule.scope,
                            risk_class=classify_browser_operation(rule.scope.action),
                        ),
                    )
                    migrated = True
                rules.append(rule)
            except ValueError as exc:
                message = f"rule[{index}] invalid: {exc}"
                self._load_errors.append(message)
                logger.warning(
                    "Desktop approval store rejected due to invalid rule",
                    extra={"path": str(self.path), "index": index, "error": str(exc)},
                )
        if self._load_errors:
            raise ValueError(
                "Desktop approval store contains invalid rules: " + "; ".join(self._load_errors)
            )
        if migrated and not self._load_errors and persist_legacy_mapping:
            try:
                self._write_locked(rules)
            except DesktopApprovalCapacityError:
                # The migrated form would cross the load ceiling:
                # keep the previous readable file and serve the
                # migration in memory on every load instead of
                # bricking the store by reading it.
                pass
        return rules

    def _write_locked(self, rules: list[DesktopApprovalRule]) -> None:
        if self._read_only:
            raise RuntimeError("Desktop approval store is read-only (effects disabled)")
        payload = [rule.to_dict() for rule in rules]
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        # Every write path (add, update, remove, reset, legacy
        # migration) refuses a result the load bound would then
        # reject: individually-valid rules must not serialize
        # past the ceiling and brick the store (even list and
        # remove would refuse) until an external reset.
        if len(serialized.encode("utf-8")) > self._max_load_bytes:
            raise DesktopApprovalCapacityError("desktop approval store capacity exceeded")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp_path.write_text(serialized, encoding="utf-8")
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, self.path)
        finally:
            if temp_path.exists():
                temp_path.unlink()


# E02-T09: операции, которые editing-грант покрывает явным перечислением.
# Новая операция класса local_mutation грантом автоматически не покрывается.
BROWSER_EDITING_ACTIONS: tuple[str, ...] = ("input", "select")


def exact_scope_for_action(action: DesktopAction, *, exact: bool = False) -> DesktopApprovalScope:
    if (
        not exact
        and action.tool == "desktop_browser"
        and action.action in BROWSER_EDITING_ACTIONS
        and action.origin is not None
    ):
        # Editing-грант: точный origin, любой selector на нём, только
        # input/select и только текущий run. Без известного origin
        # грант не создаётся — ниже legacy exact scope на конкретный
        # selector (поведение до E02-T09).
        return DesktopApprovalScope(
            tool=action.tool,
            action=action.action,
            target_pattern=None,
            command_class=action.command_class,
            command_exact=action.command,
            risk_class=action.risk_class,
            execution_target=action.execution_target,
            origin_pattern=action.origin,
            actions=BROWSER_EDITING_ACTIONS,
            run_id=action.run_id,
        )
    if (
        exact
        and action.tool == "desktop_browser"
        and action.action in BROWSER_EDITING_ACTIONS
        and action.origin is not None
        and action.target is not None
    ):
        # Точное подтверждение explicit ask: сужаем до selector, но
        # сохраняем доверенные origin и run identity. Legacy scope
        # без них разрешал бы тот же selector на другом сайте, а при
        # approve_session — и в следующих запусках, вопреки
        # approval-промпту («сайт X, только текущий запуск»).
        return DesktopApprovalScope(
            tool=action.tool,
            action=action.action,
            target_pattern=action.target,
            command_class=action.command_class,
            command_exact=action.command,
            risk_class=action.risk_class,
            execution_target=action.execution_target,
            origin_pattern=action.origin,
            run_id=action.run_id,
        )
    return DesktopApprovalScope(
        tool=action.tool,
        action=action.action,
        target_pattern=action.target,
        command_class=action.command_class,
        command_exact=action.command,
        risk_class=action.risk_class,
        execution_target=action.execution_target,
    )


def desktop_actions_from_request(request: ToolRequest) -> list[DesktopAction]:
    args = request.args
    tool = request.name
    target: str | None = None
    action = ""
    command_class: str | None = None
    command: str | None = None
    actions: list[DesktopAction] = []
    risk_class: str | None = None
    if tool == "desktop_file_search":
        action, target = "search", _optional_string(args.get("root"))
    elif tool == "desktop_file_read":
        action, target = "read", _optional_string(args.get("path"))
    elif tool == "desktop_file_write":
        action, target = "write", _optional_string(args.get("path"))
        risk_class = "overwrite" if args.get("overwrite") is True else "create"
    elif tool == "desktop_file_transfer":
        action = str(args.get("operation") or "move").strip().lower()
        target = _optional_string(args.get("destination"))
        risk_class = "overwrite" if args.get("overwrite") is True else "write"
        source = _optional_string(args.get("source"))
        if source is not None:
            source_action = "read_source" if action == "copy" else "move_source"
            actions.append(
                DesktopAction(
                    tool=tool,
                    action=source_action,
                    target=source,
                    risk_class="read" if source_action == "read_source" else "write",
                )
            )
    elif tool == "desktop_file_delete":
        action, target, risk_class = "delete", _optional_string(args.get("path")), "destructive"
    elif tool == "desktop_archive_extract":
        action = "archive_extract"
        target = _optional_string(args.get("destination"))
        risk_class = "write"
        archive = _optional_string(args.get("archive"))
        if archive is not None:
            actions.append(
                DesktopAction(
                    tool=tool,
                    action="read_archive",
                    target=archive,
                    risk_class="read",
                )
            )
    elif tool == "desktop_shell":
        action = "execute"
        command_class = classify_command(args.get("argv"))
        command = _command_string(args.get("argv"))
        target = _optional_string(args.get("cwd"))
        risk_class = command_risk_class(command_class)
    elif tool == "desktop_launch":
        action = "launch"
        command_class = classify_command(args.get("argv"))
        command = _command_string(args.get("argv"))
        target = _optional_string(args.get("cwd"))
        risk_class = command_risk_class(command_class)
    elif tool == "desktop_clipboard":
        action = str(args.get("operation") or "read").strip().lower()
        target = "clipboard"
        risk_class = "sensitive_read" if action == "read" else "external_side_effect"
    elif tool == "desktop_system_info":
        action = str(args.get("operation") or "summary").strip().lower()
        target = _optional_string(args.get("query"))
        risk_class = "read"
    elif tool == "desktop_process":
        action = str(args.get("operation") or "list").strip().lower()
        if action == "launch":
            command_class = classify_command(args.get("argv"))
            command = _command_string(args.get("argv"))
            target = _optional_string(args.get("cwd"))
            risk_class = command_risk_class(command_class)
        else:
            pid = args.get("pid")
            expected = args.get("expected_create_time")
            if isinstance(pid, int) and not isinstance(pid, bool):
                target = f"process:{pid}:{expected}" if expected is not None else f"process:{pid}"
            else:
                target = _optional_string(args.get("query"))
            risk_class = (
                "destructive"
                if action == "kill"
                else "system_impact"
                if action == "terminate"
                else "read"
            )
    elif tool == "desktop_cleanup_unverified_launches":
        action = "rollback"
        target = "current-desktop-run"
        risk_class = "rollback"
    elif tool == "desktop_systemd":
        action = str(args.get("operation") or "status").strip().lower()
        scope = str(args.get("scope") or "system").strip().lower()
        unit = _optional_string(args.get("unit"))
        target = f"{scope}:{unit}" if unit is not None else scope
        risk_class = "read" if action in {"status", "logs"} else "system_impact"
    elif tool == "desktop_package":
        action = str(args.get("operation") or "query").strip().lower()
        target = _optional_string(args.get("package")) or "apt-metadata"
        command_class = (
            "package_management" if action in {"install", "remove", "update_metadata"} else None
        )
        risk_class = (
            "destructive"
            if action == "remove"
            else "install"
            if action in {"install", "update_metadata"}
            else "read"
        )
    elif tool == "desktop_session":
        action = str(args.get("operation") or "capabilities").strip().lower()
        target = _optional_string(args.get("title")) or "desktop-session"
        risk_class = "read" if action == "capabilities" else "system_impact"
    elif tool == "desktop_open":
        action, target, risk_class = (
            "open",
            _optional_string(args.get("target")),
            "external_side_effect",
        )
    elif tool == "desktop_browser":
        action = str(args.get("operation") or "snapshot").strip().lower()
        target = (
            _optional_string(args.get("url"))
            or _optional_string(args.get("page_id"))
            or _optional_string(args.get("selector"))
        )
        if action == "download":
            destination = _optional_string(args.get("destination"))
            if destination is not None:
                actions.append(
                    DesktopAction(
                        tool=tool,
                        action="download_destination",
                        target=destination,
                        risk_class=("overwrite" if args.get("overwrite") is True else "write"),
                    )
                )
            # E02-T05 rework (P1): _download() инициирует скачивание
            # обычным locator.click() по selector. Инициирующий клик
            # проходит ту же проверку external-side-effect, что и
            # самостоятельная операция click, — до любого эффекта;
            # запись файла отдельно проверяется как write/overwrite
            # действием download_destination выше.
            actions.append(
                DesktopAction(
                    tool=tool,
                    action="click",
                    target=target,
                    risk_class=classify_browser_operation("click"),
                )
            )
        # E02-T05: эффект операции берётся из одной явной таблицы
        # (core/browser_effects.py): read/navigate не требуют approval,
        # ввод в поля — local_mutation, submit/click — external side
        # effect, download — write; неизвестная операция fail-closed.
        risk_class = classify_browser_operation(action)
    elif tool == "desktop_gui":
        action = str(args.get("operation") or "observe").strip().lower()
        target = _optional_string(args.get("accessible_path")) or _optional_string(
            args.get("window_id")
        )
        if target is None and action == "click":
            target = f"screen:{args.get('x')}:{args.get('y')}"
        risk_class = (
            "sensitive_read"
            if action in {"windows", "active_window", "observe", "screenshot"}
            else "ui_interaction"
        )
    elif tool == "desktop_verify":
        action, target, risk_class = "verify", _optional_string(args.get("path")), "read"
    else:
        return []
    actions.append(
        DesktopAction(
            tool=tool,
            action=action,
            target=target,
            command_class=command_class,
            command=command,
            risk_class=risk_class,
        )
    )
    return actions


def desktop_action_from_request(request: ToolRequest) -> DesktopAction | None:
    actions = desktop_actions_from_request(request)
    return actions[-1] if actions else None


def classify_command(argv_raw: object) -> str:
    if not isinstance(argv_raw, list) or not argv_raw:
        return "malformed"
    first = argv_raw[0]
    if not isinstance(first, str) or not first.strip():
        return "malformed"
    executable = Path(first.strip()).name.lower()
    if executable in {"sudo", "su", "pkexec", "doas"}:
        return "privilege_escalation"
    if executable in {"mkfs", "fdisk", "parted", "dd", "grub-install", "update-grub"}:
        return "disk_boot"
    if executable in {"sh", "bash", "dash", "zsh", "fish"}:
        return "shell_indirection"
    if executable in {
        "env",
        "xargs",
        "nohup",
        "command",
        "timeout",
        "nice",
        "ionice",
        "chrt",
        "setsid",
        "stdbuf",
        "busybox",
        "systemd-run",
    }:
        return "shell_indirection"
    if executable in {"python", "python3"} and any(item in {"-c", "-m"} for item in argv_raw[1:]):
        return "shell_indirection"
    if executable in {"node", "perl", "ruby"} and any(
        item in {"-e", "--eval"} for item in argv_raw[1:]
    ):
        return "shell_indirection"
    if executable == "find" and any(item in {"-exec", "-execdir"} for item in argv_raw[1:]):
        return "shell_indirection"
    if executable in {"apt", "apt-get", "dnf", "yum", "pacman", "snap", "flatpak"}:
        return "package_management"
    if executable in {"systemctl", "service", "journalctl"}:
        return "service_management"
    if executable in {"kill", "pkill", "killall"}:
        return "process_management"
    if executable in {"curl", "wget", "ssh", "scp", "rsync"}:
        return "network"
    if executable == "git":
        subcommand = next(
            (str(item).lower() for item in argv_raw[1:] if isinstance(item, str) and item),
            "",
        )
        if subcommand in {"status", "log", "diff", "show", "branch", "rev-parse"}:
            return "read_only"
        return "filesystem_mutation"
    if executable in {"unzip"}:
        return "filesystem_mutation"
    if executable == "tar" and any(
        isinstance(item, str) and ("x" in item.lstrip("-") or item == "--extract")
        for item in argv_raw[1:]
    ):
        return "filesystem_mutation"
    if executable == "sed" and any(
        isinstance(item, str) and (item == "-i" or item.startswith("--in-place"))
        for item in argv_raw[1:]
    ):
        return "filesystem_mutation"
    if executable in {
        "rm",
        "mv",
        "cp",
        "install",
        "chmod",
        "chown",
        "ln",
        "truncate",
        "tee",
        "touch",
        "mkdir",
        "rmdir",
    }:
        return "filesystem_mutation"
    if executable in {"python", "python3", "pytest", "node", "npm", "npx", "make"}:
        return "project_execution"
    if executable in {
        "pwd",
        "ls",
        "find",
        "stat",
        "file",
        "du",
        "df",
        "grep",
        "rg",
        "head",
        "tail",
        "wc",
        "uname",
        "whoami",
        "id",
        "ps",
        "which",
        "realpath",
    }:
        return "read_only"
    return "unknown"


def command_risk_class(command_class: str) -> str:
    mapping = {
        "privilege_escalation": "privileged",
        "disk_boot": "destructive",
        "shell_indirection": "indirect",
        "package_management": "install",
        "service_management": "system",
        "process_management": "system",
        "network": "network",
        "project_execution": "arbitrary_code",
        "read_only": "read",
        "malformed": "malformed",
        "unknown": "unknown",
        "filesystem_mutation": "write",
    }
    return mapping.get(command_class, "unknown")


def _command_string(argv_raw: object) -> str | None:
    if not isinstance(argv_raw, list) or not argv_raw:
        return None
    if not all(isinstance(item, str) and item.strip() for item in argv_raw):
        return None
    return shlex.join([str(item) for item in argv_raw])


def _optional_string(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _optional_actions(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("scope.actions должен быть непустым списком операций")
    actions: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("scope.actions должен содержать только непустые строки")
        actions.append(item.strip())
    return tuple(actions)


def _validate_persistent_rule(rule: DesktopApprovalRule) -> None:
    if rule.scope.run_id is not None:
        raise ValueError("Run-scoped editing-грант не может быть persistent rule")
    if rule.scope.tool == "desktop_cleanup_unverified_launches":
        raise ValueError("Runtime cleanup policy недоступна для persistent Desktop rules")
    if rule.effect == "allow" and not rule.scope.supports_persistent_allow:
        raise ValueError("Persistent allow запрещён для unrestricted or sensitive Desktop scopes")
