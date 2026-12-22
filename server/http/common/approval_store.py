from __future__ import annotations

import asyncio

from core.approval_policy import ApprovalCategory
from core.desktop_policy import DesktopApprovalRule, same_desktop_grant
from server.agent_provider import AgentScope

# Bounded approval stores (E08 slice 72), same class as the
# session/folder/subscriber caps: approve-session pre-grants a
# scope with no hub session, so the drop callback never clears
# it, and session desktop rules accumulated without dedup or a
# limit. Capacity refusal is explicit and never evicts a live
# grant; existing scopes always update. Hub sessions are capped
# at 1000 total, so 4096 scopes leaves generous headroom for
# automation pre-grants.
MAX_APPROVAL_SCOPES = 4096
MAX_SESSION_DESKTOP_RULES_PER_SCOPE = 128
MAX_TOTAL_SESSION_DESKTOP_RULES = 4096


class ApprovalStoreCapacityError(RuntimeError):
    """A new approval scope or session desktop rule exceeds its budget."""


class SessionApprovalStore:
    def __init__(
        self,
        *,
        max_scopes: int = MAX_APPROVAL_SCOPES,
        max_desktop_rules_per_scope: int = MAX_SESSION_DESKTOP_RULES_PER_SCOPE,
        max_total_desktop_rules: int = MAX_TOTAL_SESSION_DESKTOP_RULES,
    ) -> None:
        self._approved: dict[AgentScope, set[ApprovalCategory]] = {}
        self._desktop_rules: dict[AgentScope, list[DesktopApprovalRule]] = {}
        self._lock = asyncio.Lock()
        self._max_scopes = max_scopes if max_scopes > 0 else MAX_APPROVAL_SCOPES
        self._max_desktop_rules_per_scope = (
            max_desktop_rules_per_scope
            if max_desktop_rules_per_scope > 0
            else MAX_SESSION_DESKTOP_RULES_PER_SCOPE
        )
        self._max_total_desktop_rules = (
            max_total_desktop_rules
            if max_total_desktop_rules > 0
            else MAX_TOTAL_SESSION_DESKTOP_RULES
        )

    def _check_new_scope_locked(self, scope: AgentScope) -> None:
        if scope in self._approved or scope in self._desktop_rules:
            return
        if len(set(self._approved) | set(self._desktop_rules)) >= self._max_scopes:
            raise ApprovalStoreCapacityError("approval scope capacity exceeded")

    async def approve(
        self, scope: AgentScope, categories: set[ApprovalCategory]
    ) -> set[ApprovalCategory]:
        async with self._lock:
            existing = self._approved.get(scope)
            if not categories:
                return set(existing) if existing is not None else set()
            if existing is None:
                self._check_new_scope_locked(scope)
                existing = set()
                self._approved[scope] = existing
            existing.update(categories)
            return set(existing)

    async def revoke(
        self, scope: AgentScope, categories: set[ApprovalCategory]
    ) -> set[ApprovalCategory]:
        async with self._lock:
            existing = self._approved.get(scope)
            if existing is None:
                return set()
            existing.difference_update(categories)
            if not existing:
                del self._approved[scope]
                return set()
            return set(existing)

    async def is_approved(self, scope: AgentScope) -> bool:
        async with self._lock:
            return bool(self._approved.get(scope))

    async def get_categories(self, scope: AgentScope) -> set[ApprovalCategory]:
        async with self._lock:
            return set(self._approved.get(scope, set()))

    async def add_desktop_rule(
        self,
        scope: AgentScope,
        rule: DesktopApprovalRule,
    ) -> list[DesktopApprovalRule]:
        if rule.source not in {"once", "session"}:
            raise ValueError("SessionApprovalStore принимает once/session desktop rules")
        async with self._lock:
            rules = list(self._desktop_rules.get(scope, []))
            # Session grants dedup exactly; once grants are
            # single-use and stay distinct.
            if rule.source == "session" and any(same_desktop_grant(item, rule) for item in rules):
                return rules
            if not rules and scope not in self._desktop_rules:
                self._check_new_scope_locked(scope)
            total = sum(len(items) for items in self._desktop_rules.values())
            if (
                len(rules) >= self._max_desktop_rules_per_scope
                or total >= self._max_total_desktop_rules
            ):
                raise ApprovalStoreCapacityError("session desktop rule capacity exceeded")
            rules.append(rule)
            self._desktop_rules[scope] = rules
            return list(rules)

    async def get_desktop_rules(self, scope: AgentScope) -> list[DesktopApprovalRule]:
        async with self._lock:
            return list(self._desktop_rules.get(scope, []))

    async def remove_desktop_rules(self, scope: AgentScope, rule_ids: set[str]) -> None:
        if not rule_ids:
            return
        async with self._lock:
            rules = self._desktop_rules.get(scope, [])
            remaining = [rule for rule in rules if rule.rule_id not in rule_ids]
            if remaining:
                self._desktop_rules[scope] = remaining
            else:
                self._desktop_rules.pop(scope, None)

    async def clear_desktop_rules(self, scope: AgentScope) -> None:
        async with self._lock:
            self._desktop_rules.pop(scope, None)

    async def clear_session(self, scope: AgentScope) -> None:
        async with self._lock:
            self._approved.pop(scope, None)
            self._desktop_rules.pop(scope, None)

    def clear_session_now(self, scope: AgentScope) -> None:
        """Synchronous drop for the session-prune callback.

        The callback runs under the hub lock while the session is
        being dropped; deferring the clear to a task would let a
        session recreated under the same id inherit (or lose) the
        previous incarnation's approvals depending on scheduling.
        Every async method above mutates these dicts without an
        await inside the lock, so a synchronous pop cannot
        interleave inside one of those critical sections.
        """
        self._approved.pop(scope, None)
        self._desktop_rules.pop(scope, None)
