from __future__ import annotations

import asyncio
import contextlib
import mimetypes
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlparse

from playwright.sync_api import (
    Browser,
    BrowserContext,
    CDPSession,
    ElementHandle,
    Frame,
    Locator,
    Page,
    Playwright,
    sync_playwright,
)
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from core.browser_lease import (
    BrowserProfileBusyError,
    BrowserProfileLease,
    BrowserProfileLeaseError,
)
from core.browser_service import (
    BrowserAutomationBackend,
    BrowserProfile,
    BrowserService,
    BrowserSessionCapacityError,
    acquire_browser_profile_lease,
    browser_origin_of_url,
    resolve_browser_profile_dir,
    validate_browser_profile_dir,
)
from core.desktop_security import DesktopPathSecurity
from core.postconditions import browser_expectation_digest
from core.user_auth import UserAuthRequest, UserAuthRequired
from shared.models import JSONValue, ToolRequest, ToolResult
from shared.sanitize import redact_url_secrets, redact_urls_in_text

__all__ = ["BrowserAutomationBackend", "DesktopBrowserTool", "PlaywrightBrowserBackend"]

MAX_BROWSER_TEXT_CHARS = 30_000
MAX_BROWSER_FIND_RESULTS = 50
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024
SENSITIVE_VALUE_MASK = "[redacted]"


class _SafeBrowserError(ValueError):
    """Internal browser error whose message is safe for model and logs.

    E02 secret boundary: only static messages raise this type — never
    interpolate an entered value, a page URL, a selector or a filesystem
    path into it. ``DesktopBrowserTool.handle`` passes the message
    through; every other exception is mapped to a stable code plus the
    exception type, because Playwright/backend exception text can embed
    the entered value or a URL secret.
    """


# E05-T03 fix-pass #3 (DOT [FINDING] P1 2026-12-08): операции, которые
# только наблюдают уже открытую сессию. Они никогда не запускают
# браузер: на холодной сессии (нет browser/context) наблюдение
# возвращает fail-closed вместо запуска Chromium — запрос с
# headless=false открыл бы видимое окно. Множество обязано совпадать
# с read_only_operations дескриптора desktop_browser
# (tools/tool_descriptors.py); дрейф ловит тест
# test_browser_read_only_operations_match_descriptor.
_READ_ONLY_OPERATIONS: frozenset[str] = frozenset({"snapshot", "read", "find", "wait", "tabs"})

# E02-T09 rework round 4: ожидание свежего URL ограничено.
# ``Page.evaluate`` в Playwright Python не имеет timeout: если JS
# страницы блокирует основной поток (бесконечный цикл), evaluate
# ждёт неограниченно и держит единственный Desktop executor при
# удержанном host lease, а отмена такой вызов не прерывает.
# ``wait_for_function`` с timeout прерывается драйвером даже на
# зависшей странице; по истечении — None (fail-closed, без
# fallback на устаревший кеш ``Page.url``).
FRESH_URL_TIMEOUT_MS = 3_000

# E02 masking remainder: mask/verify/restore JS runs through
# ``wait_for_function`` with a driver timeout, never bare
# ``evaluate`` (which has no timeout and would hang the single
# Desktop executor on a page with a blocked main thread, holding
# the profile lease). This is one budget for all masking work of
# an observation (mask + verify-before + verify-after across every
# frame; the read itself is excluded, it has the request timeout),
# not a per-call allowance that multiplies by frames and phases.
# Restore cleanup gets a separate budget of the same size. A
# timeout or JS error withholds the observation (fail-closed);
# restore is still attempted within its budget, and a failed or
# short restore withholds the result instead of silently leaving
# fields masked. The JSHandle ``json_value`` read of the already
# computed ``{count}`` result is a driver protocol read without
# its own timeout parameter; the budget bounds the page-JS waits.
MASKING_JS_TIMEOUT_MS = 3_000

# E02-T10: захват browser_state вокруг click/submit. Опрос состояния
# после действия идёт в пределах общего таймаута вызова; одно чтение
# ограничено, чтобы зависший JS страницы не держал executor.
BROWSER_STATE_POLL_MS = 100
BROWSER_STATE_READ_TIMEOUT_MS = 2_000
# Одно чтение числа сущностей: строгий ``element_handle`` ждёт
# появления элемента, поэтому probe ограничен отдельно от общего
# бюджета чтения — иначе отсутствующая сущность съедала бы весь
# остаток таймаута вызова на каждом чтении «до».
BROWSER_STATE_COUNT_PROBE_MS = 500

# E02-T09 rework round 5: origin документа элемента нельзя читать
# evaluate в main world страницы — скрипт cross-origin iframe может
# подменить ``ownerDocument``/``window.origin`` через
# ``Object.defineProperty`` и вернуть гранту чужой origin как свой.
# Вместо этого init-скрипт контекста при создании каждого документа
# (до любых скриптов страницы) фиксирует ``window.origin`` в
# non-configurable свойстве: значение нельзя переопределить или
# удалить из JS страницы. CDP isolated world не используется: вызовы
# CDP-сессии (``Page.getFrameTree``/``Runtime.evaluate``) не имеют
# timeout и неограниченно висят на фрейме с заблокированным основным
# потоком (проверено на Playwright 1.62), а чтение запечатанного
# значения через ``wait_for_function`` ограничено timeout драйвера.
# E02-T10 rework round 3: тем же init-скриптом запечатывается токен
# непрерывности документа. ``performance.timeOrigin`` страница может
# переопределить одинаковым значением на исходном и целевом
# документах — чтение в main world вернуло бы одинаковый токен для
# разных документов и склеило бы наблюдение через навигацию. Токен
# генерируется при создании документа до скриптов страницы и
# уникален для каждого документа; same-document изменения URL
# (pushState/hash) init-скрипт не перезапускают — токен стабилен.
_DOCUMENT_ORIGIN_PROPERTY = "__slavikai_document_origin__"
_DOCUMENT_TOKEN_PROPERTY = "__slavikai_document_token__"
# E02 masking remainder: a closed shadow root is invisible to page JS
# (``el.shadowRoot`` is null, exactly like no shadow root), so masking
# cannot reach fields inside it and verify cannot confirm their
# absence. The init script therefore wraps ``attachShadow`` before
# any page script runs and records closed-root hosts as WeakRefs in
# a closure the page cannot mutate; only a sealed count accessor is
# exposed. WeakRefs so tracking never retains a removed component
# or its shadow subtree on a long-lived page, including non-strict
# observations that never call the accessor. Pruning removes only
# dead WeakRefs: a live detached host may be inserted into the
# document later and must stay registered; the accessor counts
# currently connected hosts.
# Strict masking withholds the observation when the count is
# non-zero (or the accessor is missing: absence unconfirmed).
# The registry alone is not complete (checked on real Chromium):
# declarative shadow DOM (``<template shadowrootmode="closed">``,
# parser / ``setHTMLUnsafe`` / ``setHTML``), a root attached
# through another realm's ``attachShadow`` after that realm's
# frame is removed, and a clone of a clonable closed root all
# bypass it, and a MutationObserver in the init script never sees
# the declarative template (the parser consumes it before the
# host insertion is reported). Strict masking therefore also
# counts closed roots through CDP ``DOM.getDocument`` with
# ``pierce=True`` (``shadowRootType == "closed"``, open and
# user-agent roots ignored, iframe ``contentDocument`` followed,
# inert ``templateContent`` not followed), which sees every
# connected closed root however it was created; removing the
# host removes it from that tree. The CDP calls (session creation
# and ``DOM.getDocument``) have no driver timeout in Playwright
# 1.62 and hang on a frame whose main thread is blocked (checked
# on Chromium, including ``CDPSession.detach``, which is therefore
# never called), so they run only after the JS mask/verify phase
# succeeded in every frame, and each is bounded by the remaining
# masking budget: a watchdog thread cancels the driver task when
# the budget expires (``_bounded_cdp_call``), which releases the
# single desktop executor with a static refusal instead of hanging
# it — a main thread that blocks between the JS verify and the
# CDP request included; if the task is not recognized by
# qualname, the watchdog escalates to every task created during
# the call. If the driver loop cannot be identified for that
# cancellation, the CDP call is refused before it starts
# (fail-closed), never run unbounded. Honest remainder: this is
# cancellation of the identified/escalated driver task (verified
# on real Chromium), not a hard deadline for a driver loop that
# cannot process cancellation at all, and
# non-strict masking does not withhold on closed roots
# (aria_snapshot/inner_text do not pierce them, checked on
# Chromium).
_CLOSED_SHADOW_COUNT_PROPERTY = "__slavikai_closed_shadow_count__"
_DOCUMENT_ORIGIN_INIT_SCRIPT = (
    "try { Object.defineProperty(window, "
    f'"{_DOCUMENT_ORIGIN_PROPERTY}", '
    "{ value: window.origin, configurable: false, writable: false, "
    "enumerable: false }); } catch (e) {} "
    "try { Object.defineProperty(window, "
    f'"{_DOCUMENT_TOKEN_PROPERTY}", '
    "{ value: String(performance.timeOrigin) + ':' + Math.random() + ':' + Math.random(), "
    "configurable: false, writable: false, enumerable: false }); } catch (e) {} "
    "try { const closedHosts = []; "
    "const pruneClosedHosts = () => { let connected = 0; "
    "for (let i = closedHosts.length - 1; i >= 0; i--) { "
    "const host = closedHosts[i].deref(); "
    "if (!host) closedHosts.splice(i, 1); "
    "else if (host.isConnected) connected += 1; } "
    "return connected; }; "
    "const attachShadow = Element.prototype.attachShadow; "
    "Element.prototype.attachShadow = function(init) { "
    "const root = attachShadow.call(this, init); "
    "if (init && init.mode === 'closed') { "
    "pruneClosedHosts(); closedHosts.push(new WeakRef(this)); } "
    "return root; }; "
    "Object.defineProperty(window, "
    f'"{_CLOSED_SHADOW_COUNT_PROPERTY}", '
    "{ value: pruneClosedHosts, "
    "configurable: false, writable: false, enumerable: false }); "
    "} catch (e) {}"
)

# E02-T04: Playwright aria_snapshot печатает value текстовых полей, включая
# type=password (проверено на Chromium 2026-11-19). Перед снимком значения
# чувствительных полей временно подменяются маской и сразу восстанавливаются:
# снимок модели и tool log никогда не видят пароль или MFA-код. Для обычного
# snapshot критерий — структурные признаки поля (type=password,
# autocomplete), без угадывания по тексту страницы. Для observation после
# ручного входа (``_finish_login_handoff``) этого мало: MFA-форма может
# держать код в обычном текстовом поле без autocomplete, и структурно такое
# поле неотличимо от любого другого. Поэтому там маскируются ВСЕ непустые
# текстовые поля, а если отсутствие секретов подтвердить нельзя — snapshot
# модели не уходит (fail-closed, см. _VERIFY_ALL_MASKED_JS).
# E02-T04 rework round 3: строгая маскировка — свойство состояния сессии,
# а не одной операции _finish_login_handoff(). После «Готово» MFA-код может
# остаться в обычном поле той же страницы, и следующий обычный snapshot
# отдал бы его модели. Поэтому страница ручного входа остаётся в строгом
# режиме (``_strict_masking_pages``) до её закрытия; все model-visible
# observations этой страницы идут через строгую маскировку. Другие
# страницы сессии не затронуты: обычный просмотр не теряет содержимое
# полей, а выход из строгого режима — явное закрытие вкладки, не тихое
# ослабление по таймеру или навигации.
# Все скрипты маскировки возвращают объект ``{count: n}``: вызов идёт
# через ``wait_for_function`` (driver timeout, см.
# MASKING_JS_TIMEOUT_MS), а он поллит до truthy — голый 0 или
# undefined заставили бы его повторять скрипт до таймаута.
# contenteditable: aria_snapshot и inner_text печатают его текст как
# обычный текст страницы, поэтому введённый секрет там утекал мимо
# input/textarea. Маскируется только корень редактирования
# (isContentEditable, родитель не редактируем): вложенные
# contenteditable и contenteditable=false-острова покрыты корнем.
# Маскируются только текстовые узлы (первый — маской, остальные —
# пустыми), оригиналы в stash парами [узел, текст]: замена innerHTML
# уничтожила бы потомков, включая shadow hosts, чьё shadow-содержимое
# восстановлением innerHTML не вернуть. Вложенный editable-корень
# через contenteditable=false-остров делит текстовые узлы с внешним:
# узел stash-ит только первый корень в порядке документа, полностью
# покрытый внутренний корень stash не получает и не считается —
# иначе его stash сохранил бы уже маску и restore вернул бы маску
# поверх восстановленного оригинала.
_MASK_SENSITIVE_JS = """(mask) => {
  const maskedTextNodes = new Set();
  const tokens = new Set(['current-password', 'new-password', 'one-time-code']);
  const sensitive = (el) => {
    const auto = (el.getAttribute('autocomplete') || '').toLowerCase().split(/\\s+/);
    return auto.some((token) => tokens.has(token));
  };
  const editableRoot = (el) =>
    el.isContentEditable && !(el.parentElement && el.parentElement.isContentEditable);
  let masked = 0;
  const visit = (root) => {
    for (const el of root.querySelectorAll('input, textarea')) {
      if (!(el.type === 'password' || sensitive(el))) continue;
      if (!el.value || el.__slavikaiMasked !== undefined) continue;
      el.__slavikaiMasked = el.value;
      el.value = mask;
      masked += 1;
    }
    for (const el of root.querySelectorAll('[contenteditable]')) {
      if (!editableRoot(el) || !sensitive(el)) continue;
      if (!el.textContent.trim() || el.__slavikaiMaskedContent !== undefined) continue;
      const walker = el.ownerDocument.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      const stash = [];
      let node;
      while ((node = walker.nextNode())) {
        if (maskedTextNodes.has(node)) continue;
        maskedTextNodes.add(node);
        stash.push([node, node.data]);
      }
      if (!stash.length) continue;
      el.__slavikaiMaskedContent = stash;
      stash.forEach(([textNode], index) => { textNode.data = index === 0 ? mask : ''; });
      masked += 1;
    }
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) visit(el.shadowRoot);
    }
  };
  visit(document);
  return {count: masked};
}"""
# Restore считается только когда оригинал подтверждённо вернулся в
# актуальное содержимое документа: stash удаляется после проверки.
# Если страница/редактор заменили узлы во время чтения
# (replaceChildren новым узлом с маской), сохранённые текстовые
# узлы отсоединены — запись в них оригинал в форму не возвращает и
# restored не считается; stash остаётся. То же для input/textarea:
# присвоение value может молча не сработать (getter-only), поэтому
# значение перечитывается. Элемент, целиком заменённый/удалённый во
# время чтения, restore-скрипт вообще не видит — это ловит Python
# сравнением restored >= masked по каждому фрейму.
_RESTORE_SENSITIVE_JS = """() => {
  let restored = 0;
  const visit = (root) => {
    for (const el of root.querySelectorAll('input, textarea')) {
      if (el.__slavikaiMasked === undefined) continue;
      el.value = el.__slavikaiMasked;
      if (el.value !== el.__slavikaiMasked) continue;
      delete el.__slavikaiMasked;
      restored += 1;
    }
    // По всем элементам, не по [contenteditable]: атрибут могли снять
    // во время чтения, а stash обязан восстановиться.
    for (const el of root.querySelectorAll('*')) {
      if (el.__slavikaiMaskedContent !== undefined) {
        const stash = el.__slavikaiMaskedContent;
        const attached = stash.every(
          ([textNode]) => textNode.isConnected && el.contains(textNode)
        );
        if (attached) {
          for (const [textNode, data] of stash) textNode.data = data;
          if (stash.every(([textNode, data]) => textNode.data === data)) {
            delete el.__slavikaiMaskedContent;
            restored += 1;
          }
        }
      }
      if (el.shadowRoot) visit(el.shadowRoot);
    }
  };
  visit(document);
  return {count: restored};
}"""
# Проверка после маскировки: сколько чувствительных полей всё ещё держат
# реальное значение (включая открытые shadow roots и чувствительные
# contenteditable). Ноль — маскировка подтверждена; иначе snapshot
# модели не уходит (fail-closed).
_VERIFY_MASKED_JS = """(mask) => {
  const tokens = new Set(['current-password', 'new-password', 'one-time-code']);
  const sensitive = (el) => {
    const auto = (el.getAttribute('autocomplete') || '').toLowerCase().split(/\\s+/);
    return auto.some((token) => tokens.has(token));
  };
  const editableRoot = (el) =>
    el.isContentEditable && !(el.parentElement && el.parentElement.isContentEditable);
  let exposed = 0;
  const visit = (root) => {
    for (const el of root.querySelectorAll('input, textarea')) {
      if ((el.type === 'password' || sensitive(el)) && el.value && el.value !== mask) {
        exposed += 1;
      }
    }
    for (const el of root.querySelectorAll('[contenteditable]')) {
      if (!editableRoot(el) || !sensitive(el)) continue;
      const text = el.textContent.trim();
      if (text && text !== mask) exposed += 1;
    }
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) visit(el.shadowRoot);
    }
  };
  visit(document);
  return {count: exposed};
}"""
# Строгая маскировка для observation после ручного входа: ВСЕ непустые
# текстовые поля (input и textarea, кроме file — ему value не присвоить)
# и ВСЕ непустые contenteditable-корни, включая открытые shadow roots.
# MFA-код в обычном поле без autocomplete="one-time-code" структурно
# неотличим от любого текста, поэтому после handoff модели не уходит
# ни одно введённое значение.
_MASK_ALL_TEXT_FIELDS_JS = """(mask) => {
  const maskedTextNodes = new Set();
  const editableRoot = (el) =>
    el.isContentEditable && !(el.parentElement && el.parentElement.isContentEditable);
  let masked = 0;
  const visit = (root) => {
    for (const el of root.querySelectorAll('input, textarea')) {
      if (el.type === 'file' || !el.value || el.__slavikaiMasked !== undefined) continue;
      el.__slavikaiMasked = el.value;
      el.value = mask;
      masked += 1;
    }
    for (const el of root.querySelectorAll('[contenteditable]')) {
      if (!editableRoot(el)) continue;
      if (!el.textContent.trim() || el.__slavikaiMaskedContent !== undefined) continue;
      const walker = el.ownerDocument.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      const stash = [];
      let node;
      while ((node = walker.nextNode())) {
        if (maskedTextNodes.has(node)) continue;
        maskedTextNodes.add(node);
        stash.push([node, node.data]);
      }
      if (!stash.length) continue;
      el.__slavikaiMaskedContent = stash;
      stash.forEach(([textNode], index) => { textNode.data = index === 0 ? mask : ''; });
      masked += 1;
    }
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) visit(el.shadowRoot);
    }
  };
  visit(document);
  return {count: masked};
}"""
# Подтверждение строгой маскировки: ни одно текстовое поле и ни один
# contenteditable-корень не держат реальное значение, и в документе нет
# зарегистрированных closed shadow roots (их содержимое маскировке
# недоступно — отсутствие секретов подтвердить нельзя, observation
# запрещён, а не молча пропущен). Отсутствующий accessor реестра —
# тоже неподтверждённость. Ноль — snapshot безопасен.
_VERIFY_ALL_MASKED_JS = """(mask) => {
  const editableRoot = (el) =>
    el.isContentEditable && !(el.parentElement && el.parentElement.isContentEditable);
  let exposed = 0;
  const visit = (root) => {
    for (const el of root.querySelectorAll('input, textarea')) {
      if (el.type === 'file') continue;
      if (el.value && el.value !== mask) exposed += 1;
    }
    for (const el of root.querySelectorAll('[contenteditable]')) {
      if (!editableRoot(el)) continue;
      const text = el.textContent.trim();
      if (text && text !== mask) exposed += 1;
    }
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) visit(el.shadowRoot);
    }
  };
  visit(document);
  try {
    const closedCount = window.__slavikai_closed_shadow_count__;
    exposed += typeof closedCount === 'function' ? closedCount() : 1;
  } catch (e) {
    exposed += 1;
  }
  return {count: exposed};
}"""


class DesktopBrowserTool:
    """Thin adapter: request validation and cancellation, then the service.

    Session lifecycle (which backend serves which profile, creation on first
    use, teardown on close) lives in :class:`BrowserService`; this tool
    holds no backend itself. ``service``/``profile`` are injectable so one
    service can be shared; by default the tool builds its own service with
    the owner's default profile. The default backend is persistent (E02-T02):
    one dedicated ``user_data_dir`` per profile, resolved from profile
    identity only — a request can never select an arbitrary directory, and
    the owner's main Chrome profile is never used. The default persistent
    backend also takes the profile's active-writer lease (E02-T03): a
    second run on the same profile fails with ``profile_busy`` instead of
    starting a second Chromium on one ``user_data_dir``.
    """

    def __init__(
        self,
        security: DesktopPathSecurity,
        *,
        backend_factory: Callable[[], BrowserAutomationBackend] | None = None,
        cancelled: Callable[[], bool] | None = None,
        service: BrowserService | None = None,
        profile: BrowserProfile | None = None,
        profile_root: Path | None = None,
    ) -> None:
        self._security = security
        self._cancelled = cancelled or (lambda: False)
        self._profile = profile or BrowserProfile.default()
        if service is not None:
            self._service = service
        else:
            lease_provider: Callable[[BrowserProfile], BrowserProfileLease] | None = None
            if backend_factory is None:

                def _lease_for(profile: BrowserProfile) -> BrowserProfileLease:
                    return acquire_browser_profile_lease(profile, root=profile_root)

                lease_provider = _lease_for
            self._service = BrowserService(
                self._make_backend_factory(backend_factory, profile_root),
                lease_provider=lease_provider,
            )

    def _make_backend_factory(
        self,
        backend_factory: Callable[[], BrowserAutomationBackend] | None,
        profile_root: Path | None,
    ) -> Callable[[BrowserProfile], BrowserAutomationBackend]:
        if backend_factory is not None:
            supplied = backend_factory

            def _from_supplied(_profile: BrowserProfile) -> BrowserAutomationBackend:
                return supplied()

            return _from_supplied

        def _persistent(profile: BrowserProfile) -> BrowserAutomationBackend:
            return PlaywrightBrowserBackend(
                self._security,
                cancelled=self._cancelled,
                user_data_dir=resolve_browser_profile_dir(profile, root=profile_root),
                profile_root=profile_root,
            )

        return _persistent

    def current_origin(self, page_id: str | None = None) -> str | None:
        """Origin фактической целевой страницы профиля (E02-T09)."""
        return self._service.current_origin(self._profile, page_id)

    def handle(self, request: ToolRequest) -> ToolResult:
        if self._cancelled():
            return ToolResult.failure("Browser operation cancelled before execution.")
        operation = _operation(request, default="snapshot")
        if operation in {"input", "select"} and request.expected_browser_origin is not None:
            # E02-T09: повторная проверка origin непосредственно перед
            # исполнением. Redirect, ручной переход или переключение
            # вкладки между policy-решением и исполнением меняют
            # фактический origin — действие не выполняется по старому
            # разрешению, policy переоценивается на следующем вызове.
            page_id_raw = request.args.get("page_id")
            page_id_hint = (
                page_id_raw.strip()
                if isinstance(page_id_raw, str) and page_id_raw.strip()
                else None
            )
            actual_origin = self.current_origin(page_id_hint)
            if actual_origin != request.expected_browser_origin:
                return ToolResult.failure(
                    "Browser origin changed since the policy decision "
                    f"(expected {request.expected_browser_origin}, "
                    f"actual {actual_origin or 'unknown'}); "
                    "the edit was not executed and policy must be re-evaluated."
                )
        try:
            return self._service.handle(self._profile, request)
        except BrowserSessionCapacityError:
            # Stable code like profile_busy; no principal, profile or
            # count of other sessions reaches the model or tool log.
            return ToolResult.failure(
                "browser_capacity_exceeded: too many live browser sessions; "
                "close another browser session first",
                meta={
                    "reason_code": "browser_capacity_exceeded",
                    "error_type": "BrowserSessionCapacityError",
                },
            )
        except BrowserProfileBusyError:
            # Recognizable stable code (consumers/tests match
            # ``profile_busy``); holder pid and raw text stay out.
            return ToolResult.failure(
                "profile_busy: browser profile is held by another run",
                meta={"reason_code": "profile_busy", "error_type": "BrowserProfileBusyError"},
            )
        except _SafeBrowserError as exc:
            return ToolResult.failure(
                str(exc),
                meta={"reason_code": "browser_error", "error_type": "_SafeBrowserError"},
            )
        except PlaywrightTimeoutError:
            return ToolResult.failure(
                "Browser operation timed out.",
                meta={"reason_code": "browser_timeout", "error_type": "PlaywrightTimeoutError"},
            )
        except BrowserProfileLeaseError:
            return ToolResult.failure(
                "Browser profile lease could not be taken.",
                meta={
                    "reason_code": "profile_lease_error",
                    "error_type": "BrowserProfileLeaseError",
                },
            )
        except (OSError, RuntimeError, ValueError, PlaywrightError) as exc:
            # Raw exception text never reaches the model or the tool log:
            # it can embed the entered value or a URL secret.
            return ToolResult.failure(
                f"Browser automation failed ({type(exc).__name__}).",
                meta={
                    "reason_code": "browser_automation_failed",
                    "error_type": type(exc).__name__,
                },
            )

    def close(self) -> None:
        self._service.close(self._profile)

    def close_confirmed(self) -> bool:
        return self._service.close_confirmed(self._profile)


_CDP_CALL = TypeVar("_CDP_CALL")
# Driver tasks a strict-masking CDP wait can block in. The sync API
# exposes no timeout for either call (Playwright 1.62), so the
# watchdog below identifies the task by coroutine qualname.
_CDP_TASK_QUALNAMES = ("BrowserContext.new_cdp_session", "CDPSession.send")


class PlaywrightBrowserBackend:
    """Playwright backend with a dedicated persistent profile per session.

    With ``user_data_dir`` the backend starts a persistent context
    (``launch_persistent_context``): cookies, local storage and logins live
    in that directory and survive a browser restart. Without it the backend
    keeps the old disposable behaviour (``launch`` + ``new_context``).
    The directory is validated at construction to live under the dedicated
    browser profile root, so the owner's main Chrome profile can never be
    selected and no foreign profile data is ever read or copied.
    """

    def __init__(
        self,
        security: DesktopPathSecurity,
        *,
        cancelled: Callable[[], bool],
        user_data_dir: Path | None = None,
        profile_root: Path | None = None,
    ) -> None:
        self._security = security
        self._cancelled = cancelled
        self._user_data_dir = (
            validate_browser_profile_dir(user_data_dir, root=profile_root)
            if user_data_dir is not None
            else None
        )
        # A persistent context owns its browser: closing the context already
        # closes the browser, so the browser must not be closed twice.
        self._owns_browser = user_data_dir is None
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._pages: dict[str, Page] = {}
        self._active_page_id: str | None = None
        # E02-T04: активная попытка ручного входа (attempt_id, page_id).
        self._handoff: tuple[str, str] | None = None
        # E02-T04 rework round 3: страницы в строгом режиме маскировки.
        # Включается при открытии окна ручного входа, снимается только при
        # закрытии страницы (close_tab/close) — секреты, введённые вручную,
        # могут оставаться в полях страницы после «Готово».
        self._strict_masking_pages: set[str] = set()
        # E02 declarative closed shadow: CDP-сессии строгой проверки
        # по page_id. Сессия кешируется и никогда не detach-ится:
        # detach на зависшем main thread висит без таймаута
        # (проверено на Chromium); закрытие страницы/контекста
        # убивает сессию само, здесь только сбрасывается ссылка.
        self._cdp_sessions: dict[str, CDPSession] = {}
        # E02-T04 rework: ошибка неподтверждённого закрытия Chromium. Пока она
        # сохранена, close() не превращается в подтверждённое закрытие, а
        # новый контекст на этом профиле не стартует.
        self._close_error: BaseException | None = None

    def handle(self, request: ToolRequest) -> ToolResult:
        operation = _operation(request, default="snapshot")
        if operation == "login_handoff":
            return self._login_handoff(request)
        if request.user_auth_resume is not None:
            raise _SafeBrowserError("user_auth_resume is only valid for login_handoff")
        if operation == "start":
            self._ensure_started(request)
            return ToolResult.success(
                {
                    "output": "Browser automation session started.",
                    "operation": operation,
                    "pages": self._tab_items(),
                }
            )
        if operation in _READ_ONLY_OPERATIONS:
            # Наблюдение не запускает браузер (см. _READ_ONLY_OPERATIONS):
            # для read-only нужен уже открытый контекст либо доверенный
            # факт запуска; иначе — fail-closed, без эффекта.
            if not self._is_started():
                return ToolResult.failure(
                    "Browser session is not started; an observation cannot start it. "
                    "Call start first."
                )
        elif operation == "close":
            # Закрытие тоже не запускает браузер: на холодной сессии
            # закрывать нечего, а запуск Chromium ради немедленного
            # закрытия — тот же класс побочного эффекта.
            # На тёплой сессии отмена проверяется до эффекта: close
            # после отмены не должен закрывать браузер (DOT [FINDING]
            # 2026-12-08 — регрессия fix-pass #3).
            if self._is_started() and self._cancelled():
                return ToolResult.failure("Browser operation cancelled.")
            started = self._is_started()
            self.close()
            if not started:
                # Холодная сессия: закрывать было нечего. Это подтверждённое
                # отсутствие эффекта, а не изменение состояния, поэтому
                # ``verified`` (доказательство изменения) не ставится
                # (DOT [FINDING] P2, E05-T03). Факт — ``already_closed``.
                return ToolResult.success(
                    {
                        "output": "Browser automation session was already closed.",
                        "operation": operation,
                        "already_closed": True,
                        "changed": False,
                    }
                )
            return ToolResult.success(
                {
                    "output": "Browser automation session closed.",
                    "operation": operation,
                    "changed": True,
                    "verified": True,
                }
            )
        else:
            self._ensure_started(request)
        if self._cancelled():
            return ToolResult.failure("Browser operation cancelled.")
        if operation in {"open", "new_tab"}:
            return self._open(request)
        if operation == "navigate":
            page_id, page = self._page(request)
            return self._navigate(page_id, page, _required_url(request), request=request)
        if operation == "snapshot":
            page_id, page = self._page(request)
            return ToolResult.success(
                {"operation": operation, **self._observation(page_id, page, request)}
            )
        if operation == "read":
            page_id, page = self._page(request)
            locator = _locator(page, request)
            # inner_text goes through the same mask/verify/restore as
            # snapshot: a locator can target a field itself (textarea,
            # strict-masking page), and its value must not reach the
            # model just because the read path skipped masking.
            with self._masked_fields(page_id, page) as (masked, strict):
                text = redact_urls_in_text(locator.inner_text(timeout=_timeout_ms(request)))
            visible, truncated = _truncate(text)
            return ToolResult.success(
                {
                    "output": visible,
                    "operation": operation,
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                    "text": visible,
                    "truncated": truncated,
                    "total_chars": len(text),
                    "masked_sensitive_fields": masked,
                    "strict_masking": strict,
                }
            )
        if operation == "find":
            return self._find(request)
        if operation == "click":
            page_id, page = self._page(request)
            before_url = page.url
            declaration = _browser_state_declaration(request)
            deadline = time.monotonic() + _timeout_ms(request) / 1000
            capture = (
                self._begin_browser_state_capture(page_id, page, declaration, deadline=deadline)
                if declaration is not None
                else None
            )
            click_timeout = _timeout_ms(request)
            if declaration is not None:
                click_timeout = max(1.0, (deadline - time.monotonic()) * 1000)
            # Захват «до» мог занять секунды: отмена, пришедшая во
            # время чтений, обязана остановить действие до его начала.
            if self._cancelled():
                return ToolResult.failure("Browser operation cancelled.")
            _locator(page, request).click(timeout=click_timeout)
            url_after = before_url
            settled = True
            try:
                page.wait_for_timeout(50)
                url_after = page.url
            except Exception:  # noqa: BLE001 - наблюдение после успешного действия
                if declaration is None:
                    raise
                # Вкладка закрылась после успешного действия: фактов
                # захвата не будет, результат остаётся неподтверждённым
                # (UNVERIFIED), а не failure самого действия.
                settled = False
            data: dict[str, JSONValue] = {
                "output": "Browser element clicked; inspect resulting page state.",
                "operation": operation,
                "page_id": page_id,
                "before_url": redact_url_secrets(before_url),
                "url": redact_url_secrets(url_after),
                "requires_followup_observation": True,
            }
            if declaration is not None and capture is not None and settled:
                facts = self._finish_browser_state_capture(
                    page, declaration, capture[0], capture[1], deadline=deadline
                )
                if facts is not None:
                    data["browser_state"] = facts
            return ToolResult.success(data)
        if operation == "input":
            page_id, page = self._page(request)
            origin_failure = self._origin_recheck_failure(page, request)
            if origin_failure is not None:
                return origin_failure
            value = _required_string(request, "value", allow_empty=True)
            locator = _locator(page, request)
            handle, element_failure = self._verified_element_handle(locator, request)
            if element_failure is not None:
                return element_failure
            # STOP recheck: element verification can wait; a cancellation
            # that arrived during it must stop the mutation itself.
            if self._cancelled():
                return ToolResult.failure("Browser operation cancelled.")
            if handle is not None:
                # Мутация привязана к проверенному элементу: handle.fill
                # не разрешает селектор заново, смена документа между
                # проверкой и вводом даёт detached-ошибку, а не ввод в
                # чужой документ по старому гранту.
                handle.fill(value, timeout=_timeout_ms(request))
                verified = handle.input_value(timeout=_timeout_ms(request)) == value
            else:
                locator.fill(value, timeout=_timeout_ms(request))
                verified = locator.input_value(timeout=_timeout_ms(request)) == value
            if not verified:
                return ToolResult.failure("Browser input verification failed.")
            return ToolResult.success(
                {
                    "output": "Browser input filled and verified.",
                    "operation": operation,
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                    # No value, length or hash: an unsalted sha256 of a
                    # password/OTP is offline brute-forceable, and the
                    # result goes to the model and logs. ``verified``
                    # (read-back equality inside the tool) is the fact.
                    "verified": True,
                }
            )
        if operation == "select":
            page_id, page = self._page(request)
            origin_failure = self._origin_recheck_failure(page, request)
            if origin_failure is not None:
                return origin_failure
            value = _required_string(request, "value")
            locator = _locator(page, request)
            handle, element_failure = self._verified_element_handle(locator, request)
            if element_failure is not None:
                return element_failure
            if self._cancelled():
                return ToolResult.failure("Browser operation cancelled.")
            if handle is not None:
                # Как и fill: выбор выполняется на проверенном элементе,
                # без повторного разрешения селектора в новом документе.
                selected = handle.select_option(
                    value=value,
                    timeout=_timeout_ms(request),
                )
            else:
                selected = locator.select_option(
                    value=value,
                    timeout=_timeout_ms(request),
                )
            verified = value in selected
            if not verified:
                return ToolResult.failure("Browser select verification failed.")
            return ToolResult.success(
                {
                    "output": "Browser option selected and verified.",
                    "operation": operation,
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                    # Selected raw values stay out for the same reason
                    # as input values; ``verified`` is the fact.
                    "verified": True,
                }
            )
        if operation == "submit":
            page_id, page = self._page(request)
            before_url = page.url
            declaration = _browser_state_declaration(request)
            deadline = time.monotonic() + _timeout_ms(request) / 1000
            capture = (
                self._begin_browser_state_capture(page_id, page, declaration, deadline=deadline)
                if declaration is not None
                else None
            )
            submit_timeout = _timeout_ms(request)
            if declaration is not None:
                submit_timeout = max(1.0, (deadline - time.monotonic()) * 1000)
            # Захват «до» мог занять секунды: отмена, пришедшая во
            # время чтений, обязана остановить действие до его начала.
            if self._cancelled():
                return ToolResult.failure("Browser operation cancelled.")
            _locator(page, request).press("Enter", timeout=submit_timeout)
            url_after = before_url
            settled = True
            try:
                page.wait_for_timeout(50)
                url_after = page.url
            except Exception:  # noqa: BLE001 - наблюдение после успешного действия
                if declaration is None:
                    raise
                # Вкладка закрылась после успешного действия: фактов
                # захвата не будет, результат остаётся неподтверждённым
                # (UNVERIFIED), а не failure самого действия.
                settled = False
            data = {
                "output": "Browser form submitted; inspect resulting page state.",
                "operation": operation,
                "page_id": page_id,
                "before_url": redact_url_secrets(before_url),
                "url": redact_url_secrets(url_after),
                "requires_followup_observation": True,
            }
            if declaration is not None and capture is not None and settled:
                facts = self._finish_browser_state_capture(
                    page, declaration, capture[0], capture[1], deadline=deadline
                )
                if facts is not None:
                    data["browser_state"] = facts
            return ToolResult.success(data)
        if operation == "wait":
            page_id, page = self._page(request)
            locator = _locator(page, request)
            state = _optional_string(request, "state") or "visible"
            if state not in {"attached", "detached", "visible", "hidden"}:
                return ToolResult.failure("state must be attached|detached|visible|hidden")
            locator.wait_for(state=state, timeout=_timeout_ms(request))  # type: ignore[arg-type]
            return ToolResult.success(
                {
                    "output": f"Browser wait condition reached: {state}.",
                    "operation": operation,
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                    "state": state,
                    "verified": True,
                }
            )
        if operation == "tabs":
            return ToolResult.success(
                {
                    "output": "Browser tabs listed.",
                    "operation": operation,
                    "items": self._tab_items(),
                }
            )
        if operation == "switch_tab":
            page_id, page = self._page(request, require_explicit=True)
            page.bring_to_front()
            self._active_page_id = page_id
            return ToolResult.success(
                {
                    "output": f"Switched to {page_id}.",
                    "operation": operation,
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                }
            )
        if operation == "close_tab":
            page_id, page = self._page(request, require_explicit=True)
            page.close()
            self._pages.pop(page_id, None)
            # Страница закрыта — строгий режим маскировки для неё окончен.
            self._strict_masking_pages.discard(page_id)
            self._cdp_sessions.pop(page_id, None)
            self._active_page_id = next(iter(self._pages), None)
            return ToolResult.success(
                {
                    "output": f"Closed browser tab {page_id}.",
                    "operation": operation,
                    "page_id": page_id,
                    "verified": page_id not in self._pages,
                }
            )
        if operation == "download":
            return self._download(request)
        return ToolResult.failure(
            "operation must be start|open|new_tab|navigate|snapshot|read|find|click|input|"
            "select|submit|wait|tabs|switch_tab|close_tab|download|close|login_handoff"
        )

    @staticmethod
    def _run_masking_js(frame: Frame, js: str, *, failure: str, budget_seconds: list[float]) -> int:
        """One masking script in one frame, bounded by the driver.

        ``wait_for_function`` instead of bare ``evaluate``: on a page
        whose main thread is blocked the driver raises TimeoutError
        instead of hanging the executor. ``budget_seconds`` is the
        shared remaining masking budget of the observation (one
        element, mutated): each call gets at most what is left, so
        frames and phases cannot multiply the wait. An exhausted
        budget refuses without calling the driver. The scripts
        return ``{count: n}`` (truthy even for zero, so the poll
        runs the script exactly once). Any error, timeout or
        malformed result is a static-message refusal — raw
        Playwright/JS error text can embed page content and never
        reaches the model.
        """
        remaining_ms = budget_seconds[0] * 1000
        if remaining_ms <= 0:
            raise _SafeBrowserError(failure)
        started = time.monotonic()
        try:
            handle = frame.wait_for_function(
                js,
                arg=SENSITIVE_VALUE_MASK,
                timeout=min(float(MASKING_JS_TIMEOUT_MS), remaining_ms),
            )
            value = handle.json_value()
        except Exception as exc:  # noqa: BLE001 - mapped to static refusal
            raise _SafeBrowserError(failure) from exc
        finally:
            budget_seconds[0] -= time.monotonic() - started
        if not isinstance(value, dict):
            raise _SafeBrowserError(failure)
        count = value.get("count")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise _SafeBrowserError(failure)
        return count

    @staticmethod
    def _bounded_cdp_call(
        call: Callable[[], _CDP_CALL],
        *,
        loop_owner: object,
        failure: str,
        budget_seconds: list[float],
    ) -> _CDP_CALL:
        """One CDP wait bounded by the remaining masking budget.

        ``new_cdp_session`` and ``CDPSession.send`` have no driver
        timeout in the sync API: on a page whose main thread blocks
        after the bounded JS verify they would hang the single
        desktop executor (and with it every later desktop operation
        and resource close) instead of refusing. A watchdog thread
        therefore cancels the driver task when the budget expires;
        cancelling it releases the sync caller with
        ``CancelledError`` (checked on real Chromium; the late CDP
        response is discarded by the driver and the session stays
        usable, though the caller drops it anyway). At the deadline
        only tasks created after this call started and matching a
        CDP coroutine qualname are cancelled; if the caller is
        still blocked after a grace period (task not recognized
        under a driver refactor), the watchdog escalates to every
        task created after this call started — background driver
        tasks predating the call are never touched. This is not a
        hard deadline for a driver loop that cannot process the
        cancellation at all; that case stays a documented
        remainder, not a claimed guarantee. If the driver loop
        cannot be identified up front, the call is refused before
        it starts. Elapsed time is deducted from the shared
        masking budget, and a call that only returns after the
        watchdog fired is still a refusal.
        """
        if budget_seconds[0] <= 0:
            raise _SafeBrowserError(failure)
        loop = getattr(loop_owner, "_loop", None)
        if not isinstance(loop, asyncio.AbstractEventLoop) or loop.is_closed():
            raise _SafeBrowserError(failure)
        try:
            known_tasks = {id(task) for task in asyncio.all_tasks(loop)}
        except Exception as exc:  # noqa: BLE001 - mapped to static refusal
            raise _SafeBrowserError(failure) from exc
        done = threading.Event()
        watchdog_fired = threading.Event()

        def watchdog() -> None:
            if done.wait(budget_seconds[0]):
                return
            deadline = time.monotonic()
            while not done.is_set():
                try:
                    tasks = asyncio.all_tasks(loop)
                except Exception:  # noqa: BLE001 - retry until caller returns
                    tasks = set()
                # Escalation: a CDP task not recognized by qualname
                # (driver refactor) must not leave the caller
                # blocked forever — after a grace period every task
                # created during this call is cancelled.
                escalate = time.monotonic() - deadline > 1
                targets = [
                    task
                    for task in tasks
                    if id(task) not in known_tasks
                    and not task.done()
                    and (
                        escalate
                        or getattr(task.get_coro(), "__qualname__", "").rsplit("<locals>.", 1)[-1]
                        in _CDP_TASK_QUALNAMES
                    )
                ]
                for task in targets:
                    watchdog_fired.set()
                    loop.call_soon_threadsafe(task.cancel)
                # Cancellation lands asynchronously; keep retrying
                # while the caller is still blocked (the task may
                # also appear only after the deadline).
                done.wait(0.5 if targets else 0.05)

        thread = threading.Thread(target=watchdog, name="slavikai-cdp-watchdog", daemon=True)
        started = time.monotonic()
        thread.start()
        try:
            result = call()
        except BaseException as exc:
            done.set()
            if watchdog_fired.is_set():
                # The watchdog cancelled the driver task: the sync
                # caller surfaces CancelledError (a BaseException,
                # not mapped by callers exception handlers). It is
                # this bounded refusal, not external cancellation.
                raise _SafeBrowserError(failure) from exc
            raise
        finally:
            budget_seconds[0] -= time.monotonic() - started
        done.set()
        thread.join(timeout=1)
        if watchdog_fired.is_set():
            raise _SafeBrowserError(failure)
        return result

    def _closed_shadow_count_cdp(
        self, page_id: str, page: Page, *, failure: str, budget_seconds: list[float]
    ) -> int:
        """Connected closed shadow roots in the page, counted via CDP.

        ``DOM.getDocument(depth=-1, pierce=True)`` is the only read
        that sees declarative / cross-realm / cloned closed roots
        (see the registry comment above). Only the count leaves
        this method: the returned tree carries attribute values
        and text, so it is never logged or returned, and any
        driver error or malformed tree is the same static
        fail-closed refusal as an unconfirmed JS verify. The
        walk is iterative (page depth is page-controlled) and
        follows ``children``, ``shadowRoots`` and iframe
        ``contentDocument``; inert ``templateContent`` is not
        followed, so a declarative template inside an inert
        ``<template>`` (no shadow root in the document) does not
        withhold the observation. Callers must gate this on a
        successful bounded JS verify, and both CDP waits (session
        creation and the request) are bounded by the remaining
        masking budget via ``_bounded_cdp_call``.
        """
        session = self._cdp_sessions.get(page_id)
        try:
            if session is None:
                session = self._bounded_cdp_call(
                    lambda: page.context.new_cdp_session(page),
                    loop_owner=page.context,
                    failure=failure,
                    budget_seconds=budget_seconds,
                )
                self._cdp_sessions[page_id] = session
            document = self._bounded_cdp_call(
                lambda: session.send("DOM.getDocument", {"depth": -1, "pierce": True}),
                loop_owner=session,
                failure=failure,
                budget_seconds=budget_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - mapped to static refusal
            # A failed session is not reused: the next strict
            # observation creates a fresh one instead of trusting
            # a half-dead channel.
            self._cdp_sessions.pop(page_id, None)
            raise _SafeBrowserError(failure) from exc
        if not isinstance(document, dict) or not isinstance(document.get("root"), dict):
            raise _SafeBrowserError(failure)
        count = 0
        stack: list[object] = [document["root"]]
        while stack:
            node = stack.pop()
            if not isinstance(node, dict):
                raise _SafeBrowserError(failure)
            shadow_roots = node.get("shadowRoots")
            if shadow_roots is not None:
                if not isinstance(shadow_roots, list):
                    raise _SafeBrowserError(failure)
                for root in shadow_roots:
                    if not isinstance(root, dict) or not isinstance(
                        root.get("shadowRootType"), str
                    ):
                        raise _SafeBrowserError(failure)
                    if root["shadowRootType"] == "closed":
                        count += 1
                    stack.append(root)
            children = node.get("children")
            if children is not None:
                if not isinstance(children, list):
                    raise _SafeBrowserError(failure)
                stack.extend(children)
            content_document = node.get("contentDocument")
            if content_document is not None:
                if not isinstance(content_document, dict):
                    raise _SafeBrowserError(failure)
                stack.append(content_document)
        return count

    @contextlib.contextmanager
    def _masked_fields(
        self,
        page_id: str,
        page: Page,
        *,
        mask_all_text_fields: bool = False,
    ) -> Iterator[tuple[int, bool]]:
        """Mask field values for one model-visible read, then restore.

        Strict masking (every non-empty text field and contenteditable
        root) applies when explicitly requested (observation after
        manual login) OR the page is in the session strict set (the
        login page until it is closed): an MFA code can sit in a plain
        field without ``autocomplete``, and absence of secrets cannot
        be confirmed otherwise. Strict masking also withholds the
        read when the document holds a closed shadow root: the
        init-script registry (see ``_CLOSED_SHADOW_COUNT_PROPERTY``)
        plus the CDP pierce count for declarative / cross-realm /
        cloned roots the registry cannot see. Its fields are
        unreachable, so absence cannot be confirmed. Otherwise only
        structurally sensitive fields (password / password-or-OTP
        autocomplete on input, textarea and contenteditable roots,
        including open shadow roots) are masked.

        Masking is verified before AND after the read (a page script
        or framework re-render can put the real value back during the
        snapshot; a frame added during the read is verified too).
        Masking work shares one ``MASKING_JS_TIMEOUT_MS`` budget
        across frames and phases (restore cleanup a separate one);
        a timeout or error withholds the
        observation — an explicit refusal, not a fallback — and
        restore is still attempted. A failed restore withholds the
        result too: silently leaving ``[redacted]`` in the user's
        form (submittable as-is) is worse than refusing. Restore is
        counted per frame against what masking stashed there: a
        field or contenteditable node replaced/removed by page JS
        during the read cannot be confirmed restored (the restore
        script cannot even see a detached stash), so a shortfall
        withholds the result instead of reporting success while the
        mask stays in the form and the original is lost. Yields
        ``(masked_count, strict)``.
        """
        strict = mask_all_text_fields or page_id in self._strict_masking_pages
        mask_js = _MASK_ALL_TEXT_FIELDS_JS if strict else _MASK_SENSITIVE_JS
        verify_js = _VERIFY_ALL_MASKED_JS if strict else _VERIFY_MASKED_JS
        unconfirmed = "sensitive field masking could not be confirmed; observation withheld"
        frames = list(page.frames)
        if not frames:
            # A live page always has at least its main frame; an empty
            # list means masking would silently cover nothing.
            raise _SafeBrowserError(unconfirmed)
        masked = 0
        masked_by_frame: dict[int, int] = {}
        seen: list[Frame] = list(frames)
        primary: BaseException | None = None
        budget = [MASKING_JS_TIMEOUT_MS / 1000]
        try:
            for frame in frames:
                count = self._run_masking_js(
                    frame, mask_js, failure=unconfirmed, budget_seconds=budget
                )
                masked_by_frame[id(frame)] = count
                masked += count
            for frame in frames:
                if self._run_masking_js(
                    frame, verify_js, failure=unconfirmed, budget_seconds=budget
                ):
                    raise _SafeBrowserError(unconfirmed)
            if strict and self._closed_shadow_count_cdp(
                page_id, page, failure=unconfirmed, budget_seconds=budget
            ):
                raise _SafeBrowserError(unconfirmed)
            yield masked, strict
            # Re-verify on the current frame set before the caller may
            # use what it read: values restored by page JS during the
            # read, or a frame added mid-read, withhold the result.
            for frame in page.frames:
                if frame not in seen:
                    seen.append(frame)
                if self._run_masking_js(
                    frame, verify_js, failure=unconfirmed, budget_seconds=budget
                ):
                    raise _SafeBrowserError(unconfirmed)
            if strict and self._closed_shadow_count_cdp(
                page_id, page, failure=unconfirmed, budget_seconds=budget
            ):
                raise _SafeBrowserError(unconfirmed)
        except BaseException as exc:
            # Первичная причина отказа сохраняется: на зависшей
            # странице restore тоже упадёт по таймауту, но observation
            # запрещена из-за неподтверждённой маскировки.
            primary = exc
            raise
        finally:
            restore_failure = "sensitive field masking could not be restored; observation withheld"
            restore_failed = False
            restore_budget = [MASKING_JS_TIMEOUT_MS / 1000]
            for frame in seen:
                if frame.is_detached():
                    # Документ ушёл целиком вместе с замаскированными
                    # полями: восстанавливать нечего, shortfall нет.
                    continue
                try:
                    restored = self._run_masking_js(
                        frame,
                        _RESTORE_SENSITIVE_JS,
                        failure=restore_failure,
                        budget_seconds=restore_budget,
                    )
                    if restored < masked_by_frame.get(id(frame), 0):
                        # Часть stash не подтверждена в актуальном
                        # документе (узлы/поля заменены во время
                        # чтения): маска могла остаться в форме.
                        restore_failed = True
                except _SafeBrowserError:
                    if frame.is_detached():
                        # The document went away mid-restore: nothing
                        # left to restore in it.
                        continue
                    # Остальные фреймы всё равно восстанавливаем:
                    # отказ по одному не оставляет маску в других.
                    restore_failed = True
            if restore_failed and primary is None:
                raise _SafeBrowserError(restore_failure)

    def _observation(
        self,
        page_id: str,
        page: Page,
        request: ToolRequest,
        *,
        mask_all_text_fields: bool = False,
    ) -> dict[str, JSONValue]:
        """Accessibility snapshot страницы без значений password/MFA-полей.

        Строгая маскировка (все непустые текстовые поля) действует, когда
        явно запрошена (``mask_all_text_fields``, observation после ручного
        входа) ИЛИ страница находится в строгом режиме сессии
        (``_strict_masking_pages`` — страница ручного входа до её закрытия):
        MFA-код может лежать в обычном поле без ``autocomplete``, и
        подтвердить отсутствие секретов иначе нельзя.
        """
        with self._masked_fields(page_id, page, mask_all_text_fields=mask_all_text_fields) as (
            masked,
            strict,
        ):
            snapshot = page.locator("body").aria_snapshot(timeout=_timeout_ms(request), mode="ai")
        # aria_snapshot prints link targets (``- /url: ...``) and page
        # text can embed absolute URLs: both get the safe URL
        # representation, query/fragment/userinfo never reach the model.
        snapshot = _scrub_snapshot_urls(snapshot)
        visible, truncated = _truncate(snapshot)
        return {
            "output": visible,
            "page_id": page_id,
            "url": redact_url_secrets(page.url),
            "title": redact_urls_in_text(page.title()),
            "snapshot": visible,
            "truncated": truncated,
            "total_chars": len(snapshot),
            "masked_sensitive_fields": masked,
            # Честный сигнал модели: страница в строгом режиме, значения
            # всех текстовых полей скрыты до закрытия вкладки.
            "strict_masking": strict,
        }

    def _login_handoff(self, request: ToolRequest) -> ToolResult:
        """E02-T04: передать вход пользователю в видимом окне того же профиля.

        Первый вызов: headless-сессия закрывается, тот же ``user_data_dir``
        запускается headed (profile lease держит BrowserService, он не
        отпускается), страница входа открывается в окне, и когда окно готово,
        бросается :class:`UserAuthRequired`. Вызов с ``user_auth_resume``
        (только после «Готово» владельца run) отвечает свежим observation —
        это не подтверждение входа, решение остаётся за моделью.
        """
        if request.user_auth_resume is not None:
            return self._finish_login_handoff(request, request.user_auth_resume)
        if self._user_data_dir is None:
            return ToolResult.failure("login_handoff requires a persistent browser profile.")
        if self._handoff is not None:
            return ToolResult.failure("A login handoff is already waiting for the user.")
        # url обязателен: явный retry повторяет тот же вызов после закрытия окна,
        # и страница входа не должна зависеть от уже закрытой вкладки.
        explicit_url = _optional_string(request, "url")
        if explicit_url is None:
            raise _SafeBrowserError("login_handoff requires url of the login page")
        url = _validated_url(explicit_url)
        page_id = f"page-{uuid.uuid4().hex[:10]}"
        # Тот же профиль, видимое окно: headless-контекст закрывается, lease нет.
        self.close()
        self._ensure_started(request, headless=False)
        context = self._context
        if context is None:
            raise _SafeBrowserError("browser context unavailable")
        page = context.new_page()
        self._pages[page_id] = page
        self._active_page_id = page_id
        page.goto(url, wait_until="domcontentloaded", timeout=_timeout_ms(request))
        page.bring_to_front()
        # Строгий режим маскировки для этой страницы — с момента открытия
        # окна и до закрытия вкладки: пользователь вводит секреты вручную,
        # и они могут остаться в полях после «Готово».
        self._strict_masking_pages.add(page_id)
        attempt_id = uuid.uuid4().hex
        self._handoff = (attempt_id, page_id)
        raise UserAuthRequired(
            UserAuthRequest(
                attempt_id=attempt_id,
                tool="desktop_browser",
                page_id=page_id,
                url=page.url,
                title=page.title(),
                window_ready_monotonic=time.monotonic(),
            )
        )

    def _finish_login_handoff(self, request: ToolRequest, attempt_id: str) -> ToolResult:
        handoff, self._handoff = self._handoff, None
        if handoff is None or handoff[0] != attempt_id:
            self._handoff = handoff
            return ToolResult.failure(
                "Login handoff attempt is not active.",
                meta={"reason_code": "user_auth_attempt_unavailable"},
            )
        page_id = handoff[1]
        page = self._pages.get(page_id)
        if page is None or page.is_closed():
            return ToolResult.failure(
                "The login window was closed; login state is unknown.",
                meta={"reason_code": "user_auth_window_closed"},
            )
        return ToolResult.success(
            {
                "operation": "login_handoff",
                # Строгая маскировка: пользователь только что вводил секреты
                # вручную, и MFA-код мог остаться в обычном текстовом поле.
                **self._observation(page_id, page, request, mask_all_text_fields=True),
                "user_returned_control": True,
                # «Готово» — возврат управления, не доказательство входа.
                "login_verified": False,
            }
        )

    def close(self) -> None:
        if self._close_error is not None:
            # Закрытие уже падало: повторный cleanup не подтверждает его задним
            # числом — BrowserService удержит profile lease (fail-closed).
            raise self._close_error
        context, browser, playwright = self._context, self._browser, self._playwright
        self._pages.clear()
        self._active_page_id = None
        self._handoff = None
        self._strict_masking_pages.clear()
        self._cdp_sessions.clear()
        self._context = None
        self._browser = None
        self._playwright = None
        error: Exception | None = None
        try:
            if context is not None:
                context.close()
        except Exception as exc:  # noqa: BLE001 - ошибка сохраняется ниже
            error = exc
        try:
            if self._owns_browser and browser is not None:
                browser.close()
        except Exception as exc:  # noqa: BLE001 - ошибка сохраняется ниже
            error = error or exc
        try:
            if playwright is not None:
                playwright.stop()
        except Exception as exc:  # noqa: BLE001 - ошибка сохраняется ниже
            error = error or exc
        if error is not None:
            # E02-T04 rework: неподтверждённое закрытие (в т.ч. при перезапуске
            # headless -> headed внутри login_handoff) сохраняется на backend,
            # чтобы последующий cleanup не отпустил profile lease.
            self._close_error = error
            raise error

    def _is_started(self) -> bool:
        """True, когда контекст браузера уже открыт в этом процессе.

        Единственный доверенный факт запуска, который backend может
        проверить сам: живые browser и context. Read-only операции
        работают на этом факте; всё остальное идёт через
        ``_ensure_started``.
        """
        return self._browser is not None and self._context is not None

    def _ensure_started(self, request: ToolRequest, *, headless: bool | None = None) -> None:
        if self._close_error is not None:
            raise _SafeBrowserError(
                "browser close was not confirmed; refusing to start another "
                "Chromium on this profile"
            )
        if self._is_started():
            return
        if headless is None:
            headless_raw = request.args.get("headless")
            headless = headless_raw if isinstance(headless_raw, bool) else True
        playwright = sync_playwright().start()
        context: BrowserContext | None = None
        browser: Browser | None = None
        try:
            if self._user_data_dir is not None:
                context = playwright.chromium.launch_persistent_context(
                    str(self._user_data_dir),
                    headless=headless,
                    accept_downloads=True,
                )
                context.set_default_timeout(15_000)
                browser = context.browser
                if browser is None:
                    raise _SafeBrowserError("persistent browser context has no browser")
            else:
                browser = playwright.chromium.launch(headless=headless)
                context = browser.new_context(accept_downloads=True)
                context.set_default_timeout(15_000)
            # E02-T09 rework round 5: запечатать window.origin каждого
            # документа до скриптов страницы (см. _DOCUMENT_ORIGIN_*).
            context.add_init_script(script=_DOCUMENT_ORIGIN_INIT_SCRIPT)
        except BaseException:
            # Частичный старт: контекст/браузер уже могли подняться.
            # Cleanup обязан закрыть всё созданное; если cleanup сам
            # упал, закрытие Chromium не подтверждено — _close_error
            # не даст close() подтвердить его задним числом, и
            # BrowserService удержит profile lease (fail-closed), а не
            # отпустит его при возможно живом orphan Chromium.
            cleanup_error: BaseException | None = None
            if context is not None:
                try:
                    context.close()
                except BaseException as exc:  # noqa: BLE001 - сохраняется ниже
                    cleanup_error = exc
            if self._owns_browser and browser is not None:
                try:
                    browser.close()
                except BaseException as exc:  # noqa: BLE001 - сохраняется ниже
                    cleanup_error = cleanup_error or exc
            try:
                playwright.stop()
            except BaseException as exc:  # noqa: BLE001 - сохраняется ниже
                cleanup_error = cleanup_error or exc
            if cleanup_error is not None:
                self._close_error = cleanup_error
            raise
        self._playwright = playwright
        self._browser = browser
        self._context = context

    def _open(self, request: ToolRequest) -> ToolResult:
        context = self._context
        if context is None:
            raise _SafeBrowserError("browser context unavailable")
        page = context.new_page()
        page_id = f"page-{uuid.uuid4().hex[:10]}"
        self._pages[page_id] = page
        self._active_page_id = page_id
        url = _optional_string(request, "url")
        if url is None:
            return ToolResult.success(
                {
                    "output": f"Opened blank browser tab {page_id}.",
                    "operation": "new_tab",
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                }
            )
        try:
            return self._navigate(page_id, page, _validated_url(url), request=request)
        except Exception:
            page.close()
            self._pages.pop(page_id, None)
            self._active_page_id = next(iter(self._pages), None)
            raise

    def _navigate(
        self,
        page_id: str,
        page: Page,
        url: str,
        *,
        request: ToolRequest,
    ) -> ToolResult:
        response = page.goto(url, wait_until="domcontentloaded", timeout=_timeout_ms(request))
        final_url = page.url
        status = response.status if response is not None else None
        if not final_url or final_url == "about:blank":
            return ToolResult.failure("Browser navigation produced no page.")
        return ToolResult.success(
            {
                "output": f"Browser navigated to {redact_url_secrets(final_url)}.",
                "operation": "navigate",
                "page_id": page_id,
                "url": redact_url_secrets(final_url),
                "title": redact_urls_in_text(page.title()),
                "http_status": status,
                "verified": True,
            }
        )

    def _find(self, request: ToolRequest) -> ToolResult:
        page_id, page = self._page(request)
        locator = _locator(page, request)
        limit = _bounded_int(request.args.get("limit"), 20, 1, MAX_BROWSER_FIND_RESULTS)
        items: list[JSONValue] = []
        # Same mask/verify/restore as snapshot/read: find items carry
        # inner_text, which can be a field value on a strict page.
        with self._masked_fields(page_id, page) as (masked, strict):
            total = locator.count()
            for index in range(min(total, limit)):
                item = locator.nth(index)
                try:
                    text = redact_urls_in_text(item.inner_text(timeout=2000))[:1000]
                except PlaywrightError:
                    text = ""
                items.append({"index": index, "text": text, "visible": item.is_visible()})
        return ToolResult.success(
            {
                "output": f"Found {total} browser element(s).",
                "operation": "find",
                "page_id": page_id,
                "url": redact_url_secrets(page.url),
                "items": items,
                "total": total,
                "truncated": total > limit,
                "masked_sensitive_fields": masked,
                "strict_masking": strict,
            }
        )

    def _download(self, request: ToolRequest) -> ToolResult:
        page_id, page = self._page(request)
        destination_raw = _required_string(request, "destination")
        resolved = self._security.require_not_denied(destination_raw, mutation=True)
        destination = resolved.canonical
        overwrite = request.args.get("overwrite") is True
        if destination.exists() and not overwrite:
            return ToolResult.failure("Download destination exists; set overwrite=true.")
        self._security.require_not_denied(str(destination.parent))
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.download")
        locator = _locator(page, request)
        try:
            with page.expect_download(timeout=_timeout_ms(request)) as download_info:
                locator.click(timeout=_timeout_ms(request))
            download = download_info.value
            failure = download.failure()
            if failure:
                return ToolResult.failure("Browser download failed.")
            download.save_as(str(staging))
            size = staging.stat().st_size
            if size > MAX_DOWNLOAD_BYTES:
                return ToolResult.failure("Browser download exceeds maximum artifact size.")
            os.replace(staging, destination)
        finally:
            if staging.exists():
                staging.unlink()
        if not destination.is_file():
            return ToolResult.failure("Downloaded artifact does not exist after save.")
        mime = _detect_mime(destination)
        size = destination.stat().st_size
        return ToolResult.success(
            {
                "output": f"Downloaded and verified {destination} ({size} bytes).",
                "operation": "download",
                "page_id": page_id,
                "url": redact_url_secrets(page.url),
                "path": str(destination),
                "size_bytes": size,
                "mime_type": mime,
                "suggested_filename": download.suggested_filename,
                "verified": True,
            }
        )

    @staticmethod
    def _fresh_url(page: Page) -> str | None:
        """Текущий URL документа через протокольный round-trip.

        ``Page.url`` читает кеш ``Frame._url``, который обновляется
        обработчиком события навигации; само чтение свойства события не
        обрабатывает. Если страница перешла на другой origin во время
        ожидания модели или approval, кеш отдаёт устаревший адрес.
        Синхронизация с браузером возвращает href фактического
        документа. Ожидание ограничено ``FRESH_URL_TIMEOUT_MS``:
        ``Page.evaluate`` в Playwright Python не имеет timeout и на
        странице с заблокированным основным потоком ждал бы
        неограниченно, поэтому используется ``wait_for_function`` —
        его timeout прерывается драйвером независимо от JS страницы
        (проверено на Playwright 1.62: evaluate на busy-loop странице
        висит, wait_for_function падает по TimeoutError). Ошибка или
        истечение timeout (зависший JS, навигация в процессе, закрытая
        страница) — None: fail-closed, без fallback на кеш.
        """
        try:
            handle = page.wait_for_function(
                "() => window.location.href",
                timeout=FRESH_URL_TIMEOUT_MS,
            )
            href = handle.json_value()
        except Exception:  # noqa: BLE001 - policy-провайдер не должен ронять decide
            return None
        return href if isinstance(href, str) and href else None

    def _origin_recheck_failure(self, page: Page, request: ToolRequest) -> ToolResult | None:
        """Перепроверка origin на исполняющей странице перед input/select.

        Привязывает исполнение к проверенному документу: свежий origin
        читается протокольным вызовом на той же странице непосредственно
        перед fill/select_option. Не совпал с origin policy-решения —
        действие не выполняется, policy переоценивается.
        """
        expected = request.expected_browser_origin
        if expected is None:
            return None
        actual = browser_origin_of_url(self._fresh_url(page))
        if actual == expected:
            return None
        return ToolResult.failure(
            "Browser origin changed since the policy decision "
            f"(expected {expected}, actual {actual or 'unknown'}); "
            "the edit was not executed and policy must be re-evaluated."
        )

    def _verified_element_handle(
        self, locator: Locator, request: ToolRequest
    ) -> tuple[ElementHandle | None, ToolResult | None]:
        """Элемент, проверенный на origin документа, для input/select.

        Грант привязан к origin верхнего документа, но css-селектор с
        переходом во фрейм (``iframe >> internal:control=enter-frame``)
        может выбрать поле внутри iframe другого origin — проверка URL
        страницы такой ввод не ловит. Принадлежность элемента фрейму
        определяет Playwright по своему дереву фреймов
        (``owner_frame``), а origin документа читается из значения,
        запечатанного init-скриптом контекста при создании документа
        (см. ``_DOCUMENT_ORIGIN_INIT_SCRIPT``) — скрипты страницы не
        могут его подменить.

        Возвращается сам проверенный ``ElementHandle``: мутация
        (fill/select_option) выполняется на нём, а не через locator.
        ``locator.fill()`` заново разрешает селектор с авто-retry,
        пока ждёт готовности поля: если same-origin iframe за это
        время навигируется на другой origin, locator заполнил бы уже
        чужой документ по старому гранту. Handle привязан к
        конкретному элементу конкретного документа: смена документа
        делает его detached, и мутация падает ошибкой вместо ввода
        в чужой документ.

        ``owner_frame`` резолвится серверной стороной Playwright по
        дереву фреймов браузера, без исполнения JS страницы. Для
        cross-origin iframe, выбранного page-level селектором с
        переходом во фрейм, ``owner_frame`` возвращает None: элемент
        не принадлежит документу верхней страницы, и грант на её
        origin такой ввод не покрывает. Origin документа берётся из
        ``window.origin``, зафиксированного init-скриптом до запуска
        скриптов страницы в non-configurable свойстве: наследование
        (iframe без ``src``/``srcdoc``) даёт origin родителя, opaque
        origin (sandbox без ``allow-same-origin``, CSP sandbox) —
        строку ``"null"``, которая не совпадает ни с каким грантом.
        Чтение через ``wait_for_function`` ограничено
        ``FRESH_URL_TIMEOUT_MS``: на фрейме с заблокированным основным
        потоком падает по timeout драйвера, а не висит.

        Несовпадение с origin policy-решения или ошибка чтения —
        fail-closed: действие не выполняется, policy переоценивается.
        Без ``expected_browser_origin`` (legacy-путь без гранта)
        возвращается ``(None, None)`` — исполнение через locator,
        как прежде.
        """
        expected = request.expected_browser_origin
        if expected is None:
            return None, None
        handle: ElementHandle | None = None
        actual: str | None = None
        try:
            handle = locator.element_handle(timeout=_timeout_ms(request))
            frame = handle.owner_frame()
            if frame is not None:
                origin_handle = frame.wait_for_function(
                    f"() => window.{_DOCUMENT_ORIGIN_PROPERTY}",
                    timeout=FRESH_URL_TIMEOUT_MS,
                )
                value = origin_handle.json_value()
                actual = browser_origin_of_url(value if isinstance(value, str) else None)
        except Exception:  # noqa: BLE001 - проверка origin не должна ронять handle
            actual = None
        if actual == expected:
            return handle, None
        return None, ToolResult.failure(
            "Browser target element is in a document with a different origin "
            f"(expected {expected}, actual {actual or 'unknown'}); "
            "the edit was not executed and policy must be re-evaluated."
        )

    def _document_token(self, page: Page) -> str | None:
        """Токен непрерывности документа (запечатанный init-скриптом).

        Уникален для каждого документа: меняется при навигации на
        новый документ и не меняется при same-document изменениях URL
        (pushState/hash). Читается значение, зафиксированное
        init-скриптом контекста до скриптов страницы (см.
        ``_DOCUMENT_ORIGIN_INIT_SCRIPT``): ``performance.timeOrigin``
        страница может переопределить одинаковым значением на обоих
        документах, и чтение в main world склеило бы наблюдение
        через навигацию. Чтение через ``wait_for_function`` с
        timeout драйвера: на зависшей странице — None (fail-closed),
        а не неограниченное ожидание evaluate.
        """
        try:
            handle = page.wait_for_function(
                f"() => window.{_DOCUMENT_TOKEN_PROPERTY}",
                timeout=FRESH_URL_TIMEOUT_MS,
            )
            value = handle.json_value()
        except Exception:  # noqa: BLE001 - захват не должен ронять действие
            return None
        return value if isinstance(value, str) and value else None

    def _entity_selector(self, entity_id: str) -> str:
        escaped = entity_id.replace("\\", "\\\\").replace('"', '\\"')
        return f'[id="{escaped}"]'

    def _entity_locator(self, page: Page, entity_id: str) -> Locator:
        return page.locator(self._entity_selector(entity_id))

    def _read_entity_text(
        self, page: Page, declaration: dict[str, JSONValue], *, timeout_ms: float
    ) -> str | None:
        """Текст статуса внутри единственного элемента ``entity_id``.

        Идентичность записи — сам ID: селектор статуса разрешается
        внутри элемента с этим ID, а не по странице (селектор с одним
        совпадением после перерисовки может указывать на другую
        запись). Принадлежность найденного элемента сущности
        проверяется пересечением с потомками entity (``and_``):
        селектор, выходящий за пределы entity (например xpath с
        ``..`` в соседнюю запись), пересечения не даёт. Все чтения
        ограничены timeout драйвера: ``Locator.count()`` отправляется
        без timeout (kNoTimeout) и на зависшей странице держит
        executor неограниченно, поэтому здесь его нет —
        неоднозначность ловит строгий ``element_handle`` (0 совпадений
        или зависшая страница — TimeoutError, больше одного — strict
        mode violation). Любая ошибка — None: захват недоступен, не
        догадка.
        """
        try:
            if self._read_entity_count(page, declaration, timeout_ms=timeout_ms) != 1:
                return None
            entity = self._entity_locator(page, str(declaration["entity_id"]))
            index = declaration.get("index")
            name = declaration.get("name")
            status = _build_locator(
                entity,
                selector_type=str(declaration["selector_type"]),
                selector=str(declaration["selector"]),
                name=name if isinstance(name, str) else None,
                exact=declaration.get("exact") is True,
                index=index if isinstance(index, int) and not isinstance(index, bool) else None,
            )
            status = status.and_(entity.locator("*"))
            if status.element_handle(timeout=timeout_ms) is None:
                return None
            return status.inner_text(timeout=timeout_ms)
        except Exception:  # noqa: BLE001 - захват не должен ронять действие
            return None

    def _read_entity_count(
        self, page: Page, declaration: dict[str, JSONValue], *, timeout_ms: float
    ) -> int | None:
        """Точное число элементов с ``entity_id`` через движок селекторов драйвера.

        ``wait_for_function`` выполняется в main world: скрипт страницы,
        переопределивший ``document.querySelectorAll``, фабрикует
        ``before_count=0, after_count=1`` без создания элемента — DONE
        для несуществующей сущности. Резолв селекторов Playwright идёт
        в изолированном utility world и подмене не подвержен, но
        ``Locator.count()`` отправляется без timeout (kNoTimeout) и на
        зависшей странице держит executor неограниченно. Поэтому число
        выводится из ограниченных по времени строгих чтений:
        ``element_handle`` возвращает handle ровно при одном совпадении,
        при нескольких сразу падает strict mode violation, при нуле или
        зависшей странице — TimeoutError по истечении probe. Timeout
        сам по себе отсутствие не доказывает: основной поток мог быть
        занят дольше probe, и liveness-проба после него не доказывает,
        что элемента не было во время чтения. Отсутствие подтверждает
        отдельное защищённое чтение ``wait_for(state="detached")``: оно
        возвращается только если резолв селектора реально выполнился и
        ничего не нашёл; на занятой странице оно тоже падает по
        timeout — результат неизвестен (None → UNVERIFIED), а не
        вымышленный ноль. Больше одного совпадения кодируется как 2:
        verifier подтверждает только 0 -> 1. Любая иная ошибка — None
        (захват недоступен → UNVERIFIED).
        """
        probe_ms = min(timeout_ms, float(BROWSER_STATE_COUNT_PROBE_MS))
        entity = self._entity_locator(page, str(declaration["entity_id"]))
        try:
            handle = entity.element_handle(timeout=probe_ms)
        except PlaywrightTimeoutError:
            try:
                entity.wait_for(state="detached", timeout=probe_ms)
            except PlaywrightTimeoutError:
                return None
            except PlaywrightError as exc:
                if "strict mode violation" in str(exc):
                    return 2
                return None
            except Exception:  # noqa: BLE001 - захват не должен ронять действие
                return None
            return 0
        except PlaywrightError as exc:
            if "strict mode violation" in str(exc):
                return 2
            return None
        except Exception:  # noqa: BLE001 - захват не должен ронять действие
            return None
        return 1 if handle is not None else None

    def _begin_browser_state_capture(
        self,
        page_id: str,
        page: Page,
        declaration: dict[str, JSONValue],
        *,
        deadline: float,
    ) -> tuple[str | int, str] | None:
        """Захват «до» и токена документа перед click/submit (E02-T10).

        None — захват недоступен (неоднозначная идентичность, строгая
        маскировка для text, ошибка чтения): действие выполняется как
        обычно, но фактов не будет и результат останется
        неподтверждённым (UNVERIFIED), а не failure.
        """
        expect = declaration.get("expect")
        if not isinstance(expect, dict):
            return None
        if expect.get("kind") == "text" and page_id in self._strict_masking_pages:
            # Страница ручного входа в строгом режиме: её содержимое
            # может держать секреты в обычных полях, текстовое
            # доказательство на ней не собирается (fail-closed).
            return None
        token = self._document_token(page)
        if token is None:
            return None
        if expect.get("kind") == "text":
            before = self._read_entity_text(
                page, declaration, timeout_ms=_read_timeout_ms(deadline)
            )
            if before is None:
                return None
            return before, token
        before_count = self._read_entity_count(
            page, declaration, timeout_ms=_read_timeout_ms(deadline)
        )
        if before_count is None:
            return None
        return before_count, token

    def _finish_browser_state_capture(
        self,
        page: Page,
        declaration: dict[str, JSONValue],
        before: str | int,
        token: str,
        *,
        deadline: float,
    ) -> dict[str, JSONValue] | None:
        """Опрос «после» и факты сравнения для verifier (E02-T10).

        Опрос — в пределах общего таймаута вызова и с учётом отмены;
        повторного click/submit нет. Совпадение принимается только
        если чтение завершилось до deadline: подтверждение, полученное
        после истечения срока, фактов не даёт (UNVERIFIED). Навигация
        на другой документ (токен изменился или не читается) ломает
        непрерывность наблюдения: фактов нет, результат
        неподтверждён. Для text в результат идут только факты точного
        сравнения с объявленным ожиданием — сырые строки не покидают
        tool (result.data целиком уходит модели). Вместе с фактами
        идёт ``expectation_sha256`` — дайджест объявленного ожидания,
        против которого посчитаны сравнения: typed-проверка требует
        его равенства revision посткондишена, иначе факты за одно
        ожидание подтверждали бы другое. Наблюдённый текст
        по-прежнему не покидает tool.
        """
        expect = declaration.get("expect")
        if not isinstance(expect, dict):
            return None
        kind = expect.get("kind")
        after_expected = expect.get("after")
        matched = False
        observed = False
        last_after: str | int | None = None
        try:
            while True:
                if time.monotonic() >= deadline:
                    # Срок вызова истёк до чтения: новых наблюдений не
                    # делаем. Уже собранные честные факты (без
                    # совпадения) уходят как есть — подтверждения в
                    # них нет; если наблюдений не было, фактов не будет.
                    break
                if kind == "text":
                    value = self._read_entity_text(
                        page, declaration, timeout_ms=_read_timeout_ms(deadline)
                    )
                    if value is not None:
                        observed = True
                        last_after = value
                        matched = value == after_expected
                else:
                    count = self._read_entity_count(
                        page, declaration, timeout_ms=_read_timeout_ms(deadline)
                    )
                    if count is not None:
                        observed = True
                        last_after = count
                        matched = count == after_expected
                if matched:
                    if time.monotonic() >= deadline:
                        # Совпадение получено чтением, завершившимся
                        # после deadline: не принимать (UNVERIFIED).
                        return None
                    break
                if self._cancelled() or time.monotonic() >= deadline:
                    break
                remaining_ms = (deadline - time.monotonic()) * 1000
                page.wait_for_timeout(max(0.0, min(float(BROWSER_STATE_POLL_MS), remaining_ms)))
        except Exception:  # noqa: BLE001 - ошибка наблюдения после успешного действия
            # Вкладка закрылась (отложенный window.close) или страница
            # перестала отвечать во время опроса: действие уже успешно,
            # подтверждающих фактов нет — результат неподтверждён
            # (UNVERIFIED), а не failure самого действия.
            return None
        if not observed:
            return None
        if self._document_token(page) != token:
            return None
        if kind == "text":
            facts: dict[str, JSONValue] = {
                "kind": "text",
                "entity_id": declaration["entity_id"],
                "before_matches_after": before == after_expected,
                "after_matches_after": matched,
                # Digest of the declared expectation the booleans were
                # computed against (same payload as
                # Postcondition.revision for these params): the typed
                # checker requires it to match, so facts taken for one
                # expectation cannot confirm another. No observed text
                # leaves the tool — only this hash of the criterion.
                "expectation_sha256": browser_expectation_digest(
                    {
                        "entity_id": declaration["entity_id"],
                        "kind": "text",
                        "after": after_expected,
                        "before": expect.get("before"),
                        "has_before": "before" in expect,
                    }
                ),
            }
            if "before" in expect:
                facts["before_matches_expected_before"] = before == expect["before"]
            return facts
        return {
            "kind": "count",
            "entity_id": declaration["entity_id"],
            "before_count": before if isinstance(before, int) else None,
            "after_count": last_after if isinstance(last_after, int) else None,
        }

    def page_url(self, page_id: str | None = None) -> str | None:
        """URL целевой страницы для провайдера origin (E02-T09).

        Явный ``page_id`` резолвится в backend-состоянии страниц, без
        него — активная страница. Нет страницы/неизвестный id — None,
        без исключений: policy-провайдер обязан быть fail-closed.
        URL читается свежим протокольным вызовом (см. ``_fresh_url``),
        а не из кеша ``Page.url``.
        """
        resolved = page_id if page_id is not None else self._active_page_id
        if resolved is None:
            return None
        page = self._pages.get(resolved)
        if page is None:
            return None
        return self._fresh_url(page)

    def _page(
        self,
        request: ToolRequest,
        *,
        require_explicit: bool = False,
    ) -> tuple[str, Page]:
        page_id = _optional_string(request, "page_id")
        if page_id is None and not require_explicit:
            page_id = self._active_page_id
        if page_id is None:
            raise _SafeBrowserError("page_id is required; open a browser tab first")
        page = self._pages.get(page_id)
        if page is None or page.is_closed():
            raise _SafeBrowserError("Unknown or closed browser page.")
        return page_id, page

    def _tab_items(self) -> list[JSONValue]:
        items: list[JSONValue] = []
        for page_id, page in self._pages.items():
            if page.is_closed():
                continue
            items.append(
                {
                    "page_id": page_id,
                    "url": redact_url_secrets(page.url),
                    "title": redact_urls_in_text(page.title()),
                    "active": page_id == self._active_page_id,
                }
            )
        return items


_SNAPSHOT_URL_LINE_RE = re.compile(r"(?m)^(\s*- /url: )(\S+)\s*$")


def _scrub_snapshot_urls(snapshot: str) -> str:
    """Safe URL representation inside an aria_snapshot.

    Link targets print as ``- /url: <href>`` and may be relative, so
    they are rewritten line-wise (path kept, query/fragment dropped);
    absolute URLs embedded in page text go through the shared scrub.
    """
    scrubbed = _SNAPSHOT_URL_LINE_RE.sub(
        lambda match: match.group(1) + redact_url_secrets(match.group(2)),
        snapshot,
    )
    return redact_urls_in_text(scrubbed)


def _build_locator(
    scope: Page | Locator,
    *,
    selector_type: str,
    selector: str,
    name: str | None,
    exact: bool,
    index: int | None,
) -> Locator:
    if selector_type == "role":
        locator = scope.get_by_role(selector, name=name, exact=exact)  # type: ignore[arg-type]
    elif selector_type == "label":
        locator = scope.get_by_label(selector, exact=exact)
    elif selector_type == "text":
        locator = scope.get_by_text(selector, exact=exact)
    elif selector_type == "placeholder":
        locator = scope.get_by_placeholder(selector, exact=exact)
    elif selector_type == "test_id":
        locator = scope.get_by_test_id(selector)
    elif selector_type == "css":
        locator = scope.locator(selector)
    else:
        raise _SafeBrowserError("selector_type must be role|label|text|placeholder|test_id|css")
    if index is not None:
        if index < 0:
            raise _SafeBrowserError("index must be non-negative")
        locator = locator.nth(index)
    return locator


def _locator(page: Page, request: ToolRequest) -> Locator:
    selector_type = _optional_string(request, "selector_type") or "role"
    selector = _required_string(request, "selector")
    exact = request.args.get("exact") is True
    name = _optional_string(request, "name")
    index_raw = request.args.get("index")
    index = index_raw if isinstance(index_raw, int) and not isinstance(index_raw, bool) else None
    return _build_locator(
        page,
        selector_type=selector_type,
        selector=selector,
        name=name,
        exact=exact,
        index=index,
    )


_BROWSER_STATE_KINDS = {"text", "count"}
_BROWSER_STATE_SELECTOR_TYPES = {"role", "label", "text", "placeholder", "test_id", "css"}


def _browser_state_declaration(request: ToolRequest) -> dict[str, JSONValue] | None:
    """Валидированное объявление ``browser_state`` (E02-T10) или None.

    Невалидное объявление действие не блокирует: захвата не будет, и
    click/submit останется неподтверждённым (UNVERIFIED), как без
    объявления. Схема tool ограничивает форму для модели; здесь —
    fail-closed проверка фактических аргументов (gateway схему не
    валидирует).
    """
    raw = request.args.get("browser_state")
    if not isinstance(raw, dict):
        return None
    entity_id = raw.get("entity_id")
    expect_raw = raw.get("expect")
    if not isinstance(entity_id, str) or not entity_id.strip():
        return None
    if not isinstance(expect_raw, dict):
        return None
    kind = expect_raw.get("kind")
    if not isinstance(kind, str) or kind not in _BROWSER_STATE_KINDS:
        return None
    after = expect_raw.get("after")
    before = expect_raw.get("before")
    expect: dict[str, JSONValue] = {"kind": kind, "after": after}
    if kind == "text":
        if not isinstance(after, str):
            return None
        if before is not None:
            if not isinstance(before, str):
                return None
            expect["before"] = before
        selector_type = raw.get("selector_type") or "role"
        if not isinstance(selector_type, str) or selector_type not in _BROWSER_STATE_SELECTOR_TYPES:
            return None
        selector = raw.get("selector")
        if not isinstance(selector, str) or not selector.strip():
            return None
        name = raw.get("name")
        if name is not None and not isinstance(name, str):
            return None
        index = raw.get("index")
        if index is not None and (
            not isinstance(index, int) or isinstance(index, bool) or index < 0
        ):
            return None
        return {
            "entity_id": entity_id,
            "selector_type": selector_type,
            "selector": selector,
            "name": name,
            "exact": raw.get("exact") is True,
            "index": index,
            "expect": expect,
        }
    # kind == "count": только появление конкретной сущности 0 -> 1.
    if not isinstance(after, int) or isinstance(after, bool) or after != 1:
        return None
    if before is not None:
        if not isinstance(before, int) or isinstance(before, bool):
            return None
        expect["before"] = before
    return {"entity_id": entity_id, "expect": expect}


def _read_timeout_ms(deadline: float) -> float:
    """Timeout одного чтения захвата browser_state.

    Остаток общего бюджета вызова, но не ниже 250 мс и не выше
    ``BROWSER_STATE_READ_TIMEOUT_MS``: timeout=0 у Playwright означает
    «без ограничения», его отдавать нельзя.
    """
    remaining = (deadline - time.monotonic()) * 1000
    return max(250.0, min(float(BROWSER_STATE_READ_TIMEOUT_MS), remaining))


def _operation(request: ToolRequest, *, default: str) -> str:
    raw = request.args.get("operation")
    return raw.strip().lower() if isinstance(raw, str) and raw.strip() else default


def _optional_string(request: ToolRequest, key: str) -> str | None:
    raw = request.args.get(key)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _required_string(request: ToolRequest, key: str, *, allow_empty: bool = False) -> str:
    raw = request.args.get(key)
    if not isinstance(raw, str) or (not allow_empty and not raw.strip()):
        raise _SafeBrowserError(f"{key} is required")
    return raw if allow_empty else raw.strip()


def _required_url(request: ToolRequest) -> str:
    return _validated_url(_required_string(request, "url"))


def _validated_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise _SafeBrowserError("Only absolute http/https browser URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise _SafeBrowserError("Credentials in browser URLs are not allowed.")
    return url


def _timeout_ms(request: ToolRequest) -> float:
    raw = request.args.get("timeout_seconds")
    seconds = _bounded_int(raw, 20, 1, 120)
    return float(seconds * 1000)


def _bounded_int(value: object, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return max(minimum, min(maximum, value))


def _truncate(value: str) -> tuple[str, bool]:
    if len(value) <= MAX_BROWSER_TEXT_CHARS:
        return value, False
    return value[:MAX_BROWSER_TEXT_CHARS] + "\n...[browser content truncated]", True


def _detect_mime(path: os.PathLike[str] | str) -> str:
    destination = os.fspath(path)
    try:
        with open(destination, "rb") as handle:
            prefix = handle.read(16)
    except OSError:
        prefix = b""
    signatures = (
        (b"PK\x03\x04", "application/zip"),
        (b"\x1f\x8b", "application/gzip"),
        (b"%PDF-", "application/pdf"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
    )
    for signature, mime in signatures:
        if prefix.startswith(signature):
            return mime
    guessed, _ = mimetypes.guess_type(destination)
    return guessed or "application/octet-stream"
