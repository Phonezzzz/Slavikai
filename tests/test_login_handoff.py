"""Ручной вход пользователя в браузере (E02-T04, manual login handoff).

Решение владельца (вариант A): пауза run — существующий continuation, фаза
``WAITING_USER_INPUT``, причина ``NEEDS_USER_AUTH``. Тот же persistent profile
перезапускается в видимом Chromium с удержанием lease; «Готово» — только
возврат управления, после него агент снимает свежий observation. Таймаут
5 минут от готовности окна: окно закрывается, lease профиля отпускается
только после подтверждённого закрытия, «Готово» больше не принимается,
доступен явный retry. Пароль/MFA не попадают ни в модель, ни в tool log,
ни в effect log, ни в snapshot.

Быстрые тесты используют fake Playwright (headed-окно на мониторе владельца
в автотестах не открывается). Реальная проверка редакции aria_snapshot —
opt-in, только headless: ``SLAVIK_RUN_BROWSER_PERSISTENCE_E2E=1``.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from core.approval_policy import ApprovalContext, ApprovalRequired
from core.browser_lease import BrowserProfileBusyError
from core.browser_service import BrowserProfile, acquire_browser_profile_lease
from core.computer_activity_log import ComputerActivityLog
from core.desktop_policy import (
    DesktopApprovalRule,
    DesktopApprovalScope,
    DesktopPolicyRuntime,
)
from core.desktop_runtime import (
    DesktopContinuationUnavailable,
    DesktopExecutionControl,
    DesktopRunCoordinator,
    DesktopRuntime,
)
from core.desktop_security import DesktopPathSecurity
from core.response_preferences import ResponsePreferences
from core.run_contract import RunPolicy
from core.tool_gateway import ToolGateway
from core.tool_loop import AgentToolLoop
from core.user_auth import NEEDS_USER_AUTH, UserAuthRequest, UserAuthRequired
from llm.brain_base import Brain
from llm.stream_model import Done, TextDelta, ToolCallCompleted
from llm.types import LLMResult, ToolCall
from shared.models import LLMMessage, ToolRequest, ToolResult
from tools import desktop_browser_tool
from tools.desktop_browser_tool import (
    SENSITIVE_VALUE_MASK,
    DesktopBrowserTool,
    PlaywrightBrowserBackend,
)
from tools.tool_logger import ToolCallLogger
from tools.tool_registry import ToolRegistry

PASSWORD = "S3cr3t-PW-xyz"
OTP = "424242"
LOGIN_URL = "https://login.example.test/signin"


# --- fake Playwright: страница входа с password/OTP-полями ------------------


class _Field:
    def __init__(
        self,
        name: str,
        *,
        sensitive: bool,
        value: str = "",
        maskable: bool = True,
        contenteditable: bool = False,
    ) -> None:
        self.name = name
        self.sensitive = sensitive
        self.value = value
        self.maskable = maskable
        self.contenteditable = contenteditable
        self.stash: str | None = None


class _JSHandle:
    def __init__(self, value: dict[str, int]) -> None:
        self._value = value

    def json_value(self) -> dict[str, int]:
        return self._value


class _Frame:
    """Эмулирует DOM-семантику скриптов маскировки по их идентичности.

    Маскировка обязана идти через ``wait_for_function`` с driver
    timeout (E02 remainder): голый ``evaluate`` без таймаута здесь
    намеренно не реализован — его вызов упадёт AttributeError.
    ``fail_on`` инжектит PlaywrightTimeoutError на выбранной фазе
    (mask — после частичной маскировки, как зависший JS посреди
    работы); текст ошибки несёт секрет, чтобы тест доказывал, что
    он не утекает в результат.
    """

    def __init__(self, page: _LoginPage) -> None:
        self.page = page
        self.detached = False
        self.fail_on: str | None = None
        self.delay_seconds = 0.0
        self.timeouts: list[float] = []

    def _visible_fields(self, script: str) -> list[_Field]:
        # Скрипт без обхода shadowRoot полей в shadow DOM не видит — как в
        # реальном Chromium с document.querySelectorAll. Скрипт без
        # contenteditable-селектора не видит contenteditable-полей.
        fields = [
            field
            for field in self.page.fields
            if not field.contenteditable
            or "isContentEditable" in script
            or script == desktop_browser_tool._RESTORE_SENSITIVE_JS
        ]
        if "shadowRoot" in script:
            fields += self.page.shadow_fields
        return fields

    def _maybe_fail(self, phase: str) -> None:
        if self.fail_on == phase:
            raise PlaywrightTimeoutError(f"driver timeout near {PASSWORD}")

    def wait_for_function(
        self, script: str, *, arg: object = None, timeout: float | None = None
    ) -> _JSHandle:
        assert timeout is not None
        assert 0 < timeout <= desktop_browser_tool.MASKING_JS_TIMEOUT_MS
        self.timeouts.append(timeout)
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        if script in (
            desktop_browser_tool._MASK_SENSITIVE_JS,
            desktop_browser_tool._MASK_ALL_TEXT_FIELDS_JS,
        ):
            strict = script == desktop_browser_tool._MASK_ALL_TEXT_FIELDS_JS
            masked = 0
            for field in self._visible_fields(script):
                if (
                    (strict or field.sensitive)
                    and field.maskable
                    and field.value
                    and field.stash is None
                ):
                    field.stash, field.value = field.value, str(arg)
                    masked += 1
            self._maybe_fail("mask")
            return _JSHandle({"count": masked})
        if script in (
            desktop_browser_tool._VERIFY_MASKED_JS,
            desktop_browser_tool._VERIFY_ALL_MASKED_JS,
        ):
            self._maybe_fail("verify")
            strict = script == desktop_browser_tool._VERIFY_ALL_MASKED_JS
            exposed = sum(
                1
                for field in self._visible_fields(script)
                if (strict or field.sensitive) and field.value and field.value != str(arg)
            )
            if strict:
                # Closed shadow roots маскировке недоступны: строгая
                # проверка считает их неподтверждённостью.
                assert "__slavikai_closed_shadow_count__" in script
                exposed += self.page.closed_shadow_hosts
            return _JSHandle({"count": exposed})
        if script == desktop_browser_tool._RESTORE_SENSITIVE_JS:
            self._maybe_fail("restore")
            restored = 0
            shortfall = self.fail_on == "restore_shortfall"
            for field in self._visible_fields(script):
                if field.stash is not None:
                    if shortfall:
                        # Узлы поля заменены во время чтения: stash не
                        # подтверждён в документе, restore его не
                        # считает и не удаляет.
                        shortfall = False
                        continue
                    field.value, field.stash = field.stash, None
                    restored += 1
            return _JSHandle({"count": restored})
        raise AssertionError(f"unexpected script: {script[:40]}")

    def is_detached(self) -> bool:
        return self.detached


class _CDPSession:
    """Fake CDP: DOM.getDocument pierce tree from page counters.

    Declarative / cross-realm / cloned closed roots are invisible
    to the JS registry (``closed_shadow_hosts``) but present here,
    exactly like real Chromium; open and user-agent roots are
    present too and must not withhold a strict observation.
    ``detach`` is deliberately absent: production must never call
    it (it hangs on a busy main thread in real Chromium).
    """

    def __init__(self, page: _LoginPage, loop: asyncio.AbstractEventLoop) -> None:
        self.page = page
        # Production refuses an unbounded CDP wait when the driver
        # loop cannot be identified; the fake models it.
        self._loop = loop
        self.calls: list[tuple[str, dict[str, object]]] = []

    def send(self, method: str, params: dict[str, object]) -> dict[str, object]:
        self.calls.append((method, params))
        assert method == "DOM.getDocument"
        assert params == {"depth": -1, "pierce": True}
        if self.page.cdp_fail:
            raise RuntimeError(f"cdp failed near {PASSWORD}")
        if self.page.cdp_result is not None:
            return self.page.cdp_result
        page = self.page

        def host(mode: str) -> dict[str, object]:
            return {
                "nodeName": "DIV",
                "children": [],
                "shadowRoots": [
                    {"nodeName": "#document-fragment", "shadowRootType": mode, "children": []}
                ],
            }

        children: list[dict[str, object]] = [host("closed")] * page.declarative_closed_hosts
        children += [host("open")] * page.open_shadow_hosts
        # Every input carries a user-agent root in real Chromium.
        children.append(host("user-agent"))
        if page.frame_declarative_closed_hosts:
            children.append(
                {
                    "nodeName": "IFRAME",
                    "children": [],
                    "contentDocument": {
                        "nodeName": "#document",
                        "children": [host("closed")] * page.frame_declarative_closed_hosts,
                    },
                }
            )
        return {"root": {"nodeName": "#document", "children": children}}


class _BodyLocator:
    def __init__(self, page: _LoginPage) -> None:
        self.page = page

    def aria_snapshot(self, *, timeout: float, mode: str) -> str:
        # Как реальный Chromium: значение textbox печатается открытым текстом.
        assert timeout > 0 and mode == "ai"
        lines = [f'- heading "{self.page.heading}"']
        lines.extend(f'- textbox "{field.name}": {field.value}' for field in self.page.fields)
        # Реальный aria_snapshot обходит Shadow DOM и печатает значения оттуда.
        lines.extend(
            f'- textbox "{field.name}": {field.value}' for field in self.page.shadow_fields
        )
        if self.page.declarative_on_snapshot:
            # Closed root появился во время чтения: verify-after обязан
            # поймать его, а не только verify-before.
            self.page.declarative_closed_hosts = 1
        return "\n".join(lines)


class _LoginPage:
    def __init__(self) -> None:
        self.url = "about:blank"
        self.heading = "Sign in"
        self.closed = False
        self.front = False
        self.fields = [
            _Field("Email", sensitive=False),
            _Field("Password", sensitive=True),
            _Field("Code", sensitive=True),
        ]
        self.shadow_fields = [
            _Field("ShadowPassword", sensitive=True),
            _Field("ShadowCode", sensitive=True),
        ]
        self.frames = [_Frame(self)]
        self.closed_shadow_hosts = 0
        # Closed roots, невидимые JS-реестру, но видимые CDP pierce:
        # declarative parser/setHTMLUnsafe, cross-realm после удаления
        # фрейма, clonable clone. Open/user-agent — не блокируют.
        self.declarative_closed_hosts = 0
        self.frame_declarative_closed_hosts = 0
        self.open_shadow_hosts = 0
        self.declarative_on_snapshot = False
        self.cdp_fail = False
        self.cdp_result: dict[str, object] | None = None
        self.context: _Context | None = None

    def locator(self, selector: str) -> _BodyLocator:
        assert selector == "body"
        return _BodyLocator(self)

    def goto(self, url: str, *, wait_until: str, timeout: float) -> None:
        assert wait_until == "domcontentloaded" and timeout > 0
        self.url = url

    def title(self) -> str:
        return "Sign in"

    def bring_to_front(self) -> None:
        self.front = True

    def is_closed(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    def type_credentials(self) -> None:
        """Пользователь сам вводит логин, пароль и MFA в видимом окне."""
        self.fields[0].value = "owner@example.test"
        self.fields[1].value = PASSWORD
        self.fields[2].value = OTP
        self.heading = "Welcome back"

    def type_shadow_credentials(self) -> None:
        """Пользователь ввёл пароль и MFA в форму внутри открытого shadow root."""
        self.shadow_fields[0].value = PASSWORD
        self.shadow_fields[1].value = OTP
        self.heading = "Welcome back"


class _Context:
    def __init__(self, chromium: _Chromium, *, headless: bool) -> None:
        self.chromium = chromium
        self.headless = headless
        self.closed = False
        self.pages: list[_LoginPage] = []
        self.browser = object()
        self.init_scripts: list[str] = []
        self.cdp_sessions: list[_CDPSession] = []
        self._loop = asyncio.new_event_loop()

    def set_default_timeout(self, timeout: int) -> None:
        assert timeout > 0

    def add_init_script(self, *, script: str) -> None:
        self.init_scripts.append(script)

    def new_page(self) -> _LoginPage:
        page = _LoginPage()
        page.context = self
        self.pages.append(page)
        return page

    def new_cdp_session(self, page: _LoginPage) -> _CDPSession:
        assert page in self.pages
        session = _CDPSession(page, self._loop)
        self.cdp_sessions.append(session)
        return session

    def close(self) -> None:
        if self.chromium.fail_close:
            raise RuntimeError("chromium did not exit")
        self.closed = True
        for page in self.pages:
            page.closed = True


class _Chromium:
    def __init__(self) -> None:
        self.contexts: list[_Context] = []
        self.persistent_calls: list[dict[str, object]] = []
        self.fail_close = False

    def launch_persistent_context(self, user_data_dir: str, **kwargs: object) -> _Context:
        self.persistent_calls.append({"user_data_dir": user_data_dir, **kwargs})
        context = _Context(self, headless=bool(kwargs["headless"]))
        self.contexts.append(context)
        return context


class _Playwright:
    def __init__(self) -> None:
        self.chromium = _Chromium()

    def start(self) -> _Playwright:
        return self

    def stop(self) -> None:
        return None


def _security(tmp_path: Path) -> DesktopPathSecurity:
    return DesktopPathSecurity(
        home=tmp_path, policy_store_path=tmp_path / ".run" / "desktop-approvals.json"
    )


def _profile() -> BrowserProfile:
    return BrowserProfile(profile_id="default", owner_id="local")


@pytest.fixture
def playwright(monkeypatch: pytest.MonkeyPatch) -> _Playwright:
    fake = _Playwright()
    monkeypatch.setattr(desktop_browser_tool, "sync_playwright", lambda: fake)
    return fake


def _tool(tmp_path: Path) -> DesktopBrowserTool:
    return DesktopBrowserTool(
        _security(tmp_path), profile=_profile(), profile_root=tmp_path / "profiles"
    )


def _handoff(url: str = LOGIN_URL) -> ToolRequest:
    return ToolRequest("desktop_browser", {"operation": "login_handoff", "url": url})


def _lease_is_held(tmp_path: Path) -> bool:
    try:
        lease = acquire_browser_profile_lease(_profile(), root=tmp_path / "profiles")
    except BrowserProfileBusyError:
        return True
    lease.release()
    return False


# --- backend / service ------------------------------------------------------


def test_handoff_relaunches_same_profile_headed_and_keeps_lease(
    tmp_path: Path, playwright: _Playwright
) -> None:
    tool = _tool(tmp_path)
    opened = tool.handle(
        ToolRequest("desktop_browser", {"operation": "open", "url": "https://shop.example.test/"})
    )
    assert opened.ok
    headless_context = playwright.chromium.contexts[0]
    assert _lease_is_held(tmp_path)

    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())

    calls = playwright.chromium.persistent_calls
    assert [call["headless"] for call in calls] == [True, False]
    assert calls[0]["user_data_dir"] == calls[1]["user_data_dir"]
    assert headless_context.closed
    headed_page = playwright.chromium.contexts[1].pages[0]
    assert headed_page.url == LOGIN_URL and headed_page.front
    request = paused.value.request
    assert request.reason == NEEDS_USER_AUTH
    assert request.url == LOGIN_URL and request.window_ready_monotonic > 0
    # Lease не отпускался ни на перезапуске, ни во время ожидания входа.
    assert _lease_is_held(tmp_path)
    tool.close()
    assert not _lease_is_held(tmp_path)


def test_handoff_resume_returns_fresh_masked_observation_once(
    tmp_path: Path, playwright: _Playwright
) -> None:
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.type_credentials()
    attempt = paused.value.request.attempt_id
    resumed = ToolRequest(
        "desktop_browser",
        {"operation": "login_handoff", "url": LOGIN_URL},
        user_auth_resume=attempt,
    )

    result = tool.handle(resumed)

    assert result.ok
    assert result.data["user_returned_control"] is True
    # «Готово» — не доказательство входа: решение за моделью по observation.
    assert result.data["login_verified"] is False
    snapshot = str(result.data["snapshot"])
    assert "Welcome back" in snapshot
    assert PASSWORD not in snapshot and OTP not in snapshot
    # Строгая маскировка после handoff: скрыты все текстовые поля, включая
    # Email — MFA-код в обычном поле без autocomplete неотличим от текста.
    assert "owner@example.test" not in snapshot
    assert snapshot.count(SENSITIVE_VALUE_MASK) == 3
    assert result.data["masked_sensitive_fields"] == 3
    # Значения в окне пользователя восстановлены после снимка.
    assert page.fields[0].value == "owner@example.test"
    assert page.fields[1].value == PASSWORD and page.fields[2].value == OTP

    again = tool.handle(resumed)
    assert not again.ok
    assert again.meta == {"reason_code": "user_auth_attempt_unavailable"}
    tool.close()


def test_snapshot_never_contains_password_or_otp(tmp_path: Path, playwright: _Playwright) -> None:
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    playwright.chromium.contexts[0].pages[0].type_credentials()

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok
    text = repr(snapshot.data)
    assert PASSWORD not in text and OTP not in text
    assert "owner@example.test" in text
    tool.close()


def test_user_auth_resume_is_only_valid_for_handoff(
    tmp_path: Path, playwright: _Playwright
) -> None:
    backend = PlaywrightBrowserBackend(
        _security(tmp_path),
        cancelled=lambda: False,
        user_data_dir=tmp_path / "profiles" / "local" / "default",
        profile_root=tmp_path / "profiles",
    )
    with pytest.raises(ValueError, match="user_auth_resume"):
        backend.handle(
            ToolRequest("desktop_browser", {"operation": "snapshot"}, user_auth_resume="x")
        )
    unknown = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume="never-issued",
        )
    )
    assert not unknown.ok
    assert unknown.meta == {"reason_code": "user_auth_attempt_unavailable"}
    assert playwright.chromium.persistent_calls == []


def test_handoff_requires_url_and_persistent_profile(tmp_path: Path) -> None:
    disposable = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)
    refused = disposable.handle(_handoff())
    assert not refused.ok and "persistent" in str(refused.error)
    tool = _tool(tmp_path)
    missing = tool.handle(ToolRequest("desktop_browser", {"operation": "login_handoff"}))
    assert not missing.ok and "url" in str(missing.error)


def test_failed_close_keeps_profile_lease(tmp_path: Path, playwright: _Playwright) -> None:
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired):
        tool.handle(_handoff())
    playwright.chromium.fail_close = True

    with pytest.raises(RuntimeError, match="chromium did not exit"):
        tool.close()

    # Chromium может быть жив на этом user_data_dir: lease не отпускается.
    assert _lease_is_held(tmp_path)
    playwright.chromium.fail_close = False


# --- DesktopRuntime: пауза, «Готово», таймаут, retry -------------------------


class _ScriptedBrain(Brain):
    supports_native_tools = True

    def __init__(self, results: list[LLMResult]) -> None:
        self.results = list(results)
        self.messages_seen: list[list[LLMMessage]] = []

    def generate(self, messages, config=None, tools=None):  # type: ignore[override]
        del config, tools
        self.messages_seen.append(list(messages))
        return self.results.pop(0)


class _Parent:
    response_preferences = ResponsePreferences()

    def __init__(self, brain: Brain, registry: ToolRegistry, tool: DesktopBrowserTool) -> None:
        self.brain = brain
        self.tool_registry = registry
        self.tool = tool
        self.main_config = None
        self.desktop_execution_control = DesktopExecutionControl()
        self.activity = ComputerActivityLog()
        self.closed_resources = 0

    def _get_main_brain(self) -> Brain:
        return self.brain

    def _build_tool_gateway(self, *, budget=None) -> ToolGateway:  # noqa: ANN001
        del budget
        return ToolGateway(
            self.tool_registry,
            pre_call=self.activity.pre_call,
            post_call=self.activity.post_call,
            run_policy=RunPolicy(mode="desktop", execution_target="desktop"),
        )

    def close_desktop_resources(self) -> None:
        self.closed_resources += 1
        self.tool.close()


def _handoff_call(call_id: str = "login-1") -> LLMResult:
    return LLMResult(
        text="need login",
        tool_calls=[
            ToolCall(
                id=call_id,
                name="desktop_browser",
                arguments={"operation": "login_handoff", "url": LOGIN_URL},
            )
        ],
    )


def _snapshot_call(call_id: str = "snapshot-1") -> LLMResult:
    # Re-check the page after a handoff resume: control return is not
    # proof of login (DOT [FINDING] P1 follow-up, E05-T03), so the model
    # must observe the page again before the run can be DONE. No page_id:
    # the snapshot defaults to the active page, i.e. the handoff page.
    return LLMResult(
        text="recheck",
        tool_calls=[
            ToolCall(
                id=call_id,
                name="desktop_browser",
                arguments={"operation": "snapshot"},
            )
        ],
    )


def _runtime_setup(
    tmp_path: Path, results: list[LLMResult], *, timeout: float = 300.0
) -> tuple[DesktopRuntime, _Parent, _ScriptedBrain, Path]:
    log_path = tmp_path / "tool_calls.log"
    registry = ToolRegistry(call_logger=ToolCallLogger(log_path))
    tool = _tool(tmp_path)
    registry.register(
        "desktop_browser",
        tool,
        capability="exec",
        risk_classes=["network", "external_side_effect"],
        execution_targets={"desktop"},
    )
    brain = _ScriptedBrain(results)
    parent = _Parent(brain, registry, tool)
    runtime = DesktopRuntime(
        parent,  # type: ignore[arg-type]
        run_coordinator=DesktopRunCoordinator(),
        user_auth_timeout_seconds=timeout,
    )
    return runtime, parent, brain, log_path


def _assert_no_secret_leak(parent: _Parent, brain: _ScriptedBrain, log_path: Path) -> None:
    model_text = repr(brain.messages_seen)
    assert PASSWORD not in model_text and OTP not in model_text
    log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    assert PASSWORD not in log_text and OTP not in log_text
    activity = repr(parent.activity.drain())
    assert PASSWORD not in activity and OTP not in activity


def test_runtime_pauses_then_done_resumes_with_fresh_observation(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, parent, brain, log_path = _runtime_setup(
        tmp_path,
        [_handoff_call(), _snapshot_call(), LLMResult(text="Logged in, continuing.")],
    )
    with pytest.raises(UserAuthRequired) as paused:
        runtime.run("buy the thing")
    continuation = paused.value.continuation
    assert continuation is not None
    pause = continuation.approval
    assert isinstance(pause, UserAuthRequest)
    assert pause.timeout_seconds == 300.0 and pause.expires_at_epoch is not None
    assert runtime.has_continuation(continuation)
    assert _lease_is_held(tmp_path)
    assert len(brain.messages_seen) == 1
    playwright.chromium.contexts[0].pages[0].type_credentials()

    outcome = runtime.resume("buy the thing", continuation, user_auth="done")

    assert outcome.text == "Logged in, continuing."
    # Модель получила свежий observation как результат того же tool call,
    # а затем перепроверила страницу snapshot'ом: без него run не DONE.
    tool_messages = [m for m in brain.messages_seen[-1] if m.role == "tool"]
    assert len(tool_messages) == 2
    assert "Welcome back" in tool_messages[0].content
    assert '"login_verified": false' in tool_messages[0].content
    _assert_no_secret_leak(parent, brain, log_path)
    # Run завершён: окно закрыто, lease профиля и хоста отпущены.
    assert not runtime.has_continuation(continuation)
    assert not _lease_is_held(tmp_path)
    with pytest.raises(DesktopContinuationUnavailable):
        runtime.resume("buy the thing", continuation, user_auth="done")
    runtime.close()


def test_runtime_refuses_wrong_resume_kind_and_early_retry(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, _parent, _brain, _log = _runtime_setup(tmp_path, [_handoff_call()])
    with pytest.raises(UserAuthRequired) as paused:
        runtime.run("login")
    continuation = paused.value.continuation
    assert continuation is not None
    with pytest.raises(DesktopContinuationUnavailable, match="approval_continuation"):
        runtime.resume("login", continuation)
    with pytest.raises(DesktopContinuationUnavailable, match="user_auth_retry_unavailable"):
        runtime.resume("login", continuation, user_auth="retry")
    # Отказ не снимает паузу: run всё ещё ждёт входа, окно открыто.
    assert runtime.has_continuation(continuation)
    assert not playwright.chromium.contexts[0].closed
    runtime.cancel_pending()
    assert not _lease_is_held(tmp_path)
    runtime.close()


def test_timeout_closes_window_keeps_needs_user_auth_and_allows_retry(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, parent, brain, log_path = _runtime_setup(
        tmp_path,
        [_handoff_call(), _snapshot_call(), LLMResult(text="Logged in after retry.")],
        timeout=0.05,
    )
    with pytest.raises(UserAuthRequired) as paused:
        runtime.run("login")
    continuation = paused.value.continuation
    assert continuation is not None
    deadline = time.monotonic() + 5
    while not runtime.user_auth_expired(continuation) and time.monotonic() < deadline:
        time.sleep(0.01)

    assert runtime.user_auth_expired(continuation)
    # Попытка закончилась: окно закрыто, lease профиля отпущен после закрытия.
    assert playwright.chromium.contexts[0].closed
    assert parent.closed_resources == 1
    assert not _lease_is_held(tmp_path)
    # Run остаётся в NEEDS_USER_AUTH: пауза жива, просроченное «Готово» — отказ.
    assert runtime.has_continuation(continuation)
    with pytest.raises(DesktopContinuationUnavailable, match="user_auth_attempt_expired"):
        runtime.resume("login", continuation, user_auth="done")
    assert runtime.has_continuation(continuation)

    with pytest.raises(UserAuthRequired) as retried:
        runtime.resume("login", continuation, user_auth="retry")

    # Явный retry — новая попытка в новом видимом окне того же профиля.
    assert [call["headless"] for call in playwright.chromium.persistent_calls] == [False, False]
    retry_continuation = retried.value.continuation
    assert retry_continuation is not None
    assert retried.value.request.attempt_id != paused.value.request.attempt_id
    assert _lease_is_held(tmp_path)
    playwright.chromium.contexts[1].pages[0].type_credentials()
    outcome = runtime.resume("login", retry_continuation, user_auth="done")
    assert outcome.text == "Logged in after retry."
    _assert_no_secret_leak(parent, brain, log_path)
    runtime.close()


def test_timeout_with_failed_close_keeps_profile_lease(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, parent, _brain, _log = _runtime_setup(tmp_path, [_handoff_call()], timeout=0.05)
    with pytest.raises(UserAuthRequired) as paused:
        runtime.run("login")
    continuation = paused.value.continuation
    assert continuation is not None
    playwright.chromium.fail_close = True
    deadline = time.monotonic() + 5
    while not runtime.user_auth_expired(continuation) and time.monotonic() < deadline:
        time.sleep(0.01)

    assert runtime.user_auth_expired(continuation)
    assert parent.closed_resources == 1
    # Закрытие Chromium не подтверждено — lease профиля не освобождается.
    assert _lease_is_held(tmp_path)
    with pytest.raises(DesktopContinuationUnavailable, match="user_auth_retry_unavailable"):
        runtime.resume("login", continuation, user_auth="retry")
    assert runtime.has_continuation(continuation)
    playwright.chromium.fail_close = False
    receipt = runtime.cancel_pending()
    assert receipt is not None and receipt.resources == "unknown"
    assert not runtime.run_coordinator.try_acquire()
    runtime.close()


def test_handoff_tool_log_records_pause_without_window_contents(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, _parent, _brain, log_path = _runtime_setup(tmp_path, [_handoff_call()])
    with pytest.raises(UserAuthRequired):
        runtime.run("login")
    records = ToolCallLogger(log_path).read_recent()
    assert [(item.tool, item.ok, item.error) for item in records] == [
        ("desktop_browser", False, NEEDS_USER_AUTH)
    ]
    assert records[0].args == {"operation": "login_handoff", "url": LOGIN_URL}
    runtime.cancel_pending()
    runtime.close()


def test_gateway_resume_refuses_foreign_subject(tmp_path: Path) -> None:
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "log"))
    calls: list[ToolRequest] = []

    def handler(request: ToolRequest) -> ToolResult:
        calls.append(request)
        return ToolResult.success({"ok": True})

    registry.register("desktop_browser", handler, capability="exec", execution_targets={"desktop"})
    gateway = ToolGateway(
        registry, run_policy=RunPolicy(mode="desktop", execution_target="desktop")
    )
    pause = UserAuthRequest(
        attempt_id="a1",
        tool="desktop_browser",
        page_id="p",
        url=LOGIN_URL,
        title="Sign in",
        window_ready_monotonic=1.0,
        control_returned=True,
    )
    request = ToolRequest("desktop_browser", {"operation": "login_handoff", "url": LOGIN_URL})
    with pytest.raises(ValueError, match="user_auth_subject_mismatch"):
        gateway.call_user_auth_resumed(ToolRequest("other", {}), pause)
    with pytest.raises(ValueError, match="user_auth_subject_mismatch"):
        gateway.call_user_auth_resumed(
            request, UserAuthRequest(**{**pause.__dict__, "session_id": "s2"})
        )
    with pytest.raises(ValueError, match="user_auth_subject_mismatch"):
        gateway.call_user_auth_resumed(
            request, UserAuthRequest(**{**pause.__dict__, "control_returned": False})
        )
    assert calls == []
    assert gateway.call_user_auth_resumed(request, pause).ok
    assert calls[0].user_auth_resume == "a1"


# --- E02-T04 rework (PR #181 round 1): регрессии на findings Codex ------------


def test_snapshot_masks_shadow_dom_password_and_otp(
    tmp_path: Path, playwright: _Playwright
) -> None:
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    page.type_shadow_credentials()

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok
    text = str(snapshot.data["snapshot"])
    assert PASSWORD not in text and OTP not in text
    assert snapshot.data["masked_sensitive_fields"] == 2
    # Значения в shadow DOM восстановлены после снимка.
    assert page.shadow_fields[0].value == PASSWORD
    assert page.shadow_fields[1].value == OTP
    tool.close()


def test_snapshot_withheld_when_masking_unconfirmed(
    tmp_path: Path, playwright: _Playwright
) -> None:
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    page.fields[1].maskable = False  # маскировка не может подтвердить поле
    page.type_credentials()

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert not snapshot.ok
    assert "masking could not be confirmed" in str(snapshot.error)
    assert "snapshot" not in snapshot.data
    assert PASSWORD not in repr(snapshot.data)
    tool.close()


PLAIN_MFA = "135790"


def test_handoff_resume_masks_plain_text_field_without_autocomplete(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # MFA-форма держит код в обычном текстовом поле без
    # autocomplete="one-time-code" (fake: sensitive=False) — после
    # handoff он не должен уйти в snapshot модели.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.fields[0].value = PLAIN_MFA  # обычное поле без структурных признаков
    page.fields[1].value = PASSWORD
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert result.ok
    assert PLAIN_MFA not in repr(result.data)
    assert PASSWORD not in repr(result.data)
    assert result.data["masked_sensitive_fields"] == 2
    assert page.fields[0].value == PLAIN_MFA  # восстановлено после снимка
    tool.close()


def test_handoff_resume_withheld_when_plain_field_unmaskable(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Если отсутствие секретов в обычном поле подтвердить нельзя —
    # snapshot модели не уходит (явный отказ, не fallback).
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.fields[0].maskable = False
    page.fields[0].value = PLAIN_MFA
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    assert "snapshot" not in result.data
    assert PLAIN_MFA not in repr(result.data)
    tool.close()


# --- E02 masking remainder: contenteditable, closed shadow, timeout -------


def test_snapshot_masks_sensitive_contenteditable_only(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Обычный snapshot: contenteditable с autocomplete one-time-code —
    # структурно чувствительный, маскируется; обычный contenteditable
    # текст страницы остаётся видимым (структурная граница, не угадывание).
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    otp_editor = _Field("OtpEditor", sensitive=True, value=OTP, contenteditable=True)
    note_editor = _Field("NoteEditor", sensitive=False, value="public note", contenteditable=True)
    page.fields.extend([otp_editor, note_editor])

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok
    text = str(snapshot.data["snapshot"])
    assert OTP not in text
    assert "public note" in text
    assert otp_editor.value == OTP  # восстановлено после снимка
    assert note_editor.value == "public note"
    tool.close()


def test_handoff_resume_masks_plain_contenteditable(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Строгая маскировка после ручного входа: секрет, введённый в
    # обычный contenteditable без autocomplete, не уходит в snapshot.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    editor = _Field("Editor", sensitive=False, value=PLAIN_MFA, contenteditable=True)
    page.fields.append(editor)
    page.fields[1].value = PASSWORD
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert result.ok
    assert PLAIN_MFA not in repr(result.data)
    assert PASSWORD not in repr(result.data)
    assert editor.value == PLAIN_MFA  # восстановлено
    tool.close()


def test_strict_observation_withheld_with_closed_shadow_root(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Closed shadow root маскировке недоступен: строгая observation
    # запрещена явным отказом, а не молча пропущена. Поля при этом
    # восстановлены (mask успел отработать до verify).
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.closed_shadow_hosts = 1
    page.fields[1].value = PASSWORD
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    assert "snapshot" not in result.data
    assert PASSWORD not in repr(result.data)
    assert page.fields[1].value == PASSWORD  # восстановлено
    tool.close()


def test_strict_observation_withheld_with_declarative_closed_shadow(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Declarative closed shadow JS-реестру невидим (closed_shadow_hosts=0),
    # но CDP pierce его видит: строгая observation запрещена. Удаление
    # host снимает счёт — следующая строгая observation проходит.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.declarative_closed_hosts = 1
    page.fields[1].value = PASSWORD
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    assert "snapshot" not in result.data
    assert PASSWORD not in repr(result.data)
    assert page.fields[1].value == PASSWORD  # восстановлено
    context = playwright.chromium.contexts[0]
    assert len(context.cdp_sessions) == 1
    assert context.cdp_sessions[0].calls  # CDP реально спрашивали

    page.declarative_closed_hosts = 0  # host удалён из документа
    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
    assert snapshot.ok, snapshot.error
    assert snapshot.data["strict_masking"] is True
    assert PASSWORD not in repr(snapshot.data)
    # Сессия кешируется, а не создаётся на каждую observation.
    assert len(context.cdp_sessions) == 1
    tool.close()


def test_strict_observation_withheld_with_frame_declarative_closed_shadow(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Declarative closed внутри iframe: CDP pierce следует за
    # contentDocument, строгая observation запрещена.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.frame_declarative_closed_hosts = 1
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    tool.close()


def test_strict_observation_open_declarative_shadow_does_not_block(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Open declarative root маскировке доступен (JS обходит open
    # shadow), user-agent roots есть у каждого input: ни тот, ни
    # другой строгую observation не запрещают.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.open_shadow_hosts = 2
    page.type_credentials()
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert result.ok, result.error
    assert PASSWORD not in repr(result.data)
    tool.close()


def test_strict_observation_declarative_added_during_read_withheld(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Closed root появился во время чтения (verify-before чист):
    # verify-after CDP обязан запретить результат.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.declarative_on_snapshot = True
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    assert "snapshot" not in result.data
    context = playwright.chromium.contexts[0]
    assert len(context.cdp_sessions[0].calls) == 2  # до и после чтения
    tool.close()


def test_strict_observation_cdp_failure_fail_closed_and_session_dropped(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Ошибка CDP — неподтверждённость, а не пропуск проверки: строгая
    # observation запрещена, текст ошибки драйвера (с секретом) не
    # утекает, поля восстановлены, упавшая сессия не переиспользуется.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.cdp_fail = True
    page.fields[1].value = PASSWORD
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    assert PASSWORD not in repr(result.data)
    assert PASSWORD not in str(result.error)
    assert page.fields[1].value == PASSWORD

    page.cdp_fail = False
    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
    assert snapshot.ok, snapshot.error
    assert len(playwright.chromium.contexts[0].cdp_sessions) == 2
    tool.close()


@pytest.mark.parametrize(
    "cdp_result",
    [
        {},
        {"root": []},
        {"root": {"children": "nope"}},
        {"root": {"children": [{"shadowRoots": "nope"}]}},
        {"root": {"children": [{"shadowRoots": [{"children": []}]}]}},
        {"root": {"children": [{"contentDocument": []}]}},
    ],
)
def test_strict_observation_cdp_malformed_tree_fail_closed(
    tmp_path: Path, playwright: _Playwright, cdp_result: dict[str, object]
) -> None:
    # Битое дерево CDP — отсутствие closed roots не подтверждено.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.cdp_result = cdp_result
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    tool.close()


def test_non_strict_snapshot_does_not_call_cdp(tmp_path: Path, playwright: _Playwright) -> None:
    # Обычный просмотр CDP не дёргает и при declarative closed не
    # запрещается (aria_snapshot closed roots не пробивает).
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    page.declarative_closed_hosts = 1
    page.type_credentials()

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok, snapshot.error
    assert PASSWORD not in repr(snapshot.data)
    assert playwright.chromium.contexts[0].cdp_sessions == []
    tool.close()


def test_strict_busy_verify_timeout_never_reaches_cdp(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # CDP-запрос без driver timeout: на уже зависшей странице до него
    # не доходим — ограниченный JS verify запрещает observation раньше.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.frames[0].fail_on = "verify"
    attempt = paused.value.request.attempt_id

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )

    assert not result.ok
    assert "masking could not be confirmed" in str(result.error)
    assert playwright.chromium.contexts[0].cdp_sessions == []
    tool.close()


def test_bounded_cdp_call_watchdog_cancels_driver_task() -> None:
    # Codex P1 #416: CDP send без driver timeout. Если main thread
    # завис после JS verify, watchdog отменяет задачу драйвера по
    # истечении бюджета маскировки и освобождает executor отказом,
    # а не висит неограниченно. Здесь задача-муляж с тем же
    # qualname, что у Playwright CDPSession.send; реальный драйвер
    # проверяет opt-in Chromium-тест ниже.
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    released = threading.Event()

    class CDPSession:
        async def send(self) -> None:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                released.set()
                raise

    def blocking_call() -> str:
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(CDPSession().send()))
        assert released.wait(timeout=10)
        return "late"

    budget = [0.2]
    started = time.monotonic()
    try:
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            PlaywrightBrowserBackend._bounded_cdp_call(
                blocking_call,
                loop_owner=type("Owner", (), {"_loop": loop})(),
                failure="sensitive field masking could not be confirmed; observation withheld",
                budget_seconds=budget,
            )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5)
        loop.close()
    assert time.monotonic() - started < 5
    assert budget[0] <= 0


def test_bounded_cdp_call_watchdog_escalates_to_unrecognized_task() -> None:
    # DOT P2 #416: задача драйвера не распознана по qualname
    # (рефактор драйвера) — watchdog после grace-периода отменяет
    # все задачи, созданные во время вызова, а не ждёт вечно.
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    released = threading.Event()

    async def renamed_driver_wait() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            released.set()
            raise

    def blocking_call() -> str:
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(renamed_driver_wait()))
        assert released.wait(timeout=10)
        return "late"

    started = time.monotonic()
    try:
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            PlaywrightBrowserBackend._bounded_cdp_call(
                blocking_call,
                loop_owner=type("Owner", (), {"_loop": loop})(),
                failure="sensitive field masking could not be confirmed; observation withheld",
                budget_seconds=[0.2],
            )
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5)
        loop.close()
    # Бюджет 0.2 + grace 1 c + запас; не неограниченно.
    assert time.monotonic() - started < 5


def test_bounded_cdp_call_refuses_without_driver_loop_or_budget() -> None:
    # Неограниченное CDP-ожидание не запускается вообще: без
    # идентифицируемого driver loop (watchdog не сможет отменить)
    # или без остатка бюджета вызов запрещён до старта.
    called = False

    def call() -> str:
        nonlocal called
        called = True
        return "ok"

    failure = "sensitive field masking could not be confirmed; observation withheld"
    with pytest.raises(ValueError, match="masking could not be confirmed"):
        PlaywrightBrowserBackend._bounded_cdp_call(
            call, loop_owner=object(), failure=failure, budget_seconds=[1.0]
        )
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            PlaywrightBrowserBackend._bounded_cdp_call(
                call,
                loop_owner=type("Owner", (), {"_loop": loop})(),
                failure=failure,
                budget_seconds=[0.0],
            )
    finally:
        loop.close()
    assert not called


@pytest.mark.parametrize("phase", ["mask", "verify", "restore"])
def test_masking_driver_timeout_withholds_observation(
    tmp_path: Path, playwright: _Playwright, phase: str
) -> None:
    # Driver timeout на любой фазе mask/verify/restore: observation
    # запрещена, секрет из текста ошибки драйвера не утекает, снимка
    # в результате нет. После mask/verify timeout поля восстановлены;
    # после restore timeout поле остаётся замаскированным со stash, и
    # следующий успешный snapshot восстанавливает оригинал.
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    page.type_credentials()
    page.frames[0].fail_on = phase

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert not snapshot.ok
    assert "snapshot" not in snapshot.data
    assert PASSWORD not in repr(snapshot.data)
    assert PASSWORD not in str(snapshot.error)
    if phase == "restore":
        assert "could not be restored" in str(snapshot.error)
        assert page.fields[1].value == SENSITIVE_VALUE_MASK
        assert page.fields[1].stash == PASSWORD
        page.frames[0].fail_on = None
        retry = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
        assert retry.ok
        assert PASSWORD not in str(retry.data["snapshot"])
        assert page.fields[1].value == PASSWORD  # stash восстановлен
    else:
        assert "masking could not be confirmed" in str(snapshot.error)
        assert page.fields[1].value == PASSWORD  # restore отработал
    tool.close()


def test_masking_budget_is_shared_across_phases(
    tmp_path: Path, playwright: _Playwright, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DOT P2 #383: таймаут — один бюджет на всю маскировку
    # observation, не по вызову на фазу/фрейм. Медленные mask+verify
    # съедают бюджет, verify-after отказывает без вызова драйвера;
    # restore идёт по отдельному бюджету и поля восстанавливает.
    monkeypatch.setattr(desktop_browser_tool, "MASKING_JS_TIMEOUT_MS", 100)
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    page.type_credentials()
    page.frames[0].delay_seconds = 0.06

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert not snapshot.ok
    assert "masking could not be confirmed" in str(snapshot.error)
    assert "snapshot" not in snapshot.data
    assert PASSWORD not in repr(snapshot.data)
    # mask получил полный бюджет, verify — только остаток.
    assert page.frames[0].timeouts[0] == 100
    assert page.frames[0].timeouts[1] < 100
    assert page.fields[1].value == PASSWORD  # restore по своему бюджету
    tool.close()


def test_restore_shortfall_withholds_observation(tmp_path: Path, playwright: _Playwright) -> None:
    # Codex P2 #383: поле/узлы заменены страницей во время чтения —
    # restore не подтвердил оригинал в актуальном документе.
    # Observation запрещена, а не успешна с маской в форме; stash
    # сохранён, следующий snapshot восстанавливает оригинал.
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    page = playwright.chromium.contexts[0].pages[0]
    page.type_credentials()
    page.frames[0].fail_on = "restore_shortfall"

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert not snapshot.ok
    assert "could not be restored" in str(snapshot.error)
    assert "snapshot" not in snapshot.data
    assert PASSWORD not in repr(snapshot.data)
    assert page.fields[1].stash == PASSWORD

    page.frames[0].fail_on = None
    retry = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
    assert retry.ok
    assert PASSWORD not in str(retry.data["snapshot"])
    assert page.fields[1].value == PASSWORD
    tool.close()


def test_init_script_registers_closed_shadow_roots(tmp_path: Path, playwright: _Playwright) -> None:
    # Реестр closed shadow ставится init-скриптом контекста до
    # скриптов страницы; поведение на реальном Chromium — opt-in
    # e2e ниже.
    tool = _tool(tmp_path)
    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": LOGIN_URL}))
    assert opened.ok
    scripts = playwright.chromium.contexts[0].init_scripts
    assert len(scripts) == 1
    assert "attachShadow" in scripts[0]
    assert "__slavikai_closed_shadow_count__" in scripts[0]
    # Реестр не удерживает удалённые closed hosts сильными ссылками
    # (Codex P2 #383): только WeakRef.
    assert "WeakRef" in scripts[0]
    assert "closedHosts.add" not in scripts[0]
    tool.close()


def test_failed_close_during_handoff_restart_keeps_lease(
    tmp_path: Path, playwright: _Playwright
) -> None:
    tool = _tool(tmp_path)
    opened = tool.handle(
        ToolRequest("desktop_browser", {"operation": "open", "url": "https://shop.example.test/"})
    )
    assert opened.ok
    playwright.chromium.fail_close = True

    # Перезапуск headless -> headed падает на закрытии: headed-окно не
    # открывается, handoff не начинается.
    refused = tool.handle(_handoff())
    assert not refused.ok
    assert [call["headless"] for call in playwright.chromium.persistent_calls] == [True]

    # Повторный cleanup не превращает упавшее закрытие в подтверждённое:
    # lease профиля остаётся удержанным.
    with pytest.raises(RuntimeError, match="chromium did not exit"):
        tool.close()
    assert _lease_is_held(tmp_path)
    assert tool._service.unconfirmed_close_count() == 1
    # Повторный cleanup — no-op на уровне сервиса: lease не освобождается.
    tool.close()
    assert _lease_is_held(tmp_path)
    assert tool._service.unconfirmed_close_count() == 1
    playwright.chromium.fail_close = False


def test_gateway_approval_on_resume_keeps_attempt_id(tmp_path: Path) -> None:
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "log"))
    calls: list[ToolRequest] = []

    def handler(request: ToolRequest) -> ToolResult:
        calls.append(request)
        return ToolResult.success({"ok": True})

    registry.register("desktop_browser", handler, capability="exec", execution_targets={"desktop"})
    scope = DesktopApprovalScope(
        tool="desktop_browser",
        action="login_handoff",
        target_pattern=LOGIN_URL,
        risk_class="user_handoff",
    )
    ask_rule = DesktopApprovalRule.create(effect="ask", source="persistent", scope=scope)
    security = DesktopPathSecurity(
        home=tmp_path, policy_store_path=tmp_path / ".run" / "desktop_approvals.json"
    )

    def gateway_with(rules: list[DesktopApprovalRule]) -> ToolGateway:
        return ToolGateway(
            registry,
            approval_context=ApprovalContext(
                safe_mode=True,
                session_id="desktop-session",
                approved_categories=set(),
                execution_target="desktop",
                desktop_policy=DesktopPolicyRuntime(rules),
                desktop_security=security,
            ),
            run_policy=RunPolicy(mode="desktop", execution_target="desktop"),
        )

    pause = UserAuthRequest(
        attempt_id="a1",
        tool="desktop_browser",
        page_id="p",
        url=LOGIN_URL,
        title="Sign in",
        window_ready_monotonic=1.0,
        session_id="desktop-session",
        control_returned=True,
    )
    request = ToolRequest("desktop_browser", {"operation": "login_handoff", "url": LOGIN_URL})

    with pytest.raises(ApprovalRequired) as required:
        gateway_with([ask_rule]).call_user_auth_resumed(request, pause)
    # Approval на продолжение несёт тот же attempt_id.
    assert required.value.request.user_auth_attempt_id == "a1"
    assert calls == []

    once_allow = DesktopApprovalRule.create(effect="allow", source="once", scope=scope)
    result = gateway_with([ask_rule, once_allow]).call_approved_once(
        request, required.value.request
    )

    assert result.ok
    # Подтверждение завершило ту же попытку, а не запустило новый handoff.
    assert calls[0].user_auth_resume == "a1"


class _StreamingBrain:
    supports_native_tools = True

    def __init__(self) -> None:
        self.calls = 0
        self.messages_seen: list[list[LLMMessage]] = []

    def generate(self, messages, config=None, tools=None):  # type: ignore[no-untyped-def]
        del config, tools
        self.calls += 1
        self.messages_seen.append(list(messages))
        if self.calls == 1:
            return _handoff_call()
        return LLMResult(text="streaming cannot login")

    def generate_stream_events(self, messages, config=None, tools=None, cancellation_token=None):  # type: ignore[no-untyped-def]
        result = self.generate(messages, config, tools)
        for call in result.tool_calls:
            yield ToolCallCompleted(call=call)
        if result.text:
            yield TextDelta(text=result.text)
        yield Done()


def test_streaming_path_refuses_login_handoff_before_window(
    tmp_path: Path, playwright: _Playwright
) -> None:
    registry = ToolRegistry(call_logger=ToolCallLogger(tmp_path / "log"))
    tool = _tool(tmp_path)
    registry.register(
        "desktop_browser",
        tool,
        capability="exec",
        risk_classes=["network", "external_side_effect"],
        execution_targets={"desktop"},
    )
    policy = RunPolicy(mode="desktop", execution_target="desktop")
    brain = _StreamingBrain()

    events = list(
        AgentToolLoop(max_iterations=4).run_stream_events(
            brain=brain,  # type: ignore[arg-type]
            gateway=ToolGateway(registry, run_policy=policy),
            messages=[LLMMessage(role="user", content="login please")],
            tools=registry.list_tool_specs(policy=policy),
        )
    )

    completed = [event for event in events if isinstance(event, ToolCallCompleted)]
    assert len(completed) == 1
    assert completed[0].result is not None
    assert not completed[0].result.ok
    assert completed[0].result.meta == {
        "reason_code": "user_auth_streaming_unsupported",
        "execution_started": False,
    }
    # Отказ до открытия окна: Chromium не стартовал вовсе.
    assert playwright.chromium.persistent_calls == []
    assert brain.calls == 2
    tool.close()


# --- opt-in: реальный headless Chromium, редакция aria_snapshot --------------

LOGIN_FORM_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<label>Email <input name="email" autocomplete="username"></label>
<label>Password <input type="password" name="pw"></label>
<label>Code <input name="otp" autocomplete="one-time-code"></label>
</body></html>
"""


class _FormHandler(BaseHTTPRequestHandler):
    html = LOGIN_FORM_HTML

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        payload = self.html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        del args


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_snapshot_redacts_password_and_otp(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        for label, value in (
            ("Email", "owner@example.test"),
            ("Password", PASSWORD),
            ("Code", OTP),
        ):
            typed = tool.handle(
                ToolRequest(
                    "desktop_browser",
                    {
                        "operation": "input",
                        "selector_type": "label",
                        "selector": label,
                        "value": value,
                    },
                )
            )
            assert typed.ok, typed.error
        snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
        assert snapshot.ok, snapshot.error
        text = str(snapshot.data["snapshot"])
        assert PASSWORD not in text and OTP not in text
        assert "owner@example.test" in text
        assert snapshot.data["masked_sensitive_fields"] == 2
        read_back = tool.handle(
            ToolRequest(
                "desktop_browser",
                {
                    "operation": "input",
                    "selector_type": "label",
                    "selector": "Password",
                    "value": PASSWORD,
                },
            )
        )
        assert read_back.ok, read_back.error
    finally:
        tool.close()
        server.shutdown()


SHADOW_PASSWORD = "shadow-pw-synthetic-123"
SHADOW_OTP = "987654"

SHADOW_FORM_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<label>Email <input name="email" autocomplete="username"></label>
<label>Password <input type="password" name="pw"></label>
<div id="shadow-host"></div>
<script>
  const root = document.getElementById('shadow-host').attachShadow({mode: 'open'});
  root.innerHTML =
    '<label>Vault key <input type="password" name="spw"></label>' +
    '<label>Vault code <input name="sotp" autocomplete="one-time-code"></label>';
  root.querySelector('[name=spw]').value = 'SHADOW_PASSWORD_VALUE';
  root.querySelector('[name=sotp]').value = 'SHADOW_OTP_VALUE';
</script>
</body></html>
""".replace("SHADOW_PASSWORD_VALUE", SHADOW_PASSWORD).replace("SHADOW_OTP_VALUE", SHADOW_OTP)


class _ShadowFormHandler(_FormHandler):
    html = SHADOW_FORM_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_snapshot_redacts_shadow_dom_secrets(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ShadowFormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        for label, value in (("Email", "owner@example.test"), ("Password", PASSWORD)):
            typed = tool.handle(
                ToolRequest(
                    "desktop_browser",
                    {
                        "operation": "input",
                        "selector_type": "label",
                        "selector": label,
                        "value": value,
                    },
                )
            )
            assert typed.ok, typed.error
        snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
        assert snapshot.ok, snapshot.error
        text = str(snapshot.data["snapshot"])
        assert PASSWORD not in text
        assert SHADOW_PASSWORD not in text and SHADOW_OTP not in text
        assert "owner@example.test" in text
        # Light password + shadow password + shadow OTP замаскированы.
        assert snapshot.data["masked_sensitive_fields"] == 3
    finally:
        tool.close()
        server.shutdown()


NOTE_SECRET = "note-secret-value"
SHADOW_PLAIN = "shadow-plain-value"

PLAIN_MFA_FORM_HTML = (
    """<!doctype html><html><body><h1>Sign in</h1>
<label>Email <input name="email" autocomplete="username"></label>
<label>Password <input type="password" name="pw"></label>
<label>MFA <input name="mfa" inputmode="numeric" maxlength="6"></label>
<label>Notes <textarea name="notes"></textarea></label>
<div id="shadow-host"></div>
<script>
  document.querySelector('[name=email]').value = 'owner@example.test';
  document.querySelector('[name=pw]').value = 'PW_VALUE';
  document.querySelector('[name=mfa]').value = 'MFA_VALUE';
  document.querySelector('[name=notes]').value = 'NOTE_VALUE';
  const root = document.getElementById('shadow-host').attachShadow({mode: 'open'});
  root.innerHTML = '<label>Vault <input name="svault"></label>';
  root.querySelector('[name=svault]').value = 'SHADOW_VALUE';
</script>
</body></html>
""".replace("PW_VALUE", PASSWORD)
    .replace("MFA_VALUE", PLAIN_MFA)
    .replace("NOTE_VALUE", NOTE_SECRET)
    .replace("SHADOW_VALUE", SHADOW_PLAIN)
)


class _PlainMfaFormHandler(_FormHandler):
    html = PLAIN_MFA_FORM_HTML


def _backend_and_page(tool: DesktopBrowserTool):
    backend = next(iter(tool._service._sessions.values())).backend
    page_id = backend._active_page_id
    assert page_id is not None
    return backend, page_id, backend._pages[page_id]


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_strict_observation_masks_plain_mfa_field(tmp_path: Path) -> None:
    # Тот же код, что _finish_login_handoff после «Готово»: MFA-код в
    # обычном поле без autocomplete, пароль, textarea и обычное поле в
    # shadow DOM не попадают в snapshot; значения восстановлены.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PlainMfaFormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        observation = backend._observation(
            page_id,
            page,
            ToolRequest("desktop_browser", {"operation": "snapshot"}),
            mask_all_text_fields=True,
        )
        text = str(observation["snapshot"])
        for secret in (PASSWORD, PLAIN_MFA, NOTE_SECRET, SHADOW_PLAIN, "owner@example.test"):
            assert secret not in text
        # Email + password + plain MFA + textarea + shadow plain field.
        assert observation["masked_sensitive_fields"] == 5
        values = page.evaluate(
            """() => ({
              email: document.querySelector('[name=email]').value,
              pw: document.querySelector('[name=pw]').value,
              mfa: document.querySelector('[name=mfa]').value,
              notes: document.querySelector('[name=notes]').value,
              vault: document.getElementById('shadow-host').shadowRoot
                .querySelector('[name=svault]').value,
            })"""
        )
        assert values == {
            "email": "owner@example.test",
            "pw": PASSWORD,
            "mfa": PLAIN_MFA,
            "notes": NOTE_SECRET,
            "vault": SHADOW_PLAIN,
        }
    finally:
        tool.close()
        server.shutdown()


UNMASKABLE_FORM_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<label>MFA <input name="mfa" inputmode="numeric" maxlength="6"></label>
<script>
  const el = document.querySelector('[name=mfa]');
  Object.defineProperty(el, 'value', { get() { return '246810'; } });
</script>
</body></html>
"""


class _UnmaskableFormHandler(_FormHandler):
    html = UNMASKABLE_FORM_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_strict_observation_withheld_when_unmaskable(tmp_path: Path) -> None:
    # Поле, чьё значение нельзя подменить маской: отсутствие секретов не
    # подтверждено — observation запрещён (fail-closed).
    server = ThreadingHTTPServer(("127.0.0.1", 0), _UnmaskableFormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            backend._observation(
                page_id,
                page,
                ToolRequest("desktop_browser", {"operation": "snapshot"}),
                mask_all_text_fields=True,
            )
    finally:
        tool.close()
        server.shutdown()


CE_SECRET = "ce-plain-secret-31415"
CE_OTP = "ce-otp-27182"
CLOSED_PW = "closed-shadow-pw-16180"

CONTENTEDITABLE_CLOSED_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<div id="ce" contenteditable="true"><b>ce-plain-</b>secret-31415</div>
<div id="ce-otp" contenteditable="true" autocomplete="one-time-code">CE_OTP_VALUE</div>
<div id="closed-host"></div>
<script>
  const root = document.getElementById('closed-host').attachShadow({mode: 'closed'});
  root.innerHTML = '<input type="password" value="CLOSED_PW_VALUE">';
</script>
</body></html>
""".replace("CE_OTP_VALUE", CE_OTP).replace("CLOSED_PW_VALUE", CLOSED_PW)


class _ContenteditableClosedHandler(_FormHandler):
    html = CONTENTEDITABLE_CLOSED_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_contenteditable_and_closed_shadow(tmp_path: Path) -> None:
    # Реальный Chromium: чувствительный contenteditable маскируется в
    # обычном snapshot, обычный виден; closed shadow в snapshot не
    # пробивается, но строгая observation при нём запрещена (реестр
    # init-скрипта); после удаления host строгая observation маскирует
    # оба contenteditable и восстанавливает разметку.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ContenteditableClosedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)

        snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
        assert snapshot.ok, snapshot.error
        text = str(snapshot.data["snapshot"])
        assert CE_OTP not in text
        assert CLOSED_PW not in text
        assert CE_SECRET in text  # обычный contenteditable — текст страницы

        with pytest.raises(ValueError, match="masking could not be confirmed"):
            backend._observation(
                page_id,
                page,
                ToolRequest("desktop_browser", {"operation": "snapshot"}),
                mask_all_text_fields=True,
            )

        page.evaluate("() => document.getElementById('closed-host').remove()")
        observation = backend._observation(
            page_id,
            page,
            ToolRequest("desktop_browser", {"operation": "snapshot"}),
            mask_all_text_fields=True,
        )
        text = str(observation["snapshot"])
        assert CE_SECRET not in text and CE_OTP not in text
        restored = page.evaluate(
            "() => ({ce: document.getElementById('ce').innerHTML,"
            " otp: document.getElementById('ce-otp').textContent})"
        )
        assert restored == {"ce": "<b>ce-plain-</b>secret-31415", "otp": CE_OTP}
    finally:
        tool.close()
        server.shutdown()


BUSY_HTML = """<!doctype html><html><body><h1>Busy</h1>
<input type="password" value="busy-pw">
<script>setTimeout(() => { while (true) {} }, 100);</script>
</body></html>
"""


class _BusyHandler(_FormHandler):
    html = BUSY_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_masking_timeout_on_busy_page(tmp_path: Path) -> None:
    # Заблокированный main thread: mask/verify/restore ограничены
    # driver timeout — snapshot запрещён за ограниченное время, а не
    # висит на evaluate неограниченно.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BusyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        time.sleep(0.5)  # main thread заблокирован
        started = time.monotonic()
        snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
        elapsed = time.monotonic() - started
        assert not snapshot.ok
        assert "masking could not be confirmed" in str(snapshot.error)
        assert "snapshot" not in snapshot.data
        # mask timeout + restore timeout, с запасом; не неограниченно.
        assert elapsed < 2 * desktop_browser_tool.MASKING_JS_TIMEOUT_MS / 1000 + 5
    finally:
        tool.close()
        server.shutdown()


REPLACED_NODES_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<input id="pw" type="password" value="PW_VALUE">
<div id="ce" contenteditable="true" autocomplete="one-time-code">CE_OTP_VALUE</div>
</body></html>
""".replace("PW_VALUE", PASSWORD).replace("CE_OTP_VALUE", CE_OTP)


class _ReplacedNodesHandler(_FormHandler):
    html = REPLACED_NODES_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_restore_shortfall_on_replaced_nodes(tmp_path: Path) -> None:
    # Codex P2 #383, реальный Chromium: страница заменяет input и
    # дочерние узлы contenteditable между маскировкой и restore
    # (новые узлы содержат маску, verify проходит). Restore не может
    # подтвердить оригинал в актуальном документе — observation
    # запрещена, а не успешна с маской в форме и потерянным
    # оригиналом.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ReplacedNodesHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        with pytest.raises(ValueError, match="could not be restored"):
            with backend._masked_fields(page_id, page):
                page.evaluate(
                    """() => {
                      const pw = document.getElementById('pw');
                      const clone = pw.cloneNode();
                      clone.value = '[redacted]';
                      pw.replaceWith(clone);
                      document.getElementById('ce')
                        .replaceChildren(document.createTextNode('[redacted]'));
                    }"""
                )
    finally:
        tool.close()
        server.shutdown()


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_closed_host_not_retained_by_registry(tmp_path: Path) -> None:
    # Codex P2 #383: реестр closed shadow держит WeakRef, поэтому
    # удалённый host собирается GC без вызова count-accessor и без
    # strict observation (обычные snapshot/read/find accessor не
    # дёргают). Сильный Set удерживал бы host навсегда.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        _backend, _page_id, page = _backend_and_page(tool)
        page.evaluate(
            """() => {
              window.__closedCollected = false;
              window.__closedRegistry = new FinalizationRegistry(() => {
                window.__closedCollected = true;
              });
              let host = document.createElement('div');
              host.attachShadow({mode: 'closed'}).innerHTML = '<p>x</p>';
              document.body.appendChild(host);
              window.__closedRegistry.register(host);
              host.remove();
              host = null;
            }"""
        )
        cdp = page.context.new_cdp_session(page)
        collected = False
        for _ in range(20):
            cdp.send("HeapProfiler.collectGarbage")
            page.wait_for_timeout(100)
            if page.evaluate("() => window.__closedCollected"):
                collected = True
                break
        assert collected
    finally:
        tool.close()
        server.shutdown()


NESTED_EDITABLE_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<div id="outer" contenteditable="true"><div contenteditable="false">
<div id="inner" contenteditable="true">nested-secret-999</div></div></div>
</body></html>
"""


class _NestedEditableHandler(_FormHandler):
    html = NESTED_EDITABLE_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_nested_editable_roots_restore_original(tmp_path: Path) -> None:
    # Codex P2 #383: внешний и внутренний (через false-остров)
    # editable-корни делят текстовый узел. Узел stash-ит только
    # внешний корень; строгая observation маскирует секрет и
    # восстанавливает оригинал, а не маску поверх него.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _NestedEditableHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        observation = backend._observation(
            page_id,
            page,
            ToolRequest("desktop_browser", {"operation": "snapshot"}),
            mask_all_text_fields=True,
        )
        assert "nested-secret-999" not in str(observation["snapshot"])
        assert observation["masked_sensitive_fields"] == 1
        assert page.evaluate("() => document.getElementById('inner').textContent") == (
            "nested-secret-999"
        )
    finally:
        tool.close()
        server.shutdown()


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_detached_closed_host_stays_registered(tmp_path: Path) -> None:
    # Codex P2 #383: живой отсоединённый closed host не вычищается из
    # реестра при создании второго компонента; после вставки в
    # документ он считается, и строгая observation запрещена.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        count = page.evaluate(
            """() => {
              const first = document.createElement('div');
              first.attachShadow({mode: 'closed'}).innerHTML = '<p>1</p>';
              const second = document.createElement('div');
              second.attachShadow({mode: 'closed'}).innerHTML = '<p>2</p>';
              window.__closedHosts = [first, second];
              document.body.appendChild(first);
              return window.__slavikai_closed_shadow_count__();
            }"""
        )
        assert count == 1
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            backend._observation(
                page_id,
                page,
                ToolRequest("desktop_browser", {"operation": "snapshot"}),
                mask_all_text_fields=True,
            )
        # Удаление из документа: живой host не считается, но запись
        # сохраняется — повторная вставка снова считается.
        count = page.evaluate(
            """() => {
              const [first] = window.__closedHosts;
              first.remove();
              const removed = window.__slavikai_closed_shadow_count__();
              document.body.appendChild(first);
              return [removed, window.__slavikai_closed_shadow_count__()];
            }"""
        )
        assert count == [0, 1]
    finally:
        tool.close()
        server.shutdown()


DECLARATIVE_CLOSED_HTML = """<!doctype html><html><body><h1>Sign in</h1>
<div id="decl-closed"><template shadowrootmode="closed">
<input type="password" value="DECL_PW_VALUE"></template></div>
<div id="decl-open"><template shadowrootmode="open">
<input type="password" value="OPEN_PW_VALUE"></template></div>
<iframe id="decl-frame" srcdoc="<div id=frame-closed>
<template shadowrootmode=closed><input value=frame-secret>
</template></div>"></iframe>
</body></html>
""".replace("DECL_PW_VALUE", CLOSED_PW).replace("OPEN_PW_VALUE", PASSWORD)


class _DeclarativeClosedHandler(_FormHandler):
    html = DECLARATIVE_CLOSED_HTML


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_declarative_closed_shadow_strict_withheld(tmp_path: Path) -> None:
    # Реальный Chromium: declarative closed (parser) JS-реестру невидим
    # и MutationObserver template не видит, но строгая observation при
    # нём запрещена (CDP pierce). Open declarative не блокирует, после
    # удаления closed host и iframe с declarative closed строгая
    # observation проходит и маскирует пароль в open root.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _DeclarativeClosedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        page.wait_for_timeout(300)  # srcdoc iframe догрузился
        # JS-реестр declarative не видит — это и есть закрываемый обход.
        assert page.evaluate("() => window.__slavikai_closed_shadow_count__()") == 0
        assert page.evaluate("() => document.getElementById('decl-closed').shadowRoot") is None
        assert page.evaluate("() => !!document.getElementById('decl-open').shadowRoot")

        snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
        assert snapshot.ok, snapshot.error
        text = str(snapshot.data["snapshot"])
        assert CLOSED_PW not in text
        assert PASSWORD not in text  # пароль в open root замаскирован

        with pytest.raises(ValueError, match="masking could not be confirmed"):
            backend._observation(
                page_id,
                page,
                ToolRequest("desktop_browser", {"operation": "snapshot"}),
                mask_all_text_fields=True,
            )

        # Удаление main-frame host недостаточно: в iframe остаётся
        # declarative closed, CDP следует за contentDocument.
        page.evaluate("() => document.getElementById('decl-closed').remove()")
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            backend._observation(
                page_id,
                page,
                ToolRequest("desktop_browser", {"operation": "snapshot"}),
                mask_all_text_fields=True,
            )

        page.evaluate("() => document.getElementById('decl-frame').remove()")
        observation = backend._observation(
            page_id,
            page,
            ToolRequest("desktop_browser", {"operation": "snapshot"}),
            mask_all_text_fields=True,
        )
        text = str(observation["snapshot"])
        assert CLOSED_PW not in text and PASSWORD not in text
        # Open root пароль восстановлен после маскировки.
        restored = page.evaluate(
            "() => document.getElementById('decl-open').shadowRoot.querySelector('input').value"
        )
        assert restored == PASSWORD
    finally:
        tool.close()
        server.shutdown()


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_dynamic_closed_shadow_paths_strict_withheld(tmp_path: Path) -> None:
    # Реальный Chromium, остальные пути создания closed root мимо
    # JS-реестра: setHTMLUnsafe declarative, cross-realm attachShadow
    # после удаления фрейма-источника, clone clonable declarative.
    # innerHTML и DOM-append template shadow НЕ создают (template
    # остаётся инертным в DOM) и строгую observation не блокируют.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)

        def strict_withheld() -> None:
            with pytest.raises(ValueError, match="masking could not be confirmed"):
                backend._observation(
                    page_id,
                    page,
                    ToolRequest("desktop_browser", {"operation": "snapshot"}),
                    mask_all_text_fields=True,
                )

        def strict_ok() -> None:
            observation = backend._observation(
                page_id,
                page,
                ToolRequest("desktop_browser", {"operation": "snapshot"}),
                mask_all_text_fields=True,
            )
            assert PASSWORD not in str(observation["snapshot"])

        strict_ok()

        # innerHTML / appendChild(template): shadow не создаётся.
        page.evaluate(
            """() => {
              const c = document.createElement('div');
              c.id = 'inert';
              c.innerHTML = '<div><template shadowrootmode="closed"><input></template></div>';
              const h = document.createElement('div');
              const t = document.createElement('template');
              t.setAttribute('shadowrootmode', 'closed');
              t.innerHTML = '<input>';
              h.appendChild(t);
              document.body.append(c, h);
            }"""
        )
        strict_ok()
        page.evaluate("() => document.getElementById('inert').remove()")

        # setHTMLUnsafe: declarative closed создаётся динамически.
        page.evaluate(
            """() => {
              const c = document.createElement('div');
              c.id = 'unsafe';
              document.body.appendChild(c);
              c.setHTMLUnsafe(
                '<div id="unsafe-host"><template shadowrootmode="closed">' +
                '<input type="password" value="x"></template></div>'
              );
            }"""
        )
        assert page.evaluate("() => window.__slavikai_closed_shadow_count__()") == 0
        strict_withheld()
        page.evaluate("() => document.getElementById('unsafe-host').remove()")
        strict_ok()

        # Cross-realm attachShadow: пока iframe жив, его реестр считает
        # host; после удаления iframe реестр теряется, CDP — нет.
        page.evaluate(
            """() => {
              const f = document.createElement('iframe');
              f.id = 'xr-frame';
              f.srcdoc = '<p>frame</p>';
              document.body.appendChild(f);
            }"""
        )
        page.wait_for_timeout(300)
        page.evaluate(
            """() => {
              const f = document.getElementById('xr-frame');
              const h = document.createElement('div');
              h.id = 'xr-host';
              document.body.appendChild(h);
              f.contentWindow.Element.prototype.attachShadow
                .call(h, {mode: 'closed'}).innerHTML = '<input type="password" value="x">';
              f.remove();
            }"""
        )
        assert page.evaluate("() => window.__slavikai_closed_shadow_count__()") == 0
        strict_withheld()
        page.evaluate("() => document.getElementById('xr-host').remove()")
        strict_ok()

        # Clone clonable declarative host: clone несёт closed root мимо
        # реестра; удаление оригинала счёт не снимает, удаление clone — да.
        page.evaluate(
            """() => {
              const c = document.createElement('div');
              c.id = 'clonable-wrap';
              document.body.appendChild(c);
              c.setHTMLUnsafe(
                '<div id="clonable"><template shadowrootmode="closed" shadowrootclonable>' +
                '<input type="password" value="x"></template></div>'
              );
              const clone = document.getElementById('clonable').cloneNode(true);
              clone.id = 'clonable-clone';
              document.body.appendChild(clone);
              document.getElementById('clonable').remove();
            }"""
        )
        strict_withheld()
        page.evaluate(
            """() => {
              document.getElementById('clonable-clone').remove();
              document.getElementById('clonable-wrap').remove();
            }"""
        )
        strict_ok()
    finally:
        tool.close()
        server.shutdown()


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_cdp_count_bounded_on_busy_page(tmp_path: Path) -> None:
    # Codex P1 #416, реальный Chromium: main thread завис уже после
    # JS verify — CDP DOM.getDocument без driver timeout не должен
    # вешать executor. Watchdog отменяет задачу драйвера по бюджету,
    # observation запрещена статическим отказом, упавшая сессия
    # сброшена; после разблокировки страницы счёт снова работает и
    # закрытие штатно.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, page = _backend_and_page(tool)
        page.evaluate(
            "() => { setTimeout(() => {"
            " const end = Date.now() + 6000; while (Date.now() < end) {}"
            " }, 50); }"
        )
        time.sleep(0.5)  # main thread заблокирован
        started = time.monotonic()
        with pytest.raises(ValueError, match="masking could not be confirmed"):
            backend._closed_shadow_count_cdp(
                page_id,
                page,
                failure="sensitive field masking could not be confirmed; observation withheld",
                budget_seconds=[0.5],
            )
        assert time.monotonic() - started < 4
        assert backend._cdp_sessions == {}
        # Executor освобождён: после конца блокировки счёт проходит
        # на свежей сессии.
        time.sleep(6)
        assert (
            backend._closed_shadow_count_cdp(
                page_id,
                page,
                failure="sensitive field masking could not be confirmed; observation withheld",
                budget_seconds=[3.0],
            )
            == 0
        )
    finally:
        tool.close()
        server.shutdown()


# --- E02-T04 rework round 3: строгая маскировка как состояние сессии --------


def test_snapshot_after_handoff_done_keeps_strict_masking(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Цепочка login_handoff → done → snapshot: MFA-код остался в обычном
    # поле после «Готово» — следующий обычный snapshot не должен отдать
    # его модели. Строгий режим — состояние страницы сессии.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.fields[0].value = PLAIN_MFA  # обычное поле без структурных признаков
    page.fields[1].value = PASSWORD
    page.fields[2].value = OTP
    attempt = paused.value.request.attempt_id

    done = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )
    assert done.ok
    assert done.data["strict_masking"] is True

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok
    for secret in (PLAIN_MFA, PASSWORD, OTP):
        assert secret not in repr(snapshot.data)
    assert snapshot.data["masked_sensitive_fields"] == 3
    assert snapshot.data["strict_masking"] is True
    # Значения восстановлены после снимка — страница не повреждена.
    assert page.fields[0].value == PLAIN_MFA
    tool.close()


def test_snapshot_on_new_tab_after_handoff_is_not_strict(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Обычный просмотр других страниц сессии содержимое полей не теряет:
    # строгий режим привязан к странице ручного входа, не ко всей сессии.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    attempt = paused.value.request.attempt_id
    done = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )
    assert done.ok

    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "new_tab", "url": LOGIN_URL}))
    assert opened.ok
    new_page = playwright.chromium.contexts[0].pages[-1]
    new_page.fields[0].value = "visible note"

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok
    assert "visible note" in str(snapshot.data["snapshot"])
    assert snapshot.data["strict_masking"] is False
    assert snapshot.data["masked_sensitive_fields"] == 0
    tool.close()


def test_strict_masking_ends_when_handoff_tab_closed(
    tmp_path: Path, playwright: _Playwright
) -> None:
    # Жизненный цикл: строгий режим снимается явным закрытием вкладки
    # ручного входа, а не тихо по навигации или таймеру.
    tool = _tool(tmp_path)
    with pytest.raises(UserAuthRequired) as paused:
        tool.handle(_handoff())
    page = playwright.chromium.contexts[0].pages[0]
    page.fields[0].value = PLAIN_MFA
    attempt = paused.value.request.attempt_id
    done = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "login_handoff", "url": LOGIN_URL},
            user_auth_resume=attempt,
        )
    )
    assert done.ok
    handoff_page_id = str(done.data["page_id"])

    closed = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "close_tab", "page_id": handoff_page_id},
        )
    )
    assert closed.ok

    opened = tool.handle(ToolRequest("desktop_browser", {"operation": "new_tab", "url": LOGIN_URL}))
    assert opened.ok
    new_page = playwright.chromium.contexts[0].pages[-1]
    new_page.fields[0].value = "after close"

    snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert snapshot.ok
    assert "after close" in str(snapshot.data["snapshot"])
    assert snapshot.data["strict_masking"] is False
    tool.close()


@pytest.mark.skipif(
    os.environ.get("SLAVIK_RUN_BROWSER_PERSISTENCE_E2E") != "1",
    reason="real headless Chromium redaction check is opt-in",
)
def test_real_chromium_session_strict_masking_covers_later_snapshot(tmp_path: Path) -> None:
    # Реальный Chromium: страница в строгом режиме сессии — обычный
    # snapshot (не _finish_login_handoff) маскирует все поля; после
    # закрытия вкладки и открытия новой обычный просмотр снова виден.
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PlainMfaFormHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/login"
    tool = _tool(tmp_path)
    try:
        opened = tool.handle(ToolRequest("desktop_browser", {"operation": "open", "url": url}))
        assert opened.ok, opened.error
        backend, page_id, _page = _backend_and_page(tool)
        # Состояние, которое выставляет открытие окна ручного входа.
        backend._strict_masking_pages.add(page_id)

        snapshot = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

        assert snapshot.ok, snapshot.error
        text = str(snapshot.data["snapshot"])
        for secret in (PASSWORD, PLAIN_MFA, NOTE_SECRET, SHADOW_PLAIN, "owner@example.test"):
            assert secret not in text
        assert snapshot.data["masked_sensitive_fields"] == 5
        assert snapshot.data["strict_masking"] is True

        closed = tool.handle(
            ToolRequest("desktop_browser", {"operation": "close_tab", "page_id": page_id})
        )
        assert closed.ok
        reopened = tool.handle(ToolRequest("desktop_browser", {"operation": "new_tab", "url": url}))
        assert reopened.ok, reopened.error

        normal = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

        assert normal.ok, normal.error
        assert normal.data["strict_masking"] is False
        # Обычный просмотр: нечувствительное поле снова видно модели.
        assert "owner@example.test" in str(normal.data["snapshot"])
        # Структурно чувствительные поля маскируются и без строгого режима.
        assert PASSWORD not in str(normal.data["snapshot"])
    finally:
        tool.close()
        server.shutdown()


def test_cancelled_handoff_close_failure_retains_host_lease(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, parent, brain, _ = _runtime_setup(tmp_path, [_handoff_call()])
    with pytest.raises(UserAuthRequired) as paused:
        runtime.run("synthetic login fixture")
    continuation = paused.value.continuation
    assert continuation is not None
    playwright.chromium.fail_close = True
    receipt = runtime.cancel_pending()
    assert receipt is not None and receipt.resources == "unknown"
    assert _lease_is_held(tmp_path)
    assert not runtime.has_continuation(continuation)
    assert not runtime.run_coordinator.try_acquire()
    refused = runtime.run("no new work while cleanup is unknown")
    assert refused.loop_result.error == "desktop_host_busy"
    assert len(brain.messages_seen) == 1
    runtime.close()
    assert not runtime.run_coordinator.try_acquire()


def test_cancelled_handoff_confirmed_close_releases_host_lease(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, parent, _, _ = _runtime_setup(tmp_path, [_handoff_call()])
    with pytest.raises(UserAuthRequired):
        runtime.run("synthetic login fixture")
    receipt = runtime.cancel_pending()
    assert receipt is not None and receipt.resources == "confirmed"
    assert not _lease_is_held(tmp_path)
    assert runtime.run_coordinator.try_acquire()
    runtime.run_coordinator.release()
    runtime.close()


def test_failed_tracked_rollback_keeps_host_lease_after_confirmed_browser_close(
    tmp_path: Path, playwright: _Playwright
) -> None:
    from types import SimpleNamespace

    runtime, parent, _, _ = _runtime_setup(tmp_path, [_handoff_call()])
    with pytest.raises(UserAuthRequired):
        runtime.run("synthetic login fixture")
    # Synthetic tracked handle only; no real process signalling or launch.
    parent.desktop_execution_control.register_launch(SimpleNamespace(pid=43210))  # type: ignore[arg-type]
    parent.tool_registry.register(
        "desktop_cleanup_unverified_launches",
        lambda _: ToolResult.failure("synthetic retained handle"),
        capability="exec",
        model_exposed=False,
        execution_targets={"desktop"},
    )
    receipt = runtime.cancel_pending()
    assert receipt is not None
    assert receipt.resources == "confirmed" and receipt.rollback == "unknown"
    assert parent.desktop_execution_control.has_unverified_launches()
    assert not _lease_is_held(tmp_path)
    assert not runtime.run_coordinator.try_acquire()
    runtime.close()


def test_completed_browser_work_reports_unconfirmed_cleanup_separately(
    tmp_path: Path, playwright: _Playwright
) -> None:
    runtime, _, _, _ = _runtime_setup(
        tmp_path,
        [
            LLMResult(
                text="open fixture",
                tool_calls=[
                    ToolCall(
                        id="open-1",
                        name="desktop_browser",
                        arguments={"operation": "open", "url": LOGIN_URL},
                    )
                ],
            ),
            _snapshot_call(),
            LLMResult(text="fixture observed"),
        ],
    )
    playwright.chromium.fail_close = True
    outcome = runtime.run("synthetic page observation")
    assert outcome.local_cleanup is not None and not outcome.local_cleanup.confirmed
    assert outcome.local_cleanup.resources == "unknown"
    assert "cleanup is unconfirmed" in outcome.text
    assert outcome.cleanup_failure == "desktop_resource_cleanup_unconfirmed"
    assert not runtime.run_coordinator.try_acquire()
    runtime.close()


@pytest.mark.parametrize("resuming", [False, True])
def test_verifier_exception_after_close_keeps_unverified_launch_lease(
    tmp_path: Path, playwright: _Playwright, monkeypatch: pytest.MonkeyPatch, resuming: bool
) -> None:
    from types import SimpleNamespace

    from core.mwv.verifier_runtime import VerifierRuntime

    results = (
        [_handoff_call(), _snapshot_call(), LLMResult(text="fixture observed")]
        if resuming
        else [LLMResult(text="fixture observed")]
    )
    runtime, parent, brain, _ = _runtime_setup(tmp_path, results)
    continuation = None
    if resuming:
        with pytest.raises(UserAuthRequired) as paused:
            runtime.run("synthetic fixture")
        continuation = paused.value.continuation
        assert continuation is not None
    # A dummy tracked handle, never used for signalling or actual process work.
    parent.desktop_execution_control.register_launch(SimpleNamespace(pid=43210))  # type: ignore[arg-type]

    def fail_verifier(_self, _observations):  # noqa: ANN001, ANN202
        # This verifier runs after the loop's resource-close finally block.
        raise RuntimeError("synthetic verifier fault")

    monkeypatch.setattr(VerifierRuntime, "verify_browser_postconditions", fail_verifier)
    with pytest.raises(RuntimeError, match="synthetic verifier fault"):
        if continuation is not None:
            runtime.resume("synthetic fixture", continuation, user_auth="done")
        else:
            runtime.run("synthetic fixture")
    assert parent.desktop_execution_control.has_unverified_launches()
    receipt = runtime.cancel_pending()
    assert receipt is not None
    assert receipt.resources == "confirmed" and receipt.rollback == "unknown"
    assert not runtime.run_coordinator.try_acquire()
    assert not _lease_is_held(tmp_path)
    calls = len(brain.messages_seen)
    assert runtime.run("must not dispatch").loop_result.error == "desktop_host_busy"
    assert len(brain.messages_seen) == calls
    runtime.close()


def test_cancel_exception_with_late_tracked_handle_retains_lease(
    tmp_path: Path, playwright: _Playwright, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    runtime, parent, _, _ = _runtime_setup(tmp_path, [_handoff_call()])
    with pytest.raises(UserAuthRequired):
        runtime.run("synthetic fixture")
    gateway = runtime._paused_gateway
    assert gateway is not None

    def fail_cleanup(_request):  # noqa: ANN001, ANN202
        assert not parent.desktop_execution_control.has_unverified_launches()
        parent.desktop_execution_control.register_launch(SimpleNamespace(pid=43210))  # type: ignore[arg-type]
        raise RuntimeError("synthetic cleanup fault")

    monkeypatch.setattr(gateway, "call", fail_cleanup)
    with pytest.raises(RuntimeError, match="synthetic cleanup fault"):
        runtime.cancel_pending()
    receipt = runtime.cancel_pending()
    assert receipt is not None
    assert receipt.resources == "confirmed" and receipt.rollback == "unknown"
    assert parent.desktop_execution_control.has_unverified_launches()
    assert not runtime.run_coordinator.try_acquire()
    assert not _lease_is_held(tmp_path)
    runtime.close()
