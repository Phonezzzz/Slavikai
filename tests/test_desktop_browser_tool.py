from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.desktop_security import DesktopPathSecurity
from shared.models import JSONValue, ToolRequest, ToolResult
from tools.desktop_browser_tool import (
    _READ_ONLY_OPERATIONS,
    DesktopBrowserTool,
    PlaywrightBrowserBackend,
    _locator,
    _validated_url,
)
from tools.tool_descriptors import TOOL_METADATA


class FakeBackend:
    def __init__(self) -> None:
        self.requests: list[ToolRequest] = []
        self.closed = False

    def handle(self, request: ToolRequest) -> ToolResult:
        self.requests.append(request)
        return ToolResult.success(
            {"operation": request.args.get("operation", ""), "output": "semantic result"}
        )

    def close(self) -> None:
        self.closed = True


class FakeDownload:
    suggested_filename = "artifact.zip"

    def __init__(self, payload: bytes, *, fail: bool = False) -> None:
        self.payload = payload
        self.fail = fail

    def failure(self) -> str | None:
        return None

    def save_as(self, path: str) -> None:
        if self.fail:
            raise RuntimeError("injected interrupted download")
        Path(path).write_bytes(self.payload)


class DownloadContext:
    def __init__(self, download: FakeDownload) -> None:
        self.value = download

    def __enter__(self) -> DownloadContext:
        return self

    def __exit__(self, *args: object) -> None:
        del args


class FakeLocator:
    def click(self, *, timeout: int) -> None:
        assert timeout > 0


class FakePage:
    url = "https://example.test/download"

    def __init__(self, download: FakeDownload) -> None:
        self.download = download
        self.selector_calls: list[tuple[str, str]] = []

    def expect_download(self, *, timeout: int) -> DownloadContext:
        assert timeout > 0
        return DownloadContext(self.download)

    def is_closed(self) -> bool:
        return False

    def get_by_text(self, value: str, *, exact: bool) -> FakeLocator:
        self.selector_calls.append(("text", value))
        assert exact is False
        return FakeLocator()


class SelectorPage:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def get_by_role(self, role: str, *, name: str | None = None, exact: bool = True) -> str:
        self.calls.append(("role", f"{role}:{name}:{exact}"))
        return "role-locator"

    def get_by_label(self, value: str, *, exact: bool = True) -> str:
        self.calls.append(("label", f"{value}:{exact}"))
        return "label-locator"


class InteractiveLocator:
    def __init__(self, text: str = "content") -> None:
        self.text = text
        self.value = ""
        self.clicked = False
        self.pressed: list[str] = []
        self.waited_for: list[str] = []

    def aria_snapshot(self, *, timeout: float, mode: str) -> str:
        assert timeout > 0 and mode == "ai"
        return "- document: Example"

    def inner_text(self, *, timeout: float) -> str:
        assert timeout > 0
        return self.text

    def click(self, *, timeout: float) -> None:
        assert timeout > 0
        self.clicked = True

    def fill(self, value: str, *, timeout: float) -> None:
        assert timeout > 0
        self.value = value

    def input_value(self, *, timeout: float) -> str:
        assert timeout > 0
        return self.value

    def select_option(self, *, value: str, timeout: float) -> list[str]:
        assert timeout > 0
        self.value = value
        return [value]

    def press(self, key: str, *, timeout: float) -> None:
        assert timeout > 0
        self.pressed.append(key)

    def wait_for(self, *, state: str, timeout: float) -> None:
        assert timeout > 0
        self.waited_for.append(state)

    def count(self) -> int:
        return 2

    def nth(self, index: int) -> InteractiveLocator:
        return InteractiveLocator(f"item-{index}")

    def is_visible(self) -> bool:
        return True


class FakeResponse:
    status = 204


class _EmptyMaskingFrame:
    """Main frame of a page without fields: masking confirms zero."""

    def wait_for_function(
        self, script: str, *, arg: object = None, timeout: float | None = None
    ) -> object:
        del script, arg
        assert timeout is not None and timeout > 0

        class _Handle:
            def json_value(self) -> dict[str, int]:
                return {"count": 0}

        return _Handle()

    def is_detached(self) -> bool:
        return False


class _NoClosedShadowCDPSession:
    """Strict masking CDP pierce check: no closed roots on fake pages.

    Declarative closed behaviour is covered in test_login_handoff.py;
    here the fake only proves strict read/find still work when the
    CDP count confirms zero. ``detach`` is deliberately absent.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        # Production refuses an unbounded CDP wait when the driver
        # loop cannot be identified; the fake models it.
        self._loop = loop

    def send(self, method: str, params: dict[str, object]) -> dict[str, object]:
        assert method == "DOM.getDocument"
        assert params == {"depth": -1, "pierce": True}
        return {"root": {"nodeName": "#document", "children": []}}


class InteractivePage:
    def __init__(self, *, url: str = "https://example.test/start") -> None:
        self.url = url
        self.context = InteractiveContext()
        self.closed = False
        self.front = False
        self.locators: dict[str, InteractiveLocator] = {}
        # Главный фрейм без полей: маскировка (E02-T04) подтверждает ноль.
        self.frames: list[object] = [_EmptyMaskingFrame()]

    def _locator_for(self, key: str) -> InteractiveLocator:
        return self.locators.setdefault(key, InteractiveLocator())

    def locator(self, selector: str) -> InteractiveLocator:
        return self._locator_for(f"css:{selector}")

    def get_by_role(
        self,
        role: str,
        *,
        name: str | None = None,
        exact: bool = True,
    ) -> InteractiveLocator:
        return self._locator_for(f"role:{role}:{name}:{exact}")

    def get_by_label(self, value: str, *, exact: bool = True) -> InteractiveLocator:
        return self._locator_for(f"label:{value}:{exact}")

    def get_by_text(self, value: str, *, exact: bool = True) -> InteractiveLocator:
        return self._locator_for(f"text:{value}:{exact}")

    def get_by_placeholder(self, value: str, *, exact: bool = True) -> InteractiveLocator:
        return self._locator_for(f"placeholder:{value}:{exact}")

    def get_by_test_id(self, value: str) -> InteractiveLocator:
        return self._locator_for(f"test-id:{value}")

    def title(self) -> str:
        return "Example page"

    def wait_for_timeout(self, timeout: int) -> None:
        assert timeout >= 0

    def bring_to_front(self) -> None:
        self.front = True

    def close(self) -> None:
        self.closed = True

    def is_closed(self) -> bool:
        return self.closed

    def goto(self, url: str, *, wait_until: str, timeout: float) -> FakeResponse:
        assert wait_until == "domcontentloaded" and timeout > 0
        self.url = url
        return FakeResponse()


class InteractiveContext:
    def __init__(self) -> None:
        self.closed = False
        self.created_pages: list[InteractivePage] = []
        self._loop = asyncio.new_event_loop()

    def new_page(self) -> InteractivePage:
        page = InteractivePage(url="about:blank")
        page.context = self
        self.created_pages.append(page)
        return page

    def new_cdp_session(self, page: InteractivePage) -> _NoClosedShadowCDPSession:
        del page
        return _NoClosedShadowCDPSession(self._loop)

    def close(self) -> None:
        self.closed = True


class ClosableBrowser:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class StoppablePlaywright:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def _security(tmp_path: Path) -> DesktopPathSecurity:
    return DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop-approvals.json",
    )


def test_browser_wrapper_preserves_backend_abstraction_and_closes(tmp_path: Path) -> None:
    backend = FakeBackend()
    tool = DesktopBrowserTool(_security(tmp_path), backend_factory=lambda: backend)

    result = tool.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "find", "selector_type": "role", "role": "button"},
        )
    )
    tool.close()

    assert result.ok
    assert backend.requests[0].args["selector_type"] == "role"
    assert backend.closed


def test_browser_cancellation_prevents_backend_creation(tmp_path: Path) -> None:
    created = False

    def create() -> FakeBackend:
        nonlocal created
        created = True
        return FakeBackend()

    tool = DesktopBrowserTool(_security(tmp_path), backend_factory=create, cancelled=lambda: True)
    result = tool.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))

    assert not result.ok
    assert not created


def test_browser_url_validation_rejects_local_and_credential_urls() -> None:
    assert _validated_url("https://example.test/path") == "https://example.test/path"
    for value in ("file:///etc/passwd", "javascript:alert(1)", "https://user:pass@example.test"):
        with pytest.raises(ValueError):
            _validated_url(value)


def test_semantic_selector_prefers_role_and_label() -> None:
    page = SelectorPage()

    role = _locator(
        page,  # type: ignore[arg-type]
        ToolRequest(
            "desktop_browser",
            {"selector_type": "role", "selector": "button", "name": "Save"},
        ),
    )
    label = _locator(
        page,  # type: ignore[arg-type]
        ToolRequest(
            "desktop_browser",
            {"selector_type": "label", "selector": "Email"},
        ),
    )

    assert role == "role-locator"
    assert label == "label-locator"
    assert page.calls == [("role", "button:Save:False"), ("label", "Email:False")]


def test_download_is_saved_as_verified_first_class_artifact(tmp_path: Path) -> None:
    destination = tmp_path / "downloads" / "artifact.zip"
    page = FakePage(FakeDownload(b"PK\x03\x04test-data"))
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)
    backend._pages["page-1"] = page  # type: ignore[assignment]
    backend._active_page_id = "page-1"

    result = backend._download(  # noqa: SLF001
        ToolRequest(
            "desktop_browser",
            {
                "operation": "download",
                "selector_type": "text",
                "selector": "Download",
                "destination": str(destination),
            },
        )
    )

    assert result.ok and result.data["verified"] is True
    assert result.data["path"] == str(destination)
    assert result.data["size_bytes"] == len(b"PK\x03\x04test-data")
    assert result.data["mime_type"] == "application/zip"
    assert destination.read_bytes() == b"PK\x03\x04test-data"
    assert page.selector_calls == [("text", "Download")]


def test_interrupted_download_is_not_reported_as_success_and_cleans_staging(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "artifact.zip"
    page = FakePage(FakeDownload(b"partial", fail=True))
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)
    backend._pages["page-1"] = page  # type: ignore[assignment]
    backend._active_page_id = "page-1"

    with pytest.raises(RuntimeError, match="interrupted"):
        backend._download(  # noqa: SLF001
            ToolRequest(
                "desktop_browser",
                {
                    "operation": "download",
                    "selector_type": "text",
                    "selector": "Download",
                    "destination": str(destination),
                },
            )
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".artifact.zip.*.download"))


def test_browser_semantic_operations_share_page_and_verify_results(tmp_path: Path) -> None:
    page = InteractivePage()
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)
    backend._browser = object()  # type: ignore[assignment]
    backend._context = object()  # type: ignore[assignment]
    backend._pages["page-1"] = page  # type: ignore[assignment]
    backend._active_page_id = "page-1"

    snapshot = backend.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
    read = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "read", "selector_type": "css", "selector": "main"},
        )
    )
    found = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "find", "selector_type": "text", "selector": "result", "limit": 1},
        )
    )
    clicked = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "click", "selector_type": "role", "selector": "button"},
        )
    )
    entered = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "input",
                "selector_type": "label",
                "selector": "Email",
                "value": "user@example.test",
            },
        )
    )
    selected = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "select",
                "selector_type": "test_id",
                "selector": "country",
                "value": "LT",
            },
        )
    )
    submitted = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "submit",
                "selector_type": "placeholder",
                "selector": "Search",
            },
        )
    )
    waited = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "wait",
                "selector_type": "text",
                "selector": "Done",
                "state": "visible",
            },
        )
    )
    invalid_wait = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "wait",
                "selector_type": "text",
                "selector": "Done",
                "state": "unknown",
            },
        )
    )
    navigated = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "navigate", "url": "https://example.test/next"},
        )
    )
    tabs = backend.handle(ToolRequest("desktop_browser", {"operation": "tabs"}))
    switched = backend.handle(
        ToolRequest("desktop_browser", {"operation": "switch_tab", "page_id": "page-1"})
    )
    unknown = backend.handle(ToolRequest("desktop_browser", {"operation": "unknown"}))

    assert snapshot.ok and snapshot.data["title"] == "Example page"
    assert read.ok and read.data["text"] == "content"
    assert found.ok and found.data["truncated"] is True
    assert found.data["items"] == [{"index": 0, "text": "item-0", "visible": True}]
    assert clicked.ok and clicked.data["requires_followup_observation"] is True
    assert entered.ok and entered.data["verified"] is True
    assert selected.ok and selected.data["verified"] is True
    assert "selected" not in selected.data
    assert submitted.ok and submitted.data["requires_followup_observation"] is True
    assert waited.ok and waited.data["verified"] is True
    assert not invalid_wait.ok
    assert navigated.ok and navigated.data["http_status"] == 204
    assert tabs.ok and tabs.data["items"][0]["active"] is True
    assert switched.ok and page.front
    assert not unknown.ok

    closed = backend.handle(
        ToolRequest("desktop_browser", {"operation": "close_tab", "page_id": "page-1"})
    )
    assert closed.ok and closed.data["verified"] is True


def test_browser_opens_blank_and_url_tabs_then_closes_runtime(tmp_path: Path) -> None:
    context = InteractiveContext()
    browser = ClosableBrowser()
    playwright = StoppablePlaywright()
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)
    backend._context = context  # type: ignore[assignment]
    backend._browser = browser  # type: ignore[assignment]
    backend._playwright = playwright  # type: ignore[assignment]

    started = backend.handle(ToolRequest("desktop_browser", {"operation": "start"}))
    blank = backend.handle(ToolRequest("desktop_browser", {"operation": "new_tab"}))
    opened = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "open", "url": "https://example.test/opened"},
        )
    )
    closed = backend.handle(ToolRequest("desktop_browser", {"operation": "close"}))

    assert started.ok and started.data["pages"] == []
    assert blank.ok and blank.data["url"] == "about:blank"
    assert opened.ok and opened.data["url"] == "https://example.test/opened"
    assert closed.ok and closed.data["verified"] is True
    assert context.closed and browser.closed and playwright.stopped


class _NeverStartedPlaywright:
    """sync_playwright stub: любой запуск браузера роняет тест."""

    def __init__(self) -> None:
        self.calls = 0
        self.start_calls = 0

    def __call__(self) -> _NeverStartedPlaywright:
        self.calls += 1
        return self

    def start(self) -> _NeverStartedPlaywright:
        self.start_calls += 1
        raise AssertionError(
            "sync_playwright().start() must not run for a cold read-only observation"
        )


class _StartedContext(InteractiveContext):
    def __init__(self) -> None:
        super().__init__()
        self.default_timeout: float | None = None
        self.init_scripts: list[str] = []

    def set_default_timeout(self, timeout: float) -> None:
        self.default_timeout = timeout

    def add_init_script(self, *, script: str) -> None:
        self.init_scripts.append(script)


class _FakeBrowser:
    def __init__(self, context: _StartedContext) -> None:
        self.context = context
        self.closed = False

    def new_context(self, *, accept_downloads: bool) -> _StartedContext:
        assert accept_downloads
        return self.context

    def close(self) -> None:
        self.closed = True


class _FakeChromium:
    def __init__(self, browser: _FakeBrowser) -> None:
        self.browser = browser
        self.launch_calls: list[bool] = []

    def launch(self, *, headless: bool) -> _FakeBrowser:
        self.launch_calls.append(headless)
        return self.browser


class _FakePlaywright:
    def __init__(self, chromium: _FakeChromium) -> None:
        self.chromium = chromium
        self.start_calls = 0
        self.stopped = False

    def start(self) -> _FakePlaywright:
        self.start_calls += 1
        return self

    def stop(self) -> None:
        self.stopped = True


_COLD_READ_ONLY_REQUESTS: list[dict[str, JSONValue]] = [
    {"operation": "snapshot", "page_id": "page-1"},
    {"operation": "read", "selector_type": "css", "selector": "main"},
    {"operation": "find", "selector_type": "text", "selector": "result"},
    {"operation": "wait", "selector_type": "text", "selector": "Done", "state": "visible"},
    {"operation": "tabs"},
]


@pytest.mark.parametrize(
    "args",
    _COLD_READ_ONLY_REQUESTS,
    ids=["snapshot", "read", "find", "wait", "tabs"],
)
def test_browser_read_only_operation_on_cold_session_fails_without_starting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: dict[str, JSONValue]
) -> None:
    # DOT [FINDING] P1 2026-12-08: на холодной сессии наблюдение не
    # запускает браузер — ни headless, ни (с headless=false) видимый.
    # Fail-closed: typed failure, ноль вызовов sync_playwright.
    stub = _NeverStartedPlaywright()
    monkeypatch.setattr("tools.desktop_browser_tool.sync_playwright", stub)
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)

    result = backend.handle(ToolRequest("desktop_browser", args))

    assert not result.ok
    assert "not started" in (result.error or "")
    assert stub.calls == 0
    assert stub.start_calls == 0
    assert backend._browser is None
    assert backend._context is None


def test_browser_close_on_cold_session_does_not_start_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Тот же класс: холодный close запускал Chromium, чтобы тут же его
    # закрыть. Теперь — no-op success без единого вызова Playwright.
    # E05-T03: закрывать было нечего, поэтому это подтверждённое отсутствие
    # эффекта (``already_closed``), а не изменение — ``verified`` не ставится.
    stub = _NeverStartedPlaywright()
    monkeypatch.setattr("tools.desktop_browser_tool.sync_playwright", stub)
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)

    result = backend.handle(ToolRequest("desktop_browser", {"operation": "close"}))

    assert result.ok
    assert result.data["already_closed"] is True
    assert result.data["changed"] is False
    assert "verified" not in result.data
    assert stub.calls == 0
    assert stub.start_calls == 0
    assert backend._browser is None
    assert backend._context is None


def test_browser_close_on_warm_session_after_cancellation_does_not_close(
    tmp_path: Path,
) -> None:
    # DOT [FINDING] 2026-12-08: fix-pass #3 перенёс ветку close выше
    # проверки отмены — тёплый close после отмены закрывал браузер.
    # Отмена проверяется до эффекта: браузер остаётся запущенным.
    context = InteractiveContext()
    browser = ClosableBrowser()
    playwright = StoppablePlaywright()
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: True)
    backend._context = context  # type: ignore[assignment]
    backend._browser = browser  # type: ignore[assignment]
    backend._playwright = playwright  # type: ignore[assignment]

    result = backend.handle(ToolRequest("desktop_browser", {"operation": "close"}))

    assert not result.ok
    assert result.error == "Browser operation cancelled."
    assert not context.closed and not browser.closed and not playwright.stopped
    assert backend._browser is browser  # type: ignore[comparison-overlap]
    assert backend._context is context  # type: ignore[comparison-overlap]


def test_browser_state_changing_open_on_cold_session_still_starts_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # State-changing операции _ensure_started сохраняют: холодный open
    # по-прежнему запускает браузер (по умолчанию headless).
    context = _StartedContext()
    browser = _FakeBrowser(context)
    chromium = _FakeChromium(browser)
    playwright = _FakePlaywright(chromium)
    monkeypatch.setattr("tools.desktop_browser_tool.sync_playwright", lambda: playwright)
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)

    opened = backend.handle(
        ToolRequest("desktop_browser", {"operation": "open", "url": "https://example.test/opened"})
    )

    assert opened.ok
    assert opened.data["url"] == "https://example.test/opened"
    assert playwright.start_calls == 1
    assert chromium.launch_calls == [True]
    # Fake Playwright objects are not typed as Browser/BrowserContext:
    # identity against the launched objects is the assertion here.
    assert backend._browser is browser  # type: ignore[comparison-overlap]
    assert backend._context is context  # type: ignore[comparison-overlap]


def test_browser_read_only_operations_match_descriptor() -> None:
    # Дескриптор — авторитет классификации; backend не должен дрейфовать
    # от него ни в одну сторону: лишняя операция в гарде сломала бы
    # state-changing путь, недостающая — вернула бы холодный запуск.
    assert _READ_ONLY_OPERATIONS == TOOL_METADATA["desktop_browser"].read_only_operations


def _backend_with_page(tmp_path: Path, page: InteractivePage) -> PlaywrightBrowserBackend:
    backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)
    backend._browser = object()  # type: ignore[assignment]
    backend._context = object()  # type: ignore[assignment]
    backend._pages["page-1"] = page  # type: ignore[assignment]
    backend._active_page_id = "page-1"
    return backend


def test_browser_input_success_carries_no_value_length_or_hash(tmp_path: Path) -> None:
    # E02 secret boundary: the entered OTP/password, its length and its
    # unsalted sha256 must not reach result.data (model + logs); the
    # read-back ``verified`` fact stays. A query-token page URL is
    # redacted by the shared URL-secret policy.
    import hashlib

    page = InteractivePage(url="https://example.test/login?token=url-secret-1&next=/home")
    backend = _backend_with_page(tmp_path, page)
    otp = "otp-987654"
    result = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "input",
                "selector_type": "label",
                "selector": "One-time code",
                "value": otp,
            },
        )
    )
    assert result.ok and result.data["verified"] is True
    assert "value_chars" not in result.data
    assert "value_sha256" not in result.data
    serialized = str(result.data)
    assert otp not in serialized
    assert hashlib.sha256(otp.encode()).hexdigest() not in serialized
    assert "url-secret-1" not in serialized
    # Safe URL representation: query dropped wholesale, ``next`` too.
    assert result.data["url"] == "https://example.test/login?[redacted]"
    assert "/home" not in serialized


def test_browser_select_success_carries_no_selected_raw_value(tmp_path: Path) -> None:
    page = InteractivePage(url="https://example.test/form?secret=url-secret-2")
    backend = _backend_with_page(tmp_path, page)
    result = backend.handle(
        ToolRequest(
            "desktop_browser",
            {
                "operation": "select",
                "selector_type": "test_id",
                "selector": "account",
                "value": "selected-secret-value",
            },
        )
    )
    assert result.ok and result.data["verified"] is True
    assert "selected" not in result.data
    serialized = str(result.data)
    assert "selected-secret-value" not in serialized
    assert "url-secret-2" not in serialized


class _RaisingBackend:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def handle(self, request: ToolRequest) -> ToolResult:
        raise self._exc

    def close(self) -> None:
        pass


def test_browser_exception_text_with_secret_never_reaches_result(tmp_path: Path) -> None:
    # Playwright/backend exception text can embed the entered value or a
    # URL secret: only a stable message + exception type may surface.
    from playwright.sync_api import Error as PlaywrightError

    for exc in (
        RuntimeError("fill failed for value otp-987654"),
        ValueError("bad value otp-987654"),
        OSError("cannot open https://example.test/?token=url-secret-3"),
        PlaywrightError("Timeout filling otp-987654"),
    ):
        tool = DesktopBrowserTool(
            _security(tmp_path), backend_factory=lambda exc=exc: _RaisingBackend(exc)
        )
        result = tool.handle(ToolRequest("desktop_browser", {"operation": "input"}))
        assert not result.ok
        serialized = f"{result.error} {result.data} {result.meta}"
        assert "otp-987654" not in serialized
        assert "url-secret-3" not in serialized
        assert result.meta is not None
        assert result.meta["reason_code"] == "browser_automation_failed"
        assert result.meta["error_type"] == type(exc).__name__


def test_browser_profile_busy_stays_recognizable_without_raw_text(tmp_path: Path) -> None:
    from core.browser_lease import BrowserProfileBusyError

    tool = DesktopBrowserTool(
        _security(tmp_path),
        backend_factory=lambda: _RaisingBackend(
            BrowserProfileBusyError("profile_busy: held (pid 4242) /home/ki/secret-path")
        ),
    )
    result = tool.handle(ToolRequest("desktop_browser", {"operation": "start"}))
    assert not result.ok
    assert result.error is not None and "profile_busy" in result.error
    assert "4242" not in result.error
    assert "secret-path" not in result.error
    assert result.meta is not None and result.meta["reason_code"] == "profile_busy"


def test_browser_input_select_recheck_cancellation_before_mutation(tmp_path: Path) -> None:
    # STOP arriving while the element is verified must stop the fill /
    # select itself, not only the next operation.
    for operation in ("input", "select"):
        page = InteractivePage()
        calls = {"count": 0}

        def cancelled(calls: dict[str, int] = calls) -> bool:
            calls["count"] += 1
            return calls["count"] > 1

        backend = PlaywrightBrowserBackend(_security(tmp_path), cancelled=cancelled)
        backend._browser = object()  # type: ignore[assignment]
        backend._context = object()  # type: ignore[assignment]
        backend._pages["page-1"] = page  # type: ignore[assignment]
        backend._active_page_id = "page-1"
        result = backend.handle(
            ToolRequest(
                "desktop_browser",
                {
                    "operation": operation,
                    "selector_type": "label",
                    "selector": "Field",
                    "value": "must-not-be-entered",
                },
            )
        )
        assert not result.ok
        assert "cancelled" in str(result.error)
        assert all(locator.value == "" for locator in page.locators.values())


class _PartialContext:
    """Persistent context created, then a later start step fails."""

    def __init__(self, *, close_error: Exception | None = None) -> None:
        self.browser = object()
        self.close_error = close_error
        self.closed = False

    def set_default_timeout(self, _ms: int) -> None:
        pass

    def add_init_script(self, *, script: str) -> None:
        raise RuntimeError("init script failed")

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class _PartialChromium:
    def __init__(self, context: _PartialContext) -> None:
        self.context = context

    def launch_persistent_context(self, _dir: str, **_kw: object) -> _PartialContext:
        return self.context


class _PartialPlaywright:
    def __init__(self, context: _PartialContext, *, stop_error: Exception | None = None) -> None:
        self.chromium = _PartialChromium(context)
        self.stop_error = stop_error
        self.stopped = False

    def start(self) -> _PartialPlaywright:
        return self

    def stop(self) -> None:
        self.stopped = True
        if self.stop_error is not None:
            raise self.stop_error


def _partial_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, playwright: _PartialPlaywright
) -> PlaywrightBrowserBackend:
    monkeypatch.setattr("tools.desktop_browser_tool.sync_playwright", lambda: playwright)
    root = tmp_path / "profiles"
    return PlaywrightBrowserBackend(
        _security(tmp_path),
        cancelled=lambda: False,
        user_data_dir=root / "local" / "default",
        profile_root=root,
    )


def test_partial_start_cleanup_failure_is_unconfirmed_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # E02 remainder: context created, add_init_script failed, cleanup
    # context.close() also failed -> Chromium may be alive on the profile.
    # _close_error must be set so close() never confirms and the service
    # strands the lease instead of releasing it to a second Chromium.
    context = _PartialContext(close_error=RuntimeError("context close failed"))
    playwright = _PartialPlaywright(context)
    backend = _partial_backend(tmp_path, monkeypatch, playwright)

    with pytest.raises(RuntimeError, match="init script failed"):
        backend.handle(ToolRequest("desktop_browser", {"operation": "start"}))

    assert context.closed and playwright.stopped
    assert backend._close_error is not None
    with pytest.raises(RuntimeError, match="context close failed"):
        backend.close()
    with pytest.raises(Exception, match="not confirmed"):
        backend.handle(ToolRequest("desktop_browser", {"operation": "start"}))


def test_partial_start_playwright_stop_failure_is_unconfirmed_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _PartialContext()
    playwright = _PartialPlaywright(context, stop_error=RuntimeError("stop failed"))
    backend = _partial_backend(tmp_path, monkeypatch, playwright)

    with pytest.raises(RuntimeError, match="init script failed"):
        backend.handle(ToolRequest("desktop_browser", {"operation": "start"}))

    assert context.closed
    assert backend._close_error is not None
    with pytest.raises(RuntimeError, match="stop failed"):
        backend.close()


def test_partial_start_confirmed_cleanup_allows_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Cleanup confirmed: no strand, close() is a clean no-op afterwards.
    context = _PartialContext()
    playwright = _PartialPlaywright(context)
    backend = _partial_backend(tmp_path, monkeypatch, playwright)

    with pytest.raises(RuntimeError, match="init script failed"):
        backend.handle(ToolRequest("desktop_browser", {"operation": "start"}))

    assert context.closed and playwright.stopped
    assert backend._close_error is None
    backend.close()


class _RedirectPage(InteractivePage):
    """goto lands on a redirect target carrying unknown-name secrets."""

    def goto(self, url: str, *, wait_until: str, timeout: float) -> FakeResponse:
        assert wait_until == "domcontentloaded" and timeout > 0
        self.url = "https://user:pw@example.test/callback?xyzzy=magic-9#frag-secret"
        return FakeResponse()

    def title(self) -> str:
        return "Done https://example.test/cb?xyzzy=title-secret"


def test_browser_navigate_redirect_url_is_safe_representation(tmp_path: Path) -> None:
    # DOT P2 2026-12-15: the redirect result goes to output and url;
    # unknown query names, fragment and userinfo must not survive.
    page = _RedirectPage()
    backend = _backend_with_page(tmp_path, page)
    result = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "navigate", "url": "https://example.test/start"},
        )
    )
    assert result.ok
    serialized = str(result.data)
    for secret in ("magic-9", "frag-secret", "title-secret", "pw@"):
        assert secret not in serialized
    assert result.data["url"] == "https://example.test/callback?[redacted]#[redacted]"
    assert result.data["output"] == (
        "Browser navigated to https://example.test/callback?[redacted]#[redacted]."
    )

    tabs = backend.handle(ToolRequest("desktop_browser", {"operation": "tabs"}))
    assert tabs.ok
    assert "magic-9" not in str(tabs.data)
    assert "title-secret" not in str(tabs.data)
    assert tabs.data["items"][0]["url"] == "https://example.test/callback?[redacted]#[redacted]"


class _SnapshotLocator(InteractiveLocator):
    def aria_snapshot(self, *, timeout: float, mode: str) -> str:
        assert timeout > 0 and mode == "ai"
        return (
            '- link "Reset":\n'
            "  - /url: /reset/confirm?xyzzy=snap-secret#frag\n"
            '- link "External":\n'
            "  - /url: https://user:pw@example.test/cb?xyzzy=snap-2\n"
            "- text: see https://example.test/x?xyzzy=snap-3"
        )


class _SnapshotPage(InteractivePage):
    def locator(self, selector: str) -> InteractiveLocator:
        return _SnapshotLocator()


def test_browser_snapshot_scrubs_link_and_text_urls(tmp_path: Path) -> None:
    page = _SnapshotPage(url="https://example.test/home?xyzzy=page-secret")
    backend = _backend_with_page(tmp_path, page)
    result = backend.handle(ToolRequest("desktop_browser", {"operation": "snapshot"}))
    assert result.ok
    serialized = str(result.data)
    for secret in ("snap-secret", "snap-2", "snap-3", "page-secret", "pw@"):
        assert secret not in serialized
    assert "/url: /reset/confirm?[redacted]#[redacted]" in serialized
    assert result.data["url"] == "https://example.test/home?[redacted]"


class _FieldState:
    def __init__(self, value: str, *, sensitive: bool, contenteditable: bool = False) -> None:
        self.value = value
        self.sensitive = sensitive
        self.contenteditable = contenteditable
        self.stash: str | None = None


class _MaskingFrame:
    """Emulates the masking JS semantics by script identity.

    Masking must go through ``wait_for_function`` with the driver
    timeout (E02 remainder); bare ``evaluate`` is deliberately not
    implemented.
    """

    def __init__(self, fields: list[_FieldState]) -> None:
        self.fields = fields

    def wait_for_function(
        self, script: str, *, arg: object = None, timeout: float | None = None
    ) -> object:
        import tools.desktop_browser_tool as tool_module

        assert timeout is not None
        assert 0 < timeout <= tool_module.MASKING_JS_TIMEOUT_MS

        class _Handle:
            def __init__(self, count: int) -> None:
                self.count = count

            def json_value(self) -> dict[str, int]:
                return {"count": self.count}

        # A script without the contenteditable selector does not see
        # contenteditable fields, like real querySelectorAll.
        fields = [
            field
            for field in self.fields
            if not field.contenteditable
            or "isContentEditable" in script
            or script == tool_module._RESTORE_SENSITIVE_JS
        ]
        if script in (tool_module._MASK_SENSITIVE_JS, tool_module._MASK_ALL_TEXT_FIELDS_JS):
            strict = script == tool_module._MASK_ALL_TEXT_FIELDS_JS
            masked = 0
            for field in fields:
                if (strict or field.sensitive) and field.value and field.stash is None:
                    field.stash, field.value = field.value, str(arg)
                    masked += 1
            return _Handle(masked)
        if script in (tool_module._VERIFY_MASKED_JS, tool_module._VERIFY_ALL_MASKED_JS):
            strict = script == tool_module._VERIFY_ALL_MASKED_JS
            return _Handle(
                sum(
                    1
                    for field in fields
                    if (strict or field.sensitive) and field.value and field.value != str(arg)
                )
            )
        if script == tool_module._RESTORE_SENSITIVE_JS:
            restored = 0
            for field in fields:
                if field.stash is not None:
                    field.value, field.stash = field.stash, None
                    restored += 1
            return _Handle(restored)
        raise AssertionError(f"unexpected script: {script[:40]}")

    def is_detached(self) -> bool:
        return False


class _FieldLocator(InteractiveLocator):
    def __init__(self, fields: list[_FieldState]) -> None:
        super().__init__()
        self.fields = fields

    def inner_text(self, *, timeout: float) -> str:
        assert timeout > 0
        return " ".join(field.value for field in self.fields)

    def count(self) -> int:
        return 1

    def nth(self, index: int) -> InteractiveLocator:
        assert index == 0
        return self


class _FieldPage(InteractivePage):
    def __init__(self, fields: list[_FieldState]) -> None:
        super().__init__(url="https://example.test/login")
        self.fields = fields
        self.frames = [_MaskingFrame(fields)]  # type: ignore[list-item]

    def locator(self, selector: str) -> InteractiveLocator:
        return _FieldLocator(self.fields)

    def get_by_text(self, value: str, *, exact: bool) -> InteractiveLocator:
        return _FieldLocator(self.fields)


def test_browser_read_and_find_mask_sensitive_fields(tmp_path: Path) -> None:
    # Strict-masking remainder: read/find inner_text must go through
    # the same mask/verify/restore as snapshot.
    fields = [_FieldState("otp-135790", sensitive=True), _FieldState("hello", sensitive=False)]
    page = _FieldPage(fields)
    backend = _backend_with_page(tmp_path, page)

    read = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "read", "selector_type": "css", "selector": "main"},
        )
    )
    assert read.ok
    assert "otp-135790" not in str(read.data)
    assert read.data["masked_sensitive_fields"] == 1
    assert read.data["strict_masking"] is False
    assert fields[0].value == "otp-135790"  # restored after the read

    found = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "find", "selector_type": "text", "selector": "x"},
        )
    )
    assert found.ok
    assert "otp-135790" not in str(found.data)
    assert fields[0].value == "otp-135790"


def test_browser_read_and_find_strict_page_masks_plain_fields(tmp_path: Path) -> None:
    # On a strict-masking (manual login) page even a plain field value
    # must not reach the model through read/find.
    fields = [_FieldState("mfa-246810", sensitive=False)]
    page = _FieldPage(fields)
    backend = _backend_with_page(tmp_path, page)
    backend._strict_masking_pages.add("page-1")

    read = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "read", "selector_type": "css", "selector": "main"},
        )
    )
    assert read.ok and read.data["strict_masking"] is True
    assert "mfa-246810" not in str(read.data)
    assert fields[0].value == "mfa-246810"

    found = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "find", "selector_type": "text", "selector": "x"},
        )
    )
    assert found.ok and found.data["strict_masking"] is True
    assert "mfa-246810" not in str(found.data)
    assert fields[0].value == "mfa-246810"


def test_browser_read_and_find_mask_contenteditable(tmp_path: Path) -> None:
    # E02 masking remainder: a sensitive contenteditable value must
    # not reach the model through read/find inner_text; on a strict
    # page even a plain contenteditable is masked. Restored after.
    fields = [
        _FieldState("ce-otp-112233", sensitive=True, contenteditable=True),
        _FieldState("ce-note-445566", sensitive=False, contenteditable=True),
    ]
    page = _FieldPage(fields)
    backend = _backend_with_page(tmp_path, page)

    read = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "read", "selector_type": "css", "selector": "main"},
        )
    )
    assert read.ok
    assert "ce-otp-112233" not in str(read.data)
    assert "ce-note-445566" in str(read.data)
    assert fields[0].value == "ce-otp-112233"

    backend._strict_masking_pages.add("page-1")
    found = backend.handle(
        ToolRequest(
            "desktop_browser",
            {"operation": "find", "selector_type": "text", "selector": "x"},
        )
    )
    assert found.ok and found.data["strict_masking"] is True
    assert "ce-otp-112233" not in str(found.data)
    assert "ce-note-445566" not in str(found.data)
    assert fields[0].value == "ce-otp-112233"
    assert fields[1].value == "ce-note-445566"
