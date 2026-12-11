"""E05-T03: cold browser ``close`` must not produce a false PASSED.

DOT [FINDING] P2 (2026-12-11): on a cold session the tool returned
``verified: true`` although there was nothing to close, and
``verify_browser_postconditions`` accepted the flag as proof of an effect —
one call was enough for PASSED.

The fix is two-sided and is tested as a mechanism, not as an end effect:

* the tool reports the state fact (``already_closed`` / ``changed``) and
  claims ``verified`` only for a close that really closed a session;
* the verifier treats a confirmed no-effect call as "nothing changed": it is
  never a verified change, and a bar made only of such calls does not apply
  (``None``) instead of PASSED.
"""

from __future__ import annotations

from pathlib import Path

from core.desktop_security import DesktopPathSecurity
from core.mwv.models import VerificationStatus
from core.mwv.verifier_runtime import VerifierRuntime
from shared.models import JSONValue, ToolRequest, ToolResult
from tools.desktop_browser_tool import PlaywrightBrowserBackend

PAGE = "page-1"


class _Context:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Browser:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Playwright:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


def _security(tmp_path: Path) -> DesktopPathSecurity:
    return DesktopPathSecurity(
        home=tmp_path,
        policy_store_path=tmp_path / ".run" / "desktop-approvals.json",
    )


def _backend(tmp_path: Path) -> PlaywrightBrowserBackend:
    return PlaywrightBrowserBackend(_security(tmp_path), cancelled=lambda: False)


def _call(
    operation: str,
    data: dict[str, JSONValue],
    *,
    args: dict[str, JSONValue] | None = None,
    ok: bool = True,
    error: str | None = None,
) -> tuple[str, dict[str, JSONValue], ToolResult]:
    call_args: dict[str, JSONValue] = {"operation": operation}
    if args:
        call_args.update(args)
    result = ToolResult.success(data) if ok else ToolResult.failure(error or "failed")
    return ("desktop_browser", call_args, result)


def _cold_close() -> tuple[str, dict[str, JSONValue], ToolResult]:
    """Что tool отдаёт на закрытие уже закрытой/незапущенной сессии."""
    return _call(
        "close",
        {
            "output": "Browser automation session was already closed.",
            "operation": "close",
            "already_closed": True,
            "changed": False,
        },
    )


def _warm_close() -> tuple[str, dict[str, JSONValue], ToolResult]:
    return _call(
        "close",
        {
            "output": "Browser automation session closed.",
            "operation": "close",
            "changed": True,
            "verified": True,
        },
    )


def _navigate() -> tuple[str, dict[str, JSONValue], ToolResult]:
    return _call(
        "navigate",
        {"page_id": PAGE, "url": "https://example.test/", "verified": True},
        args={"url": "https://example.test/"},
    )


# --------------------------------------------------------------------------
# Tool: the state fact comes from the tool, not from the caller.
# --------------------------------------------------------------------------


def test_cold_close_reports_absence_of_effect(tmp_path: Path) -> None:
    backend = _backend(tmp_path)

    result = backend.handle(ToolRequest("desktop_browser", {"operation": "close"}))

    assert result.ok
    assert result.data["already_closed"] is True
    assert result.data["changed"] is False
    # Изменения не было — доказательства изменения быть не может.
    assert "verified" not in result.data


def test_warm_close_reports_confirmed_change(tmp_path: Path) -> None:
    backend = _backend(tmp_path)
    context, browser, playwright = _Context(), _Browser(), _Playwright()
    backend._context = context  # type: ignore[assignment]
    backend._browser = browser  # type: ignore[assignment]
    backend._playwright = playwright  # type: ignore[assignment]

    result = backend.handle(ToolRequest("desktop_browser", {"operation": "close"}))

    assert result.ok
    assert result.data["changed"] is True
    assert result.data["verified"] is True
    assert "already_closed" not in result.data
    assert context.closed and browser.closed and playwright.stopped


# --------------------------------------------------------------------------
# Verifier: a confirmed no-effect is never a verified change.
# --------------------------------------------------------------------------


def test_browser_channel_cold_close_is_not_passed() -> None:
    outcome = VerifierRuntime().verify_browser_postconditions([_cold_close()])

    assert outcome is None, "подтверждённое отсутствие эффекта — канал неприменим"


def test_browser_channel_warm_close_is_passed() -> None:
    outcome = VerifierRuntime().verify_browser_postconditions([_warm_close()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.PASSED


def test_browser_channel_no_effect_does_not_hide_a_real_change() -> None:
    outcome = VerifierRuntime().verify_browser_postconditions([_cold_close(), _navigate()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.PASSED
    assert outcome.excerpt == "Verified 1 browser postcondition(s)."


def test_desktop_channel_cold_close_is_not_passed() -> None:
    outcome = VerifierRuntime().verify_desktop_observations([_cold_close()])

    assert outcome is None, "подтверждённое отсутствие эффекта — канал неприменим"


def test_desktop_channel_warm_close_is_passed() -> None:
    outcome = VerifierRuntime().verify_desktop_observations([_warm_close()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.PASSED


def test_changed_flag_wins_over_already_closed() -> None:
    """Явное изменение отменяет no-effect: иначе close можно было бы скрыть."""
    contradictory = _call(
        "close",
        {
            "output": "Browser automation session closed.",
            "operation": "close",
            "already_closed": True,
            "changed": True,
            "verified": True,
        },
    )

    outcome = VerifierRuntime().verify_browser_postconditions([contradictory])

    assert outcome is not None
    assert outcome.status is VerificationStatus.PASSED


def test_unconfirmed_change_still_fails() -> None:
    """Регрессия: неподтверждённое изменение остаётся FAILED, а не None."""
    unconfirmed = _call(
        "click",
        {
            "page_id": PAGE,
            "requires_followup_observation": True,
            "url": "https://example.test/form",
        },
        args={"selector": "#publish"},
    )

    outcome = VerifierRuntime().verify_browser_postconditions([unconfirmed])

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "browser_postcondition_unconfirmed:click"


def test_browser_no_effect_does_not_mask_an_earlier_failure() -> None:
    """Gemini P1 (PR #313): успешный no-effect не исправляет ранний отказ.

    Сценарий: ``click`` упал, затем холодный ``close`` вернул успех без эффекта.
    Раньше проверка смотрела только на последний state-changing вызов и ошибка
    клика маскировалась.
    """
    failed_click = _call(
        "click",
        {},
        args={"selector": "#publish"},
        ok=False,
        error="click failed",
    )

    outcome = VerifierRuntime().verify_browser_postconditions([failed_click, _cold_close()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "click failed"


def test_desktop_no_effect_does_not_mask_an_earlier_failure() -> None:
    """То же для desktop-канала: упавшая запись файла не скрывается close."""
    failed_write = (
        "desktop_file_write",
        {"path": "/tmp/example.txt"},
        ToolResult.failure("write failed"),
    )

    outcome = VerifierRuntime().verify_desktop_observations([failed_write, _cold_close()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "write failed"


# --------------------------------------------------------------------------
# P2 (DOT): несколько no-effect вызовов и их комбинации не теряют FAILED
# и не дают скрытого PASSED.
# --------------------------------------------------------------------------


def _failed_click() -> tuple[str, dict[str, JSONValue], ToolResult]:
    return _call("click", {}, args={"selector": "#publish"}, ok=False, error="click failed")


def _unconfirmed_click() -> tuple[str, dict[str, JSONValue], ToolResult]:
    return _call(
        "click",
        {
            "page_id": PAGE,
            "requires_followup_observation": True,
            "url": "https://example.test/form",
        },
        args={"selector": "#publish"},
    )


def _failed_write() -> tuple[str, dict[str, JSONValue], ToolResult]:
    return (
        "desktop_file_write",
        {"path": "/tmp/example.txt"},
        ToolResult.failure("write failed"),
    )


def _unconfirmed_write() -> tuple[str, dict[str, JSONValue], ToolResult]:
    return (
        "desktop_file_write",
        {"path": "/tmp/example.txt", "content": "data"},
        ToolResult.success({"path": "/tmp/example.txt"}),
    )


def test_browser_channel_only_no_effect_calls_stay_not_applicable() -> None:
    """Только no-effect вызовы: None, а не PASSED, даже когда их несколько."""
    outcome = VerifierRuntime().verify_browser_postconditions(
        [_cold_close(), _cold_close(), _cold_close()]
    )

    assert outcome is None


def test_browser_no_effect_before_unconfirmed_change_fails() -> None:
    """no-effect не заменяет проверку неподтверждённого изменения."""
    outcome = VerifierRuntime().verify_browser_postconditions([_cold_close(), _unconfirmed_click()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "browser_postcondition_unconfirmed:click"


def test_browser_multiple_no_effect_after_failure_keep_failed() -> None:
    """Несколько no-effect после отказа не превращают FAILED в None."""
    outcome = VerifierRuntime().verify_browser_postconditions(
        [_failed_click(), _cold_close(), _cold_close()]
    )

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "click failed"


def test_browser_no_effect_between_failure_and_unconfirmed_change_keeps_failed() -> None:
    """Отказ не теряется: канал отдаёт FAILED, а не None.

    Позднее неподтверждённое изменение — собственный отказ, поэтому итоговая
    причина именно она; главное — статус FAILED, а не скрытый None/PASSED.
    """
    outcome = VerifierRuntime().verify_browser_postconditions(
        [_failed_click(), _cold_close(), _unconfirmed_click()]
    )

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "browser_postcondition_unconfirmed:click"


def test_desktop_channel_only_no_effect_calls_stay_not_applicable() -> None:
    outcome = VerifierRuntime().verify_desktop_observations(
        [_cold_close(), _cold_close(), _cold_close()]
    )

    assert outcome is None


def test_desktop_no_effect_before_unconfirmed_change_fails() -> None:
    outcome = VerifierRuntime().verify_desktop_observations([_cold_close(), _unconfirmed_write()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "desktop_result_verification_required:desktop_file_write"


def test_desktop_multiple_no_effect_after_failure_keep_failed() -> None:
    outcome = VerifierRuntime().verify_desktop_observations(
        [_failed_write(), _cold_close(), _cold_close()]
    )

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "write failed"


def test_desktop_no_effect_between_failure_and_unconfirmed_change_keeps_failed() -> None:
    """То же для desktop: FAILED сохраняется, канал не отдаёт None."""
    outcome = VerifierRuntime().verify_desktop_observations(
        [_failed_write(), _cold_close(), _unconfirmed_write()]
    )

    assert outcome is not None
    assert outcome.status is VerificationStatus.FAILED
    assert outcome.excerpt == "desktop_result_verification_required:desktop_file_write"


def test_browser_failure_corrected_by_real_change_still_passes() -> None:
    """Сохранённое поведение: отказ, исправленный реальным изменением, не блокирует."""
    outcome = VerifierRuntime().verify_browser_postconditions([_failed_click(), _navigate()])

    assert outcome is not None
    assert outcome.status is VerificationStatus.PASSED
