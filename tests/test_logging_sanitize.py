from __future__ import annotations

import logging
from pathlib import Path

import core.tracer as tracer_module
import tools.tool_logger as tool_logger_module
from core.tracer import Tracer
from shared.sanitize import sanitize_record
from tools.tool_logger import ToolCallLogger


def test_sanitizer_masks_secrets() -> None:
    data = {
        "api_key": "supersecret",
        "Authorization": "Bearer token",
        "nested": {"token": "abc"},
        "ok": True,
    }
    sanitized = sanitize_record(data)
    assert sanitized["api_key"] == "[secret]"
    assert sanitized["Authorization"] == "[secret]"
    assert sanitized["nested"]["token"] == "[secret]"


def test_tool_logger_redacts_secrets_embedded_in_command_arguments(tmp_path: Path) -> None:
    logger = ToolCallLogger(path=tmp_path / "tool-calls.log")
    logger.log(
        tool="desktop_shell",
        ok=True,
        args={
            "argv": [
                "curl",
                "--token",
                "token-value",
                "--password=hunter2",
                "Authorization: Bearer abc",
                "https://user:pass@example.test/path",
            ]
        },
    )

    record = logger.read_recent(limit=1)[0]
    argv = record.args["argv"] if record.args is not None else None
    assert isinstance(argv, list)
    serialized = str(argv)
    assert "token-value" not in serialized
    assert "hunter2" not in serialized
    assert "Bearer abc" not in serialized
    assert "user:pass@" not in serialized
    assert serialized.count("[secret]") >= 3
    # URL userinfo is dropped wholesale, not masked in place.
    assert "https://example.test/path" in serialized


def test_sanitizer_payload_keys_are_redacted_without_preview_hash_or_length() -> None:
    # E02 secret boundary: content/patch/base64/audio/bytes can carry a
    # credential (a written .env, a patch adding a key). No plaintext
    # preview, no length, no unsalted hash may reach the log record.
    import hashlib

    secret = "hunter2-otp-987654"
    for key in ("content", "patch", "base64", "audio", "bytes", "text", "value", "body"):
        sanitized = sanitize_record({key: secret})
        assert sanitized[key] == {"redacted": True}, key
        serialized = str(sanitized)
        assert secret not in serialized
        assert hashlib.sha256(secret.encode()).hexdigest() not in serialized
        assert str(len(secret.encode())) not in serialized


def test_sanitizer_nested_sensitive_payload_does_not_leak_inner_plaintext() -> None:
    sanitized = sanitize_record(
        {"args": {"value": {"inner": "nested-secret"}, "content": ["list-secret"]}}
    )
    serialized = str(sanitized)
    assert "nested-secret" not in serialized
    assert "list-secret" not in serialized


def test_sanitizer_masks_password_keys() -> None:
    sanitized = sanitize_record({"password": "hunter2", "nested": {"passwd": "hunter3"}})
    assert sanitized["password"] == "[secret]"
    assert "hunter2" not in str(sanitized)
    assert "hunter3" not in str(sanitized)


def test_desktop_text_inputs_and_url_query_secrets_are_not_logged_plaintext() -> None:
    sanitized = sanitize_record(
        {
            "tool": "desktop_browser",
            "args": {
                "value": "private form value",
                "text": "clipboard secret",
                "body": "notification contents",
                "url": "https://example.test/?token=abc123&safe=yes",
            },
        }
    )

    serialized = str(sanitized)
    assert "private form value" not in serialized
    assert "clipboard secret" not in serialized
    assert "notification contents" not in serialized
    assert "abc123" not in serialized
    # No fingerprint of the entered values either: an unsalted sha256 of
    # a short password/OTP is offline brute-forceable from the log.
    import hashlib

    for value in ("private form value", "clipboard secret", "notification contents"):
        assert hashlib.sha256(value.encode()).hexdigest() not in serialized
    assert "sha256" not in serialized
    assert "bytes_count" not in serialized
    # Safe URL representation: query dropped wholesale (safe=yes too).
    assert "https://example.test/?[redacted]" in serialized
    assert "safe=yes" not in serialized


def test_read_recent_does_not_read_whole_file(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "tool_calls.log"
    logger = ToolCallLogger(path=log_path)
    for i in range(500):
        logger.log(tool="t", ok=True, error=None, meta={"i": i}, args={"v": "x"})

    class NoReadlinesWrapper:
        def __init__(self, wrapped):
            self._wrapped = wrapped

        def __iter__(self):
            return self

        def __next__(self):
            line = self._wrapped.readline()
            if line == "":
                raise StopIteration
            return line

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self._wrapped.close()
            return False

        def readlines(self, *args, **kwargs):
            raise AssertionError("readlines should not be used")

        def close(self) -> None:
            self._wrapped.close()

        def __getattr__(self, item):
            return getattr(self._wrapped, item)

    orig_open = Path.open

    def fake_open(self, mode="r", encoding=None):  # noqa: ANN001
        f = orig_open(self, mode, encoding=encoding)
        return NoReadlinesWrapper(f)

    monkeypatch.setattr(Path, "open", fake_open, raising=False)

    recent = logger.read_recent(limit=5)
    assert len(recent) == 5
    tracer_path = tmp_path / "trace.log"
    tracer = Tracer(path=tracer_path)
    for i in range(100):
        tracer.log("evt", f"m{i}")
    recent_trace = tracer.read_recent(limit=3)
    assert len(recent_trace) == 3


def test_tool_logger_skips_invalid_json(tmp_path: Path, caplog) -> None:
    log_path = tmp_path / "tool_calls.log"
    log_path.write_text(
        '{"timestamp":"t","tool":"x","ok":true,"error":null,"meta":{},"args":{}}\n{bad json}\n',
        encoding="utf-8",
    )
    logger = ToolCallLogger(path=log_path)
    with caplog.at_level(logging.WARNING):
        records = logger.read_recent(limit=10)
    assert len(records) == 1
    assert any("некорректных строк" in record.message for record in caplog.records)


def test_tracer_skips_invalid_json(tmp_path: Path, caplog) -> None:
    tracer_path = tmp_path / "trace.log"
    tracer_path.write_text(
        '{"timestamp":"t","event":"e","message":"m","meta":{}}\n{bad json}\n',
        encoding="utf-8",
    )
    tracer = Tracer(path=tracer_path)
    with caplog.at_level(logging.WARNING):
        records = tracer.read_recent(limit=10)
    assert len(records) == 1
    assert any("некорректных строк" in record.message for record in caplog.records)


def test_tracer_rotates_by_size(tmp_path: Path, monkeypatch) -> None:
    tracer_path = tmp_path / "trace.log"
    tracer = Tracer(path=tracer_path)
    monkeypatch.setattr(tracer_module, "MAX_TRACE_LOG_BYTES", 200)
    monkeypatch.setattr(tracer_module, "MAX_TRACE_LOG_BACKUPS", 2)

    for i in range(50):
        tracer.log("evt", f"msg-{i}-" + ("x" * 20))

    assert tracer_path.exists()
    assert (tmp_path / "trace.log.1").exists()


def test_tool_logger_rotates_by_size(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "tool_calls.log"
    logger = ToolCallLogger(path=log_path)
    monkeypatch.setattr(tool_logger_module, "MAX_TOOL_LOG_BYTES", 200)
    monkeypatch.setattr(tool_logger_module, "MAX_TOOL_LOG_BACKUPS", 2)

    for i in range(50):
        logger.log(tool="t", ok=True, error=None, meta={"i": i}, args={"v": "x"})

    assert log_path.exists()
    assert (tmp_path / "tool_calls.log.1").exists()


def test_url_passwd_query_secret_is_redacted() -> None:
    from shared.sanitize import redact_url_secrets

    redacted = redact_url_secrets("https://example.test/login?passwd=hunter2&next=/home")
    assert "hunter2" not in redacted
    # Safe representation, not name-based masking: the whole query is
    # dropped, including the innocent-looking ``next`` value.
    assert redacted == "https://example.test/login?[redacted]"
    sanitized = sanitize_record({"url": "https://example.test/?passwd=hunter3"})
    assert "hunter3" not in str(sanitized)


def test_model_visible_url_drops_unknown_query_fragment_and_userinfo() -> None:
    # DOT P2 2026-12-15: a value under an unrecognized parameter name,
    # in the fragment, or in userinfo must not survive just because the
    # masker does not know the name. Encoded values and a bare
    # name-only parameter are covered by dropping the query wholesale.
    from shared.sanitize import redact_url_secrets, redact_urls_in_text

    cases = {
        "https://example.test/cb?xyzzy=magic-link-1": "https://example.test/cb?[redacted]",
        "https://example.test/cb?xyzzy": "https://example.test/cb?[redacted]",
        "https://example.test/cb?next=%2Fhome%3Fxyzzy%3Dmagic-2": (
            "https://example.test/cb?[redacted]"
        ),
        "https://example.test/app#access_token=frag-secret": (
            "https://example.test/app#[redacted]"
        ),
        "https://example.test/app#/route?xyzzy=frag-2": "https://example.test/app#[redacted]",
        "https://user:pass-1@example.test:8443/app?x=1#y": (
            "https://example.test:8443/app?[redacted]#[redacted]"
        ),
        "https://user@example.test/app": "https://example.test/app",
        "https://example.test/plain/path": "https://example.test/plain/path",
        "about:blank": "about:blank",
        "data:text/html,<script>secret-1</script>": "data:[redacted]",
        "/reset/confirm?xyzzy=rel-secret#frag": "/reset/confirm?[redacted]#[redacted]",
    }
    for raw, expected in cases.items():
        assert redact_url_secrets(raw) == expected, raw
    in_text = redact_urls_in_text(
        "see https://example.test/cb?xyzzy=text-secret#frag and https://user:pw@example.test/ok."
    )
    assert "text-secret" not in in_text
    assert "pw@" not in in_text
    assert in_text == (
        "see https://example.test/cb?[redacted]#[redacted] and https://example.test/ok."
    )


def test_redact_urls_in_text_consumes_bracketed_secret_tail() -> None:
    # DOT P2 2026-12-15 on #381: brackets/quotes are legal inside a
    # query or fragment; stopping the match there left the secret tail
    # in read/find text, titles and logs.
    from shared.sanitize import redact_urls_in_text

    cases = {
        "go https://example.test/cb?xyzzy=(magic-1) end": (
            "go https://example.test/cb?[redacted] end"
        ),
        "go https://example.test/cb?xyzzy=[magic-2] end": (
            "go https://example.test/cb?[redacted] end"
        ),
        "go https://example.test/app#frag={magic-3} end": (
            "go https://example.test/app#[redacted] end"
        ),
        "go https://example.test/cb?xyzzy='magic-4' end": (
            "go https://example.test/cb?[redacted]' end"
        ),
        # Surrounding punctuation is not part of the URL and survives.
        "(see https://example.test/plain)": "(see https://example.test/plain)",
        "[link](https://example.test/cb?xyzzy=magic-5)": (
            "[link](https://example.test/cb?[redacted])"
        ),
        '"https://example.test/cb?xyzzy=magic-6"': '"https://example.test/cb?[redacted]"',
        # Commas, dots, semicolons and pipes inside the query are
        # consumed with it; only sentence punctuation after the URL
        # is peeled back into the text.
        "go https://example.test/cb?xyzzy=magic-7,more.end;tail|pipe end": (
            "go https://example.test/cb?[redacted] end"
        ),
        "go https://example.test/cb?xyzzy=magic-8. Next": (
            "go https://example.test/cb?[redacted]. Next"
        ),
        "<https://example.test/cb?xyzzy=magic-9>": "<https://example.test/cb?[redacted]>",
        "`https://example.test/cb?xyzzy=magic-10`": "`https://example.test/cb?[redacted]`",
        "go https://example.test/app#frag=(magic-11),x end": (
            "go https://example.test/app#[redacted] end"
        ),
    }
    for raw, expected in cases.items():
        result = redact_urls_in_text(raw)
        assert result == expected, raw
        assert "magic" not in result


def test_redact_urls_in_text_pathological_inputs_stay_linear() -> None:
    # Codex P2 on #381: untrusted page text is scrubbed before
    # truncation, so pathological shapes must stay linear and still
    # fail closed (no secret tail). Threshold is generous: the linear
    # implementation runs these in milliseconds, the quadratic peel
    # took seconds at this size.
    import time

    from shared.sanitize import redact_urls_in_text

    tail = ")" * 80_000
    cases = {
        f"go https://example.test/cb?xyzzy=magic-tail{tail} end": (
            f"go https://example.test/cb?[redacted]{tail} end"
        ),
        " ".join(f"https://example.test/cb?xyzzy=magic-{i}" for i in range(5_000)): " ".join(
            "https://example.test/cb?[redacted]" for _ in range(5_000)
        ),
        "https://example.test/cb?xyzzy=" + "([{'\"" * 10_000: (
            "https://example.test/cb?[redacted]'\""
        ),
        "https://a:" * 10_000 + "?xyzzy=magic-prefix": None,
        "go https://example.test/cb?xyzzy=magic-nested" + ")] }".replace(" ", "") * 10_000: None,
    }
    started = time.monotonic()
    for raw, expected in cases.items():
        result = redact_urls_in_text(raw)
        assert "magic" not in result
        if expected is not None:
            assert result == expected
    assert time.monotonic() - started < 2.0


def test_sanitize_record_scrubs_urls_in_any_string_field() -> None:
    sanitized = sanitize_record(
        {
            "output": "navigated to https://example.test/cb?xyzzy=log-secret#frag",
            "command": "curl https://example.test/x?xyzzy=cmd-secret",
            "nested": {"note": "https://user:pw@example.test/y?z=1"},
        }
    )
    serialized = str(sanitized)
    assert "log-secret" not in serialized
    assert "cmd-secret" not in serialized
    assert "pw@" not in serialized
