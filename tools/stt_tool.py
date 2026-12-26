from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from config.stt_config import SttConfig
from llm.speech_upstream import (
    SpeechUpstreamError,
    classify_speech_response,
    content_type_from_headers,
)
from shared.models import JSONValue, ToolRequest, ToolResult
from tools.audio_storage import (
    LEGACY_AUDIO_ROOT,
    AudioNotFoundError,
    open_audio_for_read,
    resolve_audio_root,
)
from tools.http_client import HttpClient, HttpResult
from tools.provider_key import resolve_tool_api_key

#: Legacy owner audio area; scoped Agents bind a per-principal root.
SANDBOX_AUDIO = LEGACY_AUDIO_ROOT


class SttTool:
    def __init__(
        self,
        http_client: HttpClient,
        config: SttConfig | None = None,
        *,
        api_key_provider: Callable[[], str | None] | None = None,
        audio_root_getter: Callable[[], Path | None] | None = None,
    ) -> None:
        self.http = http_client
        self.config = config or SttConfig()
        # Per-principal audio root bound by the owning Agent (owner:
        # sandbox/audio; member: sandbox-principals/<hash>/audio).
        # None keeps the legacy shared root for direct/local owner
        # construction only.
        self._audio_root_getter = audio_root_getter
        # Bounded credential handle (ADR-0007): when present it is the
        # only key source, re-gated on every provider request.
        self._api_key_provider = api_key_provider

    def handle(self, request: ToolRequest) -> ToolResult:
        file_path_raw = str(request.args.get("file_path") or "").strip()
        language_raw = str(request.args.get("language") or self.config.language).strip()
        language = language_raw or self.config.language
        if not file_path_raw:
            return ToolResult.failure("Не указан путь к аудио.")

        # Endpoint validated before the file/key are touched: a saved
        # base_url or Access login host fails closed with a typed
        # diagnosis, never as an upstream JSON parse error.
        try:
            endpoint = self.config.resolve_endpoint()
        except SpeechUpstreamError as exc:
            return ToolResult.failure(str(exc))

        # Basename-only lookup inside the caller's own audio root,
        # pinned by an O_NOFOLLOW fd: a file that exists only in
        # another principal's root, a traversal/foreign path, a
        # planted symlink and a plain missing name are all the same
        # "not found" (no existence oracle, no symlink redirect).
        try:
            file_name, audio_handle = open_audio_for_read(
                resolve_audio_root(self._audio_root_getter), file_path_raw
            )
        except AudioNotFoundError:
            return ToolResult.failure("Файл не найден.")
        except OSError:
            # System error (EMFILE/EIO) from the fd opener: a typed
            # tool failure, not a missing file and not a crash.
            return ToolResult.failure("Не удалось прочитать аудиофайл.")

        api_key, refusal = resolve_tool_api_key(self._api_key_provider, self.config.resolve_api_key)
        if refusal is not None:
            audio_handle.close()
            return refusal
        if not api_key:
            audio_handle.close()
            return ToolResult.failure(
                "STT API key не задан (env OPENAI_API_KEY/STT_API_KEY или Settings → API Keys)."
            )

        # Basename only leaves the process; the pinned handle is the
        # file validated above, not a re-opened pathname.
        files = {"file": (file_name, audio_handle)}
        data = {"model": self.config.model, "language": language, "response_format": "json"}
        headers = {"Authorization": f"Bearer {api_key}"}

        try:
            result: HttpResult = self.http._request(
                "POST",
                endpoint,
                expect_json=True,
                as_bytes=False,
                files=files,
                data=data,
                headers=headers,
                timeout=self.config.timeout,
            )
        finally:
            audio_handle.close()

        # Classify the raw upstream body before trusting the parsed
        # shape: HTML (login page) on any status, a JSON error
        # payload and a non-2xx status are typed speech_upstream_*
        # failures, not json_decode_error / empty text.
        raw_body = getattr(result, "raw_body", None)
        if raw_body is None and isinstance(result.data, dict):
            import json

            raw_body = json.dumps(result.data)
        if raw_body is not None:
            speech_error = classify_speech_response(
                kind="stt",
                endpoint=endpoint,
                status=result.status_code,
                content_type=content_type_from_headers(result.headers),
                body=raw_body,
            )
            if speech_error is not None:
                return ToolResult.failure(str(speech_error))

        if not result.ok or not isinstance(result.data, dict):
            return ToolResult.failure(result.error or "Ошибка STT сервиса.")

        text = str(result.data.get("text") or "").strip()
        if not text:
            return ToolResult.failure("STT вернул пустой текст.")
        confidence_raw = result.data.get("confidence")
        meta: dict[str, JSONValue] = {"language": language}
        if isinstance(confidence_raw, (int, float)):
            meta["confidence"] = float(confidence_raw)
        confidence = meta.get("confidence")
        return ToolResult.success(
            {"output": text, "text": text, "language": language, "confidence": confidence},
            meta=meta,
        )
