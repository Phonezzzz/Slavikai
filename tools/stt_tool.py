from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from config.stt_config import SttConfig
from shared.models import JSONValue, ToolRequest, ToolResult
from tools.http_client import HttpClient, HttpResult
from tools.provider_key import resolve_tool_api_key

SANDBOX_AUDIO = Path("sandbox/audio")
SANDBOX_AUDIO.mkdir(parents=True, exist_ok=True)


class SttTool:
    def __init__(
        self,
        http_client: HttpClient,
        config: SttConfig | None = None,
        *,
        api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self.http = http_client
        self.config = config or SttConfig()
        # Bounded credential handle (ADR-0007): when present it is the
        # only key source, re-gated on every provider request.
        self._api_key_provider = api_key_provider

    def handle(self, request: ToolRequest) -> ToolResult:
        file_path_raw = str(request.args.get("file_path") or "").strip()
        language_raw = str(request.args.get("language") or self.config.language).strip()
        language = language_raw or self.config.language
        if not file_path_raw:
            return ToolResult.failure("Не указан путь к аудио.")

        file_path = (SANDBOX_AUDIO / Path(file_path_raw).name).resolve()
        if not str(file_path).startswith(str(SANDBOX_AUDIO.resolve())):
            return ToolResult.failure("Файл вне sandbox/audio.")
        if not file_path.exists():
            return ToolResult.failure("Файл не найден.")

        api_key, refusal = resolve_tool_api_key(self._api_key_provider, self.config.resolve_api_key)
        if refusal is not None:
            return refusal
        if not api_key:
            return ToolResult.failure(
                "STT API key не задан (env OPENAI_API_KEY/STT_API_KEY или Settings → API Keys)."
            )

        files = {"file": file_path.open("rb")}
        data = {"model": self.config.model, "language": language, "response_format": "json"}
        headers = {"Authorization": f"Bearer {api_key}"}

        try:
            result: HttpResult = self.http._request(
                "POST",
                self.config.endpoint,
                expect_json=True,
                as_bytes=False,
                files=files,
                data=data,
                headers=headers,
                timeout=self.config.timeout,
            )
        finally:
            files["file"].close()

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
