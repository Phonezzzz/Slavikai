from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from config.api_keys import DEFAULT_API_KEYS_PATH, load_api_keys
from llm.speech_upstream import validate_speech_endpoint


@dataclass
class TtsConfig:
    api_key: str | None = None
    model: str = "gpt-4o-mini-tts"
    voice: str = "alloy"
    endpoint: str = "https://api.openai.com/v1/audio/speech"
    format: str = "mp3"
    timeout: int = 20
    max_input_chars: int = 32_000
    max_request_chars: int = 4096
    api_keys_path: Path = DEFAULT_API_KEYS_PATH

    def resolve_endpoint(self) -> str:
        """Validated speech endpoint or a typed SpeechUpstreamError.

        Callers must use this instead of the raw field so a saved
        base_url / Access login host fails closed with a diagnosis
        before the API key leaves the process.
        """
        return validate_speech_endpoint(self.endpoint, kind="tts")

    def resolve_api_key(self) -> str | None:
        env_key = os.getenv("OPENAI_API_KEY", "").strip()
        if env_key:
            return env_key
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        return load_api_keys(path=self.api_keys_path).get("openai")

    def resolve_model(self) -> str:
        env_model = os.getenv("OPENAI_TTS_MODEL", "").strip()
        if env_model:
            return env_model
        return self.model

    def resolve_voice(self) -> str:
        env_voice = os.getenv("OPENAI_TTS_VOICE", "").strip()
        if env_voice:
            return env_voice
        return self.voice

    def resolve_format(self) -> str:
        env_format = os.getenv("OPENAI_TTS_FORMAT", "").strip().lower()
        if env_format:
            return env_format
        return self.format.lower()
