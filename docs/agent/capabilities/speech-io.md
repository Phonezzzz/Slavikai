---
id: speech-io
title: "Speech transcription and read aloud"
summary: "Request-scoped OpenAI TTS/STT, with microphone dictation and per-message playback; not realtime voice chat."
read_when: ["Need audio transcription or text-to-speech", "Troubleshoot microphone or Listen playback, provider or access error"]
related_tools: ["tts", "stt"]
dependencies: ["OpenAI speech API", "authorized provider key for purpose tts/stt", "audio root", "browser MediaRecorder and Audio for UI", "enabled registry policy for tool calls"]
related_docs: ["docs/architecture/decisions/ADR-0008-request-scoped-media-interaction.md", "docs/architecture/decisions/ADR-0007-owner-provider-credential-delegation.md"]
---

# Speech transcription and read aloud

## Select the right path
- Model `tts`: `{"text":"Привет","voice":"alloy","format":"mp3"}`. Defaults gpt-4o-mini-tts, alloy and mp3, configurable model/voice/format. Accepts mp3/wav, text <=32000 characters, split into <=4096 character requests; joins chunks (WAV compatibility checked; MP3 concatenated). Returns path, voice, model, format and chunk count. New file in caller audio root, no overwriting on collisions.
- Model `stt`: `{"file_path":"recording.wav","language":"ru"}`; reads only basename under caller audio root with pinned fd, default whisper-1/ru; returns transcript, language and optional numeric confidence. It is not arbitrary workspace file transcription; a foreign path is not a grant. Text can be inaccurate: review before action.
- UI Listen: POST JSON text with session header, optional voice/voice_id/format; owner-only, current owned session model must resolve. Requires the owner’s saved manual Listen consent in Settings → Models and connections (off by default; revocable across chats). The same owner-scoped CAS preferences allow a saved manual voice ID (1–64 ASCII letters, digits, underscores or hyphens; null clears it). A nonempty explicit request voice, then voice_id, overrides the saved voice; when unset, the configured environment/default voice applies. Saving does not validate provider/model voice compatibility or trigger synthesis. Only manual Listen uses this preference. Sends text to the configured OpenAI speech service, which may incur charges. This direct user-requested action uses validated TTS synthesis and does not invoke agent tool approval or change chat mode; authentication, effects-disabled, session and audio-scope checks still apply. Browser plays returned audio blob; pause/resume/seek/stop supported. HTTP output readback cap 10,000,000 bytes; tool HTTP per response 20,000,000 bytes.
- UI dictation: microphone through browser getUserMedia/MediaRecorder (WEBM/OGG candidates, fallback browser-selected format). On stop sends multipart audio + language ru to owner-only route, capped 10,000,000 bytes, forwards to OpenAI whisper-1. Response JSON text/model/language; inserts transcript into composer, does not submit goal automatically.

## Constraints and recovery
Ask/Plan read-only boundaries, tool enabled state, safe-mode, current principal and scoped credential govern model calls. UI TTS directly resolves an authorized speech key and uses scoped audio readback; UI STT directly resolves owner key. Neither invokes the agent registry. Obtain consent to send audio/text externally, avoid private data or blind repeats; billable calls possible, no live rate/quota proof. Speech endpoint validation and upstream response checks precede writing/trusting output; HTML login page, JSON error, malformed/empty data, non-2xx and wrong endpoint produce typed failures. Diagnose mic permission, unsupported browser, wrong route/login proxy, missing key, disabled manual Listen consent (UI), safe mode/approval (model tools), oversized input and actual bytes first. Do not change auth guards or claim working playback just from a provider response; confirm browser plays and transcript is meaningful.

## Evidence

Code:
- `core/agent.py:_register_tools`
- `tools/tts_tool.py:TtsTool.handle`
- `tools/stt_tool.py:SttTool.handle`
- `tools/audio_storage.py:open_audio_for_read`
- `tools/audio_storage.py:write_audio`
- `config/tts_config.py:TtsConfig`
- `config/stt_config.py:SttConfig`
- `server/preferences_store.py:Preferences`
- `server/http/handlers/settings.py:handle_ui_tts_speak`
- `server/http/handlers/settings.py:handle_ui_stt_transcribe`
- `server/http_api.py:MAX_STT_AUDIO_BYTES`
- `llm/speech_upstream.py:classify_speech_response`
- `ui/src/app/components/canvas.tsx:handleToggleRecording`
- `ui/src/features/audio/use-tts-audio-player.ts:useTtsAudioPlayer`

Existing tests (source inspected; not executed here):
- `tests/test_tts_stt_tools.py:test_tts_tool_splits_long_text_into_provider_sized_chunks`
- `tests/test_tts_stt_tools.py:test_stt_tool_reads_file`
- `tests/test_principal_audio_isolation.py:test_stt_same_basename_reads_own_content`
- `tests/test_principal_audio_isolation.py:test_tts_symlinked_root_and_planted_name_fail_closed`
- `tests/ui_api/test_settings_and_import_export.py:test_ui_tts_speak_works_in_default_ask_mode`
- `tests/ui_api/test_settings_and_import_export.py:test_ui_tts_speak_works_without_approval_in_safe_mode`
- `tests/ui_api/test_manual_speech_preferences.py:test_manual_tts_requires_saved_preference_and_never_calls_agent`
- `tests/ui_api/test_manual_speech_preferences.py:test_manual_tts_uses_configured_provider_through_bounded_key_resolver`
- `tests/ui_api/test_settings_and_import_export.py:test_ui_stt_transcribe_html_upstream_is_typed_speech_error`
- `ui/src/features/audio/__tests__/use-tts-audio-player.test.ts`

## Limitations

- No duplex/continuous voice session: ADR-0008 explicitly excludes it.
- Read aloud passes full trimmed message; no code-block skipping or offline speech established. Older preference readers do not recognize a saved manual voice: back up the preference store and clear the saved voice before rollback to those readers. Clearing voice does not change consent; revoking consent independently blocks new Listen requests.
- Stopping playback invalidates UI request sequence and releases audio, not proof of provider cancellation/refund.
- TTS creates a scoped audio file but endpoint serves inline audio bytes, not a generic artifact record.
