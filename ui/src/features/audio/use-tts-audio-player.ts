import { useCallback, useEffect, useRef, useState } from 'react';

export type TtsPlaybackStatus = 'idle' | 'loading' | 'playing' | 'paused' | 'error';

export type TtsPlaybackState = {
  activeMessageId: string | null;
  status: TtsPlaybackStatus;
  currentTime: number;
  duration: number;
  error: string | null;
};

const initialState: TtsPlaybackState = {
  activeMessageId: null,
  status: 'idle',
  currentTime: 0,
  duration: 0,
  error: null,
};

const extractErrorMessage = (payload: unknown, fallback: string): string => {
  if (!payload || typeof payload !== 'object') {
    return fallback;
  }
  const body = payload as { error?: { message?: unknown } };
  if (body.error && typeof body.error.message === 'string' && body.error.message.trim()) {
    return body.error.message;
  }
  return fallback;
};

const extractErrorCode = (payload: unknown): string | null => {
  if (!payload || typeof payload !== 'object') {
    return null;
  }
  const body = payload as { error?: { code?: unknown } };
  return body.error && typeof body.error.code === 'string' && body.error.code.trim()
    ? body.error.code.trim()
    : null;
};

// The TTS route can answer HTML/JSON with HTTP 200 instead of audio
// (Cloudflare Access / proxy login page in front of the route, wrong
// route): check status and content-type before response.blob(), so an
// HTML page never becomes a blob/Audio and the operator sees a typed
// speech_upstream_* diagnosis with the actual status/content-type,
// mirroring llm/speech_upstream.py and readSttTranscription. A typed
// server error keeps its code.
export async function readTtsAudioBlob(response: Response): Promise<Blob> {
  const contentType = (response.headers.get('content-type') ?? '')
    .split(';', 1)[0]
    .trim()
    .toLowerCase();
  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    const fallback = `TTS request failed (HTTP ${response.status}).`;
    const message = extractErrorMessage(payload, fallback);
    const code = extractErrorCode(payload);
    throw new Error(code && !message.startsWith(`${code}:`) ? `${code}: ${message}` : message);
  }
  if (!contentType.startsWith('audio/')) {
    let code = 'speech_upstream_unexpected_content_type';
    let detail = 'TTS endpoint вернул не-аудио вместо аудио';
    let serverMessage: string | null = null;
    if (contentType === 'application/json' || contentType.endsWith('+json')) {
      let payload: unknown = null;
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
      code = extractErrorCode(payload) ?? 'speech_upstream_error_payload';
      detail = 'TTS endpoint вернул JSON вместо аудио';
      const message = extractErrorMessage(payload, '');
      serverMessage = message.trim() ? message.trim() : null;
    } else {
      const body = await response.text().catch(() => '');
      const looksLikeHtml =
        contentType === 'text/html' ||
        /^\s*(<!doctype html|<html)/i.test(body.slice(0, 512));
      if (looksLikeHtml) {
        code = 'speech_upstream_html_response';
        detail = 'TTS endpoint вернул HTML вместо аудио';
      }
    }
    throw new Error(
      `${code}: ${detail} ` +
        `(status=${response.status}, content-type=${contentType || 'unknown'}) — ` +
        'похоже на страницу входа (Cloudflare Access/прокси) или неверный маршрут; ' +
        'проверьте доступ к /ui/api/tts/speak' +
        (serverMessage ? `: ${serverMessage}` : ''),
    );
  }
  const audioBlob = await response.blob();
  if (audioBlob.size === 0) {
    throw new Error(
      `speech_upstream_empty_response: TTS endpoint вернул пустое аудио ` +
        `(status=${response.status}, content-type=${contentType})`,
    );
  }
  return audioBlob;
}

const finiteOrZero = (value: number): number => (Number.isFinite(value) && value > 0 ? value : 0);

export function useTtsAudioPlayer(sessionId?: string | null) {
  const [state, setState] = useState<TtsPlaybackState>(initialState);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const requestSeqRef = useRef(0);

  const releaseAudio = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.src = '';
      audioRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
  }, []);

  const stop = useCallback(() => {
    requestSeqRef.current += 1;
    releaseAudio();
    setState(initialState);
  }, [releaseAudio]);

  useEffect(
    () => () => {
      requestSeqRef.current += 1;
      releaseAudio();
    },
    [releaseAudio],
  );

  const pause = useCallback(() => {
    if (!audioRef.current) {
      setState((prev) => (prev.status === 'playing' ? { ...prev, status: 'paused' } : prev));
      return;
    }
    audioRef.current.pause();
    setState((prev) => ({ ...prev, status: 'paused' }));
  }, []);

  const resume = useCallback(async () => {
    const audio = audioRef.current;
    if (!audio) {
      return;
    }
    try {
      await audio.play();
      setState((prev) => ({ ...prev, status: 'playing', error: null }));
    } catch (error) {
      releaseAudio();
      setState((prev) => ({
        ...prev,
        status: 'error',
        error: error instanceof Error ? error.message : 'Не удалось воспроизвести TTS-аудио.',
      }));
    }
  }, [releaseAudio]);

  const seek = useCallback((nextTime: number) => {
    const normalizedTime = Math.max(0, finiteOrZero(nextTime));
    const audio = audioRef.current;
    if (audio) {
      const maxTime = finiteOrZero(audio.duration);
      audio.currentTime = maxTime > 0 ? Math.min(normalizedTime, maxTime) : normalizedTime;
    }
    setState((prev) => {
      const maxTime = finiteOrZero(prev.duration);
      return {
        ...prev,
        currentTime: maxTime > 0 ? Math.min(normalizedTime, maxTime) : normalizedTime,
      };
    });
  }, []);

  const toggle = useCallback(
    async (messageId: string, text: string) => {
      const trimmedText = text.trim();
      if (!trimmedText) {
        return;
      }

      if (state.activeMessageId === messageId && state.status === 'playing') {
        pause();
        return;
      }
      if (state.activeMessageId === messageId && state.status === 'paused') {
        await resume();
        return;
      }
      if (state.activeMessageId === messageId && state.status === 'loading') {
        return;
      }

      requestSeqRef.current += 1;
      const requestSeq = requestSeqRef.current;
      releaseAudio();
      setState({
        activeMessageId: messageId,
        status: 'loading',
        currentTime: 0,
        duration: 0,
        error: null,
      });

      try {
        const response = await fetch('/ui/api/tts/speak', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(sessionId ? { 'X-Slavik-Session': sessionId } : {}),
          },
          body: JSON.stringify({ text: trimmedText }),
        });
        const audioBlob = await readTtsAudioBlob(response);
        if (requestSeqRef.current !== requestSeq) {
          return;
        }

        const objectUrl = URL.createObjectURL(audioBlob);
        const audio = new Audio(objectUrl);
        audioRef.current = audio;
        audioUrlRef.current = objectUrl;

        audio.onloadedmetadata = () => {
          setState((prev) =>
            prev.activeMessageId === messageId
              ? { ...prev, duration: finiteOrZero(audio.duration) }
              : prev,
          );
        };
        audio.ontimeupdate = () => {
          setState((prev) =>
            prev.activeMessageId === messageId
              ? {
                  ...prev,
                  currentTime: finiteOrZero(audio.currentTime),
                  duration: finiteOrZero(audio.duration) || prev.duration,
                }
              : prev,
          );
        };
        audio.onended = () => {
          if (requestSeqRef.current === requestSeq) {
            stop();
          }
        };
        audio.onerror = () => {
          if (requestSeqRef.current === requestSeq) {
            releaseAudio();
            setState({
              activeMessageId: messageId,
              status: 'error',
              currentTime: 0,
              duration: 0,
              error: 'Не удалось воспроизвести аудио от TTS сервиса.',
            });
          }
        };

        await audio.play();
        if (requestSeqRef.current === requestSeq) {
          setState((prev) => ({
            ...prev,
            activeMessageId: messageId,
            status: 'playing',
            currentTime: finiteOrZero(audio.currentTime),
            duration: finiteOrZero(audio.duration),
            error: null,
          }));
        }
      } catch (error) {
        if (requestSeqRef.current !== requestSeq) {
          return;
        }
        releaseAudio();
        setState({
          activeMessageId: messageId,
          status: 'error',
          currentTime: 0,
          duration: 0,
          error: error instanceof Error ? error.message : 'TTS failed.',
        });
      }
    },
    [pause, releaseAudio, resume, sessionId, state.activeMessageId, state.status, stop],
  );

  return {
    state,
    toggle,
    pause,
    resume,
    seek,
    stop,
  };
}
