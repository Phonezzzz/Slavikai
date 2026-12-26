import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useTtsAudioPlayer } from '../use-tts-audio-player';

class MockAudio {
  static instances: MockAudio[] = [];

  currentTime = 0;
  duration = 1;
  src: string;
  onloadedmetadata: (() => void) | null = null;
  ontimeupdate: (() => void) | null = null;
  onended: (() => void) | null = null;
  onerror: (() => void) | null = null;
  play = vi.fn(async () => {});
  pause = vi.fn(() => {});

  constructor(src: string) {
    this.src = src;
    MockAudio.instances.push(this);
  }
}

const createObjectURL = vi.fn(() => 'blob:mock-audio');
const revokeObjectURL = vi.fn(() => {});

describe('useTtsAudioPlayer response classification', () => {
  beforeEach(() => {
    MockAudio.instances = [];
    createObjectURL.mockClear();
    revokeObjectURL.mockClear();
    vi.stubGlobal('Audio', MockAudio);
    Object.assign(URL, { createObjectURL, revokeObjectURL });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('turns an HTML 200 from the TTS route into a typed error without blob/Audio', async () => {
    const response = new Response(
      '<!DOCTYPE html><html><body>Sign in</body></html>',
      { status: 200, headers: { 'Content-Type': 'text/html; charset=utf-8' } },
    );
    const blobSpy = vi.spyOn(response, 'blob');
    vi.stubGlobal('fetch', vi.fn(async () => response));

    const { result, unmount } = renderHook(() => useTtsAudioPlayer());
    await act(async () => {
      await result.current.toggle('msg-1', 'привет');
    });

    expect(result.current.state.status).toBe('error');
    expect(result.current.state.error).toMatch(
      /speech_upstream_html_response.*status=200.*content-type=text\/html/,
    );
    expect(blobSpy).not.toHaveBeenCalled();
    expect(createObjectURL).not.toHaveBeenCalled();
    expect(MockAudio.instances).toHaveLength(0);
    unmount();
  });

  it('turns a JSON 200 from the TTS route into a typed error without blob/Audio', async () => {
    const response = new Response(
      JSON.stringify({ error: { message: 'provider exploded' } }),
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    );
    const blobSpy = vi.spyOn(response, 'blob');
    vi.stubGlobal('fetch', vi.fn(async () => response));

    const { result, unmount } = renderHook(() => useTtsAudioPlayer());
    await act(async () => {
      await result.current.toggle('msg-1', 'привет');
    });

    expect(result.current.state.status).toBe('error');
    expect(result.current.state.error).toMatch(
      /speech_upstream_error_payload.*status=200.*content-type=application\/json/,
    );
    expect(blobSpy).not.toHaveBeenCalled();
    expect(createObjectURL).not.toHaveBeenCalled();
    expect(MockAudio.instances).toHaveLength(0);
    unmount();
  });

  it('plays an audio/* 200 from the TTS route', async () => {
    const response = new Response(new Uint8Array([0xff, 0xfb, 0x90, 0x00]), {
      status: 200,
      headers: { 'Content-Type': 'audio/mpeg' },
    });
    const blobSpy = vi.spyOn(response, 'blob');
    vi.stubGlobal('fetch', vi.fn(async () => response));

    const { result, unmount } = renderHook(() => useTtsAudioPlayer());
    await act(async () => {
      await result.current.toggle('msg-1', 'привет');
    });

    expect(result.current.state.status).toBe('playing');
    expect(result.current.state.error).toBeNull();
    expect(blobSpy).toHaveBeenCalledOnce();
    expect(createObjectURL).toHaveBeenCalledOnce();
    expect(MockAudio.instances).toHaveLength(1);
    expect(MockAudio.instances[0].play).toHaveBeenCalledOnce();
    unmount();
  });
});
