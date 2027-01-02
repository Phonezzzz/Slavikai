import { beforeEach, expect, it, vi } from 'vitest';
import { acknowledgeClientSend, markClientSendRegenerated, prepareClientSend } from '../client-send-request';

beforeEach(() => {
  localStorage.clear();
  let next = 0;
  vi.stubGlobal('crypto', {
    randomUUID: () => `request-${++next}`,
    subtle: { digest: async (_algorithm: string, input: Uint8Array) => input.buffer },
  });
});

it('retains one send identity through lost acknowledgement and reload', async () => {
  const first = await prepareClientSend('session', 'sensitive request');
  markClientSendRegenerated('session', first.key);
  vi.resetModules();
  const reloaded = await import('../client-send-request');
  const retry = await reloaded.prepareClientSend('session', 'sensitive request');
  expect(retry.key).toBe(first.key);
  expect(retry.regenerated).toBe(true);
  expect(localStorage.getItem('slavikai:pending-send:session')).not.toContain('sensitive request');
  reloaded.acknowledgeClientSend('session', retry.key);
  expect((await reloaded.prepareClientSend('session', 'sensitive request')).key).not.toBe(first.key);
});

it('isolates sessions and intentional replacement, and fences late acknowledgement', async () => {
  const first = await prepareClientSend('a', 'first');
  const other = await prepareClientSend('b', 'first');
  expect(other.key).not.toBe(first.key);
  await expect(prepareClientSend('a', 'changed')).rejects.toThrow('Предыдущий запрос');
  acknowledgeClientSend('a', first.key);
  const replacement = await prepareClientSend('a', 'changed');
  acknowledgeClientSend('a', first.key);
  expect((await prepareClientSend('a', 'changed')).key).toBe(replacement.key);
});

it('sends the stable identity through the actual transport on retry', async () => {
  const { act, renderHook } = await import('@testing-library/react');
  const { useSessionTransport } = await import('../use-session-transport');
  vi.stubGlobal('EventSource', class { close() {} });
  const headers: HeadersInit[] = [];
  let lost = true;
  vi.stubGlobal('fetch', vi.fn(async (_url: string, options: RequestInit) => {
    headers.push(options.headers ?? {});
    if (lost) { lost = false; throw new Error('response lost'); }
    return { ok: true, json: async () => ({ messages: [] }), headers: new Headers() };
  }));
  const { result, unmount } = renderHook(() => useSessionTransport({
    sessionHeader: 'X-Slavik-Session', selectedConversation: 'session', forceCanvasNext: false,
    consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(), onStatusMessage: vi.fn(),
    onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
    setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  }));
  await act(async () => { expect(await result.current.handleSendChat({ content: 'hello' })).toBe(false); });
  await act(async () => { expect(await result.current.handleSendChat({ content: 'hello' })).toBe(true); });
  const first = new Headers(headers[0]).get('Idempotency-Key');
  expect(first).toBeTruthy();
  expect(new Headers(headers[1]).get('Idempotency-Key')).toBe(first);
  unmount();
});

it.each(['task_run_continuation_unavailable', 'runtime_context_apply_failed', 'model_config_invalid', 'task_run_context_changed'])('allows explicit discard after %s without automatic redispatch', async (code) => {
  const { act, renderHook } = await import('@testing-library/react');
  const { useSessionTransport } = await import('../use-session-transport');
  vi.stubGlobal('EventSource', class { close() {} });
  const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const keys: (string | null)[] = [];
  const fetch = vi.fn(async (_url: string, options: RequestInit) => {
    keys.push(new Headers(options.headers).get('Idempotency-Key'));
    return { ok: false, json: async () => ({ error: { code } }), headers: new Headers() };
  });
  vi.stubGlobal('fetch', fetch);
  const { result, unmount } = renderHook(() => useSessionTransport({
    sessionHeader: 'X-Slavik-Session', selectedConversation: 'session', forceCanvasNext: false,
    consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(), onStatusMessage: vi.fn(),
    onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
    setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  }));
  await act(async () => { await result.current.handleSendChat({ content: 'same' }); });
  expect(localStorage.getItem('slavikai:pending-send:session')).not.toBeNull();
  await act(async () => { await result.current.handleSendChat({ content: 'same' }); });
  expect(keys[1]).toBe(keys[0]);
  expect(fetch).toHaveBeenCalledTimes(2);
  expect(localStorage.getItem('slavikai:pending-send:session')).toBeNull();
  expect((await prepareClientSend('session', JSON.stringify(['same']))).key).not.toBe(keys[0]);
  unmount();
  confirm.mockRestore();
});

it('retries the same regeneration target after losing the DELETE response', async () => {
  const { act, renderHook } = await import('@testing-library/react');
  const { useSessionTransport } = await import('../use-session-transport');
  vi.stubGlobal('EventSource', class { close() {} });
  const targets: (string | null)[] = [];
  let lost = true;
  vi.stubGlobal('fetch', vi.fn(async (_url: string, options: RequestInit) => {
    if (options.method === 'DELETE') {
      targets.push(new Headers(options.headers).get('If-Match'));
      if (lost) { lost = false; throw new Error('delete response lost'); }
    }
    return { ok: true, json: async () => ({ messages: [] }), headers: new Headers() };
  }));
  const { result, unmount } = renderHook(() => useSessionTransport({
    sessionHeader: 'X-Slavik-Session', selectedConversation: 'session', forceCanvasNext: false,
    consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(), onStatusMessage: vi.fn(),
    onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
    setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  }));
  const payload = { content: 'same', regenerateLast: true, regenerationTargetId: 'target-response' };
  await act(async () => { expect(await result.current.handleSendChat(payload)).toBe(false); });
  await act(async () => { expect(await result.current.handleSendChat(payload)).toBe(true); });
  expect(targets).toEqual(['target-response', 'target-response']);
  unmount();
});

it('fences changed transient modifiers after reload until explicit discard', async () => {
  const first = await prepareClientSend('session', JSON.stringify({ content: 'same', force_canvas: true, web_search: true }));
  vi.resetModules();
  const reloaded = await import('../client-send-request');
  await expect(reloaded.prepareClientSend('session', JSON.stringify({ content: 'same', force_canvas: false }))).rejects.toThrow('Предыдущий запрос');
  expect(JSON.parse(localStorage.getItem('slavikai:pending-send:session')!).key).toBe(first.key);
  reloaded.acknowledgeClientSend('session', first.key);
  expect((await reloaded.prepareClientSend('session', JSON.stringify({ content: 'same', force_canvas: false }))).key).not.toBe(first.key);
});

it('does not dispatch changed modifier payload after transport reload without discard', async () => {
  const { act, renderHook } = await import('@testing-library/react');
  const { useSessionTransport } = await import('../use-session-transport');
  vi.stubGlobal('EventSource', class { close() {} });
  const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false).mockReturnValueOnce(true);
  const fetch = vi.fn(async () => { throw new Error('response lost'); });
  vi.stubGlobal('fetch', fetch);
  const options = {
    sessionHeader: 'X-Slavik-Session', selectedConversation: 'session', forceCanvasNext: true,
    consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(), onStatusMessage: vi.fn(),
    onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
    setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  };
  const original = renderHook(() => useSessionTransport(options));
  await act(async () => { await original.result.current.handleSendChat({ content: 'same', webSearch: true }); });
  original.unmount();
  const pending = localStorage.getItem('slavikai:pending-send:session');
  const reloaded = renderHook(() => useSessionTransport({ ...options, forceCanvasNext: false }));
  await act(async () => { await reloaded.result.current.handleSendChat({ content: 'same' }); });
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(localStorage.getItem('slavikai:pending-send:session')).toBe(pending);
  await act(async () => { await reloaded.result.current.handleSendChat({ content: 'same' }); });
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(localStorage.getItem('slavikai:pending-send:session')).toBeNull();
  expect(reloaded.result.current.pendingUserMessage).toBeNull();
  reloaded.unmount();
  confirm.mockRestore();
});

it('bounded read-only refusal keeps identity and draft path without discard confirm or redispatch', async () => {
  const { act, renderHook } = await import('@testing-library/react');
  const { useSessionTransport } = await import('../use-session-transport');
  vi.stubGlobal('EventSource', class { close() {} });
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
  const onStatusMessage = vi.fn();
  const bodies: string[] = [];
  const keys: (string | null)[] = [];
  const fetch = vi.fn(async (_url: string, options: RequestInit) => {
    bodies.push(String(options.body));
    keys.push(new Headers(options.headers).get('Idempotency-Key'));
    return {
      ok: false,
      json: async () => ({ error: { code: 'bounded_deepseek_read_refused', message: 'Bounded read-only is unavailable for this route.' } }),
      headers: new Headers(),
    };
  });
  vi.stubGlobal('fetch', fetch);
  const { result, unmount } = renderHook(() => useSessionTransport({
    sessionHeader: 'X-Slavik-Session', selectedConversation: 'session', forceCanvasNext: false,
    consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(), onStatusMessage,
    onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
    setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  }));
  await act(async () => {
    expect(await result.current.handleSendChat({ content: 'inspect', boundedDeepSeekRead: true })).toBe(false);
  });
  expect(confirm).not.toHaveBeenCalled();
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(JSON.parse(bodies[0])).toMatchObject({ content: 'inspect', bounded_deepseek_read: true });
  expect(onStatusMessage).toHaveBeenCalledWith('Bounded read-only is unavailable for this route.');
  expect(localStorage.getItem('slavikai:pending-send:session')).not.toBeNull();
  // A manual repeat of the same bounded payload reuses the identity;
  // dropping the flag is a different fingerprint and must not dispatch.
  await act(async () => {
    expect(await result.current.handleSendChat({ content: 'inspect' })).toBe(false);
  });
  expect(fetch).toHaveBeenCalledTimes(1);
  unmount();
  confirm.mockRestore();
});

it('bounded send against changed pending identity: typed refusal, no confirm, key kept', async () => {
  const { act, renderHook } = await import('@testing-library/react');
  const { useSessionTransport } = await import('../use-session-transport');
  vi.stubGlobal('EventSource', class { close() {} });
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
  const fetch = vi.fn(async () => { throw new Error('response lost'); });
  vi.stubGlobal('fetch', fetch);
  const onStatusMessage = vi.fn();
  const { result, unmount } = renderHook(() => useSessionTransport({
    sessionHeader: 'X-Slavik-Session', selectedConversation: 'session', forceCanvasNext: false,
    consumeForceCanvasNext: vi.fn(), onSessionIdChange: vi.fn(), onStatusMessage,
    onStreamWarning: vi.fn(), onRuntimePayload: vi.fn(), onOpenStreamedArtifact: vi.fn(),
    setArtifactViewerArtifactId: vi.fn(), loadSessions: async () => [],
  }));
  // First (legacy) send leaves an unconfirmed pending identity.
  await act(async () => { expect(await result.current.handleSendChat({ content: 'first' })).toBe(false); });
  const pendingBefore = localStorage.getItem('slavikai:pending-send:session');
  expect(pendingBefore).not.toBeNull();
  fetch.mockClear();
  // Changed payload with bounded flag conflicts with that identity.
  await act(async () => {
    expect(await result.current.handleSendChat({ content: 'changed', boundedDeepSeekRead: true })).toBe(false);
  });
  expect(confirm).not.toHaveBeenCalled();
  expect(fetch).not.toHaveBeenCalled();
  expect(localStorage.getItem('slavikai:pending-send:session')).toBe(pendingBefore);
  expect(onStatusMessage).toHaveBeenCalledWith(expect.stringContaining('Bounded read-only was not sent'));
  unmount();
});
