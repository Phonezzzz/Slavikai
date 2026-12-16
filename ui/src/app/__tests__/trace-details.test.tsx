import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MessageRenderer } from '../../features/messages/message-renderer';
import { afterEach, expect, it, vi } from 'vitest';
import { ToolBlock } from '../../features/messages/blocks/tool-block';
import { VerifierBlock } from '../../features/messages/blocks/verifier-block';
import { buildMessageBlocks } from '../../features/messages/block-factory';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.useRealTimers(); });

it('keeps ordinary replies free of tool activity even with a trace id', () => {
  const blocks = buildMessageBlocks('chat', {
    kind: 'message',
    message: { id: 'm', messageId: 'm', role: 'assistant', content: 'Hello' },
    meta: { messageId: 'm', lane: 'chat', traceId: 't', isFinal: true, mwvReport: null },
  });
  expect(blocks.map(block => block.kind)).toEqual(['text']);
});

const props = { traceId: 't', summary: 'Test', open: true, onToggle: () => {} };

it('finishes loading and keeps errors visible until the next attempt', async () => {
  const request = vi.fn().mockRejectedValue(new Error('private'));
  vi.stubGlobal('fetch', request);
  const view = render(<ToolBlock {...props} report={null} />);
  await screen.findByText(/Details unavailable/);
  expect(request).toHaveBeenCalledTimes(2);
  view.rerender(<ToolBlock {...props} open={false} report={null} />);
  request.mockImplementation(async () => new Response('{}'));
  view.rerender(<ToolBlock {...props} report={null} />);
  await screen.findByText('No details.');
});

it('cancels the previous trace and completes verifier diagnostics', async () => {
  const request = vi.fn().mockImplementation(async () => new Response('{}'));
  vi.stubGlobal('fetch', request);
  const view = render(<VerifierBlock {...props} verifier={null} />);
  view.rerender(<VerifierBlock {...props} traceId="other" verifier={null} />);
  expect(request.mock.calls[0][1].signal.aborted).toBe(true);
  await screen.findByText('No details.');
});

it('stops waiting for an unresponsive trace', async () => {
  vi.useFakeTimers();
  const request = vi.fn(() => new Promise<Response>(() => {}));
  vi.stubGlobal('fetch', request);
  render(<ToolBlock {...props} report={null} />);
  act(() => vi.advanceTimersByTime(15000));
  expect(screen.getByText(/Details timed out/)).toBeTruthy();
  expect(screen.queryByText(/Loading trace/)).toBeNull();
});

it('shows actual activity without offering a broken details button', () => {
  const request = vi.fn();
  vi.stubGlobal('fetch', request);
  render(<ToolBlock {...props} traceId="" report={null}
    activity={{ callId: 'a', toolName: 'Read file', status: 'running', summary: null }} />);
  expect(screen.getByText('Read file')).toBeTruthy();
  expect(screen.queryByRole('button')).toBeNull();
  expect(request).not.toHaveBeenCalled();
});

it.each([0, 1])('cancels the sibling when request %i fails', async failed => {
  const signals: AbortSignal[] = [];
  vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => {
    signals.push(init.signal!);
    return signals.length - 1 === failed
      ? Promise.reject(new Error('private'))
      : new Promise<Response>(() => {});
  }));
  render(<ToolBlock {...props} report={null} />);
  await screen.findByText(/Details unavailable/);
  expect(signals).toHaveLength(2);
  expect(signals[1 - failed].aborted).toBe(true);
  expect(screen.queryByText(/private/)).toBeNull();
});

it('opens saved trace calls on demand without claiming tool use in history', async () => {
  const traceId = 'saved';
  const request = vi.fn(async (url: string) => new Response(JSON.stringify(
    url.includes('/tool-calls/') ? { tool_calls: [{ tool_name: 'read_file' }] } : { events: [] },
  )));
  vi.stubGlobal('fetch', request);
  render(<MessageRenderer context="chat" message={{
    kind: 'message',
    message: { id: 'm', messageId: 'm', role: 'assistant', content: 'Done' },
    meta: { messageId: 'm', lane: 'chat', traceId, isFinal: true, mwvReport: null },
  }} />);
  expect(screen.queryByText('Execution')).toBeNull();
  expect(request).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Response details' }));
  await screen.findByText('read_file');
  expect(request.mock.calls.map(([url]) => url)).toContain(`/ui/api/tool-calls/${traceId}`);
});
