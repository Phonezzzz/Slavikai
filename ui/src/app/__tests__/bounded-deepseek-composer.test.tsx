import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';

import { Canvas, type CanvasSendPayload } from '../components/canvas';

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(cleanup);

const restricted = { policyLabel: 'Sandbox', yoloActive: false, safeMode: true };

const renderCanvas = (overrides: Record<string, unknown> = {}) => {
  const onSendMessage = vi.fn(async (_payload: CanvasSendPayload) => true);
  const props = {
    sessionId: 'C',
    messages: [],
    modelProvider: 'deepseek',
    modelName: 'deepseek-flash',
    runtimeMode: 'auto' as const,
    sessionSecuritySummary: restricted,
    onSendMessage,
    ...overrides,
  };
  const view = render(<Canvas {...props} />);
  return { onSendMessage, view, props };
};

const openActionsAndEnable = () => {
  fireEvent.click(screen.getByRole('button', { name: 'Actions' }));
  fireEvent.click(screen.getByRole('button', { name: /Bounded read-only/ }));
};

it('offers bounded read-only only for deepseek-flash Agent Restricted and sends the per-send flag', async () => {
  const { onSendMessage } = renderCanvas();
  openActionsAndEnable();
  expect(screen.getByText(/Read-only · up to 4 API requests/)).toBeTruthy();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: 'inspect' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(onSendMessage).toHaveBeenCalledTimes(1));
  expect(onSendMessage.mock.calls[0][0]).toMatchObject({
    content: 'inspect', boundedDeepSeekRead: true,
  });
  expect(onSendMessage.mock.calls[0]?.[0].webSearch).toBeUndefined();
  // Per-send: the chip is gone after dispatch.
  await waitFor(() => expect(screen.queryByText(/Read-only · up to 4 API requests/)).toBeNull());
});

it.each([
  ['other model', { modelName: 'deepseek-chat' }],
  ['other provider', { modelProvider: 'openrouter' }],
  ['discuss mode', { runtimeMode: 'ask' }],
  ['unrestricted profile', { sessionSecuritySummary: { policyLabel: 'YOLO', yoloActive: true, safeMode: false } }],
  ['project profile', { sessionSecuritySummary: { policyLabel: 'Index', yoloActive: false, safeMode: true } }],
])('does not offer bounded read-only for %s', (_label, overrides) => {
  renderCanvas(overrides);
  fireEvent.click(screen.getByRole('button', { name: 'Actions' }));
  expect(screen.queryByRole('button', { name: /Bounded read-only/ })).toBeNull();
});

it('resets the flag when the model changes', async () => {
  const { view, props, onSendMessage } = renderCanvas();
  openActionsAndEnable();
  expect(screen.getByText(/Read-only · up to 4 API requests/)).toBeTruthy();
  view.rerender(<Canvas {...props} modelName="deepseek-chat" />);
  expect(screen.queryByText(/Read-only · up to 4 API requests/)).toBeNull();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: 'plain' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(onSendMessage).toHaveBeenCalledTimes(1));
  expect(onSendMessage.mock.calls[0]?.[0].boundedDeepSeekRead).toBeUndefined();
});

it('refuses to combine bounded read-only with Canvas and keeps the draft', async () => {
  const { onSendMessage } = renderCanvas({ forceCanvasNext: true });
  openActionsAndEnable();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: 'inspect' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(await screen.findByRole('alert')).toBeTruthy();
  expect(onSendMessage).not.toHaveBeenCalled();
  expect((screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement).value).toBe('inspect');
});

it('restores draft and flag when the send is refused', async () => {
  const onSendMessage = vi.fn(async (_payload: CanvasSendPayload) => false);
  renderCanvas({ onSendMessage });
  openActionsAndEnable();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: 'inspect' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(onSendMessage).toHaveBeenCalledTimes(1));
  await waitFor(() =>
    expect((screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement).value).toBe('inspect'));
  expect(screen.getByText(/Read-only · up to 4 API requests/)).toBeTruthy();
});

it('normal composer send carries no bounded flag', async () => {
  const { onSendMessage } = renderCanvas();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: 'hello' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(onSendMessage).toHaveBeenCalledTimes(1));
  expect(onSendMessage.mock.calls[0]?.[0].boundedDeepSeekRead).toBeUndefined();
});

it.each([
  ['A to B', ['deepseek-chat']],
  ['A to B to A', ['deepseek-chat', 'deepseek-flash']],
])('does not restore bounded after deferred refusal when context moved %s', async (_label, models) => {
  let resolveSend: (value: boolean) => void = () => {};
  const onSendMessage = vi.fn((_payload: CanvasSendPayload) =>
    new Promise<boolean>((resolve) => { resolveSend = resolve; }));
  const { view, props } = renderCanvas({ onSendMessage });
  openActionsAndEnable();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: 'inspect' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(onSendMessage).toHaveBeenCalledTimes(1));
  for (const modelName of models) {
    view.rerender(<Canvas {...props} modelName={modelName} />);
  }
  resolveSend(false);
  await waitFor(() =>
    expect((screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement).value).toBe('inspect'));
  expect(screen.queryByText(/Read-only · up to 4 API requests/)).toBeNull();
});

it('refuses a slash command locally while bounded is selected, legacy slash unchanged', async () => {
  const { onSendMessage } = renderCanvas();
  openActionsAndEnable();
  fireEvent.change(screen.getByPlaceholderText('Ask anything'), { target: { value: '/help' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(await screen.findByRole('alert')).toBeTruthy();
  expect(onSendMessage).not.toHaveBeenCalled();
  expect((screen.getByPlaceholderText('Ask anything') as HTMLTextAreaElement).value).toBe('/help');
  // Turn bounded off: the same slash command takes the ordinary path.
  fireEvent.click(screen.getByRole('button', { name: 'Actions' }));
  fireEvent.click(screen.getAllByRole('button', { name: /Bounded read-only/ })[screen.getAllByRole('button', { name: /Bounded read-only/ }).length - 1]);
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  await waitFor(() => expect(onSendMessage).toHaveBeenCalledTimes(1));
  expect(onSendMessage.mock.calls[0]?.[0]).toMatchObject({ content: '/help' });
  expect(onSendMessage.mock.calls[0]?.[0].boundedDeepSeekRead).toBeUndefined();
});
