import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';

import { Canvas } from '../components/canvas';

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn();
});
afterEach(cleanup);

// Stop vs Send reads the transport's derived generation fact, not
// this tab's local sending flag (Codex P2 on #375): a tab that only
// restored the generation shows Stop, never Send.
const renderCanvas = (props: {
  generationActive: boolean;
  generationCancelling: boolean;
  canCancelGeneration: boolean;
}) => {
  const onSendMessage = vi.fn(async () => true);
  const onCancelSend = vi.fn(async () => true);
  render(
    <Canvas
      sessionId="C"
      messages={[]}
      {...props}
      onSendMessage={onSendMessage}
      onCancelSend={onCancelSend}
    />,
  );
  return { onSendMessage, onCancelSend };
};

it('shows Send and an enabled composer when no generation is active', () => {
  const { onSendMessage, onCancelSend } = renderCanvas({
    generationActive: false, generationCancelling: false,
    canCancelGeneration: false,
  });
  expect(screen.queryByRole('button', { name: 'Stop generation' })).toBeNull();
  const composer = screen.getByPlaceholderText(
    'Type your message... (Shift+Enter for new line)',
  ) as HTMLTextAreaElement;
  expect(composer.disabled).toBe(false);
  fireEvent.change(composer, { target: { value: 'hello' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(onSendMessage).toHaveBeenCalledTimes(1);
  expect(onCancelSend).not.toHaveBeenCalled();
});

it('shows Stop instead of Send for a restored generation and cancels on click', () => {
  const { onSendMessage, onCancelSend } = renderCanvas({
    generationActive: true, generationCancelling: false,
    canCancelGeneration: true,
  });
  expect(screen.queryByRole('button', { name: 'Send' })).toBeNull();
  const composer = screen.getByPlaceholderText(
    'Type your message... (Shift+Enter for new line)',
  ) as HTMLTextAreaElement;
  expect(composer.disabled).toBe(true);
  const stop = screen.getByRole('button', {
    name: 'Stop generation',
  }) as HTMLButtonElement;
  expect(stop.disabled).toBe(false);
  fireEvent.click(stop);
  expect(onCancelSend).toHaveBeenCalledTimes(1);
  expect(onSendMessage).not.toHaveBeenCalled();
});

it('server-cancelling generation shows a retryable stopping state', () => {
  const { onCancelSend } = renderCanvas({
    generationActive: true, generationCancelling: true,
    canCancelGeneration: true,
  });
  const retry = screen.getByRole('button', {
    name: 'Retry stop generation',
  }) as HTMLButtonElement;
  expect(retry.disabled).toBe(false);
  fireEvent.click(retry);
  expect(onCancelSend).toHaveBeenCalledTimes(1);
});

it('local cancel in flight shows stopping disabled', () => {
  const { onCancelSend } = renderCanvas({
    generationActive: true, generationCancelling: true,
    canCancelGeneration: false,
  });
  const stopping = screen.getByRole('button', {
    name: 'Stopping generation',
  }) as HTMLButtonElement;
  expect(stopping.disabled).toBe(true);
  fireEvent.click(stopping);
  expect(onCancelSend).not.toHaveBeenCalled();
});

it('does not duplicate the thinking status when the composer owns generation feedback', () => {
  render(<Canvas sessionId="C" generationActive composerControls={<span role="status">SlavikAI is thinking…</span>} />);
  expect(screen.getAllByText('SlavikAI is thinking…')).toHaveLength(1);
  expect(screen.getByRole('status').textContent).toBe('SlavikAI is thinking…');
});
