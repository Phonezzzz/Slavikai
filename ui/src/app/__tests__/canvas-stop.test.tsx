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
    'Ask anything',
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
    'Ask anything',
  ) as HTMLTextAreaElement;
  expect(composer.disabled).toBe(false);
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

it('shows textual feed status without a duplicate avatar before the first token', () => {
  render(
    <Canvas
      sessionId="C"
      generationActive
      avatarState="thinking"
      messages={[{ id: 'u1', messageId: 'u1', role: 'user', content: 'hi' }]}
      composerControls={<span>Model picker</span>}
    />,
  );
  const placeholder = screen.getByTestId('slavik-generation-placeholder');
  expect(placeholder.querySelector('[data-testid="slavik-avatar"]')).toBeNull();
  expect(placeholder.textContent).toContain('Thinking…');
  // The sidebar owns the single live status; the placeholder is not one.
  expect(screen.queryByRole('status')).toBeNull();
});

it('streaming assistant text has no duplicate avatar', () => {
  const streaming = { id: 'a1', messageId: 'a1', role: 'assistant' as const, content: 'Partial answer', transient: true };
  const { container } = render(
    <Canvas sessionId="C" generationActive avatarState="thinking" messages={[]} streamingAssistantMessage={streaming} />,
  );
  expect(screen.queryByTestId('slavik-generation-placeholder')).toBeNull();
  expect(screen.queryByTestId('slavik-avatar')).toBeNull();
  expect(container.querySelector('video')).toBeNull();
  expect(screen.getByText('Partial answer')).toBeTruthy();
});

it('completed assistant messages have neither avatars nor video', () => {
  const { container } = render(
    <Canvas
      sessionId="C"
      messages={[
        { id: 'a1', messageId: 'a1', role: 'assistant', content: 'First' },
        { id: 'a2', messageId: 'a2', role: 'assistant', content: 'Second', attachments: [{name:'report.txt',mime:'text/plain',content:'synthetic'}] },
      ]}
    />,
  );
  expect(screen.queryByTestId('slavik-avatar')).toBeNull();
  expect(screen.getByText('First')).toBeTruthy();
  expect(screen.getByText('Second')).toBeTruthy();
  expect(screen.getByText('report.txt')).toBeTruthy();
  expect(screen.getAllByRole('button',{name:'Listen'})).toHaveLength(2);
  expect(screen.getAllByRole('button',{name:'Copy'})).toHaveLength(2);
  expect(container.querySelector('video')).toBeNull();
});


it('empty chat does not duplicate the sidebar avatar', () => {
  render(<Canvas sessionId="C" messages={[]} />);
  expect(screen.queryByTestId('slavik-avatar')).toBeNull();
});

it('keeps the truthful status accessible in the mobile header while navigation is closed', () => {
  const open = vi.fn();
  const {rerender} = render(<Canvas sessionId="C" messages={[]} avatarState="waiting" onOpenMobileSidebar={open} />);
  const status = screen.getByRole('status');
  expect(status.textContent).toBe('Waiting for approval');
  expect(status.className).toContain('md:hidden');
  fireEvent.click(screen.getByRole('button',{name:'Open navigation'}));
  expect(open).toHaveBeenCalledOnce();
  rerender(<Canvas sessionId="C" messages={[]} avatarState="stopping" onOpenMobileSidebar={open} />);
  expect(screen.getByRole('status').textContent).toBe('Stopping…');
  rerender(<Canvas sessionId="C" messages={[]} avatarState="stopping" onOpenMobileSidebar={open} mobileSidebarOpen />);
  expect(screen.queryByRole('status')).toBeNull();
});
