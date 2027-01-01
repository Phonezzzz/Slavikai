import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { Canvas } from '../components/canvas';
import { SessionControlShell } from '../components/session-control-shell';
import { useSessionOverlays } from '../use-session-overlays';
import { DEFAULT_SESSION_SECURITY_SUMMARY, parseSessionSecuritySummary } from '../session-security';

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const payload = (profile = 'sandbox') => ({ session_id: 'chat', security_revision: 'a'.repeat(32), policy: { profile },
  tools_state: { fs: true, shell: false, web: false, project: false, img: false, tts: false, stt: false, safe_mode: profile !== 'yolo' } });

it('keeps the existing management drawer closed until the compact composer access control is clicked', async () => {
  const fetcher = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(payload())));
  vi.stubGlobal('fetch', fetcher);
  const send = vi.fn(async () => true);
  function Harness() {
    const overlays = useSessionOverlays({ activeView: 'chat' });
    return <><Canvas sessionId="chat" modelProvider="local" messages={[]} onSendMessage={send}
      sessionSecuritySummary={parseSessionSecuritySummary(payload())} sessionDrawerOpen={overlays.sessionDrawerOpen}
      onOpenSessionDrawer={() => overlays.setSessionDrawerOpen(true)} />
      <SessionControlShell sessionId="chat" sessionHeader="X-Test" isOpen={overlays.sessionDrawerOpen}
        onClose={() => overlays.setSessionDrawerOpen(false)} mode="ask" modelLabel="Demo" selectedModelValue="local::Demo" />
    </>;
  }
  render(<Harness />);
  const composer = screen.getByTestId('chat-composer-card');
  const access = within(composer).getByRole('button', { name: 'Chat access: Restricted' });
  expect(screen.getAllByRole('button', { name: /^Chat access/ })).toHaveLength(1);
  expect(access.getAttribute('aria-expanded')).toBe('false');
  expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull();
  expect(fetcher).not.toHaveBeenCalled();
  const input = screen.getByPlaceholderText('Ask anything');
  fireEvent.change(input, { target: { value: 'keep draft' } });
  fireEvent.click(access);
  const drawer = await screen.findByRole('dialog', { name: 'Session controls' });
  await within(drawer).findByText('Session controls ready.');
  expect(within(drawer).getByRole('button', { name: 'Save session controls' })).toBeTruthy();
  expect(within(drawer).getByText('Text to speech')).toBeTruthy();
  expect(within(drawer).getByText('Speech to text')).toBeTruthy();
  expect(access.getAttribute('aria-expanded')).toBe('true');
  expect(fetcher.mock.calls.every(([, init]) => init?.method !== 'POST')).toBe(true);
  fireEvent.click(within(drawer).getByRole('button', { name: 'Close session controls' }));
  await vi.waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull());
  expect((input as HTMLTextAreaElement).value).toBe('keep draft');
  expect(send).not.toHaveBeenCalled();
});

it.each([
  ['sandbox', 'Restricted'], ['index', 'Project access'], ['yolo', 'Unrestricted (dangerous)'],
])('shows the server-read %s profile, not a local execution or approval promise', (profile, label) => {
  const open = vi.fn();
  render(<Canvas sessionId="chat" sessionSecuritySummary={parseSessionSecuritySummary(payload(profile))}
    onOpenSessionDrawer={open} />);
  fireEvent.click(screen.getByRole('button', { name: `Chat access: ${label}` }));
  expect(open).toHaveBeenCalledTimes(1);
  expect(screen.queryByText('Full access')).toBeNull();
});

it('does not present a default as active when the session security read is unavailable', () => {
  const open = vi.fn();
  const view = render(<Canvas sessionId="chat" sessionSecuritySummary={DEFAULT_SESSION_SECURITY_SUMMARY} onOpenSessionDrawer={open} />);
  const unknown = screen.getByRole('button', { name: 'Chat access: status unavailable' });
  expect((unknown as HTMLButtonElement).disabled).toBe(false);
  expect(screen.queryByText('Restricted')).toBeNull();
  view.rerender(<Canvas sessionId={null} sessionSecuritySummary={parseSessionSecuritySummary(payload('yolo'))} onOpenSessionDrawer={open} />);
  const unbound = screen.getByRole('button', { name: 'Chat access: status unavailable' });
  expect((unbound as HTMLButtonElement).disabled).toBe(true);
  expect(screen.queryByText('Unrestricted (dangerous)')).toBeNull();
  fireEvent.click(unbound);
  expect(open).not.toHaveBeenCalled();
});
