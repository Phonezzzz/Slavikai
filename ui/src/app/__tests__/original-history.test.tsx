import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { Canvas } from '../components/canvas';

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

function page(session_id: string, lane: string, contents: string[], next_cursor: string | null = null) {
  return new Response(JSON.stringify({ session_id, lane, messages: contents.map((content, i) => ({
    message_id: `m${i}`, lane, role: 'user', content, created_at: '2026-12-31T12:00:00Z', attachments: [],
  })), next_cursor }), { status: 200 });
}
const encodedFixtureId = 'A%2FB';
const plainFixtureId = 'A';

function open() { fireEvent.click(screen.getByRole('button', { name: 'Original history' })); }
function dialog() { return within(screen.getByRole('dialog', { name: 'Original history' })); }

it('only loads explicitly, preserves ordered text and the live conversation, then uses the opaque cursor', async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(page('A/B', 'chat', ['<b>literal</b>', 'second original'], 'opaque.cursor'))
    .mockResolvedValueOnce(page('A/B', 'chat', ['third original']));
  vi.stubGlobal('fetch', fetcher);
  render(<Canvas sessionId="A/B" messages={[{ id: 'live', messageId: 'live', role: 'user', content: 'live message' }]} />);
  expect(fetcher).not.toHaveBeenCalled();
  open();
  const original = await dialog().findByText('<b>literal</b>');
  expect(original.querySelector('b')).toBeNull();
  expect(original.compareDocumentPosition(dialog().getByText('second original')) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(fetcher.mock.calls[0][0]).toBe(`/ui/api/sessions/${encodedFixtureId}/history/originals?lane=chat&limit=50`);
  expect(fetcher.mock.calls[0][1].cache).toBe('no-store');
  fireEvent.click(dialog().getByRole('button', { name: 'Next page' }));
  await dialog().findByText('third original');
  expect(fetcher.mock.calls[1][0]).toBe(`/ui/api/sessions/${encodedFixtureId}/history/originals?lane=chat&limit=50&cursor=opaque.cursor`);
  expect(dialog().queryByText('<b>literal</b>')).toBeNull();
  expect(dialog().queryByRole('button', { name: 'Next page' })).toBeNull();
  fireEvent.click(dialog().getByRole('button', { name: 'Close original history' }));
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(screen.getByText('live message')).toBeTruthy();
  expect(screen.queryByText('third original')).toBeNull();
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it('selects workspace independently and restarts explicitly after a stale continuation', async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(page('A', 'chat', ['chat original']))
    .mockResolvedValueOnce(page('A', 'workspace', ['workspace original'], 'opaque'))
    .mockResolvedValueOnce(new Response('{}', { status: 409 }))
    .mockResolvedValueOnce(page('A', 'workspace', ['current original']));
  vi.stubGlobal('fetch', fetcher);
  render(<Canvas sessionId="A" />);
  open();
  await dialog().findByText('chat original');
  fireEvent.click(dialog().getByRole('button', { name: 'Workspace' }));
  await dialog().findByText('workspace original');
  expect(dialog().queryByText('chat original')).toBeNull();
  expect(fetcher.mock.calls[1][0]).toBe(`/ui/api/sessions/${plainFixtureId}/history/originals?lane=workspace&limit=50`);
  fireEvent.click(dialog().getByRole('button', { name: 'Next page' }));
  expect((await dialog().findByRole('alert')).textContent).toContain('409');
  expect(dialog().queryByText('workspace original')).toBeNull();
  expect(fetcher).toHaveBeenCalledTimes(3);
  fireEvent.click(dialog().getByRole('button', { name: 'Refresh history' }));
  await dialog().findByText('current original');
  expect(fetcher.mock.calls[3][0]).toBe(`/ui/api/sessions/${plainFixtureId}/history/originals?lane=workspace&limit=50`);
});

it.each([401, 404, 413])('reports HTTP %s without masking it as empty history', async (status) => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}', { status })));
  render(<Canvas sessionId="A" />);
  open();
  expect((await dialog().findByRole('alert')).textContent).toContain(String(status));
  expect(dialog().queryByText('No saved messages')).toBeNull();
});

it('cancels and ignores late responses on session switch and close; never loads an unselected session', async () => {
  let finish!: (response: Response) => void;
  const fetcher = vi.fn().mockImplementationOnce(() => new Promise<Response>(resolve => { finish = resolve; }))
    .mockResolvedValueOnce(page('B', 'chat', ['B original']));
  vi.stubGlobal('fetch', fetcher);
  const tree = render(<Canvas sessionId={null} />);
  expect(screen.queryByRole('button', { name: 'Original history' })).toBeNull();
  tree.rerender(<Canvas sessionId="A" />);
  open();
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1));
  const firstSignal = fetcher.mock.calls[0][1].signal as AbortSignal;
  tree.rerender(<Canvas sessionId="B" />);
  expect(firstSignal.aborted).toBe(true);
  expect(screen.queryByRole('dialog')).toBeNull();
  await act(async () => { finish(page('A', 'chat', ['wrong session original'])); });
  open();
  await dialog().findByText('B original');
  expect(dialog().queryByText('wrong session original')).toBeNull();
  fireEvent.click(dialog().getByRole('button', { name: 'Close original history' }));
  expect((fetcher.mock.calls[1][1].signal as AbortSignal).aborted).toBe(true);
  expect(fetcher).toHaveBeenCalledTimes(2);
});

it('aborts in-flight lane and dialog reads and ignores returned data even when fetch ignores abort', async () => {
  const completions: Array<(response: Response) => void> = [];
  const fetcher = vi.fn().mockImplementation(() => new Promise<Response>(resolve => { completions.push(resolve); }));
  vi.stubGlobal('fetch', fetcher);
  render(<Canvas sessionId="A" />);
  open();
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1));
  fireEvent.click(dialog().getByRole('button', { name: 'Workspace' }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2));
  expect(fetcher.mock.calls[0][1].signal.aborted).toBe(true);
  await act(async () => { completions[0](page('A', 'chat', ['late chat'])); });
  expect(dialog().queryByText('late chat')).toBeNull();
  fireEvent.keyDown(window, { key: 'Escape' });
  expect(fetcher.mock.calls[1][1].signal.aborted).toBe(true);
  expect(screen.queryByRole('dialog')).toBeNull();
  open();
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(3));
  await act(async () => { completions[1](page('A', 'workspace', ['late workspace'])); });
  expect(dialog().queryByText('late workspace')).toBeNull();
  await act(async () => { completions[2](page('A', 'chat', ['reopened chat'])); });
  expect(dialog().getByText('reopened chat')).toBeTruthy();
});

it('rejects a mismatched response instead of rendering another session or lane', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(page('B', 'chat', ['other session'])));
  render(<Canvas sessionId="A" />);
  open();
  await dialog().findByRole('alert');
  expect(dialog().queryByText('other session')).toBeNull();
});

it('accepts a bounded long opaque revision cursor and rejects a value above the server cap', async () => {
  const opaque = 'x'.repeat(240);
  const fetcher = vi.fn().mockResolvedValueOnce(page('A', 'chat', ['first'], opaque))
    .mockResolvedValueOnce(page('A', 'chat', ['invalid continuation page'], 'x'.repeat(241)));
  vi.stubGlobal('fetch', fetcher);
  render(<Canvas sessionId="A" />);
  open();
  await dialog().findByText('first');
  fireEvent.click(dialog().getByRole('button', { name: 'Next page' }));
  await dialog().findByRole('alert');
  expect(fetcher.mock.calls[1][0]).toBe(`/ui/api/sessions/${plainFixtureId}/history/originals?lane=chat&limit=50&cursor=` + opaque);
  expect(dialog().queryByText('invalid continuation page')).toBeNull();
  expect(dialog().queryByRole('button', { name: 'Next page' })).toBeNull();
});
