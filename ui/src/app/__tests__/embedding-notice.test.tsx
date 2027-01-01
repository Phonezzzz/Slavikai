import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { Settings } from '../components/Settings';
import AppSource from '../App.tsx?raw';

const statusUrl = '/ui/api/embeddings/status';
const downloadUrl = '/ui/api/embeddings/download';
const json = (payload: unknown, status = 200) => new Response(JSON.stringify(payload), { status });
const settings = (provider: 'local' | 'openai' = 'local', local = 'local-model') => ({ settings: {
  can_manage_installation: true, preferences_subject: 'owner', preferences_etag: 'etag',
  memory: { inbox_max_items: 100, inbox_ttl_days: 30, inbox_writes_per_minute: 10,
    embeddings: { provider, local_model: local, openai_model: 'remote-model' } },
} });
const status = (overrides: Record<string, unknown> = {}) => ({ provider: 'local', model: 'local-model', state: 'ready', runtime_ready: false, can_download: false, can_activate: true, ...overrides });
const memory = async () => fireEvent.click(await screen.findByRole('button', { name: 'Memory' }));
const region = () => screen.findByRole('region', { name: 'Semantic search availability' });
const setup = (provider: 'local' | 'openai', value: unknown) => {
  const fetcher = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url === '/ui/api/settings') return json(settings(provider));
    if (url === statusUrl) return json(value);
    if (url === downloadUrl) return json({ state: 'ready', model: 'local-model' });
    throw new Error(url);
  });
  vi.stubGlobal('fetch', fetcher);
  return fetcher;
};
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

// The historical contract evidence path is retained: diagnostics now live in Settings → Memory,
// not in the ordinary chat shell.
it('does not mount or fetch embedding diagnostics in the ordinary chat shell', () => {
  expect(AppSource).not.toContain('<EmbeddingNotice');
  expect(AppSource).not.toContain('/ui/api/embeddings/status');
});
it('keeps embedding diagnostics out of Settings until Memory is deliberately opened', async () => {
  const fetcher = setup('local', status({ state: 'package_missing', can_download: true }));
  render(<Settings isOpen onClose={() => undefined} />);
  await screen.findByRole('button', { name: 'Memory' });
  expect(screen.queryByRole('region', { name: 'Semantic search availability' })).toBeNull();
  expect(fetcher.mock.calls.filter(([url]) => url === downloadUrl)).toHaveLength(0);
  await memory();
  const view = await region();
  expect(await within(view).findByRole('button', { name: 'Install and download' })).toBeTruthy();
  expect(fetcher.mock.calls.filter(([url]) => url === downloadUrl)).toHaveLength(0);
});
it('shows saved OpenAI and its remote model without misreading the local package status as remote failure', async () => {
  const fetcher = setup('openai', status({ provider: 'openai', state: 'package_missing', can_activate: false }));
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  const view = await region();
  expect(within(view).getByText(/OpenAI.*remote-model/)).toBeTruthy();
  expect(within(view).getByText(/Remote availability has not been checked/)).toBeTruthy();
  expect(within(view).queryByText(/library is missing/)).toBeNull();
  expect(within(view).queryByRole('button', { name: 'Recheck semantic search' })).toBeNull();
  expect(screen.queryByRole('button', { name: /install and download|activate local model/i })).toBeNull();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});
it('distinguishes local model files from active runtime and requests activation only on explicit click', async () => {
  const fetcher = setup('local', status());
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  const view = await region();
  expect(within(view).getByText(/Local.*local-model/)).toBeTruthy();
  expect(within(view).getByText(/has not been activated/)).toBeTruthy();
  expect(within(view).getByText(/Chat remains available/)).toBeTruthy();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
  fireEvent.click(within(view).getByRole('button', { name: 'Activate local model' }));
  await vi.waitFor(() => expect(fetcher.mock.calls.filter(([url]) => url === downloadUrl)).toHaveLength(1));
  expect(JSON.parse(String(fetcher.mock.calls.find(([url]) => url === downloadUrl)?.[1]?.body))).toEqual({ confirm: true, model: 'local-model' });
});
it('does not display stale model readiness or allow download for an unsaved provider/model draft', async () => {
  const fetcher = setup('local', status({ model: 'stale-model', state: 'missing', can_download: true, can_activate: false }));
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  const view = await region();
  expect(within(view).getByText(/Status does not match the saved embedding configuration/)).toBeTruthy();
  expect(within(view).queryByRole('button', { name: 'Download model' })).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'OpenAI' }));
  expect(within(view).getByText(/Local.*local-model/)).toBeTruthy();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});
it('aborts old status when a new saved provider is refreshed and never promotes it to remote readiness', async () => {
  let provider: 'openai' | 'local' = 'local';
  let resolve!: (value: Response) => void;
  let first = true;
  const old = new Promise<Response>(done => { resolve = done; });
  const fetcher = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url === '/ui/api/settings') return json(settings(provider));
    if (url === statusUrl) {
      if (first) { first = false; return old; }
      return json(status({ provider: 'openai', state: 'package_missing', can_activate: false }));
    }
    throw new Error(url);
  });
  vi.stubGlobal('fetch', fetcher);
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  provider = 'openai';
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  await screen.findByText(/Remote availability has not been checked/);
  await act(async () => { resolve(json(status({ runtime_ready: true }))); });
  const view = await region();
  expect(within(view).getByText(/OpenAI.*remote-model/)).toBeTruthy();
  expect(within(view).queryByText(/Semantic search is ready/)).toBeNull();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});

it.each([
  status({ state: 'missing', can_download: false, can_activate: false }),
  status({ state: 'package_missing', can_download: undefined, can_activate: false }),
  status({ state: 'ready', runtime_ready: undefined, can_activate: true }),
  status({ state: 'unexpected', can_download: true }),
])('fails closed when setup is unavailable or status is malformed', async value => {
  const fetcher = setup('local', value);
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  const view = await region();
  await vi.waitFor(() => expect(within(view).queryByText('checking')).toBeNull());
  expect(within(view).queryByRole('button', { name: /download|activate|retry model/i })).toBeNull();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});
it('even forged setup flags never offer installation to a member', async () => {
  const fetcher = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url === '/ui/api/settings') return json({ settings: { ...settings().settings, can_manage_installation: false } });
    if (url === statusUrl) return json(status({ state: 'package_missing', can_download: true, can_activate: false }));
    throw new Error(url);
  });
  vi.stubGlobal('fetch', fetcher);
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  const view = await region();
  await within(view).findByText(/library is missing/);
  expect(within(view).queryByRole('button', { name: 'Install and download' })).toBeNull();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});
it('requires explicit owner click for missing library installation and Recheck is only a status read', async () => {
  const fetcher = setup('local', status({ state: 'package_missing', can_download: true, can_activate: false }));
  render(<Settings isOpen onClose={() => undefined} />);
  await memory();
  const view = await region();
  await within(view).findByRole('button', { name: 'Install and download' });
  fireEvent.click(within(view).getByRole('button', { name: 'Recheck semantic search' }));
  await within(view).findByRole('button', { name: 'Install and download' });
  expect(fetcher.mock.calls.filter(([url]) => url === downloadUrl)).toHaveLength(0);
  fireEvent.click(within(view).getByRole('button', { name: 'Install and download' }));
  await vi.waitFor(() => expect(fetcher.mock.calls.filter(([url]) => url === downloadUrl)).toHaveLength(1));
});
