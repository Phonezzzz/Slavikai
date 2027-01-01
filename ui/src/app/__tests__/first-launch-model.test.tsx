import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { useState } from 'react';
import { Canvas } from '../components/canvas';
import { SessionModelPicker } from '../components/session-model-picker';
import type { ProviderModels } from '../types';

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
afterEach(cleanup);

it('on a fresh profile opens the existing model picker on Send, keeps the draft, and only sends on a later explicit action', async () => {
  const send = vi.fn(async () => true);
  const select = vi.fn();
  const catalog: ProviderModels[] = [{ provider: 'local', models: ['demo'], error: null }];
  function Harness() {
    const [model, setModel] = useState<string | null>(null);
    const [request, setRequest] = useState(0);
    return <><button onClick={() => setModel(null)}>Clear model</button><Canvas sessionId="fresh" messages={[]} modelProvider={model ? 'local' : null}
      onModelSelectionRequired={() => setRequest(n => n + 1)} onSendMessage={send}
      composerControls={<SessionModelPicker sessionId="fresh" modelLabel={model ?? 'Model'}
        selectedModelValue={model && `local::${model}`} providerModels={catalog}
        openRequest={request || undefined} onLoadProviderModels={async () => catalog[0]}
        onStartLocalOllama={async () => null} onSelectModel={(provider, value) => { select(provider, value); setModel(value); }} />}
    /></>;
  }
  render(<Harness />);
  const input = screen.getByPlaceholderText('Ask anything');
  expect(screen.queryByRole('region', { name: 'Model selection' })).toBeNull();
  fireEvent.change(input, { target: { value: 'keep this' } });
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  const picker = await screen.findByRole('region', { name: 'Model selection' });
  expect(within(picker).getByRole('alert').textContent).toContain('Please select a model first.');
  expect(send).not.toHaveBeenCalled();
  expect((input as HTMLTextAreaElement).value).toBe('keep this');
  fireEvent.click(within(picker).getByRole('button', { name: 'demo' }));
  expect(select).toHaveBeenCalledWith('local', 'demo');
  expect(send).not.toHaveBeenCalled();
  expect((input as HTMLTextAreaElement).value).toBe('keep this');
  fireEvent.click(screen.getByRole('button', { name: 'Send' }));
  expect(send).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Clear model' }));
  expect(screen.queryByRole('region', { name: 'Model selection' })).toBeNull();
});

it('explains an empty catalog without selecting anything and offers deliberate settings navigation', async () => {
  const configure = vi.fn();
  const select = vi.fn();
  render(<SessionModelPicker sessionId="fresh" modelLabel="Model" selectedModelValue={null}
    providerModels={[]} onLoadProviderModels={async () => null} onStartLocalOllama={async () => null}
    onSelectModel={select} onOpenModelSettings={configure} />);
  fireEvent.click(screen.getByRole('button', { name: 'Select model' }));
  expect(screen.getByText('No model connections are available.')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Configure model connections' }));
  expect(configure).toHaveBeenCalledTimes(1);
  expect(select).not.toHaveBeenCalled();
  expect(screen.queryByRole('region', { name: 'Model selection' })).toBeNull();
});

it('blocks regeneration with no selected model before dispatching and leaves old messages visible', () => {
  const send = vi.fn(async () => true);
  const choose = vi.fn();
  render(<Canvas sessionId="fresh" modelProvider={null} onModelSelectionRequired={choose} onSendMessage={send}
    messages={[{ id: 'u', messageId: 'u', role: 'user', content: 'original question' },
      { id: 'a', messageId: 'a', parentUserMessageId: 'u', role: 'assistant', content: 'original answer' }]} />);
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  expect(choose).toHaveBeenCalledTimes(1);
  expect(send).not.toHaveBeenCalled();
  expect(screen.getByText('original answer')).toBeTruthy();
});

it('holds draft during session startup without dispatching', () => {
  const choose = vi.fn();
  const send = vi.fn(async () => true);
  render(<Canvas sessionId={null} modelProvider={null} onSendMessage={send} onModelSelectionRequired={choose} />);
  const input = screen.getByPlaceholderText('Ask anything');
  fireEvent.change(input, { target: { value: 'draft before session' } });
  fireEvent.keyDown(input, { key: 'Enter' });
  expect(choose).toHaveBeenCalledTimes(1);
  expect(send).not.toHaveBeenCalled();
  expect((input as HTMLTextAreaElement).value).toBe('draft before session');
});

it('a newly keyed session does not inherit the previous model-selection prompt', async () => {
  const props = { modelLabel: 'Model', providerModels: [], selectedModelValue: null,
    onSelectModel: vi.fn(), onLoadProviderModels: async () => null, onStartLocalOllama: async () => null };
  const view = render(<SessionModelPicker key="A" sessionId="A" openRequest={1} {...props} />);
  await screen.findByRole('region', { name: 'Model selection' });
  view.rerender(<SessionModelPicker key="B" sessionId="B" {...props} />);
  expect(screen.queryByRole('region', { name: 'Model selection' })).toBeNull();
});

it('explains an explicitly empty ready catalog without offering a fake model', () => {
  const select = vi.fn();
  render(<SessionModelPicker sessionId="fresh" modelLabel="Model" selectedModelValue={null}
    providerModels={[{ provider: 'deepseek', models: [], status: 'ready', error: null }]}
    onLoadProviderModels={async () => null} onStartLocalOllama={async () => null} onSelectModel={select} />);
  fireEvent.click(screen.getByRole('button', { name: 'Select model' }));
  expect(screen.getByText('No models are available for this connection.')).toBeTruthy();
  expect(screen.queryByText('Select provider to load its models.')).toBeNull();
  expect(select).not.toHaveBeenCalled();
});

it('loads an already running local catalog without starting a service or selecting a model', async () => {
  const select = vi.fn();
  const start = vi.fn(async () => null);
  const result: ProviderModels = { provider: 'local', models: ['running-local'], error: null };
  const load = vi.fn(async () => result);
  function Harness() {
    const [providers, setProviders] = useState<ProviderModels[]>([{ provider: 'local', models: [], error: null }]);
    return <SessionModelPicker sessionId="fresh" modelLabel="Model" selectedModelValue={null}
      providerModels={providers} onLoadProviderModels={async () => { const value = await load(); setProviders([value]); return value; }}
      onStartLocalOllama={start} onSelectModel={select} />;
  }
  render(<Harness />);
  fireEvent.click(screen.getByRole('button', { name: 'Select model' }));
  expect(load).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Check local models' }));
  await screen.findByRole('button', { name: 'running-local' });
  expect(load).toHaveBeenCalledTimes(1);
  expect(start).not.toHaveBeenCalled();
  expect(select).not.toHaveBeenCalled();
});

it('keeps the generic Model label only on the chooser trigger, not repeated in the open picker', () => {
  render(<SessionModelPicker sessionId="fresh" modelLabel="Model" selectedModelValue={null}
    providerModels={[]} onLoadProviderModels={async () => null} onStartLocalOllama={async () => null}
    onSelectModel={vi.fn()} />);
  const trigger = screen.getByRole('button', { name: 'Select model' });
  fireEvent.click(trigger);
  const picker = screen.getByRole('region', { name: 'Model selection' });
  expect(screen.getAllByText('Model', { exact: true })).toHaveLength(1);
  expect(within(picker).queryByText('Model', { exact: true })).toBeNull();
  const search = within(picker).getByRole('searchbox', { name: 'Search models' });
  expect(document.activeElement).toBe(search);
  fireEvent.keyDown(search, { key: 'Escape' });
  expect(screen.queryByRole('region', { name: 'Model selection' })).toBeNull();
  expect(document.activeElement).toBe(trigger);
});
