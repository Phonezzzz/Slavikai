import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { SessionModelPicker } from '../components/session-model-picker';
import { formatCompactModelLabel, parseProviderModels } from '../session-payload';
import { setLanguage } from '../language';
import type { ProviderModels } from '../types';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setLanguage('en');
});

const provider = 'custom-0123456789abcdef0123456789abcdef';

function renderPicker(result: ProviderModels, onSelectModel = vi.fn()) {
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    if (url === '/ui/api/session/security') return new Response(JSON.stringify({}), { status: 200 });
    throw new Error(`Unexpected URL: ${url}`);
  }));
  const onLoadProviderModels = vi.fn(async (_selectedProvider: string) => result);
  function Wrapper() {
    const [providers, setProviders] = useState<ProviderModels[]>([
      { provider: result.provider, displayName: result.displayName ?? 'Example', models: [], error: null },
    ]);
    return <SessionModelPicker
    sessionId="session-test"
    modelLabel="Model not selected"
    providerModels={providers}
    selectedModelValue={null}
    onLoadProviderModels={async (selectedProvider) => {
      const loaded = await onLoadProviderModels(selectedProvider);
      setProviders([loaded]);
      return loaded;
    }}
    onStartLocalOllama={async () => null}
    onSelectModel={onSelectModel}
  />;
  }
  render(<Wrapper />);
  fireEvent.click(screen.getByRole('button', { name: 'Select model' }));
  return { onLoadProviderModels, onSelectModel };
}

describe('chat session model picker for generic providers', () => {
  it('loads a successful catalog and offers only its IDs', async () => {
    const { onLoadProviderModels, onSelectModel } = renderPicker({
      provider, displayName: 'Example', models: ['opaque/model'], error: null, status: 'ready',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Example' }));
    await vi.waitFor(() => expect(onLoadProviderModels).toHaveBeenCalledWith(provider));
    expect(screen.queryByLabelText('Manual model ID')).toBeNull();
    fireEvent.click(await screen.findByRole('button', { name: 'opaque/model' }));
    expect(onSelectModel).toHaveBeenCalledWith(provider, 'opaque/model');
  });

  it('filters the discovered catalog without selecting a model or querying again', async () => {
    const { onLoadProviderModels, onSelectModel } = renderPicker({
      provider, displayName: 'Example', models: ['opaque/model', 'other/model'], error: null, status: 'ready',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Example' }));
    await screen.findByRole('button', { name: 'other/model' });
    fireEvent.change(screen.getByRole('searchbox', { name: 'Search models' }), { target: { value: 'OPAQUE' } });
    expect(screen.queryByRole('button', { name: 'other/model' })).toBeNull();
    expect(screen.getByRole('button', { name: 'opaque/model' })).toBeTruthy();
    expect(onLoadProviderModels).toHaveBeenCalledTimes(1);
    expect(onSelectModel).not.toHaveBeenCalled();
  });

  it('closes with Escape and returns focus without selecting a model', async () => {
    const { onSelectModel } = renderPicker({ provider, models: ['opaque/model'], error: null });
    const search = screen.getByRole('searchbox', { name: 'Search models' });
    fireEvent.keyDown(search, { key: 'Escape' });
    expect(screen.queryByRole('region', { name: 'Model selection' })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Select model' }));
    expect(onSelectModel).not.toHaveBeenCalled();
  });

  it('offers manual ID in the picker when the catalog is unavailable', async () => {
    const { onSelectModel } = renderPicker({
      provider, displayName: 'Example', models: [], error: 'Catalog unavailable.', status: 'models_unavailable',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Example' }));
    const manual = await screen.findByRole('textbox', { name: 'Manual model ID' });
    fireEvent.change(manual, { target: { value: 'manual/opaque' } });
    fireEvent.click(screen.getByRole('button', { name: 'Set' }));
    expect(onSelectModel).toHaveBeenCalledWith(provider, 'manual/opaque');
  });

  it('does not offer manual ID when the saved key is rejected', async () => {
    renderPicker({
      provider, displayName: 'Example', models: [], error: 'API key rejected.', status: 'invalid_api_key',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Example' }));
    await screen.findByText('API key rejected.');
    expect(screen.queryByLabelText('Manual model ID')).toBeNull();
  });

  it('finds a subscription model by its display name and selects its exact account and slug', async () => {
    const planProvider = 'chatgpt-plan-0123456789abcdef0123456789abcdef';
    const accountLabel = 'Подписка ChatGPT · Рабочий аккаунт';
    const [catalog] = parseProviderModels([{
      provider: planProvider,
      display_name: accountLabel,
      models: ['opaque/slug', 'other-model'],
      model_display_names: { 'opaque/slug': 'GPT Work' },
    }]);
    const { onLoadProviderModels, onSelectModel } = renderPicker(catalog);
    fireEvent.click(screen.getByRole('button', { name: accountLabel }));
    await screen.findByRole('button', { name: 'GPT Work' });
    fireEvent.change(screen.getByRole('searchbox', { name: 'Search models' }), { target: { value: 'GPT WORK' } });
    expect(screen.queryByRole('button', { name: 'other-model' })).toBeNull();
    expect(onSelectModel).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'GPT Work' }));
    expect(onLoadProviderModels).toHaveBeenCalledWith(planProvider);
    expect(onSelectModel).toHaveBeenCalledWith(planProvider, 'opaque/slug');
  });

  it('explains an empty subscription catalog without offering manual model selection', async () => {
    const planProvider = 'chatgpt-plan-0123456789abcdef0123456789abcdef';
    const accountLabel = 'Подписка ChatGPT · Рабочий аккаунт';
    const { onSelectModel } = renderPicker({
      provider: planProvider, displayName: accountLabel, models: [], error: null,
    });
    fireEvent.click(screen.getByRole('button', { name: accountLabel }));
    await screen.findByText('No models are available for this ChatGPT account.');
    expect(screen.queryByLabelText('Manual model ID')).toBeNull();
    expect(onSelectModel).not.toHaveBeenCalled();
  });
});

it('keeps companion account ordinals stable in the composer and picker after catalog upsert', async () => {
  const first: ProviderModels = {
    provider: 'chatgpt-plan-0123456789abcdef0123456789abcdef',
    displayName: 'ChatGPT · Work (first@example.com)', models: ['gpt-5'], error: null,
  };
  const second: ProviderModels = {
    provider: 'chatgpt-plan-fedcba9876543210fedcba9876543210',
    displayName: 'ChatGPT · Work (second@example.com)', models: ['gpt-5'], error: null,
  };
  const onSelectModel = vi.fn();
  function Wrapper() {
    const [providers, setProviders] = useState([first, second]);
    const selection = { provider: first.provider, model: 'gpt-5' };
    return <SessionModelPicker sessionId="test"
      modelLabel={formatCompactModelLabel(selection, providers)}
      providerModels={providers} selectedModelValue={`${first.provider}::gpt-5`}
      onLoadProviderModels={async (provider) => {
        const loaded = providers.find((item) => item.provider === provider)!;
        setProviders((current) => [...current.filter((item) => item.provider !== provider), loaded]);
        return loaded;
      }}
      onStartLocalOllama={async () => null} onSelectModel={onSelectModel} />;
  }
  render(<Wrapper />);
  const trigger = screen.getByRole('button', { name: 'Select model' });
  expect(trigger.getAttribute('title')).toBe('gpt-5 · Work #1');
  fireEvent.click(trigger);
  const account = screen.getByRole('button', { name: '#1 · ChatGPT · Work (first@example.com)' });
  fireEvent.click(account);
  await vi.waitFor(() => {
    expect(trigger.getAttribute('title')).toBe('gpt-5 · Work #1');
    expect(screen.getByRole('button', { name: '#2 · ChatGPT · Work (second@example.com)' })).toBeTruthy();
  });
  act(() => { setLanguage('ru'); });
  expect(screen.getByRole('searchbox', { name: 'Поиск модели' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Выбрать модель' }).getAttribute('title')).toBe('gpt-5 · Work #1');
  fireEvent.click(screen.getByRole('button', { name: 'gpt-5' }));
  expect(onSelectModel).toHaveBeenCalledWith(first.provider, 'gpt-5');
});

it('refreshes only the connected local catalog without starting a server-local service', async () => {
  const load = vi.fn(async () => ({provider:'local', models:['qwen3:8b'],error:null,status:'ready'}));
  const start = vi.fn(async () => null);
  const select = vi.fn();
  function Wrapper() {
    const [providers, setProviders] = useState<ProviderModels[]>([{provider:'local',models:[],error:'Unavailable'}]);
    return <SessionModelPicker sessionId="connected-session" connectedOnly modelLabel="Model not selected" providerModels={providers} selectedModelValue={null}
      onLoadProviderModels={async (provider) => {const result=await load();expect(provider).toBe('local');setProviders([result]);return result;}}
      onStartLocalOllama={start} onSelectModel={select} />;
  }
  render(<Wrapper />);
  fireEvent.click(screen.getByRole('button',{name:'Select model'}));
  expect(screen.queryByRole('button',{name:'Local Ollama'})).toBeNull();
  fireEvent.click(screen.getByRole('button',{name:'Refresh local model catalog'}));
  fireEvent.click(await screen.findByRole('button',{name:'qwen3:8b'}));
  expect(load).toHaveBeenCalledTimes(1);
  expect(start).not.toHaveBeenCalled();
  expect(select).toHaveBeenCalledWith('local','qwen3:8b');
});
