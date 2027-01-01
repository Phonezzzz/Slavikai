import { cleanup, fireEvent, render, screen, within, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { SessionModelPicker } from '../components/session-model-picker';

afterEach(() => cleanup());

const PROVIDER = 'chatgpt-plan-' + 'a'.repeat(32);

it('locked state is compact and recovery requires deliberately opening the picker disclosure', async () => {
  const onClearLock = vi.fn(async () => {});
  const onSelectModel = vi.fn();
  render(<SessionModelPicker sessionId="s1" modelLabel="gpt-x" providerModels={[
    {provider: PROVIDER, displayName:'ChatGPT', models:['gpt-x','gpt-instant'], error:null, quotaLocked:true},
  ]} selectedModelValue={`${PROVIDER}::gpt-x`} onLoadProviderModels={async()=>null}
    onStartLocalOllama={async()=>null} onSelectModel={onSelectModel} onClearPlanQuotaLock={onClearLock} />);
  const trigger = screen.getByRole('button',{name:'Select model'});
  expect(within(trigger).getByText('Quota exhausted')).toBeTruthy();
  expect(screen.queryByRole('region',{name:'Model selection'})).toBeNull();
  expect(onClearLock).not.toHaveBeenCalled();
  fireEvent.click(trigger);
  const picker = screen.getByRole('region',{name:'Model selection'});
  expect(within(picker).getByText('Plan quota exhausted. Reset time is unknown.')).toBeTruthy();
  expect(within(picker).queryByText(/Other providers remain available/)).toBeNull();
  expect((within(picker).getByRole('button',{name:'gpt-instant'}) as HTMLButtonElement).disabled).toBe(true);
  const recovery = within(picker).getByText('Plan recovery').closest('details')!;
  expect(recovery.open).toBe(false);
  fireEvent.click(within(picker).getByText('Plan recovery'));
  expect(recovery.open).toBe(true);
  expect(within(recovery).getByRole('link',{name:'Check ChatGPT Usage'}).getAttribute('href')).toContain('chatgpt.com');
  expect(within(recovery).getByText(/does not verify quota/)).toBeTruthy();
  fireEvent.click(within(recovery).getByRole('button',{name:'Clear local pause after checking availability'}));
  await waitFor(()=>expect(onClearLock).toHaveBeenCalledWith(PROVIDER));
  expect(onSelectModel).not.toHaveBeenCalled();
});

it('picker disables locked plan models with the reason', async () => {
  const onSelectModel = vi.fn();
  render(
    <SessionModelPicker
      sessionId="s1"
      modelLabel="gpt-x"
      providerModels={[
        { provider: PROVIDER, displayName: 'ChatGPT', models: ['gpt-x'], error: null, quotaLocked: true },
        { provider: 'deepseek', models: ['deepseek-chat'], error: null },
      ]}
      selectedModelValue={`${PROVIDER}::gpt-x`}
      onLoadProviderModels={async () => null}
      onStartLocalOllama={async () => null}
      onSelectModel={onSelectModel}
      onClearPlanQuotaLock={() => {}}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /Select model/ }));
  expect(await screen.findByText(/Plan quota exhausted/)).toBeTruthy();
  const modelButton = screen.getByRole('button', { name: /gpt-x/ });
  expect((modelButton as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(modelButton);
  expect(onSelectModel).not.toHaveBeenCalled();
});

it('API-key providers stay selectable while plan is locked', async () => {
  const onSelectModel = vi.fn();
  const onLoadProviderModels = vi.fn(async (provider: string) => ({
    provider, models: ['deepseek-chat'], error: null,
  }));
  render(
    <SessionModelPicker
      sessionId="s1"
      modelLabel="gpt-x"
      providerModels={[
        { provider: PROVIDER, displayName: 'ChatGPT', models: ['gpt-x'], error: null, quotaLocked: true },
        { provider: 'deepseek', models: ['deepseek-chat'], error: null },
      ]}
      selectedModelValue={`${PROVIDER}::gpt-x`}
      onLoadProviderModels={onLoadProviderModels}
      onStartLocalOllama={async () => null}
      onSelectModel={onSelectModel}
      onClearPlanQuotaLock={() => {}}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /Select model/ }));
  fireEvent.click(await screen.findByRole('button', { name: /DeepSeek/ }));
  const deepseekModel = await screen.findByRole('button', { name: /deepseek-chat/ });
  expect((deepseekModel as HTMLButtonElement).disabled).toBe(false);
  fireEvent.click(deepseekModel);
  expect(onSelectModel).toHaveBeenCalledWith('deepseek', 'deepseek-chat');
});
