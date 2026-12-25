import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { PlanQuotaBanner } from '../components/plan-quota-banner';
import { SessionModelPicker } from '../components/session-model-picker';

afterEach(() => cleanup());

const PROVIDER = 'chatgpt-plan-' + 'a'.repeat(32);

it('banner is honest: no remainder/reset, Usage link, manual unlock only', () => {
  const onClearLock = vi.fn();
  render(
    <PlanQuotaBanner
      lockedProviders={[{ provider: PROVIDER, models: ['gpt-x'], error: null, quotaLocked: true }]}
      onClearLock={onClearLock}
    />,
  );
  expect(screen.getByText(/does not report the remainder or reset time/)).toBeTruthy();
  const link = screen.getByRole('link', { name: /ChatGPT Usage/ });
  expect(link.getAttribute('href')).toContain('chatgpt.com');
  fireEvent.click(screen.getByRole('button', { name: /Unlock manually/ }));
  expect(onClearLock).toHaveBeenCalledWith(PROVIDER);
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
  expect(await screen.findByText(/Plan models are paused/)).toBeTruthy();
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
