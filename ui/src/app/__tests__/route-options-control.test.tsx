import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { RouteOptionsControl } from '../components/route-options-control';
import { setLanguage, translate } from '../language';
import {
  formatTypedProviderError,
  parseLastUsage,
  parseRouteOptionsState,
  parseTypedProviderError,
} from '../session-payload';
import type { RouteOptionsState } from '../types';

afterEach(() => {
  cleanup();
  setLanguage('en');
});

const state = (patch: Partial<RouteOptionsState> = {}): RouteOptionsState => ({
  provider: 'inception',
  model: 'mercury-2',
  requested: null,
  effective: { reasoning_effort: 'instant', thinking: 'prompt_injected', reasoning_summary: true },
  capabilities: {
    effort: 'sent', thinking: 'prompt_injected', summary: 'sent',
    effort_default: 'instant', summary_default: true,
  },
  discrepancies: [],
  matchesRequest: true,
  quota: 'unknown',
  fallbackEnabled: false,
  fallbackRoutes: [],
  ...patch,
});

it('effort select and toggle pills emit explicit options', () => {
  const onChange = vi.fn();
  render(<RouteOptionsControl state={state()} busy={false} hasModel onChange={onChange} />);
  fireEvent.click(document.querySelector("[aria-expanded]")!);
  fireEvent.change(screen.getByRole('combobox', { name: 'Reasoning effort' }),
    { target: { value: 'high' } });
  expect(onChange).toHaveBeenCalledWith({
    reasoning_effort: 'high', thinking_enabled: null, reasoning_summary: null,
  });
  const thinking = screen.getByRole('button', { name: /Thinking/ });
  expect(thinking.getAttribute('aria-pressed')).toBe('false');
  expect(thinking.textContent).toContain('via prompt');
  fireEvent.click(thinking);
  expect(onChange).toHaveBeenCalledWith({
    reasoning_effort: null, thinking_enabled: true, reasoning_summary: null,
  });
});

it('DeepSeek Flash enables documented effort and reports real thinking state', () => {
  const onChange = vi.fn();
  const deepseek = state({
    provider: 'deepseek', model: 'deepseek-flash',
    effective: { reasoning_effort: null, thinking: 'sent', thinking_enabled: false, reasoning_summary: null },
    capabilities: {
      effort: 'sent', thinking: 'sent', summary: 'not_sent',
      effort_default: 'high', effort_levels: ['low', 'medium', 'high', 'max'], summary_default: null,
    },
  });
  render(<RouteOptionsControl state={deepseek} busy={false} hasModel onChange={onChange} />);
  fireEvent.click(document.querySelector("[aria-expanded]")!);
  const select = screen.getByRole('combobox', { name: 'Reasoning effort' }) as HTMLSelectElement;
  expect(select.disabled).toBe(false);
  expect(Array.from(select.options).map(option => option.value)).toEqual(['', 'low', 'medium', 'high', 'max']);
  expect(screen.getByText('Medium (= High)')).toBeTruthy();
  expect(screen.getByText(/Thinking Off \(sent\)/)).toBeTruthy();
  expect((screen.getByRole('button', { name: /Summary/ }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.change(select, { target: { value: 'max' } });
  expect(onChange).toHaveBeenCalledWith({
    reasoning_effort: 'max', thinking_enabled: true, reasoning_summary: null,
  });
});

it('not_sent disables enabling but shows discrepancy and allows clearing', () => {
  const onChange = vi.fn();
  const deepseek = state({
    provider: 'deepseek',
    requested: { reasoning_effort: 'high', thinking_enabled: true, reasoning_summary: false },
    effective: { reasoning_effort: null, thinking: 'sent', reasoning_summary: null },
    capabilities: {
      effort: 'not_sent', thinking: 'sent', summary: 'not_sent',
      effort_default: null, summary_default: null,
    },
    discrepancies: ['effort_requested_but_not_sent', 'summary_requested_but_not_sent'],
    matchesRequest: false,
  });
  render(<RouteOptionsControl state={deepseek} busy={false} hasModel onChange={onChange} />);
  fireEvent.click(document.querySelector("[aria-expanded]")!);
  expect(screen.getByText(/Effort is requested but not sent/)).toBeTruthy();
  expect(screen.getByText(/Effective:/)).toBeTruthy();
  const select = screen.getByRole('combobox', { name: 'Reasoning effort' }) as HTMLSelectElement;
  expect(select.value).toBe('high');
  // Non-auto options are disabled; Auto (clearing) stays available.
  const options = Array.from(select.options);
  expect(options.find((option) => option.value === 'low')?.disabled).toBe(true);
  expect(options.find((option) => option.value === '')?.disabled).toBe(false);
  fireEvent.change(select, { target: { value: '' } });
  expect(onChange).toHaveBeenCalledWith({
    reasoning_effort: null, thinking_enabled: true, reasoning_summary: false,
  });
});

it('unknown capability is labelled unknown, busy disables controls', () => {
  const onChange = vi.fn();
  const unknown = state({
    provider: 'mystery',
    capabilities: {
      effort: 'unknown', thinking: 'unknown', summary: 'unknown',
      effort_default: null, summary_default: null,
    },
    effective: { reasoning_effort: null, thinking: 'unknown', reasoning_summary: null },
  });
  const { rerender } = render(
    <RouteOptionsControl state={unknown} busy={false} hasModel onChange={onChange} />,
  );
  fireEvent.click(document.querySelector("[aria-expanded]")!);
  expect(screen.getAllByText('unknown').length).toBeGreaterThan(0);
  rerender(<RouteOptionsControl state={unknown} busy hasModel onChange={onChange} />);
  expect((screen.getByRole('combobox', { name: 'Reasoning effort' }) as HTMLSelectElement)
    .disabled).toBe(true);
  expect((screen.getByRole('button', { name: /Thinking/ }) as HTMLButtonElement)
    .disabled).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: /Thinking/ }));
  expect(onChange).not.toHaveBeenCalled();
});

it('parses route state, typed errors and usage without inventing facts', () => {
  const parsed = parseRouteOptionsState({
    provider: 'deepseek', model: 'deepseek-chat',
    requested: { reasoning_effort: 'high', thinking_enabled: true, reasoning_summary: null },
    effective: { reasoning_effort: null, thinking: 'sent', reasoning_summary: null },
    capabilities: { effort: 'not_sent', thinking: 'sent', summary: 'not_sent' },
    discrepancies: ['effort_requested_but_not_sent'],
    matches_request: false,
    usage: { usage: null, quota: 'unknown' },
    fallback: { enabled: true, routes: [{ provider: 'local', model: 'm1' }] },
  });
  expect(parsed?.matchesRequest).toBe(false);
  expect(parsed?.quota).toBe('unknown');
  expect(parsed?.fallbackRoutes).toEqual([{ provider: 'local', model: 'm1' }]);
  expect(parseRouteOptionsState(null)).toBeNull();

  const typed = parseTypedProviderError({
    typed_error: { code: 'rate_limited', retryable: true, retry_after_seconds: 12.2 },
    message: 'slow down',
  });
  expect(typed?.code).toBe('rate_limited');
  expect(formatTypedProviderError(typed!, (text) => text, 'slow down'))
    .toContain('Retry after 13 seconds');
  // Message text alone is never classified.
  expect(parseTypedProviderError({ message: 'quota exceeded 429' })).toBeNull();
  expect(parseTypedProviderError({ code: 'stream_error' })).toBeNull();
  const outcome = parseTypedProviderError({ code: 'outcome_unknown', retryable: false });
  expect(formatTypedProviderError(outcome!, (text) => text)).toContain('outcome is unknown');

  expect(parseLastUsage({ prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 }))
    .toEqual({ promptTokens: 10, completionTokens: 5, totalTokens: 15 });
  expect(parseLastUsage({})).toBeNull();
});

it('appearance and control strings have Russian translations', () => {
  const appearance = [
    'Warm', 'Warm dark tones instead of neutral gray.', 'Your messages',
    'Background color of your own message bubbles. Applies immediately as a preview; Save keeps it.',
    'Graphite', 'Brown', 'Warm gray', 'Olive', 'Burgundy', 'Your message',
  ];
  for (const text of appearance) {
    expect(translate(text, 'ru'), text).not.toBe(text);
  }
  render(<RouteOptionsControl state={state()} busy={false} hasModel onChange={vi.fn()} />);
  fireEvent.click(document.querySelector("[aria-expanded]")!);
  act(() => { setLanguage('ru'); });
  expect(screen.getByRole('combobox', { name: 'Усилие рассуждения' })).toBeTruthy();
  expect(screen.getByRole('button', { name: /Мышление/ })).toBeTruthy();
});


it('collapses route options when the model is cleared and keeps them collapsed on restore', () => {
  const onChange = vi.fn();
  const { rerender } = render(<RouteOptionsControl state={state()} busy={false} hasModel onChange={onChange} />);
  fireEvent.click(screen.getByRole('button', { name: 'Options' }));
  expect(screen.getByRole('combobox', { name: 'Reasoning effort' })).toBeTruthy();
  rerender(<RouteOptionsControl state={null} busy={false} hasModel={false} onChange={onChange} />);
  const button = screen.getByRole('button', { name: 'Options' }) as HTMLButtonElement;
  expect(button.disabled).toBe(true);
  expect(button.getAttribute('aria-expanded')).toBe('false');
  expect(screen.queryByRole('combobox', { name: 'Reasoning effort' })).toBeNull();
  rerender(<RouteOptionsControl state={state()} busy={false} hasModel onChange={onChange} />);
  expect(screen.getByRole('button', { name: 'Options' }).getAttribute('aria-expanded')).toBe('false');
  expect(screen.queryByRole('combobox', { name: 'Reasoning effort' })).toBeNull();
  expect(onChange).not.toHaveBeenCalled();
});
