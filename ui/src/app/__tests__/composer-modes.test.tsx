import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { ComposerModes } from '../components/composer-modes';
import { setLanguage } from '../language';
import { parseModeTransitions, parseUiDecision } from '../session-payload';
import { SESSION_MODE_VALUES, type ModeTransitionsContract, type SessionMode } from '../types';

afterEach(() => {
  cleanup();
  setLanguage('en');
});
const transitions = (mode: SessionMode): ModeTransitionsContract => parseModeTransitions({ current_mode: mode,
  targets: Object.fromEntries(SESSION_MODE_VALUES.map((value) => [value, {
    allowed: value !== mode && value !== 'act', reason_code: null, requires_confirm: false, message: null,
  }])),
})!;

it('maps public chat modes to the existing enums without an Act toggle', () => {
  const change = vi.fn(async () => {});
  render(<ComposerModes sessionId="C" mode="ask" transitions={transitions('ask')} busy={false} onChangeMode={change} />);
  fireEvent.click(screen.getByRole('button', { name: 'Agent' }));
  fireEvent.click(screen.getByRole('button', { name: 'Plan' }));
  expect(change.mock.calls).toEqual([['auto'], ['plan']]);
  expect(screen.queryByRole('button', { name: 'Act' })).toBeNull();
  expect(screen.getByRole('button', { name: 'Discuss' }).getAttribute('aria-pressed')).toBe('true');

  act(() => { setLanguage('ru'); });
  expect(screen.getByRole('button', { name: 'Обсудить' }).getAttribute('aria-pressed')).toBe('true');
  expect(screen.getByRole('button', { name: 'Агент' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'План' })).toBeTruthy();
  expect(screen.getByRole('combobox', { name: 'Рабочая среда' })).toBeTruthy();
});

it('requires an explicit computer environment and prevents unsupported chat combinations', () => {
  const change = vi.fn(async () => {});
  const { rerender } = render(<ComposerModes sessionId="C" mode="ask" transitions={transitions('ask')} busy={false} onChangeMode={change} />);
  fireEvent.change(screen.getByRole('combobox', { name: 'Working environment' }), { target: { value: 'computer' } });
  expect(change.mock.calls).toEqual([['desktop']]);
  rerender(<ComposerModes sessionId="C" mode="desktop" transitions={transitions('desktop')} busy={false} onChangeMode={change} />);
  expect((screen.getByRole('button', { name: 'Plan' }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.change(screen.getByRole('combobox', { name: 'Working environment' }), { target: { value: 'chat' } });
  expect(change.mock.calls).toEqual([['desktop'], ['ask']]);
});

it.each(['busy', 'unknown', 'no-session'] as const)('disables changes for %s without inventing capability', (state) => {
  const change = vi.fn(async () => {});
  render(<ComposerModes sessionId={state === 'no-session' ? null : 'C'} mode="ask"
    transitions={state === 'unknown' ? null : transitions('ask')} busy={state === 'busy'} onChangeMode={change} />);
  fireEvent.click(screen.getByRole('button', { name: 'Agent' }));
  expect(change).not.toHaveBeenCalled();
  expect((screen.getByRole('combobox') as HTMLSelectElement).disabled).toBe(true);
});

it('keeps server-denied transitions unavailable and explains the reason', () => {
  const rules = transitions('ask');
  rules.targets.plan = { allowed: false, message: 'Модель не поддерживает этот режим.', reasonCode: 'mode_transition_not_allowed', requiresConfirm: false };
  render(<ComposerModes sessionId="C" mode="ask" transitions={rules} busy={false} onChangeMode={vi.fn()} />);
  const button = screen.getByRole('button', { name: 'Plan' }) as HTMLButtonElement;
  expect(button.disabled).toBe(true);
  expect(button.title).toBe('Модель не поддерживает этот режим.');
});

it('fails closed when the server transition contract is incomplete', () => {
  const raw = { current_mode: 'ask', targets: { ask: { allowed: false, requires_confirm: false } } };
  expect(parseModeTransitions(raw)).toBeNull();
});

it.each(['pending', 'executing', 'resolved'] as const)('honours a blocking %s decision without freezing a resolved action', (status) => {
  const decision = parseUiDecision({ id: 'D', kind: 'approval', status, blocking: true,
    reason: 'scope', summary: 'confirm', created_at: '', updated_at: '' });
  render(<ComposerModes sessionId="C" mode="ask" transitions={transitions('ask')} busy={false}
    decision={decision} onChangeMode={vi.fn()} />);
  expect((screen.getByRole('button', { name: 'Agent' }) as HTMLButtonElement).disabled).toBe(status !== 'resolved');
});

it('takes the environment from the server presentation, not the raw mode', () => {
  const rules = transitions('ask');
  rules.presentation = { intent: 'computer', target: 'computer' };
  render(<ComposerModes sessionId="C" mode="ask" transitions={rules} busy={false} onChangeMode={vi.fn()} />);
  expect((screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement).value).toBe('computer');
  expect((screen.getByRole('button', { name: 'Plan' }) as HTMLButtonElement).disabled).toBe(true);
});

it('parses presentation additively and falls back for old payloads', () => {
  const targets = Object.fromEntries(SESSION_MODE_VALUES.map((value) => [value, {
    allowed: true, reason_code: null, requires_confirm: false, message: null,
  }]));
  expect(parseModeTransitions({ current_mode: 'desktop', targets })?.presentation)
    .toEqual({ intent: 'computer', target: 'computer' });
  expect(parseModeTransitions({
    current_mode: 'auto', presentation: { intent: 'agent', target: 'chat' }, targets,
  })?.presentation).toEqual({ intent: 'agent', target: 'chat' });
  expect(parseModeTransitions({
    current_mode: 'plan', presentation: { intent: 'bogus', target: 'mars' }, targets,
  })?.presentation).toEqual({ intent: 'plan', target: 'chat' });
});

it('ignores a stale transitions snapshot after a mode change from another tab', () => {
  const change = vi.fn(async () => {});
  // Mode already switched to chat (SSE), transitions snapshot still desktop.
  render(<ComposerModes sessionId="C" mode="ask" transitions={transitions('desktop')} busy={false} onChangeMode={change} />);
  expect((screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement).value).toBe('chat');
  expect((screen.getByRole('button', { name: 'Plan' }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: 'Plan' }));
  expect(change).not.toHaveBeenCalled();
});

it('ignores stale chat permissions when the mode already switched to computer', () => {
  render(<ComposerModes sessionId="C" mode="desktop" transitions={transitions('ask')} busy={false} onChangeMode={vi.fn()} />);
  expect((screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement).value).toBe('computer');
  expect((screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement).disabled).toBe(true);
});

it('recovers controls when the fresh mode+transitions snapshot arrives', () => {
  const change = vi.fn(async () => {});
  const { rerender } = render(<ComposerModes sessionId="C" mode="desktop" transitions={transitions('ask')} busy={false} onChangeMode={change} />);
  expect((screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement).disabled).toBe(true);
  // session.workflow now delivers mode and matching transitions together.
  rerender(<ComposerModes sessionId="C" mode="desktop" transitions={transitions('desktop')} busy={false} onChangeMode={change} />);
  const select = screen.getByRole('combobox', { name: 'Working environment' }) as HTMLSelectElement;
  expect(select.disabled).toBe(false);
  expect(select.value).toBe('computer');
  fireEvent.change(select, { target: { value: 'chat' } });
  expect(change.mock.calls).toEqual([['ask']]);
});

it('computer environment shows no system texts above the composer', () => {
  render(<ComposerModes sessionId="C" mode="desktop" transitions={transitions('desktop')} busy={false} onChangeMode={vi.fn()} />);
  expect(screen.queryByText(/access rules and approvals/)).toBeNull();
  expect(screen.queryByText(/Управление компьютером/)).toBeNull();
  expect(screen.queryByText(/Браузер:/)).toBeNull();
});
