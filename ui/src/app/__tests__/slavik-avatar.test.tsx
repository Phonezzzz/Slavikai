import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HistorySidebar } from '../components/history-sidebar';
import { SlavikAvatar, deriveSlavikAvatarState, slavikAvatarStatusLabel } from '../components/slavik-avatar';

afterEach(cleanup);

describe('SlavikAvatar', () => {
  it('renders state decoratively', () => {
    render(<SlavikAvatar state="thinking" size={72} />);
    const el = screen.getByTestId('slavik-avatar');
    expect(el.getAttribute('data-state')).toBe('thinking');
    expect(el.getAttribute('aria-hidden')).toBe('true');
  });
  it('still renders an image, not a video', () => {
    const { container } = render(<SlavikAvatar state="idle" size={52} still />);
    expect(container.querySelector('video')).toBeNull();
    expect(container.querySelector('img')).not.toBeNull();
    expect(screen.getByTestId('slavik-avatar').getAttribute('data-still')).toBe('true');
  });
  it('labels states in English and Russian', () => {
    expect(slavikAvatarStatusLabel('idle', 'en')).toBe('Idle');
    expect(slavikAvatarStatusLabel('thinking', 'ru')).toBe('Думает…');
    expect(slavikAvatarStatusLabel('coding', 'ru')).toBe('Пишет…');
    expect(slavikAvatarStatusLabel('waiting', 'en')).toBe('Waiting for approval');
  });
  it('sidebar shows one large avatar with the live status text', () => {
    render(<HistorySidebar avatarState="thinking" />);
    const avatar = screen.getByTestId('slavik-avatar');
    expect((avatar as HTMLElement).style.width).toBe('92px');
    expect(avatar.getAttribute('data-state')).toBe('thinking');
    expect(screen.getByRole('status').textContent).toBe('Thinking…');
    expect(screen.getByText('SlavikAI')).toBeTruthy();
  });
  it('collapsed sidebar retains the single avatar and accessible truthful status', () => {
    const { rerender } = render(<HistorySidebar compact avatarState="idle" />);
    expect(screen.getAllByTestId('slavik-avatar')).toHaveLength(1);
    expect(screen.getByRole('status').textContent).toBe('Idle');
    for (const [state, label] of [['thinking', 'Thinking…'], ['waiting', 'Waiting for approval'], ['error', 'Something went wrong'], ['stopping', 'Stopping…'], ['idle', 'Idle']] as const) {
      rerender(<HistorySidebar compact avatarState={state} />);
      expect(screen.getAllByTestId('slavik-avatar')).toHaveLength(1);
      expect(screen.getByTestId('slavik-avatar').getAttribute('data-state')).toBe(state);
      expect(screen.getByRole('status').textContent).toBe(label);
    }
  });
  it('account menu badges real setup problems and notifications act on them', async () => {
    const payload = {
      ok: true,
      bridge: { state: 'not_configured', read_at: new Date().toISOString() },
      browser: {
        state: 'known', session: 'absent', lease: 'not_held',
        profile_class: 'owner', reason: 'ok', read_at: new Date().toISOString(),
      },
    };
    vi.stubGlobal('fetch', vi.fn(async () => ({
      ok: true, status: 200, json: async () => payload,
    })));
    const onOpenSettings = vi.fn();
    try {
      render(<HistorySidebar avatarState="idle" onOpenSettings={onOpenSettings} />);
      await act(async () => { await Promise.resolve(); });
      // Badge = number of active real problems (bridge + browser).
      expect(screen.getByRole('button', { name: /Account/ }).textContent).toContain('2');
      fireEvent.click(screen.getByRole('button', { name: /Account/ }));
      expect(screen.getByRole('menuitem', { name: 'Send feedback' })).toBeTruthy();
      expect(screen.getByRole('menuitem', { name: /Notifications/ }).textContent).toContain('2');
      expect(screen.getByRole('menuitem', { name: 'Support' })).toBeTruthy();
      fireEvent.click(screen.getByRole('menuitem', { name: /Notifications/ }));
      await act(async () => { await Promise.resolve(); });
      expect(screen.getByRole('dialog', { name: 'Notifications' })).toBeTruthy();
      expect(screen.getByText(/Управление компьютером не настроено на сервере/)).toBeTruthy();
      expect(screen.getByText(/живой сессии вашего профиля в этом сервере нет/)).toBeTruthy();
      const actions = screen.getAllByRole('button', { name: 'Open Access and environment' });
      expect(actions).toHaveLength(2);
      fireEvent.click(actions[0]);
      expect(onOpenSettings).toHaveBeenCalledWith('access');
    } finally {
      vi.unstubAllGlobals();
    }
  });
  it('derives honest states by priority', () => {
    expect(deriveSlavikAvatarState({ generationActive: false })).toBe('idle');
    expect(deriveSlavikAvatarState({ generationActive: true })).toBe('thinking');
    expect(deriveSlavikAvatarState({ generationActive: true, toolRunning: true })).toBe('tool');
    expect(deriveSlavikAvatarState({ generationActive: true, toolError: true, toolRunning: true })).toBe('error');
    expect(deriveSlavikAvatarState({ generationActive: false, waitingApproval: true })).toBe('waiting');
    expect(deriveSlavikAvatarState({ generationActive: true, generationCancelling: true })).toBe('stopping');
  });
});
