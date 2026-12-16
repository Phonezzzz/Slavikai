import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { Settings } from '../components/Settings';
import { HistorySidebar } from '../components/history-sidebar';
import { connectLanguage, setLanguage } from '../language';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  setLanguage('en');
});

it('switches the browser language without saving preferences or discarding a draft', async () => {
  const request = vi.fn(async (_url: string, _args?: RequestInit) => new Response(JSON.stringify({
    settings: { preferences_etag: '"a"', preferences_subject: 'test', can_manage_installation: false,
      personalization: { tone: 'balanced', system_prompt: '' }, providers: [] },
  })));
  vi.stubGlobal('fetch', request);
  render(<><HistorySidebar /><Settings isOpen onClose={() => undefined} /></>);
  fireEvent.change(await screen.findByRole('textbox', { name: 'Custom instructions' }), {target:{value:'My draft'}});
  fireEvent.click(screen.getByRole('button', { name: 'Appearance' }));
  fireEvent.change(screen.getByLabelText('Language'), {target:{value:'ru'}});
  expect(document.documentElement.lang).toBe('ru');
  expect(screen.getByText('Новый чат')).toBeTruthy();
  expect(screen.getByText('Тема')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Персонализация' }));
  expect(screen.getByDisplayValue('My draft')).toBeTruthy();
  expect(request.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
  expect(localStorage.getItem('slavikai.ui.language')).toBe('ru');
});

it('handles another tab, invalid stored values and denied persistence', () => {
  const disconnect = connectLanguage();
  try {
    render(<HistorySidebar />);
    for (const [value, expected] of [['ru', 'Новый чат'], ['unknown', 'New Chat']]) {
      localStorage.setItem('slavikai.ui.language', value);
      act(() => window.dispatchEvent(new StorageEvent('storage', { key: 'slavikai.ui.language' })));
      expect(screen.getByText(expected)).toBeTruthy();
    }
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('restricted'); });
    act(() => { expect(setLanguage('ru')).toBe(false); });
    expect(screen.getByText('Новый чат')).toBeTruthy();
  } finally { disconnect(); }
});
