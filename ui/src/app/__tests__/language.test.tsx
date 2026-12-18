import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { Canvas } from '../components/canvas';
import { MemoryItems } from '../components/memory-items';
import { Settings } from '../components/Settings';
import { HistorySidebar } from '../components/history-sidebar';
import { connectLanguage, setLanguage } from '../language';

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn();
});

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

it('translates a settings error by code without another request', async () => {
  const request = vi.fn(async () => new Response(JSON.stringify({
    error: { code: 'settings_load_failed', message: 'Не удалось загрузить settings.' },
  }), { status: 503 }));
  vi.stubGlobal('fetch', request);
  render(<Settings isOpen onClose={() => undefined} />);
  await screen.findByText('Failed to load settings.');
  const calls = request.mock.calls.length;
  act(() => { setLanguage('ru'); });
  expect(screen.getByText('Не удалось загрузить настройки.')).toBeTruthy();
  expect(screen.queryByText(/загрузить settings/)).toBeNull();
  expect(request).toHaveBeenCalledTimes(calls);
});

it('keeps Canvas composer banners, actions and placeholders consistent in EN and RU', () => {
  const { rerender } = render(
    <Canvas
      sessionId="s1"
      messages={[{ id: 'm1', messageId: 'm1', role: 'user', content: 'Hello' }]}
      longPasteToFileEnabled
      longPasteThresholdChars={1000}
    />,
  );
  const textarea = screen.getByPlaceholderText('Type your message... (Shift+Enter for new line)');
  fireEvent.paste(textarea, {
    clipboardData: {
      items: [],
      getData: () => 'x'.repeat(1200),
    },
  });
  expect(screen.getByText('Long pasted text was saved as a file.')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Copy' })).toBeTruthy();
  expect(screen.getByText('YOU')).toBeTruthy();

  act(() => { setLanguage('ru'); });
  expect(screen.getByText('Вставка длинного текста сохранена как файл.')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Отправить' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Копировать' })).toBeTruthy();
  expect(screen.getByText('ВЫ')).toBeTruthy();

  rerender(
    <Canvas
      sessionId="s1"
      messages={[]}
      decision={{
        id: 'd1',
        kind: 'approval',
        decision_type: 'tool_approval',
        status: 'pending',
        blocking: true,
        reason: 'r',
        summary: 's',
        proposed_action: {},
        options: [],
        default_option_id: null,
        context: {},
        created_at: '',
        updated_at: '',
        resolved_at: null,
      }}
    />,
  );
  expect(screen.getByPlaceholderText('Нужно решить запрос разрешения перед отправкой.')).toBeTruthy();
  act(() => { setLanguage('en'); });
  expect(screen.getByPlaceholderText('Resolve the approval request before sending.')).toBeTruthy();
});

it('switches MemoryItems deletion failure warning dynamically between EN and RU', async () => {
  const fetchMock = vi.fn(async (url: string) => {
    if (url.startsWith('/ui/api/memory/items')) {
      return new Response(JSON.stringify({
        preferences_subject: 'sub-1',
        subject: 'sub-1',
        items: [{
          atom_id: 'a1', revision: 'r1', stable_key: 'k1', claim_type: 'fact',
          summary_text: 'Keep user text untouched', value_json: { x: 1 }, status: 'active', pinned: false,
        }],
        next_cursor: null,
      }));
    }
    if (url === '/ui/api/memory/delete/preview') {
      return new Response(JSON.stringify({
        preferences_subject: 'sub-1',
        subject: 'sub-1',
        item: {
          atom_id: 'a1', revision: 'r1', stable_key: 'k1', claim_type: 'fact',
          summary_text: 'Keep user text untouched', value_json: { x: 1 }, status: 'active', pinned: false,
        },
        scope: 'canonical_atom_and_atom_vector',
        operation_id: 'op-1',
        expires_at: Math.floor(Date.now() / 1000) + 300,
      }));
    }
    throw new Error('Failed to fetch');
  });
  vi.stubGlobal('fetch', fetchMock);

  render(<MemoryItems subject="sub-1" pendingWrites={new Map()} />);
  fireEvent.click(await screen.findByRole('button', { name: 'Review deletion' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Confirm delete' }));
  await screen.findByText('Failed to fetch A failed connection does not prove that deletion was cancelled.');

  act(() => { setLanguage('ru'); });
  expect(screen.getByRole('alert').textContent).toBe(
    'Не удалось связаться с сервером. Обрыв связи не означает, что удаление отменено.',
  );
  expect(screen.getByText('Keep user text untouched')).toBeTruthy();
});
