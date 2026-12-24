import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { Canvas } from '../components/canvas';
import { MemoryItems } from '../components/memory-items';
import { SearchModal } from '../components/search-modal';
import { SessionDrawer } from '../components/session-drawer';
import { Settings } from '../components/Settings';
import { HistorySidebar } from '../components/history-sidebar';
import { connectLanguage, setLanguage } from '../language';
import { formatCompactModelLabel } from '../session-payload';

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
  const textarea = screen.getByPlaceholderText('Ask anything');
  fireEvent.paste(textarea, {
    clipboardData: {
      items: [],
      getData: () => 'x'.repeat(1200),
    },
  });
  expect(screen.getByText('Long pasted text was saved as a file.')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Copy' })).toBeTruthy();
  expect(screen.queryByText('YOU')).toBeNull();

  act(() => { setLanguage('ru'); });
  expect(screen.getByText('Вставка длинного текста сохранена как файл.')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Отправить' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Копировать' })).toBeTruthy();
  expect(screen.queryByText('ВЫ')).toBeNull();
  expect(screen.getByPlaceholderText('Спросите что-нибудь')).toBeTruthy();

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

it('formats compact composer model labels without emails or technical IDs while distinguishing accounts', () => {
  const planWork = 'chatgpt-plan-0123456789abcdef0123456789abcdef';
  const planPersonal = 'chatgpt-plan-fedcba9876543210fedcba9876543210';
  const customId = 'custom-11111111111111111111111111111111';
  const providers = [
    {
      provider: planWork,
      displayName: 'Подписка ChatGPT · Work (owner@example.com)',
      models: ['gpt-5'],
      modelDisplayNames: new Map([['gpt-5', 'GPT-5']]),
      error: null,
    },
    {
      provider: planPersonal,
      displayName: 'ChatGPT · second@example.com',
      models: ['gpt-5'],
      modelDisplayNames: new Map([['gpt-5', 'GPT-5']]),
      error: null,
    },
    {
      provider: customId,
      displayName: 'My Gateway',
      models: ['qwen-32b'],
      error: null,
    },
    {
      provider: 'deepseek',
      displayName: 'DeepSeek',
      models: ['deepseek-chat'],
      error: null,
    },
  ];

  const workLabel = formatCompactModelLabel({ provider: planWork, model: 'gpt-5' }, providers);
  const personalLabel = formatCompactModelLabel({ provider: planPersonal, model: 'gpt-5' }, providers);
  expect(formatCompactModelLabel({ provider: planPersonal, model: 'gpt-5' }, [...providers].reverse())).toBe(personalLabel);
  expect(workLabel).toBe('GPT-5 · Work #1');
  expect(personalLabel).toBe('GPT-5 · #2');
  expect(workLabel).not.toContain('@');
  expect(personalLabel).not.toContain('@');
  expect(workLabel).not.toContain('chatgpt-plan-');
  expect(workLabel).not.toBe(personalLabel);
  const reordered = [providers[1], providers[2], providers[0], providers[3]];
  expect(formatCompactModelLabel({ provider: planWork, model: 'gpt-5' }, reordered)).toBe(workLabel);
  expect(formatCompactModelLabel({ provider: planPersonal, model: 'gpt-5' }, reordered)).toBe(personalLabel);

  const sameNamedAccounts = [
    { ...providers[0], displayName: 'ChatGPT · Work (first@example.com)' },
    { ...providers[1], displayName: 'ChatGPT · Work (second@example.com)' },
  ];
  expect(formatCompactModelLabel({ provider: planWork, model: 'gpt-5' }, sameNamedAccounts)).toBe('GPT-5 · Work #1');
  expect(formatCompactModelLabel({ provider: planPersonal, model: 'gpt-5' }, sameNamedAccounts)).toBe('GPT-5 · Work #2');
  expect(formatCompactModelLabel({ provider: planPersonal, model: 'gpt-5' }, [...sameNamedAccounts].reverse())).toBe('GPT-5 · Work #2');


  const customLabel = formatCompactModelLabel({ provider: customId, model: 'qwen-32b' }, providers);
  expect(customLabel).toBe('My Gateway · qwen-32b');
  expect(customLabel).not.toContain('custom-');

  expect(formatCompactModelLabel({ provider: 'deepseek', model: 'deepseek-chat' }, providers)).toBe('deepseek-chat');
  const openRouter = { provider: 'openrouter', displayName: 'openrouter', models: [], error: null };
  const lazyCatalog = [...providers, openRouter];
  const selection = { provider: 'openrouter', model: 'deepseek-chat' };
  expect(formatCompactModelLabel(selection, lazyCatalog)).toBe('OpenRouter · deepseek-chat');
  expect(formatCompactModelLabel(selection, [...providers, { ...openRouter, models: ['deepseek-chat'] }])).toBe('OpenRouter · deepseek-chat');

  expect(formatCompactModelLabel(null, providers, 'Модель не выбрана')).toBe('Модель не выбрана');
});

it('localizes SessionDrawer and SearchModal in EN/RU without dead note actions', async () => {
  vi.stubGlobal('fetch', vi.fn(async (url: string) => {
    if (url === '/ui/api/session/security') {
      return new Response(JSON.stringify({
        session_id: 's1',
        revision: 'rev-1',
        policy: { profile: 'sandbox' },
        tools: { state: { fs: true, shell: false, web: false, project: false, img: false, tts: false, stt: false } },
      }));
    }
    return new Response(JSON.stringify({ runs: [] }));
  }));

  render(
    <>
      <SessionDrawer
        isOpen
        onClose={() => undefined}
        sessionId="s1"
        sessionHeader="X-Slavik-Session"
        mode="ask"
        modelLabel="deepseek-chat"
        selectedModelValue="deepseek::deepseek-chat"
      />
      <SearchModal
        isOpen
        onClose={() => undefined}
        chats={[]}
        onNewChat={() => undefined}
      />
    </>,
  );

  await screen.findByText('Session Controls');
  expect(screen.getByText('Discuss · Mode is selected by the message input.')).toBeTruthy();
  expect(screen.queryByText('Create a new note')).toBeNull();
  expect(screen.getByText('Start a new conversation')).toBeTruthy();

  act(() => { setLanguage('ru'); });
  expect(screen.getByText('Доступ текущего чата')).toBeTruthy();
  expect(screen.getByText('Обсудить · Режим выбирается у поля сообщения.')).toBeTruthy();
  expect(screen.getByText('Начать новый разговор')).toBeTruthy();
  expect(screen.getByText('Ничего не найдено')).toBeTruthy();
});
