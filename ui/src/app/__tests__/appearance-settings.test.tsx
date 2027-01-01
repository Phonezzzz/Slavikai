import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { HistorySidebar } from '../components/history-sidebar';
import { parseUserMessageColor, resolveUserMessageColor, userMessageForeground } from '../session-payload';
import { Settings } from '../components/Settings';

const SETTINGS_URL = '/ui/api/settings';
const EMBEDDINGS_URL = '/ui/api/embeddings/status';

function json(payload: unknown): Response {
  return new Response(JSON.stringify(payload), { status: 200 });
}

function settingsPayload(appearance: Record<string, string>) {
  return {
    settings: {
      preferences_etag: '"preferences-fixture-0"',
      preferences_subject: 'fixture',
      can_manage_installation: true,
      personalization: { tone: 'balanced', system_prompt: 'saved' },
      appearance,
      providers: [],
    },
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

describe('appearance preview', () => {
  it('accepts RGB and old presets but rejects malformed settings', () => {
    expect(parseUserMessageColor(settingsPayload({ theme: 'warm', user_message_color: '#fE019A' }))).toBe('#fE019A');
    expect(resolveUserMessageColor('brown')).toBe('#3A2A20');
    expect(resolveUserMessageColor('#c0ffee')).toBe('#c0ffee');
    for (const invalid of ['#123', '#12345678', 'transparent', 'toString', '#123456\n']) {
      expect(parseUserMessageColor(settingsPayload({ user_message_color: invalid }))).toBe('graphite');
    }
    expect(userMessageForeground('#FFFFFF')).toBe('#000000');
    expect(userMessageForeground('#000000')).toBe('#FFFFFF');
    expect(userMessageForeground('#FF0000')).toBe('#000000');
    expect(userMessageForeground('#0000FF')).toBe('#FFFFFF');
  });

  it('loads the already saved custom RGB value and restores contrast on unsaved changes', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url === SETTINGS_URL) return json(settingsPayload({ theme: 'default', user_message_color: '#FFFFFF' }));
      if (url === EMBEDDINGS_URL) return json({ model: 'local', state: 'ready' });
      throw new Error(`Unexpected URL: ${url}`);
    }));
    const view = render(<div data-ui-theme="default"><Settings isOpen onClose={() => undefined} /></div>);
    const root = view.container.firstElementChild as HTMLElement;
    fireEvent.click(await screen.findByRole('button', { name: 'Appearance' }));
    const picker = screen.getByLabelText('Custom RGB color') as HTMLInputElement;
    expect(picker.value).toBe('#ffffff');
    expect(root.style.getPropertyValue('--user-message-fg')).toBe('#000000');
    fireEvent.change(picker, { target: { value: '#000000' } });
    expect(root.style.getPropertyValue('--user-message-fg')).toBe('#FFFFFF');
    view.rerender(<div data-ui-theme="default"><Settings isOpen={false} onClose={() => undefined} /></div>);
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#FFFFFF');
    expect(root.style.getPropertyValue('--user-message-fg')).toBe('#000000');
  });

  it('previews theme and message color on the app root and rolls back on close without saving', async () => {
    vi.stubGlobal('fetch', vi.fn(async (url: string) => {
      if (url === SETTINGS_URL) {
        return json(settingsPayload({ theme: 'default', user_message_color: 'graphite' }));
      }
      if (url === EMBEDDINGS_URL) return json({ model: 'local', state: 'ready' });
      throw new Error(`Unexpected URL: ${url}`);
    }));
    const view = render(
      <div data-ui-theme="default">
        <Settings isOpen onClose={() => undefined} />
      </div>,
    );
    const root = view.container.firstElementChild as HTMLElement;
    fireEvent.click(await screen.findByRole('button', { name: 'Appearance' }));
    fireEvent.click(screen.getByRole('button', { name: 'Warm' }));
    expect(root.dataset.uiTheme).toBe('warm');
    fireEvent.click(screen.getByRole('button', { name: 'Burgundy' }));
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#352227');

    view.rerender(
      <div data-ui-theme="default">
        <Settings isOpen={false} onClose={() => undefined} />
      </div>,
    );
    expect(root.dataset.uiTheme).toBe('default');
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#303030');
  });

  it('saves only the changed appearance field and keeps the preview after close', async () => {
    const posts: Array<Record<string, unknown>> = [];
    let appearance = { theme: 'warm', user_message_color: 'graphite' };
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (url === SETTINGS_URL) {
        if (init?.method === 'POST') {
          const body = JSON.parse(String(init.body)) as Record<string, unknown>;
          posts.push(body);
          appearance = { ...appearance, ...(body.appearance as Record<string, string>) };
        }
        return json(settingsPayload(appearance));
      }
      if (url === EMBEDDINGS_URL) return json({ model: 'local', state: 'ready' });
      throw new Error(`Unexpected URL: ${url}`);
    }));
    const view = render(
      <div data-ui-theme="warm">
        <Settings isOpen onClose={() => undefined} />
      </div>,
    );
    const root = view.container.firstElementChild as HTMLElement;
    fireEvent.click(await screen.findByRole('button', { name: 'Appearance' }));
    fireEvent.change(screen.getByLabelText('Custom RGB color'), { target: { value: '#fefefe' } });
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#FEFEFE');
    expect(root.style.getPropertyValue('--user-message-fg')).toBe('#000000');
    expect(screen.getByText('Your message').style.color).toBe('rgb(0, 0, 0)');
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }));
    await screen.findByText('Settings saved.');
    expect(posts).toEqual([{ appearance: { user_message_color: '#FEFEFE' } }]);

    view.rerender(
      <div data-ui-theme="warm">
        <Settings isOpen={false} onClose={() => undefined} />
      </div>,
    );
    expect(root.dataset.uiTheme).toBe('warm');
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#FEFEFE');
  });
});

describe('history sidebar', () => {
  it('hides the folders section without folders and deletes through the chat menu', () => {
    const onDeleteChat = vi.fn();
    render(
      <HistorySidebar
        chats={[{ id: 'c1', title: 'First chat', messageCount: 2, date: '2026-12-24', group: 'today' }]}
        folders={[]}
        onDeleteChat={onDeleteChat}
      />,
    );
    expect(screen.queryByText('Folders')).toBeNull();
    expect(screen.queryByText('No folders yet')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Delete chat' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Chat actions' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete chat' }));
    expect(onDeleteChat).toHaveBeenCalledWith('c1');
  });

  it('collapses to compact mode and persists the preference', () => {
    render(<HistorySidebar chats={[]} folders={[{ id: 'f1', name: 'Work' }]} />);
    expect(screen.getByText('Folders')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Collapse sidebar' }));
    expect(screen.getByRole('button', { name: 'Expand sidebar' })).toBeTruthy();
    expect(window.localStorage.getItem('slavikai.sidebar-compact')).toBe('1');
    fireEvent.click(screen.getByRole('button', { name: 'Expand sidebar' }));
    expect(screen.getByRole('button', { name: 'Collapse sidebar' })).toBeTruthy();
    expect(window.localStorage.getItem('slavikai.sidebar-compact')).toBe('0');
  });
});
