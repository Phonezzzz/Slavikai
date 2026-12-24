import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { HistorySidebar } from '../components/history-sidebar';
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
    fireEvent.click(screen.getByRole('button', { name: 'Olive' }));
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#2A2E22');
    fireEvent.click(screen.getByRole('button', { name: 'Save changes' }));
    await screen.findByText('Settings saved.');
    expect(posts).toEqual([{ appearance: { user_message_color: 'olive' } }]);

    view.rerender(
      <div data-ui-theme="warm">
        <Settings isOpen={false} onClose={() => undefined} />
      </div>,
    );
    expect(root.dataset.uiTheme).toBe('warm');
    expect(root.style.getPropertyValue('--user-message-bg')).toBe('#2A2E22');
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
