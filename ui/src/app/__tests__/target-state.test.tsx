import { act, cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { TargetStateNotice } from '../components/target-state';
import {
  bridgeTargetStateLine,
  browserTargetStateLine,
  classifyBrowserTargetState,
  classifyTargetState,
  targetStateProblems,
} from '../target-state';

const response = (payload: unknown, status = 200) => new Response(JSON.stringify(payload), { status });
const now = new Date('2026-12-16T10:00:00Z');
const fresh = '2026-12-16T09:59:30Z';

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('classifyTargetState', () => {
  it('reads a known bridge fact with its count and read time', () => {
    const fact = classifyTargetState({
      ok: true,
      bridge: { state: 'known', unconfirmed_stop_count: 2, reason: 'ok', error: null, read_at: fresh },
      browser: null,
    });
    expect(fact.bridge).toEqual({ kind: 'known', unconfirmedStopCount: 2, readAt: fresh });
    // Explicit null is the older server's missing fact: unknown.
    expect(fact.browser.kind).toBe('unknown');
  });

  it('never reads a malformed count as a value', () => {
    for (const count of [true, 1.5, -1, '0', null]) {
      const fact = classifyTargetState({
        bridge: { state: 'known', unconfirmed_stop_count: count, read_at: fresh },
      });
      expect(fact.bridge.kind).toBe('unknown');
    }
  });

  it('absent bridge asserts nothing, unreadable bridge is unknown', () => {
    expect(classifyTargetState({ ok: true }).bridge).toEqual({ kind: 'absent' });
    expect(classifyTargetState({ bridge: 'ready' }).bridge.kind).toBe('unknown');
    expect(classifyTargetState(null).bridge.kind).toBe('unknown');
    expect(classifyTargetState({ bridge: { state: 'ready', read_at: fresh } }).bridge.kind)
      .toBe('unknown');
  });

  it('browser field absence asserts nothing; null is explicit unknown', () => {
    expect(classifyTargetState({}).browser).toEqual({ kind: 'absent' });
    expect(browserTargetStateLine(classifyTargetState({}).browser, now)).toBeNull();
    expect(classifyTargetState({ browser: null }).browser.kind).toBe('unknown');
    expect(browserTargetStateLine(classifyTargetState({ browser: null }).browser, now)?.text)
      .toContain('Браузер: состояние неизвестно');
  });

  it('reads a known browser fact with session, lease and read time', () => {
    const fact = classifyBrowserTargetState({
      state: 'known', session: 'present', lease: 'held_by_session',
      profile_class: 'owner', reason: 'ok', read_at: fresh,
    });
    expect(fact).toEqual({
      kind: 'known', session: 'present', lease: 'held_by_session', readAt: fresh,
    });
  });

  it('unreadable or inconsistent browser facts are unknown, never clean', () => {
    const unreadable: unknown[] = [
      'ready',
      { state: 'ready', session: 'absent', lease: 'not_held', read_at: fresh },
      { state: 'known', session: 'maybe', lease: 'not_held', read_at: fresh },
      { state: 'known', session: 'absent', lease: 'free', read_at: fresh },
      // Inconsistent pairs are not a fact the projection emits.
      { state: 'known', session: 'absent', lease: 'held_by_session', read_at: fresh },
      { state: 'known', session: 'present', lease: 'not_held', read_at: fresh },
      { state: 'known', session: 'absent', lease: 'unknown', read_at: fresh },
      { state: 'unknown', session: 'absent', lease: 'not_held', read_at: fresh },
    ];
    for (const browser of unreadable) {
      expect(classifyBrowserTargetState(browser).kind).toBe('unknown');
    }
  });
});

describe('bridgeTargetStateLine', () => {
  it('known zero claims only the answered read, with freshness', () => {
    const line = bridgeTargetStateLine(
      { kind: 'known', unconfirmedStopCount: 0, readAt: fresh }, now,
    );
    expect(line?.tone).toBe('muted');
    expect(line?.text).toContain('Компьютер отвечает');
    expect(line?.text).toContain('Неподтверждённых остановок процессов рабочего стола нет');
    expect(line?.text).toContain('обновлено');
    expect(line?.text).not.toContain('устареть');
  });

  it('known unconfirmed stops warn with the count', () => {
    const line = bridgeTargetStateLine(
      { kind: 'known', unconfirmedStopCount: 3, readAt: fresh }, now,
    );
    expect(line?.tone).toBe('warn');
    expect(line?.text).toContain('Неподтверждённых остановок процессов рабочего стола: 3');
  });

  it('unknown and not_configured are explicit, absent is silent', () => {
    expect(bridgeTargetStateLine({ kind: 'unknown', readAt: fresh }, now)?.text)
      .toContain('Состояние компьютера неизвестно');
    expect(bridgeTargetStateLine({ kind: 'not_configured', readAt: fresh }, now)?.text)
      .toContain('не настроено');
    expect(bridgeTargetStateLine({ kind: 'absent' }, now)).toBeNull();
  });

  it('a stale or untimed fact is not presented as current', () => {
    const stale = bridgeTargetStateLine(
      { kind: 'known', unconfirmedStopCount: 0, readAt: '2026-12-16T09:50:00Z' }, now,
    );
    expect(stale?.text).toContain('данные могли устареть');
    const untimed = bridgeTargetStateLine(
      { kind: 'known', unconfirmedStopCount: 0, readAt: null }, now,
    );
    expect(untimed?.text).toContain('Время обновления неизвестно');
  });
});

describe('browserTargetStateLine', () => {
  it('present session with held lease claims only the scoped fact', () => {
    const line = browserTargetStateLine(
      { kind: 'known', session: 'present', lease: 'held_by_session', readAt: fresh }, now,
    );
    expect(line?.tone).toBe('muted');
    expect(line?.text).toContain('живая сессия вашего профиля');
    expect(line?.text).toContain('lease профиля удерживается этой сессией');
    expect(line?.text).toContain('обновлено');
    expect(line?.text).not.toContain('устареть');
  });

  it('absent clean profile is scoped to this server', () => {
    const line = browserTargetStateLine(
      { kind: 'known', session: 'absent', lease: 'not_held', readAt: fresh }, now,
    );
    expect(line?.tone).toBe('muted');
    expect(line?.text).toContain('живой сессии вашего профиля в этом сервере нет');
  });

  it('unconfirmed lease warns with or without a live session', () => {
    for (const session of ['present', 'absent'] as const) {
      const line = browserTargetStateLine(
        { kind: 'known', session, lease: 'unconfirmed', readAt: fresh }, now,
      );
      expect(line?.tone).toBe('warn');
      expect(line?.text).toContain('не подтверждённо освобождён');
      expect(line?.text).toContain('прежний браузер мог ещё работать');
    }
  });

  it('present session with unknown lease warns; unknown fact is muted', () => {
    const line = browserTargetStateLine(
      { kind: 'known', session: 'present', lease: 'unknown', readAt: fresh }, now,
    );
    expect(line?.tone).toBe('warn');
    expect(line?.text).toContain('состояние lease неизвестно');
    const unknown = browserTargetStateLine({ kind: 'unknown', readAt: fresh }, now);
    expect(unknown?.tone).toBe('muted');
    expect(unknown?.text).toContain('Браузер: состояние неизвестно');
    expect(browserTargetStateLine({ kind: 'absent' }, now)).toBeNull();
  });

  it('a stale browser fact is not presented as current', () => {
    const line = browserTargetStateLine(
      { kind: 'known', session: 'absent', lease: 'not_held', readAt: '2026-12-16T09:50:00Z' },
      now,
    );
    expect(line?.text).toContain('данные могли устареть');
  });
});

describe('TargetStateNotice', () => {
  it('renders the bridge fact and explicit browser unknown for a null fact', async () => {
    const fetcher = vi.fn(async () => response({
      ok: true,
      bridge: {
        state: 'known', unconfirmed_stop_count: 1, reason: 'ok', error: null,
        read_at: new Date().toISOString(),
      },
      browser: null,
    }));
    vi.stubGlobal('fetch', fetcher);
    render(<TargetStateNotice />);
    await act(async () => { await Promise.resolve(); });
    expect(fetcher).toHaveBeenCalledWith('/ui/api/target-state', expect.anything());
    expect(screen.getByText(/Неподтверждённых остановок процессов рабочего стола: 1/)).toBeTruthy();
    expect(screen.getByText(/Браузер: состояние неизвестно/)).toBeTruthy();
  });

  it('renders the browser session/lease fact', async () => {
    const fetcher = vi.fn(async () => response({
      ok: true,
      bridge: {
        state: 'known', unconfirmed_stop_count: 0, reason: 'ok', error: null,
        read_at: new Date().toISOString(),
      },
      browser: {
        state: 'known', session: 'present', lease: 'held_by_session',
        profile_class: 'owner', reason: 'ok', read_at: new Date().toISOString(),
      },
    }));
    vi.stubGlobal('fetch', fetcher);
    render(<TargetStateNotice />);
    await act(async () => { await Promise.resolve(); });
    expect(screen.getByText(/живая сессия вашего профиля/)).toBeTruthy();
    expect(screen.queryByText(/Браузер: состояние неизвестно/)).toBeNull();
  });

  it('renders nothing on denial instead of asserting a state', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => response({ error: 'owner_required' }, 403)));
    const { container } = render(<TargetStateNotice />);
    await act(async () => { await Promise.resolve(); });
    expect(container.textContent).toBe('');
  });


  it('a delayed earlier answer never overwrites a fresher one', async () => {
    const pending: Array<(value: Response) => void> = [];
    vi.stubGlobal('fetch', vi.fn(
      () => new Promise<Response>((resolve) => { pending.push(resolve); }),
    ));
    render(<TargetStateNotice />);
    // Focus refetch starts before the mount request resolves.
    await act(async () => { window.dispatchEvent(new Event('focus')); });
    expect(pending).toHaveLength(2);
    const payload = (count: number) => response({
      ok: true,
      bridge: {
        state: 'known', unconfirmed_stop_count: count, reason: 'ok', error: null,
        read_at: new Date().toISOString(),
      },
      browser: null,
    });
    // The fresher answer (count 1) lands first, the delayed earlier
    // answer (count 0) after it: the warning must survive.
    await act(async () => { pending[1](payload(1)); });
    expect(screen.getByText(/Неподтверждённых остановок процессов рабочего стола: 1/))
      .toBeTruthy();
    await act(async () => { pending[0](payload(0)); });
    expect(screen.getByText(/Неподтверждённых остановок процессов рабочего стола: 1/))
      .toBeTruthy();
    expect(screen.queryByText(/остановок процессов рабочего стола нет/)).toBeNull();
  });

  it('a failed fetch is unknown, never a clean state', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new Error('network'); }));
    render(<TargetStateNotice />);
    await act(async () => { await Promise.resolve(); });
    expect(screen.getByText(/Состояние компьютера неизвестно/)).toBeTruthy();
    expect(screen.queryByText(/Компьютер отвечает/)).toBeNull();
  });
});

describe('targetStateProblems', () => {
  it('healthy computer and browser produce no notifications', () => {
    const fact = classifyTargetState({
      bridge: { state: 'known', unconfirmed_stop_count: 0, read_at: fresh },
      browser: { state: 'known', session: 'present', lease: 'held_by_session', read_at: fresh },
    });
    expect(targetStateProblems(fact, now)).toEqual([]);
  });
  it('not configured and no browser session are real problems', () => {
    const fact = classifyTargetState({
      bridge: { state: 'not_configured', read_at: fresh },
      browser: { state: 'known', session: 'absent', lease: 'not_held', read_at: fresh },
    });
    expect(targetStateProblems(fact, now).map((p) => p.id)).toEqual(['bridge', 'browser']);
  });
  it('unknown browser alone is not a notification', () => {
    const fact = classifyTargetState({
      bridge: { state: 'known', unconfirmed_stop_count: 0, read_at: fresh },
      browser: null,
    });
    expect(targetStateProblems(fact, now)).toEqual([]);
  });
});
