import { useEffect, useState } from 'react';

import {
  bridgeTargetStateLine,
  browserTargetStateLine,
  classifyTargetState,
  type TargetStateFact,
} from '../target-state';

type LoadState =
  | { kind: 'loading' }
  | { kind: 'denied' }
  | { kind: 'failed' }
  | { kind: 'loaded'; fact: TargetStateFact };

// Honest computer/browser target state for the computer
// environment. The fact is fetched from the owner-only
// the target-state endpoint on mount and on window focus; between
// fetches the line carries its server read time and is marked
// stale past the bound instead of posing as current. A denial
// (member/automation) renders nothing: the UI asserts no target
// state for a principal the server does not serve it to. A failed
// fetch is unknown, never a clean state.
export function TargetStateNotice() {
  const [load, setLoad] = useState<LoadState>({ kind: 'loading' });
  const [, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    const loadFact = async () => {
      try {
        const response = await fetch('/ui/api/target-state', {
          signal: controller.signal,
        });
        if (cancelled) {
          return;
        }
        if (response.status === 401 || response.status === 403) {
          setLoad({ kind: 'denied' });
          return;
        }
        if (!response.ok) {
          setLoad({ kind: 'failed' });
          return;
        }
        const payload: unknown = await response.json();
        if (!cancelled) {
          setLoad({ kind: 'loaded', fact: classifyTargetState(payload) });
        }
      } catch {
        if (!cancelled) {
          setLoad({ kind: 'failed' });
        }
      }
    };
    void loadFact();
    const onFocus = () => { void loadFact(); };
    window.addEventListener('focus', onFocus);
    // Re-evaluate staleness wording while mounted; the fact itself
    // is only refreshed by a fetch, never by the tick.
    const interval = window.setInterval(() => setTick((value) => value + 1), 15_000);
    return () => {
      cancelled = true;
      controller.abort();
      window.removeEventListener('focus', onFocus);
      window.clearInterval(interval);
    };
  }, []);

  if (load.kind === 'denied') {
    return null;
  }
  if (load.kind === 'loading') {
    return <p className="w-full text-xs text-zinc-400">Состояние компьютера: проверяю…</p>;
  }
  const now = new Date();
  const lines = load.kind === 'failed'
    ? [{ text: 'Состояние компьютера неизвестно: ответ не получен.', tone: 'warn' as const }]
    : [
      bridgeTargetStateLine(load.fact.bridge, now),
      browserTargetStateLine(load.fact),
    ].filter((line) => line !== null);
  if (lines.length === 0) {
    return null;
  }
  return <>
    {lines.map((line) => <p
      key={line.text}
      className={`w-full text-xs ${line.tone === 'warn' ? 'text-amber-200' : 'text-zinc-400'}`}
    >{line.text}</p>)}
  </>;
}
