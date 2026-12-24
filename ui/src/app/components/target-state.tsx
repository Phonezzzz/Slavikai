import { useEffect, useRef, useState } from 'react';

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
// environment. The fact is fetched from the verified-owner-only
// target-state endpoint on mount and on window focus; between
// fetches the line carries its server read time and is marked
// stale past the bound instead of posing as current. Overlapping
// fetches are sequenced: only the latest request may write state,
// so a delayed earlier answer never overwrites a fresher one. A
// denial (member/automation) renders nothing: the UI asserts no
// target state for a principal the server does not serve it to. A
// failed fetch is unknown, never a clean state.
export function TargetStateNotice() {
  const [load, setLoad] = useState<LoadState>({ kind: 'loading' });
  const [, setTick] = useState(0);
  const requestSeqRef = useRef(0);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let cancelled = false;
    const loadFact = async () => {
      const seq = ++requestSeqRef.current;
      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      const isCurrent = () => !cancelled && seq === requestSeqRef.current;
      try {
        const response = await fetch('/ui/api/target-state', {
          signal: controller.signal,
        });
        if (!isCurrent()) {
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
        if (isCurrent()) {
          setLoad({ kind: 'loaded', fact: classifyTargetState(payload) });
        }
      } catch {
        if (isCurrent()) {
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
      requestSeqRef.current += 1;
      controllerRef.current?.abort();
      window.removeEventListener('focus', onFocus);
      window.clearInterval(interval);
    };
  }, []);

  if (load.kind === 'denied') {
    return null;
  }
  if (load.kind === 'loading') {
    return <p className="w-full text-[11px] leading-4 text-zinc-500">Состояние компьютера: проверяю…</p>;
  }
  const now = new Date();
  const lines = load.kind === 'failed'
    ? [{ text: 'Состояние компьютера неизвестно: ответ не получен.', tone: 'warn' as const }]
    : [
      bridgeTargetStateLine(load.fact.bridge, now),
      browserTargetStateLine(load.fact.browser, now),
    ].filter((line) => line !== null);
  if (lines.length === 0) {
    return null;
  }
  return <>
    {lines.map((line) => <p
      key={line.text}
      className={`w-full text-[11px] leading-4 ${line.tone === 'warn' ? 'text-amber-200/90' : 'text-zinc-500'}`}
    >{line.text}</p>)}
  </>;
}
