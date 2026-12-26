import { useCallback, useEffect, useRef, useState } from 'react';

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
export function useTargetState(): { load: LoadState; reload: () => void } {
  const [load, setLoad] = useState<LoadState>({ kind: 'loading' });
  const [, setTick] = useState(0);
  const requestSeqRef = useRef(0);
  const controllerRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  const loadFact = useCallback(async () => {
    const seq = ++requestSeqRef.current;
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    const isCurrent = () => mountedRef.current && seq === requestSeqRef.current;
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
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadFact();
    const onFocus = () => { void loadFact(); };
    window.addEventListener('focus', onFocus);
    // Re-evaluate staleness wording while mounted; the fact itself
    // is only refreshed by a fetch, never by the tick.
    const interval = window.setInterval(() => setTick((value) => value + 1), 15_000);
    return () => {
      mountedRef.current = false;
      requestSeqRef.current += 1;
      controllerRef.current?.abort();
      window.removeEventListener('focus', onFocus);
      window.clearInterval(interval);
    };
  }, [loadFact]);

  return { load, reload: () => { void loadFact(); } };
}

export function TargetStateNotice({ showDenied = false }: { showDenied?: boolean } = {}) {
  const { load } = useTargetState();
  if (load.kind === 'denied') {
    return showDenied
      ? <p className="w-full text-[11px] leading-4 text-zinc-500">Состояние компьютера и браузера недоступно для этого аккаунта.</p>
      : null;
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
