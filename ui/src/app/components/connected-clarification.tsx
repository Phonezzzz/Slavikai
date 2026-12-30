import { useEffect, useRef, useState } from 'react';
import { clarificationRun, clarifyConnectedRun, readClarificationTarget, type ClarificationResult, type ClarificationTarget } from '../connected-projects';
import type { UiDecision } from '../types';
import { useLanguage } from '../language';

export function ConnectedClarification({ sessionId, decision, qualified, busy, onBusyChange }: {
  sessionId: string;
  decision: UiDecision | null;
  qualified: boolean;
  busy: boolean;
  onBusyChange: (busy: boolean) => void;
}) {
  const { language } = useLanguage();
  const ru = language === 'ru';
  const runId = qualified ? clarificationRun(decision) : null;
  const decisionId = decision?.id ?? null;
  const scope = runId && decisionId ? JSON.stringify([runId, decisionId]) : null;
  const live = useRef({ scope, busy });
  live.current = { scope, busy };
  const [eligibility, setEligibility] = useState<{ scope: string; target: ClarificationTarget | null; error?: string } | null>(null);
  const [opened, setOpened] = useState<string | null>(null);
  const [content, setContent] = useState('');
  const [pending, setPending] = useState(false);
  const [notice, setNotice] = useState<{ oldRun: string; decisionId: string; result?: ClarificationResult; error?: string } | null>(null);
  const inflight = useRef<AbortController | null>(null);
  const attempted = useRef(new Set<string>());
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; inflight.current?.abort(); onBusyChange(false); };
  }, [onBusyChange]);

  useEffect(() => {
    setEligibility(null);
    if (!scope || !runId || !decisionId || busy) return;
    const controller = new AbortController();
    void readClarificationTarget(sessionId, runId, decisionId, controller.signal).then(target => {
      if (!controller.signal.aborted && live.current.scope === scope) setEligibility({ scope, target });
    }).catch(error => {
      if (!controller.signal.aborted && live.current.scope === scope) setEligibility({scope,target:null,error:error instanceof Error ? error.message : String(error)});
    });
    return () => controller.abort();
  }, [scope, sessionId, runId, decisionId, busy]);
  const eligible = scope !== null && eligibility?.scope === scope && eligibility.target !== null;

  const submit = async () => {
    if (!scope || !runId || !decisionId || !eligible || !eligibility?.target || opened !== scope || !content.trim() || busy || inflight.current || attempted.current.has(scope)) return;
    const controller = new AbortController();
    inflight.current = controller;
    setPending(true); onBusyChange(true); setNotice(null);
    const supplemental = content.trim();
    try {
      const target = eligibility.target;
      if (controller.signal.aborted || live.current.scope !== scope || live.current.busy) return;
      // Once the POST has been initiated, do not offer a second attempt for
      // this old decision even if the network response is lost.
      attempted.current.add(scope);
      const result = await clarifyConnectedRun(sessionId, target, supplemental, crypto.randomUUID(), controller.signal);
      if (mounted.current && !controller.signal.aborted) {
        setNotice({ oldRun: runId, decisionId, result });
        setOpened(null); setContent('');
      }
    } catch (error) {
      if (mounted.current && !controller.signal.aborted) setNotice({ oldRun: runId, decisionId,
        error: error instanceof Error ? error.message : String(error) });
    } finally {
      if (mounted.current && inflight.current === controller) {
        inflight.current = null; setPending(false); onBusyChange(false);
      }
    }
  };
  if (!scope && !notice && !pending) return null;
  const attemptedCurrent = scope ? attempted.current.has(scope) : false;
  return <section className="mx-auto w-full max-w-3xl px-4 py-1 text-xs" aria-label="Connected task clarification">
    {scope && !eligible && !attemptedCurrent && eligibility?.scope === scope && <p className="text-zinc-400">
      {eligibility.error ?? (ru ? 'Уточнение недоступно: безопасный префикс не подтверждён.' : 'Clarification unavailable: safe prefix not confirmed.')}
    </p>}
    {eligible && !attemptedCurrent && opened !== scope && <button type="button" aria-label="Clarify task"
      disabled={busy || pending} onClick={() => { setOpened(scope); setContent(''); }}
      className="rounded-full bg-zinc-800 px-3 py-1.5 text-zinc-200 disabled:opacity-50">
      {ru ? 'Уточнить задачу' : 'Clarify task'}
    </button>}
    {eligible && opened === scope && !attemptedCurrent && <div className="space-y-2 rounded-xl border border-zinc-800 p-3">
      <p className="text-zinc-400">{ru ? 'Уточнение не подтверждает действие. Сервер проверит безопасный префикс, остановит старый запуск и создаст новую ревизию той же задачи.' : 'Clarification is not an approval. The server checks the safe prefix, stops the old run and creates a new revision of the same task.'}</p>
      <p className="text-zinc-400">{ru ? 'Запуск' : 'Run'}: {runId} · {ru ? 'Версия' : 'Version'}: {eligibility?.target?.expected_run_version}</p>
      <textarea aria-label="Supplemental requirement" value={content} maxLength={20000} rows={3} disabled={busy || pending}
        onChange={event => setContent(event.target.value)} className="w-full rounded-lg bg-zinc-950 p-2 text-zinc-200" />
      <button type="button" aria-label="Submit clarification" disabled={busy || pending || !content.trim()} onClick={() => void submit()}
        className="rounded-full bg-zinc-100 px-3 py-1.5 text-zinc-900 disabled:opacity-50">{ru ? 'Отправить уточнение' : 'Submit clarification'}</button>
      <button type="button" disabled={pending} className="ml-2 text-zinc-400" onClick={() => setOpened(null)}>{ru ? 'Отмена' : 'Cancel'}</button>
    </div>}
    {pending && <p role="status" className="text-zinc-400">{ru ? 'Проверка и уточнение задачи…' : 'Checking and clarifying task…'}</p>}
    {notice && <div role={notice.error ? 'alert' : 'status'} className={notice.error ? 'text-amber-300' : 'text-zinc-300'}>
      <p>{ru ? 'Старый запуск' : 'Old run'}: {notice.oldRun}</p>
      {notice.result ? <><p>{ru ? 'Новый запуск' : 'New run'}: {notice.result.task_run_id}</p><p>{ru ? 'Задача' : 'Task'}: {notice.result.task_id} · {ru ? 'Ревизия' : 'Revision'}: {notice.result.task_revision}</p></>
        : <p>{notice.error} {ru ? 'Проверьте состояние запуска; автоматического повтора или подтверждения не будет.' : 'Inspect the run state; no automatic retry or approval.'}</p>}
    </div>}
  </section>;
}
