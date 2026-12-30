import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { RecoveryRunsView } from '../components/recovery-runs-view';
import { setLanguage } from '../language';

const json = (body: unknown) => new Response(JSON.stringify(body));
const session = 'A';
const run = { task_run_id: 'run-a', recovery_prior_state: 'running', recovery_occurred_at: '2026-11-07' };
afterEach(() => { cleanup(); vi.unstubAllGlobals(); setLanguage('en'); });

it('reads the selected run and pages its evidence using the originating session', async () => {
  setLanguage('ru');
  const fetch = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url.endsWith('/recovery')) return json({ runs: [run], next_cursor: 'run-cursor' });
    if (url.endsWith('?after=run-cursor')) {
      return json({ runs: [{ ...run, task_run_id: 'run-b' }], next_cursor: null });
    }
    if (url.endsWith('/run-b/recovery-evidence')) return json({
      operations: [], next_cursor: null, external_effects: 'unreconciled',
      recovery_reason: 'server_restart_requires_reconciliation', submission: null,
    });
    if (url.endsWith('?after=cursor')) return json({
      operations: [], next_cursor: null, external_effects: 'unreconciled',
      recovery_reason: 'server_restart_requires_reconciliation',
      submission: { submission_id: 'submission-a', version: 2, kind: 'auto', content_digest: 'report-digest', has_failure: true },
    });
    return json({
      operations: [{
        operation_id: 'op', tool_attempt_id: 'attempt', request_path: 'script.py',
        publication: 'published', publication_source: 'observation',
        publication_snapshot_sha256: 'digest', publication_snapshot_source: 'workspace_root_marker',
        publication_cleanup_warning: true,
        observation: {
          exit_code: null, capture_error: null, timed_out: true,
          stdout_bytes_seen: 20, stdout_bytes_retained: 10, stdout_eof: true,
          stderr_bytes_seen: 3, stderr_bytes_retained: 3, stderr_eof: false,
        },
      }],
      next_cursor: 'cursor', external_effects: 'unreconciled',
      recovery_reason: 'server_restart_requires_reconciliation',
      submission: { submission_id: 'submission-a', version: 2, kind: 'auto', content_digest: 'report-digest', has_failure: true },
    });
  });
  vi.stubGlobal('fetch', fetch);
  setLanguage('ru');
  render(<RecoveryRunsView sessionId="A" sessionHeader="X-Test" />);
  fireEvent.click(screen.getByRole('button', { name: 'Показать запуски для сверки' }));
  fireEvent.click(await screen.findByRole('button', { name: /run-a/ }));
  expect(await screen.findByText(/SHA-256: digest/)).toBeTruthy();
  expect(screen.getByText(/Сервер перезапустился до завершения запуска/)).toBeTruthy();
  expect(screen.getByText('ID результата: submission-a')).toBeTruthy();
  expect(screen.getByText('SHA-256 результата: report-digest')).toBeTruthy();
  expect(screen.getByText('В результате отмечен сбой.')).toBeTruthy();
  expect(screen.getByText(/Приёмка требует отдельного подтверждения/)).toBeTruthy();
  expect(screen.getByText('Время выполнения истекло.')).toBeTruthy();
  expect(screen.getByText('После публикации очистка завершилась с ошибкой.')).toBeTruthy();
  expect(screen.getByText('stdout: сохранено 10 из 20 прочитанных байтов · EOF достигнут')).toBeTruthy();
  expect(screen.getByText('stderr: сохранено 3 из 3 прочитанных байтов · EOF не достигнут')).toBeTruthy();
  act(() => { setLanguage('en'); });
  expect(screen.getByText('stdout: retained 10 of 20 bytes read · EOF reached')).toBeTruthy();
  expect(screen.getByText('stderr: retained 3 of 3 bytes read · EOF not reached')).toBeTruthy();
  expect(screen.getByText('External effects: unreconciled')).toBeTruthy();
  act(() => { setLanguage('ru'); });

  fireEvent.click(screen.getByRole('button', { name: 'Следующая страница свидетельств' }));
  expect(screen.queryByText(/Сохранённых попыток нет/)).toBeNull();
  await act(async () => {});
  expect(screen.getByText(/SHA-256: digest/)).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Следующая страница запусков' }));
  await screen.findByRole('button', { name: /run-b/ });
  expect(screen.getByRole('button', { name: /run-a/ })).toBeTruthy();
  expect(screen.getByText(/SHA-256: digest/)).toBeTruthy();
  expect(fetch.mock.calls.map(([url]) => url)).toEqual([
    `/ui/api/sessions/${session}/runs/recovery`,
    `/ui/api/sessions/${session}/runs/${run.task_run_id}/recovery-evidence`,
    `/ui/api/sessions/${session}/runs/${run.task_run_id}/recovery-evidence?after=cursor`,
    `/ui/api/sessions/${session}/runs/recovery?after=run-cursor`,
  ]);
  fireEvent.click(screen.getByRole('button', { name: /run-b/ }));
  await screen.findByText('Сохранённого результата для сверки нет.');
  expect(screen.getByText(/Внешние эффекты всё ещё требуют сверки/)).toBeTruthy();
  expect(screen.queryByText('ID результата: submission-a')).toBeNull();
  for (const [, init] of fetch.mock.calls) {
    expect(init?.headers).toEqual({ 'X-Test': 'A' });
    expect(init?.method ?? 'GET').toBe('GET');
  }
});

it('renders English reconciliation headings and labels by default', () => {
  render(<RecoveryRunsView sessionId="A" sessionHeader="X-Test" />);
  expect(screen.getByText('Run reconciliation')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Show runs needing reconciliation' })).toBeTruthy();
  expect(screen.queryByText(/Сверка запусков/)).toBeNull();
});

it('aborts an old session read and discards a response that arrives after switching', async () => {
  let finish!: (response: Response) => void;
  const fetch = vi.fn((_url: string, _init?: RequestInit) => new Promise<Response>((resolve) => {
    finish = resolve;
  }));
  vi.stubGlobal('fetch', fetch);
  setLanguage('ru');
  const { rerender } = render(<RecoveryRunsView key="A" sessionId="A" sessionHeader="X-Test" />);
  fireEvent.click(screen.getByRole('button', { name: 'Показать запуски для сверки' }));
  rerender(<RecoveryRunsView key="B" sessionId="B" sessionHeader="X-Test" />);
  expect(fetch.mock.calls[0][1]?.signal?.aborted).toBe(true);
  await act(async () => finish(json({ runs: [run], next_cursor: null })));
  expect(screen.queryByRole('button', { name: /run-a/ })).toBeNull();
});

it('retries a failed evidence read and explicitly refreshes late observations', async () => {
  const fetch = vi.fn()
    .mockResolvedValueOnce(json({ runs: [run], next_cursor: null }))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(json({
      recovery_reason: 'server_restart_requires_reconciliation',
      external_effects: 'unreconciled', submission: null, next_cursor: null, operations: [],
    }))
    .mockResolvedValueOnce(json({
      recovery_reason: 'server_restart_requires_reconciliation',
      external_effects: 'unreconciled', submission: null, next_cursor: null,
      operations: [{
        operation_id: 'late', tool_attempt_id: 'attempt', request_path: 'late.py',
        publication: 'unknown', publication_source: null, observation: null,
      }],
    }));
  vi.stubGlobal('fetch', fetch);
  setLanguage('ru');
  render(<RecoveryRunsView sessionId="A" sessionHeader="X-Test" />);
  fireEvent.click(screen.getByRole('button', { name: 'Показать запуски для сверки' }));
  fireEvent.click(await screen.findByRole('button', { name: /run-a/ }));
  await screen.findByRole('alert');
  const refresh = screen.getByRole('button', { name: 'Обновить свидетельства выбранного запуска' });
  fireEvent.click(refresh);
  await screen.findByText(/Сохранённых попыток нет/);
  fireEvent.click(refresh);
  await screen.findByText(/late.py/);
  expect(screen.queryByRole('alert')).toBeNull();
  const [, ...reads] = fetch.mock.calls;
  expect(reads).toHaveLength(3);
  for (const [url, init] of reads) {
    expect(url).toBe(reads[0][0]);
    expect(init.headers).toEqual({ 'X-Test': 'A' });
    expect(init.method ?? 'GET').toBe('GET');
  }
});

it('queries a connected run receipt without replay, distinguishing unknown provider work', async () => {
  const fetcher = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url.endsWith('/recovery')) return json({ runs:[{...run, recovery_prior_state:null, recovery_occurred_at:null, run_state:'failed', pending_dispatch:true, pending_provider_attempts:1}],next_cursor:null });
    if (url.endsWith('/recovery-evidence')) return json({ operations:[], next_cursor:null, external_effects:'unreconciled', recovery_reason:'unknown', submission:null });
    if (url.endsWith('/reconcile')) return json({run_id:'run-a',run_state:'failed',automatic_replay:false,status:'receipt_observed',operation_id:'op',receipt_sha256:'a'.repeat(64),result_ok:true,execution_started:true});
    throw new Error('Unexpected request');
  });
  vi.stubGlobal('fetch', fetcher);
  render(<RecoveryRunsView connected sessionId="A" sessionHeader="X-Test"/>);
  fireEvent.click(screen.getByRole('button',{name:'Show runs needing reconciliation'}));
  fireEvent.click(await screen.findByRole('button',{name:/run-a · failed/}));
  fireEvent.click(screen.getByRole('button',{name:'Look up device receipt (no replay)'}));
  expect(await screen.findByText('Device receipt observed; run settlement is not confirmed.')).toBeTruthy();
  expect(screen.getAllByText('Provider outcome unknown. No automatic replay.')).toHaveLength(2);
  expect(fetcher.mock.calls.filter(([url]) => url.endsWith('/reconcile'))).toHaveLength(1);
  expect(fetcher.mock.calls.find(([url]) => url.endsWith('/reconcile'))?.[1]?.method).toBe('POST');
});

it('separately STOPs the exact selected connected run and never conflates an unconfirmed provider with settlement', async () => {
  const fetcher = vi.fn(async (url:string, init?:RequestInit) => {
    if (url.endsWith('/recovery')) return json({runs:[{...run,run_state:'recovery_required',pending_dispatch:true,pending_provider_attempts:1}],next_cursor:null});
    if (url.endsWith('/recovery-evidence')) return json({operations:[],next_cursor:null,external_effects:'unreconciled',recovery_reason:'server_restart_requires_reconciliation',submission:null});
    if (url.endsWith('/stop') && init?.method === 'POST') return json({session_id:'A',run_stop:{run_id:'run-a',covers:['connected_executor'],attempted:true,settled:false,unconfirmed:true,reason:'connected_stop_unconfirmed',workspace_processes:{stopped:false,pending_dispatches:0,pending_provider_attempts:1}}});
    throw Error('Unexpected request');
  });
  vi.stubGlobal('fetch',fetcher);
  render(<RecoveryRunsView connected sessionId="A" sessionHeader="X-Test"/>);
  fireEvent.click(screen.getByRole('button',{name:'Show runs needing reconciliation'}));
  fireEvent.click(await screen.findByRole('button',{name:/run-a/}));
  fireEvent.click(screen.getByRole('button',{name:'STOP selected run'}));
  expect(await screen.findByText('STOP not fully confirmed. Recheck the selected run before retrying.')).toBeTruthy();
  expect(screen.getByText('Pending provider attempts: 1')).toBeTruthy();
  expect(fetcher.mock.calls.filter(([url])=>url.endsWith('/stop'))).toHaveLength(1);
  expect(fetcher.mock.calls.find(([url])=>url.endsWith('/stop'))).toEqual(['/ui/api/connected/sessions/A/runs/run-a/stop',{method:'POST',headers:{'X-Test':'A'},signal:expect.any(AbortSignal)}]);
  expect(fetcher.mock.calls.some(([url])=>url.endsWith('/reconcile'))).toBe(false);
});
it('does not render a STOP control on legacy recovery surface', async () => {
  vi.stubGlobal('fetch',vi.fn(async (url:string)=>url.endsWith('/recovery')?json({runs:[run],next_cursor:null}):json({operations:[],next_cursor:null,external_effects:'unknown',recovery_reason:'unknown',submission:null})));
  render(<RecoveryRunsView sessionId="A" sessionHeader="X-Test"/>);
  fireEvent.click(screen.getByRole('button',{name:'Show runs needing reconciliation'}));
  fireEvent.click(await screen.findByRole('button',{name:/run-a/}));
  expect(screen.queryByRole('button',{name:'STOP selected run'})).toBeNull();
});

it('late STOP response cannot be shown against a different selected run', async () => {
  let finish!: (response:Response)=>void;
  const fetcher=vi.fn(async (url:string, init?:RequestInit)=> {
    if(url.endsWith('/recovery'))return json({runs:[run,{...run,task_run_id:'run-b'}],next_cursor:null});
    if(url.endsWith('/recovery-evidence'))return json({operations:[],next_cursor:null,external_effects:'unknown',recovery_reason:'unknown',submission:null});
    if(url.endsWith('/stop')&&init?.method==='POST')return new Promise<Response>(resolve=>{finish=resolve;});
    throw Error('Unexpected request');
  });
  vi.stubGlobal('fetch',fetcher);
  render(<RecoveryRunsView connected sessionId="A" sessionHeader="X-Test"/>);
  fireEvent.click(screen.getByRole('button',{name:'Show runs needing reconciliation'}));
  fireEvent.click(await screen.findByRole('button',{name:/run-a/}));
  const stop=screen.getByRole('button',{name:'STOP selected run'});
  fireEvent.click(stop); fireEvent.click(stop);
  expect(fetcher.mock.calls.filter(([url])=>url.endsWith('/stop'))).toHaveLength(1);
  fireEvent.click(screen.getByRole('button',{name:/run-b/}));
  await act(async()=>finish(json({session_id:'A',run_stop:{run_id:'run-a',covers:['connected_executor'],attempted:true,settled:false,unconfirmed:true}})));
  expect(screen.queryByText('STOP not fully confirmed. Recheck the selected run before retrying.')).toBeNull();
  expect(screen.getByText('STOP applies only to the selected run: run-b')).toBeTruthy();
  expect(fetcher.mock.calls.find(([url])=>url.endsWith('/stop'))?.[1]?.signal?.aborted).toBe(true);
});
