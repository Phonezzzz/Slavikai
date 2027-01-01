import { cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { RunStatusStrip } from '../components/run-status-strip';
import { parseCurrentAutoTask } from '../current-auto-task';
import { parseAutoState } from '../session-payload';

const run = '12345678-1234-4234-8234-123456789012';
const stream = 'a'.repeat(32);
const verified = {
  availability: 'verified', task_run_id: run, run_version: 1, run_state: 'running',
  activity: 'generation_active', goal: 'Точное исходное поручение', stream_id: stream,
  decision_id: null, stop_requested: false, recorded_limits: null, permission_status: 'unknown',
  operation_approval: null,
};
const legacy = parseAutoState({ run_id: 'auto-legacy', status: 'running', goal: 'Старая цель' });
const props = { mode: 'auto' as const, activePlan: null, activeTask: null, autoState: legacy,
  decision: null, generationActive: true, sessionHeader: 'X-Slavik-Session' };
const response = (session_id: string, active_auto_task: unknown) => ({
  ok: true, json: async () => ({ session_id, active_auto_task }),
}) as Response;

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('canonical Auto readback', () => {
  it('rejects malformed or internally inconsistent source facts', () => {
    expect(parseCurrentAutoTask(verified)).toEqual(verified);
    expect(parseCurrentAutoTask(null)).toBeNull();
    for (const bad of [
      {...verified, task_run_id: 'legacy-id'}, {...verified, run_version: -1},
      {...verified, stream_id: null}, {...verified, permission_status: 'granted'},
      {...verified, stop_requested: true}, {...verified, recorded_limits: { iteration: 1 }},
      {...verified, activity: 'completed'},
      {...verified, operation_approval: { status: 'active', tool: 'x', required_categories: [],
        single_use: true, expires_at: null, broader_task_permissions: 'unknown' }},
    ]) expect(parseCurrentAutoTask(bad)).toEqual({ availability: 'unknown' });
  });

  it('renders authoritative source goal and known live fact in the existing strip', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => response('s1', verified)));
    render(<RunStatusStrip {...props} sessionId="s1" />);
    expect(await screen.findByText('Точное исходное поручение')).toBeTruthy();
    expect(screen.getByText('Генерация активна')).toBeTruthy();
    expect(screen.getByText('Текущие лимиты не подтверждены.')).toBeTruthy();
    expect(screen.getByText('Общие полномочия задачи не подтверждены.')).toBeTruthy();
    expect(screen.queryByText('Старая цель')).toBeNull();
    expect(screen.getAllByRole('region', {name: 'Статус работы'})).toHaveLength(1);
  });

  it('shows recorded pause limits, not invented live rights', async () => {
    const paused = {...verified, activity: 'waiting_approval', stream_id: null,
      decision_id: 'decision-1', run_state: 'recovery_required', recorded_limits: {
        iteration: 2, max_iterations: 8, tool_calls_used: 3, max_tool_calls: 10,
        max_model_tokens: null, max_files_touched: null, deadline_seconds: 300,
      }, operation_approval: { status: 'pending', tool: 'pending_network',
        required_categories: ['NETWORK'], single_use: true,
        expires_at: '2027-01-01T12:05:00+00:00', broader_task_permissions: 'unknown' }};
    vi.stubGlobal('fetch', vi.fn(async () => response('s1', paused)));
    render(<RunStatusStrip {...props} sessionId="s1" generationActive={false} />);
    expect(await screen.findByText('Ожидает подтверждения')).toBeTruthy();
    expect(screen.getByText('Сохранённый Run')).toBeTruthy();
    expect(screen.getByText(/На момент паузы: цикл модели 2\/8, вызовы инструментов 3\/10/)).toBeTruthy();
    expect(screen.getByText('Общие полномочия задачи не подтверждены.')).toBeTruthy();
  });

  it('never applies an aborted old-session response after switching conversations', async () => {
    let release!: (value: Response) => void;
    const first = new Promise<Response>(resolve => { release = resolve; });
    const fetchMock = vi.fn().mockImplementationOnce(() => first)
      .mockImplementationOnce(async () => response('s2', {availability: 'unknown'}));
    vi.stubGlobal('fetch', fetchMock);
    const view = render(<RunStatusStrip {...props} sessionId="s1" />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    view.rerender(<RunStatusStrip {...props} sessionId="s2" />);
    expect(await screen.findByText('Текущий Run не подтверждён сервером.')).toBeTruthy();
    release(response('s1', verified));
    await waitFor(() => expect(screen.queryByText('Точное исходное поручение')).toBeNull());
    expect(screen.queryByText('Старая цель')).toBeNull();
  });
});
