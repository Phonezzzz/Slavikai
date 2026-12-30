import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { loadConnectedProjects, parseConnectedPin, createConnectedSession, reconcileConnectedRun, resolveConnectedBinding } from '../connected-projects';
import { ConnectedProjectControl } from '../components/connected-project-control';
const card = { project_id: 'p/one', machine_id: 'home', binding_id: 'a'.repeat(64), environment: 'local', state: 'online' as const, capabilities: ['fs.read'] };
const catalog = { configured: true, connected_only: true, projects: [{ ...card, capabilities: [...card.capabilities] }] };
const json = (body: unknown, status=200) => new Response(JSON.stringify(body), { status });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it('loads authoritative catalog; errors never masquerade as legacy and missing old route is compatible', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(json(catalog)).mockResolvedValueOnce(json({}, 503)).mockResolvedValueOnce(json({},404)));
  expect(await loadConnectedProjects()).toEqual(catalog);
  await expect(loadConnectedProjects()).rejects.toThrow();
  expect(await loadConnectedProjects()).toEqual({configured:false, connected_only:false, projects:[]});
});
it('offline and changed bindings never match the same project pin', () => {
  const pin = parseConnectedPin({ project_id: card.project_id, binding_id: card.binding_id });
  expect(resolveConnectedBinding(catalog, pin)?.machine_id).toBe('home');
  expect(resolveConnectedBinding({ ...catalog, projects: [{ ...card, capabilities: [], binding_id:'b'.repeat(64) }] }, pin)).toBeNull();
  expect(parseConnectedPin({project_id:'p'}).kind).toBe('unknown');
});
it('creates only a server-pinned session and rejects substituted binding', async () => {
  const session = { session_id:'session-a',workspace_root:null, connected_project: {project_id:card.project_id,binding_id:card.binding_id} };
  const fetcher = vi.fn().mockResolvedValueOnce(json({session})).mockResolvedValueOnce(json({session: {...session, connected_project:{...session.connected_project,binding_id:'b'.repeat(64)}}}));
  vi.stubGlobal('fetch', fetcher);
  await expect(createConnectedSession(catalog.projects[0])).resolves.toEqual({session});
  expect(fetcher.mock.calls[0]).toEqual(['/ui/api/connected/projects/p%2Fone/sessions',{method:'POST'}]);
  await expect(createConnectedSession(catalog.projects[0])).rejects.toThrow();
});
it('never treats an unconfirmed receipt as successful or resumes a run', async () => {
  const fetcher = vi.fn().mockResolvedValueOnce(json({run_id:'r',automatic_replay:false, run_state:'recovery_required',status:'receipt_unconfirmed'},409)).mockResolvedValueOnce(json({run_id:'wrong', automatic_replay:false,status:'no_pending_dispatch'}));
  vi.stubGlobal('fetch',fetcher);
  expect((await reconcileConnectedRun('s','r','X-Slavik-Session')).status).toBe('receipt_unconfirmed');
  expect(fetcher.mock.calls[0]).toEqual(['/ui/api/connected/sessions/s/runs/r/reconcile',{ method:'POST', headers:{'X-Slavik-Session':'s'}, signal:undefined }]);
  await expect(reconcileConnectedRun('s','r','X-Slavik-Session')).rejects.toThrow();
});
it('pinned session is immutable; selection applies only to a new session', () => {
  const create = vi.fn();
  render(<ConnectedProjectControl catalog={catalog} pin={parseConnectedPin(card)} sessionId="s" onCreate={create} onRefresh={vi.fn()} />);
  expect(screen.getByText('home')).toBeTruthy();
  expect(screen.getByText('Pinned project')).toBeTruthy();
  expect(screen.getByText('p/one')).toBeTruthy();
  expect(create).not.toHaveBeenCalled();
  fireEvent.change(screen.getByLabelText('Project for a new session'),{target:{value:card.binding_id}});
  fireEvent.click(screen.getByRole('button',{name:'Create pinned session'}));
  expect(create).toHaveBeenCalledWith(catalog.projects[0]);
});

it('does not claim STOP settled from device proof while a provider or dispatch remains pending', async () => {
  const { classifyHostStop } = await import('../session-payload');
  const base = { covers: ['connected_executor'], attempted: true, settled: true, unconfirmed: false };
  expect(classifyHostStop({ ...base, workspace_processes: { stopped: true, pending_dispatches:0, pending_provider_attempts:1 } })).toBe('unknown');
  expect(classifyHostStop({ ...base, workspace_processes: { stopped: true, pending_dispatches:1, pending_provider_attempts:0 } })).toBe('unknown');
  expect(classifyHostStop({ ...base, workspace_processes: { stopped: true, pending_dispatches:0, pending_provider_attempts:0 } })).toBe('settled');
  expect(classifyHostStop({ ...base, attempted:false, settled:false, unconfirmed:true })).toBe('unconfirmed');
});

it('filters risk escalation from connected decisions but keeps exact one-use Auto approval and reject', async () => {
  const { connectedDecisionView } = await import('../connected-projects');
  const { parseUiDecision } = await import('../session-payload');
  const decision = parseUiDecision({ id:'decision',kind:'approval',decision_type:'tool_approval',status:'pending',blocking:true,reason:'reason',summary:'summary',created_at:'now',updated_at:'now',context:{source_endpoint:'auto.run',resume_payload:{execution_mode:'auto'}},options:['approve_once','always_allow','approve_session','reject'].map(action=>({id:action,title:action,action,payload:{},risk:'high'})) });
  expect(connectedDecisionView(decision,parseConnectedPin(card))?.options.map(x=>x.action)).toEqual(['approve_once','reject']);
  expect(connectedDecisionView(decision,{kind:'unbound'})?.options.map(x=>x.action)).toEqual(['reject']);
  expect(decision?.options).toHaveLength(4);
});

it('validates recovery STOP identity and refuses false settlement when provider work remains pending', async () => {
  const { stopConnectedRun } = await import('../connected-projects');
  const stop = {run_id:'r',covers:['connected_executor'],attempted:true,settled:true,unconfirmed:false,reason:'settled',workspace_processes:{stopped:true,pending_dispatches:0,pending_provider_attempts:1}};
  const fetcher=vi.fn().mockResolvedValueOnce(json({session_id:'s',run_stop:stop})).mockResolvedValueOnce(json({session_id:'wrong',run_stop:stop})).mockResolvedValueOnce(json({session_id:'s',run_stop:{...stop,workspace_processes:{...stop.workspace_processes,pending_provider_attempts:0}}}));
  vi.stubGlobal('fetch',fetcher);
  expect((await stopConnectedRun('s','r','X-Test')).state).toBe('unknown');
  await expect(stopConnectedRun('s','r','X-Test')).rejects.toThrow();
  expect((await stopConnectedRun('s','r','X-Test')).state).toBe('settled');
});
