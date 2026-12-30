import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { ConnectedClarification } from '../components/connected-clarification';
import { clarifyConnectedRun, readClarificationTarget } from '../connected-projects';
import { parseUiDecision } from '../session-payload';

const json = (body: unknown, status=200) => new Response(JSON.stringify(body), { status });
const decision = parseUiDecision({ id:'decision-a',kind:'approval',decision_type:'tool_approval',status:'pending',blocking:true,reason:'reason',summary:'summary',created_at:'now',updated_at:'now',context:{source_endpoint:'auto.run',resume_payload:{execution_mode:'auto',durable_run_id:'run-a'}},options:[{id:'approve_once',title:'Approve once',action:'approve_once',payload:{},risk:'high'}] });
const target = { eligible:true, task_run_id:'run-a',task_id:'task-a',task_revision:1,expected_run_version:9,decision_id:'decision-a' };
const result = { task_run_id:'run-b',task_id:'task-a',task_revision:2 };
const props = { sessionId:'session-a', decision, qualified:true,busy:false,onBusyChange:vi.fn() };
const open = async () => { fireEvent.click(await screen.findByRole('button',{name:'Clarify task'})); fireEvent.change(screen.getByLabelText('Supplemental requirement'),{target:{value:'requirement'}}); };
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks(); });
it('uses only exact owned projection to send one clarification, not normal send or approval', async () => {
  const fetcher=vi.fn().mockResolvedValueOnce(json(target)).mockResolvedValueOnce(json(result));
  vi.stubGlobal('fetch',fetcher);
  render(<ConnectedClarification {...props}/>);
  await open();
  fireEvent.click(screen.getByRole('button',{name:'Submit clarification'}));
  await waitFor(()=>expect(screen.getByText('New run: run-b')).toBeTruthy());
  expect(screen.getByText('Old run: run-a')).toBeTruthy();
  expect(screen.getByText('Task: task-a · Revision: 2')).toBeTruthy();
  expect(fetcher).toHaveBeenCalledTimes(2);
  expect(fetcher.mock.calls[0][0]).toBe('/ui/api/connected/sessions/session-a/runs/run-a/clarify');
  expect(fetcher.mock.calls[0][1].method).toBeUndefined();
  expect(fetcher.mock.calls[1][0]).toBe(fetcher.mock.calls[0][0]);
  expect(fetcher.mock.calls[1][1].method).toBe('POST');
  expect(fetcher.mock.calls[1][1].headers['Idempotency-Key']).toBeTruthy();
  expect(JSON.parse(fetcher.mock.calls[1][1].body)).toEqual({content:'requirement',decision_id:'decision-a',expected_run_version:9});
  expect(screen.queryByRole('button',{name:'Clarify task'})).toBeNull();
});
it('does not expose control without exact scope or in legacy mode', () => {
  const {rerender}=render(<ConnectedClarification {...props} qualified={false}/>);
  expect(screen.queryByRole('button',{name:'Clarify task'})).toBeNull();
  rerender(<ConnectedClarification {...props} decision={null}/>);
  expect(screen.queryByRole('button',{name:'Clarify task'})).toBeNull();
});
it('does not expose mutation when eligibility refuses, identity is unreadable or selection changes', async () => {
  let resolve!: (response:Response)=>void;
  const fetcher=vi.fn().mockImplementationOnce(()=>new Promise<Response>(r=>{resolve=r;}));
  vi.stubGlobal('fetch',fetcher);
  const {rerender}=render(<ConnectedClarification {...props}/>);
  await waitFor(()=>expect(fetcher).toHaveBeenCalledTimes(1));
  rerender(<ConnectedClarification {...props} decision={null}/>);
  resolve(json(target));
  expect(screen.queryByRole('button',{name:'Clarify task'})).toBeNull();
  fetcher.mockResolvedValueOnce(json({...target,eligible:false}));
  rerender(<ConnectedClarification {...props}/>);
  await waitFor(()=>expect(fetcher).toHaveBeenCalledTimes(2));
  expect(screen.queryByRole('button',{name:'Clarify task'})).toBeNull();
  fetcher.mockResolvedValueOnce(json({...target,task_run_id:'foreign'}));
  await expect(readClarificationTarget('session-a','run-a','decision-a')).rejects.toThrow('scope');
});
it('preserves typed refusal and does not retry POST automatically or again for old decision', async () => {
  const fetcher=vi.fn().mockResolvedValueOnce(json(target)).mockResolvedValueOnce(json({error:{code:'connected_clarification_unavailable',message:'Budget unavailable'}},409));
  vi.stubGlobal('fetch',fetcher);
  render(<ConnectedClarification {...props}/>);
  await open();const button=screen.getByRole('button',{name:'Submit clarification'});fireEvent.click(button);fireEvent.click(button);
  await waitFor(()=>expect(screen.getByRole('alert').textContent).toContain('connected_clarification_unavailable: Budget unavailable'));
  expect(fetcher).toHaveBeenCalledTimes(2);
  expect(screen.queryByRole('button',{name:'Clarify task'})).toBeNull();
});
it('rejects apparent success with substituted run, task or revision', async () => {
  const fetcher=vi.fn().mockResolvedValueOnce(json({...result,task_id:'foreign'})).mockResolvedValueOnce(json({...result,task_run_id:'run-a'})).mockResolvedValueOnce(json({...result,task_revision:1}));
  vi.stubGlobal('fetch',fetcher);
  for(let i=0;i<3;i++) await expect(clarifyConnectedRun('session-a',target,'requirement','key')).rejects.toThrow('outcome unknown');
});
