import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import App from '../../App';
import { setLanguage } from '../language';

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); window.localStorage.clear(); window.history.replaceState({}, '', '/ui/'); });

class FakeEventSource {
  onopen = null;
  onmessage = null;
  onerror = null;
  close() {}
}
const stamp = '2027-01-01T00:00:00Z';
const fixtureSessionId = 'synthetic';
const json = (v: unknown, status = 200) => new Response(JSON.stringify(v), {status});
const security = { session_id: fixtureSessionId, security_revision: 'a'.repeat(32), policy: { profile:'sandbox' }, tools_state: { fs:true,shell:false,web:false,project:false,img:false,tts:false,stt:false,safe_mode:true } };
const summary = { session_id:fixtureSessionId,title:'Synthetic UI smoke',created_at:stamp,updated_at:stamp,message_count:0,chat_message_count:0,workspace_message_count:0,last_message_lane:null };

it.each(['empty', 'loaded', 'failed-init'] as const)('actual App mounts one composer selector in %s state', async (state) => {
  setLanguage('en');
  window.history.replaceState({}, '', '/ui/');
  vi.stubGlobal('EventSource', FakeEventSource);
  const messages = state === 'loaded' ? [
    { message_id:'u',role:'user',content:'Synthetic message',lane:'chat',created_at:stamp,trace_id:null,parent_user_message_id:null },
    { message_id:'a',role:'assistant',content:'Synthetic response',lane:'chat',created_at:stamp,trace_id:null,parent_user_message_id:'u' },
  ] : [];
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method && init.method !== 'GET') throw new Error('No synthetic effects allowed');
    switch(url){
      case '/ui/api/auth/status': return json({authenticated:true, browser_subject:'a'.repeat(64)});
      case '/ui/api/primary-session': return json({},404);
      case '/ui/api/sessions': return json({sessions:[summary]});
      case '/ui/api/models?summary=1': return json({providers:[]});
      case '/ui/api/settings': return json({settings:{}});
      case '/ui/api/folders': return json({folders:[]});
      case '/ui/api/target-state': return json({},403);
      case '/ui/api/session/security': return json(security);
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}`: return json({session:{session_id:fixtureSessionId,messages,artifacts:[],computer_events:[],mode:'ask',selected_model:null,decision:null}});
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/output`: return state==='failed-init' ? json({error:{message:'Blocked init fixture'}},503) : json({output:{content:null}});
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/files`: return json({files:[]});
      case '/ui/api/state': return json({mode:'ask',pending_decision:null});
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/route-options`: return json({});
      default: throw new Error(`Unknown synthetic GET ${url}`);
    }
  });
  vi.stubGlobal('fetch', fetcher);
  render(<StrictMode><App /></StrictMode>);
  await vi.waitFor(() => expect(fetcher.mock.calls.some(([url]) => url === `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/output`)).toBe(true));
  if (state==='loaded') await screen.findByText('Synthetic response');
  if (state==='failed-init') await screen.findByText('Blocked init fixture');
  await vi.waitFor(() => expect(screen.getAllByRole('button',{name:'Select model'})).toHaveLength(1));
  const card = screen.getByTestId('chat-composer-card');
  expect(within(card).getByRole('button',{name:'Select model'})).toBeTruthy();
  expect(screen.getAllByText('Model',{exact:true})).toHaveLength(1);
  const input = within(card).getByPlaceholderText('Ask anything');
  fireEvent.change(input,{target:{value:'preserve draft'}});
  fireEvent.click(within(card).getByRole('button',{name:'Send'}));
  await screen.findByRole('region',{name:'Model selection'});
  expect(screen.getAllByRole('button',{name:'Select model'})).toHaveLength(1);
  expect(screen.getAllByText('Model',{exact:true})).toHaveLength(1);
  expect((input as HTMLTextAreaElement).value).toBe('preserve draft');
  expect(fetcher.mock.calls.some(([,init])=>init?.method==='POST')).toBe(false);
});

it('actual App restores the verified ordinary primary and clears only its designation on explicit action', async () => {
  setLanguage('en');
  window.history.replaceState({}, '', '/ui/');
  vi.stubGlobal('EventSource', FakeEventSource);
  const primaryId = 'synthetic-primary';
  const workId = 'synthetic-other';
  const pointerRevision = 'b'.repeat(32);
  const historyRevision = 'c'.repeat(32);
  let pointer: {session_id: string | null; revision: string | null} = {session_id:primaryId, revision:pointerRevision};
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/ui/api/primary-session' && init?.method === 'PUT') {
      expect(JSON.parse(String(init.body))).toEqual({session_id:null, expected_revision:pointerRevision, expected_target_history_revision:null});
      pointer = {session_id:null,revision:'d'.repeat(32)};
      return json(pointer);
    }
    if (init?.method && init.method !== 'GET') throw new Error('No synthetic effects allowed');
    switch(url){
      case '/ui/api/auth/status': return json({authenticated:true, browser_subject:'a'.repeat(64)});
      case '/ui/api/primary-session': return json(pointer);
      case '/ui/api/sessions': return json({sessions:[{...summary,session_id:workId,title:'Other ordinary chat'}, {...summary,session_id:primaryId,title:'Main ordinary chat'}]});
      case '/ui/api/models?summary=1': return json({providers:[]});
      case '/ui/api/settings': return json({settings:{}});
      case '/ui/api/folders': return json({folders:[]});
      case '/ui/api/target-state': return json({},403);
      case '/ui/api/session/security': return json({...security,session_id:primaryId});
      case `/ui/api/sessions/${encodeURIComponent(primaryId)}`: return json({session:{session_id:primaryId,history_revision:historyRevision,connected_project:null,messages:[{message_id:'u',role:'user',content:'Main chat original',lane:'chat',created_at:stamp,trace_id:null,parent_user_message_id:null}],artifacts:[],computer_events:[],mode:'ask',selected_model:null,decision:null}});
      case `/ui/api/sessions/${encodeURIComponent(primaryId)}/output`: return json({output:{content:null}});
      case `/ui/api/sessions/${encodeURIComponent(primaryId)}/files`: return json({files:[]});
      case '/ui/api/state': return json({mode:'ask',pending_decision:null});
      case `/ui/api/sessions/${encodeURIComponent(primaryId)}/route-options`: return json({});
      default: throw new Error(`Unknown synthetic GET ${url}`);
    }
  });
  vi.stubGlobal('fetch', fetcher);
  render(<StrictMode><App /></StrictMode>);
  await screen.findByText('Main chat original');
  expect(screen.getByText('Primary chat')).toBeTruthy();
  expect(screen.getByTestId('chat-composer-card')).toBeTruthy();
  expect(fetcher.mock.calls.some(([, init]) => init?.method === 'PUT' || init?.method === 'POST')).toBe(false);
  fireEvent.click(screen.getAllByRole('button',{name:'Chat actions'})[0]);
  fireEvent.click(screen.getByText('Clear primary chat'));
  await vi.waitFor(()=>expect(screen.queryByText('Primary chat')).toBeNull());
  expect(screen.getByText('Main chat original')).toBeTruthy();
  expect(fetcher.mock.calls.filter(([url, init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(1);
  expect(fetcher.mock.calls.some(([, init])=>init?.method==='DELETE'||init?.method==='POST')).toBe(false);
});

it.each(['confirmed','still-locked','invalid-receipt'] as const)('actual App only exposes quota recovery in picker and keeps lock on %s', async (outcome) => {
  setLanguage('en');
  window.history.replaceState({}, '', '/ui/');
  vi.stubGlobal('EventSource', FakeEventSource);
  const planProvider = 'chatgpt-plan-'+'a'.repeat(32);
  let locked = true;
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/ui/api/plan-quota-lock/clear' && init?.method === 'POST') {
      expect(JSON.parse(String(init.body))).toEqual({provider:planProvider});
      if (outcome === 'confirmed') { locked=false; return json({provider:planProvider,quota_locked:false}); }
      if (outcome === 'still-locked') return json({provider:planProvider,quota_locked:true});
      return json({provider:'wrong-provider',quota_locked:false});
    }
    if (init?.method && init.method !== 'GET') throw new Error('No synthetic effects allowed');
    switch(url){
      case '/ui/api/auth/status': return json({authenticated:true, browser_subject:'a'.repeat(64)});
      case '/ui/api/primary-session': return json({},404);
      case '/ui/api/sessions': return json({sessions:[summary]});
      case '/ui/api/models?summary=1': return json({providers:[{provider:planProvider,display_name:'ChatGPT',models:['gpt-x','gpt-instant'],quota_locked:locked},{provider:'deepseek',models:['deepseek-model'],quota_locked:false}]});
      case '/ui/api/settings': return json({settings:{}});
      case '/ui/api/folders': return json({folders:[]});
      case '/ui/api/target-state': return json({},403);
      case '/ui/api/session/security': return json(security);
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}`: return json({session:{session_id:fixtureSessionId,messages:[],artifacts:[],computer_events:[],mode:'ask',selected_model:{provider:planProvider,model:'gpt-x'},decision:null}});
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/output`: return json({output:{content:null}});
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/files`: return json({files:[]});
      case '/ui/api/state': return json({mode:'ask',pending_decision:null});
      case `/ui/api/sessions/${encodeURIComponent(fixtureSessionId)}/route-options`: return json({});
      default: throw new Error(`Unknown synthetic GET ${url}`);
    }
  });
  vi.stubGlobal('fetch', fetcher);
  render(<StrictMode><App /></StrictMode>);
  await vi.waitFor(()=>expect(within(screen.getByRole('button',{name:'Select model'})).getByText('Quota exhausted')).toBeTruthy());
  const trigger = screen.getByRole('button',{name:'Select model'});
  expect(screen.queryByText(/Other providers remain available/)).toBeNull();
  expect(screen.queryByRole('button',{name:'Unlock manually'})).toBeNull();
  expect(screen.queryByRole('region',{name:'Model selection'})).toBeNull();
  expect(fetcher.mock.calls.some(([, init])=>init?.method==='POST')).toBe(false);
  fireEvent.click(trigger);
  const picker=screen.getByRole('region',{name:'Model selection'});
  const model=within(picker).getByRole('button',{name:'gpt-instant'}) as HTMLButtonElement;
  expect(model.disabled).toBe(true);
  fireEvent.click(within(picker).getByText('Plan recovery'));
  fireEvent.click(within(picker).getByRole('button',{name:'Clear local pause after checking availability'}));
  await vi.waitFor(()=>expect(fetcher.mock.calls.filter(([url, init])=>url==='/ui/api/plan-quota-lock/clear'&&init?.method==='POST')).toHaveLength(1));
  if (outcome==='confirmed') await vi.waitFor(()=>expect(model.disabled).toBe(false));
  else {
    await within(picker).findByRole('alert');
    expect(model.disabled).toBe(true);
  }
  expect(fetcher.mock.calls.filter(([,init])=>init?.method==='POST')).toHaveLength(1);
});
