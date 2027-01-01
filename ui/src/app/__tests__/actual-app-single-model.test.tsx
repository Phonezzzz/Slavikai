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
