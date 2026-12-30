import { act, cleanup, renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { BrowserSubjectProvider } from '../browser-subject';
import { useSessionRuntimeController } from '../use-session-runtime-controller';
import { DEFAULT_COMPOSER_SETTINGS } from '../session-payload';
import type { ConnectedCatalog, ConnectedProjectCard } from '../connected-projects';
import type { SessionSummary } from '../types';

const card: ConnectedProjectCard = { project_id:'project',machine_id:'home', binding_id:'a'.repeat(64), environment:'local',state:'online',capabilities:['fs.read'] };
const catalog: ConnectedCatalog = {configured:true,connected_only:true,projects:[card]};
const unconfigured: ConnectedCatalog = {configured:false,connected_only:false,projects:[]};
const pin = { project_id:card.project_id,binding_id:card.binding_id };
const summary = (session_id:string):SessionSummary => ({session_id,title:session_id,created_at:'',updated_at:'',message_count:0,chat_message_count:0,workspace_message_count:0,last_message_lane:null});
const session = (session_id:string, connected_project:unknown=null) => ({session_id,connected_project,workspace_root:connected_project ? null : '/legacy-server',mode:connected_project ? 'auto' : 'ask',messages:[],selected_model:{provider:'local',model:'test'}});
const json = (body:unknown) => new Response(JSON.stringify(body));
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

function mount(loadCatalog:()=>Promise<ConnectedCatalog>, initial:SessionSummary[]=[]) {
  const fetcher = vi.fn(async (url:string, init?:RequestInit) => {
    if (url === '/ui/api/connected/projects/project/sessions' && init?.method === 'POST') return json({session:session('new',pin)});
    if (url === '/ui/api/sessions' && init?.method === 'POST') return json({session:session('legacy')});
    if (url === '/ui/api/sessions/new') return json({session:session('new',pin)});
    if (url === '/ui/api/sessions/legacy') return json({session:session('legacy')});
    if (url.endsWith('/output')) return json({output:null});
    if (url.endsWith('/files')) return json({files:[]});
    if (url === '/ui/api/state') return json({mode:'auto'});
    if (url === '/ui/api/workspace/root') return json({root_path:'/legacy-server'});
    return json({});
  });
  vi.stubGlobal('fetch',fetcher);
  const onStatusMessage = vi.fn();
  const wrapper = ({children}:{children:ReactNode}) => <BrowserSubjectProvider subject={'c'.repeat(64)}>{children}</BrowserSubjectProvider>;
  const h=renderHook(()=>useSessionRuntimeController({sessionHeader:'X-Test',providerModels:[],loadSessions:async()=>initial,loadModels:async()=>[],loadComposerSettings:async()=>DEFAULT_COMPOSER_SETTINGS,onStatusMessage,transportRef:{current:null},loadConnectedCatalog:loadCatalog}),{wrapper});
  return {...h,fetcher,onStatusMessage};
}

it('no unpinned bootstrap or manual root probe when connected: explicit project creates pinned session', async () => {
  const h = mount(async()=>catalog);
  await waitFor(()=>expect(h.result.current.connectedCatalog).toEqual(catalog));
  expect(h.result.current.selectedConversation).toBeNull();
  await act(async()=>{ await h.result.current.handleCreateConversation(card); });
  expect(h.result.current.selectedConversation).toBe('new');
  expect(h.result.current.connectedPin).toEqual({kind:'pinned',...pin});
  expect(h.result.current.workspaceRoot).toBe('');
  expect(h.fetcher.mock.calls.some(([url])=>url==='/ui/api/sessions' || url==='/ui/api/workspace/root')).toBe(false);
});
it('missing executor with persisted pin is not a legacy fallback', async () => {
  const h = mount(async()=>({configured:false,connected_only:true,projects:[]}),[summary('new')]);
  await waitFor(()=>expect(h.result.current.connectedPin).toEqual({kind:'pinned',...pin}));
  expect(h.result.current.connectedOnly).toBe(true);
  await act(async()=>{await h.result.current.handleCreateConversation();});
  expect(h.fetcher.mock.calls.some(([url])=>url==='/ui/api/sessions' || url==='/ui/api/workspace/root')).toBe(false);
});
it('old server without connected support retains automatic legacy bootstrap', async () => {
  const h=mount(async()=>unconfigured);
  await waitFor(()=>expect(h.result.current.selectedConversation).toBe('legacy'));
  expect(h.result.current.connectedOnly).toBe(false);
  expect(h.fetcher.mock.calls.some(([url,init])=>url==='/ui/api/sessions' && init?.method==='POST')).toBe(true);
});
it('catalog error never automatically creates a server session', async () => {
  const h=mount(async()=>{throw new Error('offline');});
  await waitFor(()=>expect(h.result.current.connectedCatalogError).toBe('offline'));
  expect(h.result.current.connectedOnly).toBe(true);
  expect(h.fetcher.mock.calls.some(([url])=>url==='/ui/api/sessions')).toBe(false);
});
