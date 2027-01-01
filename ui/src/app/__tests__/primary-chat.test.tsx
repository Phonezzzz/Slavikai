import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react';
import { type ReactNode } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { BrowserSubjectProvider } from '../browser-subject';
import { HistorySidebar } from '../components/history-sidebar';
import { readPrimaryRevision, type KnownPrimaryChat } from '../primary-chat';
import { DEFAULT_COMPOSER_SETTINGS } from '../session-payload';
import { saveLastSessionId } from '../session-storage';
import type { SessionSummary } from '../types';
import { useSessionRuntimeController } from '../use-session-runtime-controller';

const subject = 'd'.repeat(64);
const wrapper = ({ children }: { children: ReactNode }) =>
  <BrowserSubjectProvider subject={subject}>{children}</BrowserSubjectProvider>;
const mainPointer = {session_id:'main', revision:'a'.repeat(32)};
const emptyPointer = {session_id:null, revision:null};
const historyRevision = 'b'.repeat(32);
const summary = (session_id:string):SessionSummary => ({
  session_id,title:session_id,created_at:'',updated_at:'',message_count:0,
  chat_message_count:0,workspace_message_count:0,last_message_lane:null,
});
const json = (body:unknown, status=200) => new Response(JSON.stringify(body), {status});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); window.localStorage.clear(); });

function mount({
  listed = ['work','main'],
  pointer = mainPointer as {session_id:string|null,revision:string|null},
  firstRead,
  pins={},
  missingPin=false,
  securityBarrier,
  secondDetailBad,
  badDetailSessionId,
}: {
  listed?:string[],
  pointer?:{session_id:string|null,revision:string|null},
  firstRead?:Promise<Response>,
  pins?:Record<string,{project_id:string,binding_id:string}>,
  missingPin?:boolean,
  securityBarrier?:Promise<void>,
  secondDetailBad?:'missing-pin'|'wrong-id',
  badDetailSessionId?:string,
} = {}) {
  let current = pointer;
  let nextReply: Response | null = null;
  let nextMutationBarrier: Promise<void> | null = null;
  let reads = 0;
  const detailReads = new Map<string, number>();
  let sessionIds = listed;
  const fetcher = vi.fn(async (url:string, init?:RequestInit) => {
    if (url === '/ui/api/primary-session' && init?.method === 'PUT') {
      if (nextReply) { const result=nextReply; nextReply=null; return result; }
      const payload = JSON.parse(String(init.body));
      current = {session_id:payload.session_id,revision:'c'.repeat(32)};
      const committed = current;
      if (nextMutationBarrier) {
        const barrier = nextMutationBarrier;
        nextMutationBarrier = null;
        await barrier;
      }
      return json(committed);
    }
    if (url === '/ui/api/primary-session') {
      reads++;
      if (reads === 1 && firstRead) return firstRead;
      return json(current);
    }
    if (url === '/ui/api/sessions' && init?.method === 'POST') { sessionIds = ['created']; return json({session_id:'created'}); }
    if (url.endsWith('/output')) return json({output:null});
    if (url.endsWith('/files')) return json({files:[]});
    const match = url.match(/^\/ui\/api\/sessions\/([^/]+)$/);
    if (match) {
      if (init?.method === 'DELETE') {
        sessionIds = sessionIds.filter(id=>id!==match[1]);
        if (current.session_id===match[1]) current={session_id:null,revision:'d'.repeat(32)};
        return json({});
      }
      const count = (detailReads.get(match[1]) ?? 0) + 1;
      detailReads.set(match[1], count);
      const badRead = count === 2 && (!badDetailSessionId || badDetailSessionId === match[1]);
      return json({session:{session_id:badRead && secondDetailBad === 'wrong-id' ? 'mismatched' : match[1],history_revision:historyRevision,
        ...(missingPin || (badRead && secondDetailBad === 'missing-pin') ? {} : {connected_project:pins[match[1]]??null}),workspace_root:'/server-fallback',
        mode:pins[match[1]]?'auto':'ask',messages:[],selected_model:{provider:'local',model:'test'}}});
    }
    if (url === '/ui/api/session/security' && securityBarrier) {
      await securityBarrier;
      return json({});
    }
    if (url === '/ui/api/workspace/root') return json({root_path:''});
    return json({});
  });
  vi.stubGlobal('fetch',fetcher);
  const onStatusMessage = vi.fn();
  const h=renderHook(()=>useSessionRuntimeController({
    sessionHeader:'X-Test',providerModels:[],loadSessions:async()=>sessionIds.map(summary),
    loadModels:async()=>[],loadComposerSettings:async()=>DEFAULT_COMPOSER_SETTINGS,
    onStatusMessage,transportRef:{current:null},
  }),{wrapper});
  return {...h,fetcher,onStatusMessage,changePointer:(next:typeof current)=>{current=next;},
    rejectNextMutation:()=>{nextReply=json({error:{message:'conflict'}},409);},
    failNextMutation:()=>{nextReply=json({error:{message:'unknown'}},503);},
    delayNextMutation:(barrier:Promise<void>)=>{nextMutationBarrier=barrier;}};
}

it('server primary overrides the browser hint only at initialization; explicit work selection remains',async()=>{
  saveLastSessionId(subject,'work');
  const h=mount();
  await waitFor(()=>expect(h.result.current.selectedConversation).toBe('main'));
  await act(async()=>{ await h.result.current.handleSelectConversation('work'); });
  expect(h.result.current.selectedConversation).toBe('work');
  await act(async()=>{ await h.result.current.refreshPrimaryChat(); });
  expect(h.result.current.selectedConversation).toBe('work');
  expect(h.fetcher.mock.calls.some(([url,init])=>url==='/ui/api/sessions'&&init?.method==='POST')).toBe(false);
});

it.each([200,404,503])('preserves ordinary empty-session startup when no designation is known (%s)',async status=>{
  const h=mount({listed:[],pointer:emptyPointer,firstRead:Promise.resolve(json(emptyPointer,status))});
  await waitFor(()=>expect(h.result.current.selectedConversation).toBe('created'));
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/sessions'&&init?.method==='POST')).toHaveLength(1);
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(0);
});

it('does not silently create or select a replacement for a missing designated session',async()=>{
  const h=mount({listed:['work'],pointer:mainPointer});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Primary chat changed; refresh the chat list.'));
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.fetcher.mock.calls.some(([url,init])=>url==='/ui/api/sessions'&&init?.method==='POST')).toBe(false);
});

it('late primary initialization never overrides an explicitly opened work session',async()=>{
  let resolve!: (value:Response)=>void;
  const firstRead=new Promise<Response>(r=>{resolve=r;});
  const h=mount({firstRead});
  await act(async()=>{await h.result.current.handleSelectConversation('work');});
  await act(async()=>{resolve(json(mainPointer));});
  expect(h.result.current.selectedConversation).toBe('work');
});

it('designation uses the displayed target and pointer CAS; conflict refreshes without retry or navigation',async()=>{
  const h=mount({pointer:emptyPointer});
  await waitFor(()=>expect(h.result.current.primaryCanDesignate).toBe(true));
  expect(h.result.current.selectedConversation).toBe('work');
  await act(async()=>{await h.result.current.handleSetPrimaryChat('work',h.result.current.primaryChat as KnownPrimaryChat);});
  const writes=()=>h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT');
  expect(JSON.parse(String(writes()[0][1]?.body))).toEqual({
    session_id:'work',expected_revision:null,expected_target_history_revision:historyRevision,
  });
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:'work'});
  h.changePointer(mainPointer);
  h.rejectNextMutation();
  await act(async()=>{await h.result.current.handleSetPrimaryChat(null,h.result.current.primaryChat as KnownPrimaryChat);});
  expect(writes()).toHaveLength(2);
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:'main'});
  expect(h.result.current.selectedConversation).toBe('work');
});

it('deleting the last selected chat clears known pointer and never creates another',async()=>{
  const h=mount({listed:['main']});
  await waitFor(()=>expect(h.result.current.selectedConversation).toBe('main'));
  await act(async()=>{await h.result.current.handleDeleteConversation('main');});
  expect(h.result.current.selectedConversation).toBe(null);
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:null});
  expect(h.fetcher.mock.calls.some(([url,init])=>url==='/ui/api/sessions'&&init?.method==='POST')).toBe(false);
});

it('sidebar offers designation only for the active observed chat and explicit clear for primary',()=>{
  const select=vi.fn();
  const setPrimary=vi.fn();
  const chats=[
    {id:'work',title:'Work',messageCount:0,date:'',group:'today' as const},
    {id:'main',title:'Main',messageCount:0,date:'',group:'older' as const},
  ];
  render(<HistorySidebar chats={chats} activeChatId="work" primaryChat={{kind:'known',sessionId:'main',revision:'a'.repeat(32)}} primaryCanDesignate onSetPrimaryChat={setPrimary} onSelectChat={select}/>);
  expect(screen.getByText('Primary chat')).toBeTruthy();
  fireEvent.click(screen.getByText('Main'));
  expect(select).toHaveBeenCalledWith('main');
  fireEvent.click(screen.getAllByRole('button',{name:'Chat actions'})[0]);
  fireEvent.click(screen.getByText('Clear primary chat'));
  expect(setPrimary).toHaveBeenCalledWith(null,{kind:'known',sessionId:'main',revision:'a'.repeat(32)});
  fireEvent.click(screen.getAllByRole('button',{name:'Chat actions'})[1]);
  fireEvent.click(screen.getByText('Make primary chat'));
  expect(setPrimary).toHaveBeenCalledWith('work',{kind:'known',sessionId:'main',revision:'a'.repeat(32)});
});

it('stale rendered clear action cannot clear a newly fetched primary',async()=>{
  const h=mount();
  await waitFor(()=>expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:'main'}));
  const rendered=h.result.current.primaryChat as KnownPrimaryChat;
  h.changePointer({session_id:'work',revision:'e'.repeat(32)});
  await act(async()=>{await h.result.current.refreshPrimaryChat();});
  await act(async()=>{await h.result.current.handleSetPrimaryChat(null,rendered);});
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:'work'});
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(0);
});

it('stale target conflict does not silently rebind: user must reopen displayed chat',async()=>{
  const h=mount({pointer:emptyPointer});
  await waitFor(()=>expect(h.result.current.primaryCanDesignate).toBe(true));
  h.rejectNextMutation();
  const displayed=h.result.current.primaryChat as KnownPrimaryChat;
  await act(async()=>{await h.result.current.handleSetPrimaryChat('work',displayed);});
  expect(h.result.current.primaryCanDesignate).toBe(false);
  await act(async()=>{await h.result.current.handleSetPrimaryChat('work',displayed);});
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(1);
  await act(async()=>{await h.result.current.handleSelectConversation('work');});
  expect(h.result.current.primaryCanDesignate).toBe(true);
});

it('a delayed designation receipt cannot resurrect a primary deleted while the PUT was in flight',async()=>{
  const h=mount({listed:['work'],pointer:emptyPointer});
  await waitFor(()=>expect(h.result.current.primaryCanDesignate).toBe(true));
  let release!:()=>void;
  const barrier = new Promise<void>(resolve=>{release=resolve;});
  h.delayNextMutation(barrier);
  let mutation!:Promise<void>;
  await act(async()=>{
    mutation=h.result.current.handleSetPrimaryChat('work',h.result.current.primaryChat as KnownPrimaryChat);
  });
  await waitFor(()=>expect(h.result.current.primaryBusy).toBe(true));
  await act(async()=>{await h.result.current.handleDeleteConversation('work');});
  expect(h.result.current.selectedConversation).toBeNull();
  await act(async()=>{release();await mutation;});
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:null});
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(1);
});

it('compact sidebar opens the designated primary without duplicating chat rows or status',()=>{
  const select=vi.fn();
  render(<HistorySidebar compact chats={[
    {id:'main',title:'Main',messageCount:0,date:'',group:'older'},
  ]} primaryChat={{kind:'known',sessionId:'main',revision:'a'.repeat(32)}} onSelectChat={select}/>);
  fireEvent.click(screen.getByRole('button',{name:'Primary chat'}));
  expect(select).toHaveBeenCalledWith('main');
  expect(screen.queryByText('Main')).toBeNull();
});

it.each([false,true])('designation requires an explicit ordinary session snapshot (missing pin: %s)',async missingPin=>{
  const pin={project_id:'project',binding_id:'f'.repeat(64)};
  const h=mount({listed:['work'],pointer:emptyPointer,pins:missingPin?{}:{work:pin},missingPin});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Select an ordinary chat or open a project explicitly.'));
  expect(h.result.current.selectedConversation).toBeNull();
  await act(async()=>{ await h.result.current.handleSelectConversation('work'); });
  await waitFor(()=>expect(h.result.current.selectedConversation).toBe('work'));
  expect(h.result.current.primaryCanDesignate).toBe(false);
  await act(async()=>{await h.result.current.handleSetPrimaryChat('work',h.result.current.primaryChat as KnownPrimaryChat);});
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(0);
});

it('refuses startup from a designated id whose loaded snapshot is pinned',async()=>{
  const h=mount({listed:['main'],pins:{main:{project_id:'project',binding_id:'f'.repeat(64)}}});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Primary chat changed or is unavailable. Reopen the ordinary chat.'));
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.fetcher.mock.calls.some(([url])=>url.endsWith('/output')||url.endsWith('/files'))).toBe(false);
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(0);
  expect(h.fetcher.mock.calls.some(([url,init])=>url==='/ui/api/sessions'&&init?.method==='POST')).toBe(false);
});

it('does not recover a primary whose server designation changed during startup',async()=>{
  let resolve!: (value:Response)=>void;
  const firstRead=new Promise<Response>(r=>{resolve=r;});
  const h=mount({firstRead});
  h.changePointer({session_id:null,revision:'e'.repeat(32)});
  await act(async()=>{resolve(json(mainPointer));});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Primary chat changed or is unavailable. Reopen the ordinary chat.'));
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:null});
  expect(h.fetcher.mock.calls.some(([,init])=>init?.method==='PUT'||init?.method==='POST')).toBe(false);
});

it('a failed designation response triggers readback and never retries the mutation',async()=>{
  const h=mount({pointer:emptyPointer});
  await waitFor(()=>expect(h.result.current.primaryCanDesignate).toBe(true));
  h.failNextMutation();
  await act(async()=>{await h.result.current.handleSetPrimaryChat('work',h.result.current.primaryChat as KnownPrimaryChat);});
  expect(h.fetcher.mock.calls.filter(([url,init])=>url==='/ui/api/primary-session'&&init?.method==='PUT')).toHaveLength(1);
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:null});
  expect(h.result.current.primaryCanDesignate).toBe(false);
  expect(h.onStatusMessage).toHaveBeenCalledWith('Primary chat update not confirmed. Check the selection before trying again.');
});

it('recognizes only exact revision tokens, never newline or malformed values',()=>{
  expect(readPrimaryRevision('a'.repeat(32))).toBe('a'.repeat(32));
  expect(readPrimaryRevision('a'.repeat(32)+'\n')).toBeNull();
  expect(readPrimaryRevision('A'.repeat(32))).toBeNull();
  expect(readPrimaryRevision(null)).toBeNull();
});

it('a newer focus refresh during the delayed security read prevents stale primary activation',async()=>{
  let finishSecurity!:()=>void;
  const securityBarrier = new Promise<void>(resolve=>{finishSecurity=resolve;});
  const h=mount({securityBarrier});
  await waitFor(()=>expect(h.fetcher.mock.calls.some(([url])=>url==='/ui/api/session/security')).toBe(true));
  h.changePointer({session_id:'work',revision:'e'.repeat(32)});
  await act(async()=>{window.dispatchEvent(new Event('focus'));});
  await waitFor(()=>expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:'work'}));
  await act(async()=>{finishSecurity();});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Primary chat changed or is unavailable. Reopen the ordinary chat.'));
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.result.current.primaryCanDesignate).toBe(false);
  expect(h.fetcher.mock.calls.some(([,init])=>init?.method==='PUT'||init?.method==='POST')).toBe(false);
});

it.each([503,200])('unavailable/malformed pointer (%s) does not treat an unproven session as ordinary',async status=>{
  const h=mount({listed:['work'],firstRead:Promise.resolve(json({},status)),pointer:emptyPointer,missingPin:true});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Select an ordinary chat or open a project explicitly.'));
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.result.current.primaryCanDesignate).toBe(false);
  expect(h.fetcher.mock.calls.some(([,init])=>init?.method==='PUT'||init?.method==='POST')).toBe(false);
});

it.each(['missing-pin','wrong-id'] as const)('rejects a changed ordinary fallback snapshot after valid preflight (%s)',async secondDetailBad=>{
  const h=mount({listed:['work'],pointer:emptyPointer,secondDetailBad});
  await waitFor(()=>expect(h.onStatusMessage).toHaveBeenCalledWith('Select an ordinary chat or open a project explicitly.'));
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.result.current.primaryCanDesignate).toBe(false);
  expect(h.fetcher.mock.calls.some(([,init])=>init?.method==='PUT'||init?.method==='POST')).toBe(false);
});

it('a deletion fallback also rejects an actual snapshot that loses its ordinary proof',async()=>{
  const h=mount({listed:['main','work'],secondDetailBad:'missing-pin',badDetailSessionId:'work'});
  await waitFor(()=>expect(h.result.current.primaryCanDesignate).toBe(true));
  await act(async()=>{ await h.result.current.handleDeleteConversation('main'); });
  expect(h.result.current.selectedConversation).toBeNull();
  expect(h.result.current.primaryCanDesignate).toBe(false);
  expect(h.result.current.primaryChat).toMatchObject({kind:'known',sessionId:null});
  expect(h.onStatusMessage).toHaveBeenCalledWith('Select an ordinary chat or open a project explicitly.');
  expect(h.fetcher.mock.calls.some(([,init])=>init?.method==='PUT'||init?.method==='POST')).toBe(false);
});
