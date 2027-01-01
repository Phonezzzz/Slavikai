import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { Settings } from '../components/Settings';
import { GlobalSettingsShell } from '../components/global-settings-shell';

const fixture = {settings:{can_manage_installation:true,preferences_subject:'owner',preferences_etag:'"fixture"',personalization:{system_prompt:'saved instructions'},providers:[]}};
function setup(){
  const fetcher=vi.fn(async (url:string, init?:RequestInit)=>{
    if(url==='/ui/api/settings' && (!init?.method || init.method==='GET')) return new Response(JSON.stringify(fixture));
    if(url==='/ui/api/models?skip_custom_probe=1&discovery_only=1') return new Response(JSON.stringify({providers:[]}));
    if(url==='/ui/api/embeddings/status') return new Response(JSON.stringify({provider:'local',state:'missing'}));
    throw new Error(`Unexpected fetch ${url}`);
  });
  vi.stubGlobal('fetch',fetcher);
  return fetcher;
}
afterEach(()=>{cleanup();vi.unstubAllGlobals();});

it('separates GitHub import from model settings and makes no automatic request',async()=>{
  const fetcher=setup();
  const onImport=vi.fn(async()=>({status:'pending' as const}));
  render(<GlobalSettingsShell isOpen onClose={()=>{}} onSaved={()=>{}} githubImport={{state:'available',sessionId:'s1',pendingDecision:null,onImport}} />);
  await screen.findByRole('textbox',{name:'Custom instructions'});
  expect(screen.queryByRole('textbox',{name:'Repository URL'})).toBeNull();
  fireEvent.click(screen.getByRole('button',{name:'Connectors'}));
  expect(screen.getByText('GitHub')).toBeTruthy();
  expect(screen.getByText(/does not connect a GitHub account/)).toBeTruthy();
  expect(onImport).not.toHaveBeenCalled();
  fireEvent.change(screen.getByRole('textbox',{name:'Repository URL'}),{target:{value:'https://github.com/example/project'}});
  fireEvent.change(screen.getByRole('textbox',{name:'Branch (optional)'}),{target:{value:'test-branch'}});
  fireEvent.click(screen.getByRole('button',{name:'Request import'}));
  await screen.findByText(/Close Settings to review/);
  expect(onImport).toHaveBeenCalledExactlyOnceWith('https://github.com/example/project','test-branch');
  expect(fetcher.mock.calls.every(([url,init])=>
    ['/ui/api/settings','/ui/api/models?skip_custom_probe=1&discovery_only=1','/ui/api/embeddings/status'].includes(url)
      && (!init?.method || init.method==='GET'))).toBe(true);
});

it.each([
  ['connected_only','GitHub import is unavailable in connected mode.'],
  ['session_required','Select a compatible chat and model to request an import.'],
] as const)('shows honest unavailable state without an import button (%s)',async (state,expected)=>{
  setup();
  render(<Settings isOpen onClose={()=>{}} githubImport={{state}} />);
  await screen.findByRole('textbox',{name:'Custom instructions'});
  fireEvent.click(screen.getByRole('button',{name:'Connectors'}));
  expect(screen.getByText(expected)).toBeTruthy();
  expect(screen.queryByRole('textbox',{name:'Repository URL'})).toBeNull();
  expect(screen.queryByRole('button',{name:'Request import'})).toBeNull();
});

it('clears the import form when selected session changes; no stale request is submitted',async()=>{
  setup();
  const first=vi.fn(), second=vi.fn();
  const h=render(<Settings isOpen onClose={()=>{}} githubImport={{state:'available',sessionId:'s1',pendingDecision:null,onImport:first}} />);
  await screen.findByRole('textbox',{name:'Custom instructions'});
  fireEvent.click(screen.getByRole('button',{name:'Connectors'}));
  fireEvent.change(screen.getByRole('textbox',{name:'Repository URL'}),{target:{value:'https://github.com/example/first'}});
  h.rerender(<Settings isOpen onClose={()=>{}} githubImport={{state:'available',sessionId:'s2',pendingDecision:null,onImport:second}} />);
  expect((screen.getByRole('textbox',{name:'Repository URL'}) as HTMLInputElement).value).toBe('');
  expect(first).not.toHaveBeenCalled();
  expect(second).not.toHaveBeenCalled();
});
