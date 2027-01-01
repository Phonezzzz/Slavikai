import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, renderHook } from '@testing-library/react';
import React from 'react';

import { GitPanel } from '../../features/workspace/git-panel';
import type { GitStatusResult } from '../../features/workspace/workspace-api';
import * as workspaceApi from '../../features/workspace/workspace-api';
import type { SessionTransportBridge } from '../session-bridges';
import type { UiDecision } from '../types';
import { useRepositoryActions } from '../use-repository-actions';

vi.mock('../../features/workspace/workspace-api', () => ({
  fetchWorkspaceGitStatus: vi.fn(),
  fetchWorkspaceGitDiff: vi.fn(),
  postWorkspaceGitStage: vi.fn(),
  postWorkspaceGitUnstage: vi.fn(),
  postWorkspaceGitCommit: vi.fn(),
}));

const cleanStatus: GitStatusResult = {
  ok: true,
  error: null,
  branch: 'main',
  upstream: null,
  ahead: 0,
  behind: 0,
  staged: [],
  unstaged: [],
  untracked: [],
  conflicted: [],
};

const renderPanel = (props?: Partial<React.ComponentProps<typeof GitPanel>>) => {
  return render(
    <GitPanel
      sessionId="s1"
      sessionHeader="X-Test"
      requestHeaders={{}}
      workspaceRoot="/root"
      refreshToken={0}
      {...props}
    />,
  );
};

const gitDecision: UiDecision = {
  id: 'git-decision-1',
  kind: 'approval',
  decision_type: 'tool_approval',
  status: 'pending',
  blocking: true,
  reason: 'approval_required',
  summary: 'Git commit',
  proposed_action: {},
  options: [],
  default_option_id: null,
  context: { source_endpoint: 'workspace.git' },
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
  resolved_at: null,
};

const renderRepositoryActions = () => {
  const transport: SessionTransportBridge = {
    captureGenerationSnapshot: vi.fn(() => ({
      hostStopVersion: 0, lastSeenStreamId: null, conversationEpoch: 0,
    })),
    applyGenerationSnapshot: vi.fn(),
    applyLoadedConversation: vi.fn(),
    applySessionPayload: vi.fn(() => ({ lane: 'chat' as const })),
    clearConversationState: vi.fn(),
    abandonInitialLoad: vi.fn(),
  };
  return renderHook(() =>
    useRepositoryActions({
      sessionId: 's1',
      sessionHeader: 'X-Test',
      pendingDecision: gitDecision,
      transportRef: { current: transport },
      applyRuntimePayload: vi.fn(),
      loadSessions: vi.fn(async () => []),
      onStatusMessage: vi.fn(),
    }),
  );
};

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('GitPanel decision outcome', () => {
  it('success outcome: reloads status and clears pending', async () => {
    const fetchStatus = vi
      .mocked(workspaceApi.fetchWorkspaceGitStatus)
      .mockResolvedValue(cleanStatus);
    const { rerender } = renderPanel();
    await vi.waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    rerender(
      <GitPanel
        sessionId="s1"
        sessionHeader="X-Test"
        requestHeaders={{}}
        workspaceRoot="/root"
        refreshToken={0}
        decisionOutcome={{ kind: 'success', message: 'Git operation completed.' }}
      />,
    );
    await vi.waitFor(() => expect(fetchStatus.mock.calls.length).toBeGreaterThanOrEqual(2));
  });

  it('rejected outcome: shows cancelled message without extra reload', async () => {
    const fetchStatus = vi
      .mocked(workspaceApi.fetchWorkspaceGitStatus)
      .mockResolvedValue(cleanStatus);
    const { container, rerender } = renderPanel();
    await vi.waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    rerender(
      <GitPanel
        sessionId="s1"
        sessionHeader="X-Test"
        requestHeaders={{}}
        workspaceRoot="/root"
        refreshToken={0}
        decisionOutcome={{ kind: 'rejected', message: 'Git operation cancelled.' }}
      />,
    );
    await vi.waitFor(() => {
      expect(container.textContent).toContain('Git operation cancelled.');
    });
    expect(fetchStatus.mock.calls.length).toBeLessThanOrEqual(1);
  });

  it('failed outcome: shows error to the user', async () => {
    const fetchStatus = vi
      .mocked(workspaceApi.fetchWorkspaceGitStatus)
      .mockResolvedValue(cleanStatus);
    const { container, rerender } = renderPanel();
    await vi.waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));

    rerender(
      <GitPanel
        sessionId="s1"
        sessionHeader="X-Test"
        requestHeaders={{}}
        workspaceRoot="/root"
        refreshToken={0}
        decisionOutcome={{ kind: 'failed', message: 'git commit failed' }}
      />,
    );
    await vi.waitFor(() => {
      expect(container.textContent).toContain('git commit failed');
    });
    expect(fetchStatus.mock.calls.length).toBeLessThanOrEqual(1);
  });

  it('unrelated decision (no outcome) does not mask git state', async () => {
    const fetchStatus = vi
      .mocked(workspaceApi.fetchWorkspaceGitStatus)
      .mockResolvedValue(cleanStatus);
    const { container } = renderPanel();
    await vi.waitFor(() => expect(fetchStatus).toHaveBeenCalledTimes(1));
    expect(container.textContent).not.toContain('Git operation');
  });
});

describe('useRepositoryActions git outcome derivation', () => {
  it('preserves the real backend failure message', () => {
    const hook = renderRepositoryActions();
    act(() => {
      hook.result.current.handleDecisionResume({
        ok: false,
        source_endpoint: 'workspace.git',
        data: { operation: 'commit', message: 'nothing to commit' },
      });
    });
    expect(hook.result.current.gitDecisionOutcome).toEqual({
      kind: 'failed',
      message: 'nothing to commit',
    });
  });

  it('derives success and reject only for workspace.git decisions', () => {
    const hook = renderRepositoryActions();
    act(() => {
      hook.result.current.handleDecisionResume({
        ok: true,
        source_endpoint: 'workspace.git',
        data: { operation: 'stage', message: 'ok' },
      });
    });
    expect(hook.result.current.gitDecisionOutcome).toEqual({
      kind: 'success',
      message: 'Git stage completed.',
    });

    act(() => {
      hook.result.current.handleDecisionRejected();
    });
    expect(hook.result.current.gitDecisionOutcome).toEqual({
      kind: 'rejected',
      message: 'Git operation cancelled.',
    });
  });
});

describe('GitPanel status and diff', () => {
  it('does not present a refused result as a clean repository', async () => {
    vi.mocked(workspaceApi.fetchWorkspaceGitStatus).mockResolvedValue({
      ...cleanStatus, ok: false, error: 'Isolated Git unavailable',
    });
    const { container } = renderPanel();
    await vi.waitFor(() => {
      expect(container.textContent).toContain('Isolated Git unavailable');
      expect(container.textContent).toContain('Files remain available');
      expect(container.textContent).not.toContain('Clean — no changes.');
    });
    expect(workspaceApi.fetchWorkspaceGitDiff).not.toHaveBeenCalled();
  });

  it('renders actual returned patch with file status', async () => {
    vi.mocked(workspaceApi.fetchWorkspaceGitStatus).mockResolvedValue({
      ...cleanStatus, unstaged: [{ path: 'example.txt', status: 'M' }],
    });
    vi.mocked(workspaceApi.fetchWorkspaceGitDiff).mockResolvedValue('-old\n+new');
    const { getByLabelText } = renderPanel();
    await vi.waitFor(() => expect(getByLabelText('Git diff').textContent).toBe('-old\n+new'));
  });
});

describe('terminal approval outcomes', () => {
  it('retains actual approved terminal output, nonzero exit and cwd instead of dropping it', () => {
    const hook = renderRepositoryActions();
    act(() => hook.result.current.handleDecisionResume({
      source_endpoint: 'workspace.tool', tool_name: 'desktop_shell', ok: false,
      data: { output: 'preview', stderr: 'error output', exit_code: 3, cwd: '/root' },
      error: 'Desktop command exited with code 3.',
    }));
    expect(hook.result.current.terminalDecisionOutcome).toEqual({
      decisionId: 'git-decision-1', sessionId: 's1', workspaceRoot: '',
      lines: ['preview', 'stderr: error output', 'error: Desktop command exited with code 3.', 'exit=3 cwd=/root'],
    });
    act(() => hook.result.current.handleDecisionResume({
      source_endpoint: 'workspace.tool', tool_name: 'workspace_terminal_run', ok: false,
      error: 'Unconfirmed execution.', data: {},
    }));
    expect(hook.result.current.terminalDecisionOutcome?.lines).toContain('exit=unknown cwd=unknown');
  });
});

describe('GitHub import result evidence', () => {
  it.each([
    [{cloned:false,indexed:null},'GitHub repository was not cloned.'],
    [undefined,'GitHub import result is unconfirmed.'],
    [{cloned:'true',indexed:true},'GitHub import result is unconfirmed.'],
  ])('does not present a missing or refused clone as success',async (github_import,message)=>{
    vi.stubGlobal('fetch',vi.fn(async()=>new Response(JSON.stringify({session_id:'s1',github_import}))));
    const hook=renderRepositoryActions();
    try { await expect(hook.result.current.handleWorkspaceGithubImport('https://github.com/example/project')).rejects.toThrow(message); }
    finally { vi.unstubAllGlobals(); }
  });
  it('reports clone and indexing separately',async()=>{
    vi.stubGlobal('fetch',vi.fn(async()=>new Response(JSON.stringify({session_id:'s1',github_import:{cloned:true,indexed:false,index_error_code:'index_unavailable'}}))));
    const hook=renderRepositoryActions();
    try { await act(async()=>{expect(await hook.result.current.handleWorkspaceGithubImport('https://github.com/example/project')).toEqual({status:'partial',message:'Repository cloned; indexing failed.'});}); }
    finally {vi.unstubAllGlobals();}
  });
});

it('keeps explicit project approval pending without claiming a clone',async()=>{
  const decision={...gitDecision,decision_type:'project.command/github_import',context:{source_endpoint:'project.command'}};
  vi.stubGlobal('fetch',vi.fn(async()=>new Response(JSON.stringify({session_id:'s1',decision}))));
  const hook=renderRepositoryActions();
  try { await act(async()=>{expect(await hook.result.current.handleWorkspaceGithubImport('https://github.com/example/project')).toEqual({status:'pending',message:'Close Settings to review approval in the current chat.'});}); }
  finally {vi.unstubAllGlobals();}
});

it('does not apply mismatching GitHub import response to current chat',async()=>{
  vi.stubGlobal('fetch',vi.fn(async()=>new Response(JSON.stringify({session_id:'other',github_import:{cloned:true,indexed:true}}))));
  const hook=renderRepositoryActions();
  try { await expect(hook.result.current.handleWorkspaceGithubImport('https://github.com/example/project')).rejects.toThrow('Current chat changed'); }
  finally {vi.unstubAllGlobals();}
});

it('ignores a prior-chat import response after an asynchronous session switch', async()=>{
  let resolve!: (value:Response)=>void;
  const pending=new Promise<Response>(done=>{resolve=done;});
  const applyRuntimePayload=vi.fn();
  const transport:SessionTransportBridge={
    captureGenerationSnapshot:vi.fn(()=>({hostStopVersion:0,lastSeenStreamId:null,conversationEpoch:0})),
    applyGenerationSnapshot:vi.fn(),applyLoadedConversation:vi.fn(),
    applySessionPayload:vi.fn(()=>({lane:'chat' as const})),clearConversationState:vi.fn(),abandonInitialLoad:vi.fn(),
  };
  const ref={current:transport};
  vi.stubGlobal('fetch',vi.fn(()=>pending));
  const hook=renderHook(({sessionId})=>useRepositoryActions({sessionId,sessionHeader:'X-Test',pendingDecision:null,
    transportRef:ref,applyRuntimePayload,loadSessions:async()=>[],onStatusMessage:()=>{}}),{initialProps:{sessionId:'old'}});
  try {
    const request=hook.result.current.handleWorkspaceGithubImport('https://github.com/example/project');
    hook.rerender({sessionId:'new'});
    resolve(new Response(JSON.stringify({session_id:'old',github_import:{cloned:true,indexed:true}})));
    await expect(request).rejects.toThrow('Current chat changed');
    expect(applyRuntimePayload).not.toHaveBeenCalled();
    expect(transport.applySessionPayload).not.toHaveBeenCalled();
  } finally {vi.unstubAllGlobals();}
});

it('accepts a positively proven clone and index result',async()=>{
  vi.stubGlobal('fetch',vi.fn(async()=>new Response(JSON.stringify({session_id:'s1',github_import:{cloned:true,indexed:true}}))));
  const hook=renderRepositoryActions();
  try { await act(async()=>{expect(await hook.result.current.handleWorkspaceGithubImport('https://github.com/example/project')).toEqual({status:'done',message:'GitHub import completed.'});}); }
  finally {vi.unstubAllGlobals();}
});
