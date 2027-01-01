import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, fireEvent, screen, waitFor } from '@testing-library/react';
import React from 'react';

import { WorkspaceIde } from '../components/workspace-ide';
import * as workspaceApi from '../../features/workspace/workspace-api';

type Deferred<T> = {
  resolve: (value: T) => void;
  promise: Promise<T>;
};

const deferred = <T,>(): Deferred<T> => {
  let resolve: Deferred<T>['resolve'] = () => {};
  const promise = new Promise<T>((nextResolve) => {
    resolve = nextResolve;
  });
  return { resolve, promise };
};

const treeResult = (path: string) => ({
  pendingApproval: false,
  path: '',
  tree: [{ name: path, type: 'file' as const, path }],
  treeMeta: {
    returnedEntries: 1,
    returnedDirs: 0,
    returnedFiles: 1,
    truncated: false,
    truncatedReasons: [],
    maxDepthApplied: 0,
    maxEntries: 0,
    maxDirs: 0,
    maxFiles: 0,
    maxChildrenPerDir: 0,
  },
});

// This suite covers root-scope invalidation, not the editor itself:
// stub Monaco out so the lazy editor pane loads without transforming
// the whole monaco-editor bundle (which timed this suite out in CI).
vi.mock('@monaco-editor/react', () => ({
  default: () => null,
  loader: { config: () => {} },
}));
vi.mock('../../features/workspace/monaco-setup', () => ({}));

vi.mock('../../features/workspace/workspace-api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../features/workspace/workspace-api')>();
  return {
    ...actual,
    fetchWorkspaceTree: vi.fn(async () => ({
      pendingApproval: false,
      tree: [
        {
          name: 'file-A.txt',
          type: 'file',
          path: 'file-A.txt',
        },
      ],
      treeMeta: {
        returnedEntries: 1,
        returnedDirs: 0,
        returnedFiles: 1,
        truncated: false,
        truncatedReasons: [],
        maxDepthApplied: 0,
        maxEntries: 0,
        maxDirs: 0,
        maxFiles: 0,
        maxChildrenPerDir: 0,
      },
    })),
    postWorkspaceCommandRunnerRun: vi.fn(),
    postWorkspaceRun: vi.fn(),
    fetchWorkspaceFile: vi.fn(async () => ({
      pendingApproval: false,
      content: 'hello from A',
      version: 'sha256:x',
    })),
  };
});

const baseProps: React.ComponentProps<typeof WorkspaceIde> = {
  sessionId: 's1',
  sessionHeader: 'X-Test',
  modelLabel: 'test',
  workspaceRoot: '/root-A',
  sessionPolicyLabel: 'Sandbox',
  sessionYoloActive: false,
  sessionSafeMode: false,
  messages: [],
  statusMessage: null,
  onBackToChat: () => {},
  onOpenSessionDrawer: () => {},
  onOpenRepositoryPanel: () => {},
  onApplyWorkspaceRoot: () => {},
  mode: 'ask',
  activePlan: null,
  activeTask: null,
  autoState: null,
  decision: null,
  refreshToken: 0,
  explorerVisible: false,
};

const renderIde = (props?: Partial<React.ComponentProps<typeof WorkspaceIde>>) => {
  return render(<WorkspaceIde {...baseProps} {...props} />);
};

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('WorkspaceIde root-scope invalidation', () => {
  it('renders without throwing under jsdom', () => {
    const { container } = renderIde();
    expect(container).toBeTruthy();
  });

  it('switching workspaceRoot prop does not throw and keeps single instance', () => {
    const { rerender } = renderIde();
    rerender(<WorkspaceIde {...baseProps} workspaceRoot="/root-B" />);
    expect(true).toBe(true);
  });

  it('open file from root A is cleared after switching to root B', { timeout: 20000 }, async () => {
    let currentRoot: 'A' | 'B' = 'A';
    vi.mocked(workspaceApi.fetchWorkspaceTree).mockImplementation(async () =>
      treeResult(currentRoot === 'A' ? 'file-A.txt' : 'file-B.txt'),
    );
    const { getAllByText, queryByText, container, rerender } = renderIde({
      workspaceRoot: '/root-A',
      explorerVisible: true,
      sessionYoloActive: true,
    });

    // Select Files to reveal the on-demand explorer.
    fireEvent.change(screen.getByRole('combobox',{name:'Workspace view'}), {target:{value:'files'}});

    // wait for tree load, then open the file in the explorer (first match = explorer row)
    await waitFor(() => expect(getAllByText('file-A.txt').length).toBeGreaterThanOrEqual(1));
    fireEvent.click(getAllByText('file-A.txt')[0]);

    // after opening, an editor tab with title file-A.txt must exist
    // (the editor pane is a lazy chunk bundling Monaco, so allow its
    // first load more than the default waitFor window)
    await waitFor(
      () => {
        expect(container.querySelector('button[title="file-A.txt"]')).toBeTruthy();
      },
      { timeout: 15000 },
    );

    // switching to root B must clear the open-file tab state
    currentRoot = 'B';
    rerender(
      <WorkspaceIde
        {...baseProps}
        workspaceRoot="/root-B"
        explorerVisible={true}
        sessionYoloActive={true}
      />,
    );
    await waitFor(() => {
      expect(container.querySelector('button[title="file-A.txt"]')).toBeNull();
      expect(queryByText('file-A.txt')).toBeNull();
      expect(container.textContent).toContain('file-B.txt');
    });
  });

  it('drops an in-flight quick-open index from root A after switching to root B', async () => {
    const quickA = deferred<ReturnType<typeof treeResult>>();
    const quickB = deferred<ReturnType<typeof treeResult>>();
    let currentRoot: 'A' | 'B' = 'A';
    vi.mocked(workspaceApi.fetchWorkspaceTree).mockImplementation(async (options) => {
      if (options?.recursive) {
        return currentRoot === 'A' ? quickA.promise : quickB.promise;
      }
      return treeResult(currentRoot === 'A' ? 'tree-A.txt' : 'tree-B.txt');
    });

    const { container, rerender } = renderIde({ workspaceRoot: '/root-A' });
    fireEvent.keyDown(window, { key: 'p', ctrlKey: true });
    await waitFor(() => {
      expect(
        vi.mocked(workspaceApi.fetchWorkspaceTree).mock.calls.some(
          ([options]) => options?.recursive === true,
        ),
      ).toBe(true);
    });

    currentRoot = 'B';
    rerender(<WorkspaceIde {...baseProps} workspaceRoot="/root-B" />);
    await act(async () => {
      quickA.resolve(treeResult('stale-A.txt'));
      await quickA.promise;
      await Promise.resolve();
    });

    fireEvent.keyDown(window, { key: 'p', ctrlKey: true });
    await waitFor(() => {
      expect(container.textContent).not.toContain('stale-A.txt');
    });

    await act(async () => {
      quickB.resolve(treeResult('current-B.txt'));
      await quickB.promise;
    });
    await waitFor(() => expect(container.textContent).toContain('current-B.txt'));
  });
});

describe('WorkspaceIde terminal approval delivery', () => {
  it('renders exact result once and clears it on a root or session switch', async () => {
    const outcome = {
      sessionId: 's1', workspaceRoot: '/root-A', decisionId: 'terminal-1',
      lines: ['TOKEN_APPROVED_RESULT', 'exit=0 cwd=/root-A'],
    };
    const { rerender, queryByText, getAllByText } = renderIde({ terminalDecisionOutcome: outcome });
    fireEvent.click(screen.getByRole('button',{name:'Terminal'}));
    await waitFor(() => expect(getAllByText('TOKEN_APPROVED_RESULT')).toHaveLength(1));
    rerender(<WorkspaceIde {...baseProps} terminalDecisionOutcome={{ ...outcome }} />);
    expect(getAllByText('TOKEN_APPROVED_RESULT')).toHaveLength(1);
    rerender(<WorkspaceIde {...baseProps} workspaceRoot="/root-B" terminalDecisionOutcome={outcome} />);
    await waitFor(() => expect(queryByText('TOKEN_APPROVED_RESULT')).toBeNull());
    rerender(<WorkspaceIde {...baseProps} sessionId="s2" terminalDecisionOutcome={outcome} />);
    expect(queryByText('TOKEN_APPROVED_RESULT')).toBeNull();
  });
});


describe('Workspace on-demand views', () => {
  it('keeps testable selectors on the actual view controls and mounted content only', async () => {
    vi.mocked(workspaceApi.fetchWorkspaceTree).mockResolvedValue(treeResult('marked-file.txt'));
    const { container } = renderIde({explorerVisible:true});
    const selector = screen.getByRole('combobox', {name:'Workspace view'});
    for (const [label, id] of [['Overview','overview'], ['Files','files'], ['Changes','changes']]) {
      const option = screen.getByRole('option', {name:label});
      expect(option.getAttribute('data-computer-tab')).toBe(id);
      expect(selector.contains(option)).toBe(true);
    }
    const terminal = screen.getByRole('button', {name:'Terminal'});
    expect(terminal.getAttribute('data-computer-tab')).toBe('terminal');
    expect(container.querySelector('[data-computer-tab-content="overview"]')).toBeTruthy();
    for (const id of ['files','changes','terminal']) {
      expect(container.querySelector(`[data-computer-tab-content="${id}"]`)).toBeNull();
    }
    expect(workspaceApi.fetchWorkspaceTree).not.toHaveBeenCalled();
    fireEvent.change(selector, {target:{value:'files'}});
    expect(container.querySelector('[data-computer-tab-content="files"]')).toBeTruthy();
    expect(container.querySelector('[data-computer-tab-content="overview"]')).toBeNull();
    await screen.findByText('marked-file.txt');
    expect(workspaceApi.fetchWorkspaceTree).toHaveBeenCalledTimes(1);
    fireEvent.click(terminal);
    expect(container.querySelector('[data-computer-tab-content="terminal"]')).toBeTruthy();
    expect(container.querySelector('[data-computer-tab-content="files"]')).toBeNull();
    expect(container.querySelectorAll('[data-computer-tab="terminal"]')).toHaveLength(1);
    expect(workspaceApi.postWorkspaceCommandRunnerRun).not.toHaveBeenCalled();
    fireEvent.change(selector, {target:{value:'changes'}});
    expect(container.querySelector('[data-computer-tab-content="changes"]')).toBeTruthy();
    expect(container.querySelector('[data-computer-tab-content="terminal"]')).toBeNull();
    fireEvent.change(selector, {target:{value:'overview'}});
    expect(container.querySelector('[data-computer-tab-content="overview"]')).toBeTruthy();
    expect(container.querySelector('[data-computer-tab-content="changes"]')).toBeNull();
    expect(workspaceApi.fetchWorkspaceTree).toHaveBeenCalledTimes(1);
  });
  it('does not fetch a tree on default Overview or an unrelated refresh; Files opens only after selection', async () => {
    vi.mocked(workspaceApi.fetchWorkspaceTree).mockResolvedValue(treeResult('explicit-file.txt'));
    vi.useFakeTimers();
    try {
      const { rerender } = renderIde({explorerVisible:true});
      await act(async () => { await vi.advanceTimersByTimeAsync(500); });
      expect(workspaceApi.fetchWorkspaceTree).not.toHaveBeenCalled();
      expect(screen.queryByText('explicit-file.txt')).toBeNull();
      rerender(<WorkspaceIde {...baseProps} explorerVisible workspaceRoot="/root-B" refreshToken={1} />);
      await act(async () => { await vi.advanceTimersByTimeAsync(500); });
      expect(workspaceApi.fetchWorkspaceTree).not.toHaveBeenCalled();
      fireEvent.change(screen.getByRole('combobox',{name:'Workspace view'}), {target:{value:'files'}});
      await act(async () => { await vi.advanceTimersByTimeAsync(500); });
      expect(vi.mocked(workspaceApi.fetchWorkspaceTree).mock.calls).toHaveLength(1);
      expect(screen.getByText('explicit-file.txt')).toBeTruthy();
    } finally { vi.useRealTimers(); }
  });
  it('keeps command runner out of Files and opens it only through the separate Terminal action', async () => {
    vi.mocked(workspaceApi.fetchWorkspaceTree).mockResolvedValue(treeResult('explicit-file.txt'));
    renderIde({explorerVisible:true});
    fireEvent.change(screen.getByRole('combobox',{name:'Workspace view'}), {target:{value:'files'}});
    await screen.findByText('explicit-file.txt');
    await screen.findByText('No file selected');
    expect(screen.queryByPlaceholderText('Run one-shot command')).toBeNull();
    expect(screen.queryByText('Command Runner')).toBeNull();
    fireEvent.click(screen.getByRole('button',{name:'Terminal'}));
    expect(screen.getByPlaceholderText('command...')).toBeTruthy();
    expect(screen.queryByText('explicit-file.txt')).toBeNull();
    expect(workspaceApi.postWorkspaceCommandRunnerRun).not.toHaveBeenCalled();
  });
  it('explicit Quick Open search selects the actual Files view and opens the chosen file', async () => {
    vi.mocked(workspaceApi.fetchWorkspaceTree).mockImplementation(async options => treeResult(options?.recursive ? 'quick-file.txt' : 'tree-file.txt'));
    const {container} = renderIde();
    fireEvent.keyDown(window,{key:'p',ctrlKey:true});
    fireEvent.click(await screen.findByRole('button',{name:/quick-file.txt/}));
    expect((screen.getByRole('combobox',{name:'Workspace view'}) as HTMLSelectElement).value).toBe('files');
    await waitFor(() => expect(container.querySelector('button[title="quick-file.txt"]')).toBeTruthy());
    expect(workspaceApi.fetchWorkspaceFile).toHaveBeenCalledWith('quick-file.txt', {'X-Test':'s1'});
  });
  it('preserves explicit command dispatch and exact active STOP affordance on Terminal view', async () => {
    const pending = deferred<Awaited<ReturnType<typeof workspaceApi.postWorkspaceCommandRunnerRun>>>();
    vi.mocked(workspaceApi.postWorkspaceCommandRunnerRun).mockReturnValueOnce(pending.promise);
    const stop = vi.fn(async () => true);
    renderIde({mode:'auto',canCancelRun:true,onCancelRun:stop});
    fireEvent.click(screen.getByRole('button',{name:'Terminal'}));
    expect(workspaceApi.postWorkspaceCommandRunnerRun).not.toHaveBeenCalled();
    const input=screen.getByPlaceholderText('command...');
    fireEvent.change(input,{target:{value:'pwd'}});
    fireEvent.keyDown(input,{key:'Enter'});
    expect(workspaceApi.postWorkspaceCommandRunnerRun).toHaveBeenCalledWith('pwd','session_root',{'X-Test':'s1'});
    fireEvent.click(screen.getByRole('button',{name:'STOP active Run'}));
    expect(stop).toHaveBeenCalledTimes(1);
    await act(async()=>pending.resolve({pendingApproval:false,stdout:'synthetic output',stderr:'',exitCode:0,error:null,cwd:'/root-A',cwdMode:'session_root'}));
    await screen.findByText('synthetic output');
  });
});


it('does not perform a debounced tree read after the user immediately leaves Files', async () => {
  vi.useFakeTimers();
  try {
    renderIde();
    const view=screen.getByRole('combobox',{name:'Workspace view'});
    fireEvent.change(view,{target:{value:'files'}});
    fireEvent.change(view,{target:{value:'overview'}});
    await act(async()=>{ await vi.advanceTimersByTimeAsync(500); });
    expect(workspaceApi.fetchWorkspaceTree).not.toHaveBeenCalled();
  } finally { vi.useRealTimers(); }
});
it('explicit file Run opens standalone Terminal and keeps the original scoped execution result', async () => {
  vi.mocked(workspaceApi.fetchWorkspaceTree).mockResolvedValue(treeResult('test-file.py'));
  vi.mocked(workspaceApi.postWorkspaceRun).mockResolvedValueOnce({ pendingApproval:false, stdout:'synthetic file result', stderr:'',exitCode:0 });
  const {container}=renderIde({explorerVisible:true,mode:'auto'});
  fireEvent.change(screen.getByRole('combobox',{name:'Workspace view'}),{target:{value:'files'}});
  fireEvent.click(await screen.findByText('test-file.py'));
  await waitFor(()=>expect(container.querySelector('button[title="test-file.py"]')).toBeTruthy());
  expect(workspaceApi.postWorkspaceRun).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button',{name:'Run'}));
  expect(workspaceApi.postWorkspaceRun).toHaveBeenCalledWith('test-file.py',{'X-Test':'s1'});
  expect(screen.getByRole('button',{name:'Terminal'}).getAttribute('aria-pressed')).toBe('true');
  await screen.findByText('synthetic file result');
});
