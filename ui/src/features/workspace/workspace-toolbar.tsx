import { ArrowLeft, FolderGit2, Monitor, SlidersHorizontal, SquareTerminal } from 'lucide-react';
import { useLanguage } from '../../app/language';

import { compactPath } from './workspace-helpers';

export type WorkspaceView = 'overview' | 'files' | 'changes' | 'terminal';

type WorkspaceToolbarProps = {
  modelLabel: string;
  indexing: boolean;
  workspaceRoot: string;
  sessionPolicyLabel: string;
  sessionYoloActive: boolean;
  sessionSafeMode: boolean | null;
  statusMessage: string | null | undefined;
  onBackToChat: () => void;
  onOpenSessionDrawer: () => void;
  onOpenProjectPicker: () => void;
  onReindex: () => void;
  view: WorkspaceView;
  onViewChange: (view: WorkspaceView) => void;
  onOpenRepositoryPanel: () => void;
};

export function WorkspaceToolbar({
  modelLabel,
  indexing,
  workspaceRoot,
  sessionPolicyLabel,
  sessionSafeMode,
  statusMessage,
  onBackToChat,
  onOpenSessionDrawer,
  onOpenProjectPicker,
  onReindex,
  view,
  onViewChange,
  onOpenRepositoryPanel,
}: WorkspaceToolbarProps) {
  const { t } = useLanguage();
  const policyBadge = `Session policy: ${sessionPolicyLabel}`;
  const policyClass = sessionPolicyLabel === 'YOLO' ? 'text-red-300' : 'text-zinc-400';
  const toolbarButtonClass =
    'inline-flex shrink-0 items-center gap-1.5 rounded-md border border-zinc-700/80 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300 transition-colors hover:bg-zinc-800 hover:text-zinc-100 disabled:cursor-not-allowed disabled:opacity-40';
  return (
    <>
      <div className="flex min-h-12 flex-wrap items-center gap-x-3 gap-y-2 border-b border-zinc-800/80 px-3 py-2">
        <div className="flex min-w-0 max-w-full items-center gap-2">
          <button
            onClick={onBackToChat}
            className={toolbarButtonClass}
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Chat
          </button>
          <button
            onClick={onOpenSessionDrawer}
            className={toolbarButtonClass}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Session
          </button>
          <span className="min-w-0 truncate text-xs text-zinc-500">{modelLabel}</span>
        </div>

        <div className="flex min-w-0 max-w-full flex-[1_1_260px] flex-wrap items-center justify-start gap-2">
          <div className="flex shrink-0 items-center gap-1.5 text-xs">
            <Monitor className="h-3.5 w-3.5 text-zinc-400" />
            <span className="font-medium text-zinc-300">Slavik Computer</span>
          </div>
          <span className="text-zinc-600">·</span>
          <button
            onClick={onOpenProjectPicker}
            className={`${toolbarButtonClass} min-w-0 max-w-[220px]`}
            title={workspaceRoot || 'Open project'}
          >
            <span className="truncate">
              {workspaceRoot ? compactPath(workspaceRoot, 40) : 'Open Project'}
            </span>
          </button>
          <select aria-label={t('Workspace view')} value={view}
            onChange={(event) => {
              const next = event.target.value;
              if (next === 'overview' || next === 'files' || next === 'changes') onViewChange(next);
            }} className={toolbarButtonClass}>
            <option value="overview" data-computer-tab="overview">{t('Overview')}</option>
            <option value="files" data-computer-tab="files">{t('Files')}</option>
            <option value="changes" data-computer-tab="changes">{t('Changes')}</option>
            {view === 'terminal' ? <option value="terminal" hidden>{t('Terminal')}</option> : null}
          </select>
          <button type="button" data-computer-tab="terminal" aria-pressed={view === 'terminal'} onClick={() => onViewChange('terminal')}
            className={toolbarButtonClass}>
            <SquareTerminal className="h-3.5 w-3.5" />{t('Terminal')}
          </button>
          <button
            onClick={onReindex}
            disabled={indexing}
            className={toolbarButtonClass}
          >
            {indexing ? 'Indexing...' : 'Re-index'}
          </button>
        </div>

        <div className="flex max-w-full flex-wrap items-center justify-start gap-2">
          <span className={`whitespace-nowrap text-xs ${policyClass}`}>
            {policyBadge}
          </span>
          <span className={`whitespace-nowrap text-xs ${sessionSafeMode === null ? 'text-zinc-500' : sessionSafeMode ? 'text-amber-300' : 'text-emerald-300'}`}>
            Session safe mode: {sessionSafeMode === null ? 'Unavailable' : sessionSafeMode ? 'ON' : 'OFF'}
          </span>
          <button
            onClick={onOpenRepositoryPanel}
            className={toolbarButtonClass}
          >
            <FolderGit2 className="h-3.5 w-3.5" />
            Repository
          </button>
        </div>
      </div>

      {statusMessage ? (
        <div className="border-b border-zinc-800/80 px-3 py-2 text-xs text-zinc-400">{statusMessage}</div>
      ) : null}
    </>
  );
}
