import { Github, Loader2 } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { useLanguage } from '../language';

import type { UiDecision } from '../types';

export type WorkspaceGithubImportResult = {
  status: 'done' | 'pending' | 'partial';
  message?: string | null;
};

export type GithubImportContext =
  | { state: 'connected_only' | 'session_required' }
  | { state: 'available'; sessionId: string; pendingDecision: UiDecision | null;
      onImport: (repositoryUrl: string, branch?: string) => Promise<WorkspaceGithubImportResult> };

type SubmitState = 'idle' | 'submitting' | 'pending' | 'done' | 'partial' | 'error';

const isHttpGithubUrl = (value: string): boolean => {
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
      return false;
    }
    return (parsed.host === 'github.com' || parsed.host === 'www.github.com')
      && !parsed.username && !parsed.password;
  } catch {
    return false;
  }
};

const extractDecisionSourceEndpoint = (decision: UiDecision | null | undefined): string | null => {
  if (!decision || typeof decision.context !== 'object' || !decision.context) {
    return null;
  }
  const source = decision.context.source_endpoint;
  return typeof source === 'string' ? source : null;
};

export function GithubImportForm({ pendingDecision, onImport }: Extract<GithubImportContext, {state:'available'}>) {
  const { t } = useLanguage();
  const submitting = useRef(false);
  const [repositoryUrl, setRepositoryUrl] = useState('');
  const [branch, setBranch] = useState('');
  const [submitState, setSubmitState] = useState<SubmitState>('idle');
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const pendingProjectDecision = useMemo(() => {
    return (
      pendingDecision?.status === 'pending'
      && extractDecisionSourceEndpoint(pendingDecision) === 'project.command'
    );
  }, [pendingDecision]);

  const handleImport = async () => {
    if (submitting.current || pendingProjectDecision) return;
    const repo = repositoryUrl.trim();
    const branchName = branch.trim();
    if (!repo) {
      setSubmitState('error');
      setStatusMessage('Repository URL is required.');
      return;
    }
    if (!isHttpGithubUrl(repo)) {
      setSubmitState('error');
      setStatusMessage('Enter an HTTP(S) GitHub repository URL.');
      return;
    }
    if (branchName.includes(' ')) {
      setSubmitState('error');
      setStatusMessage('Branch must not contain spaces.');
      return;
    }

    submitting.current = true;
    setSubmitState('submitting');
    setStatusMessage(null);
    try {
      const result = await onImport(repo, branchName || undefined);
      if (result.status === 'pending') {
        setSubmitState('pending');
        setStatusMessage(
          result.message ?? 'Close Settings to review approval in the current chat.',
        );
        return;
      }
      setSubmitState(result.status);
      setStatusMessage(result.message ?? (result.status === 'partial'
        ? 'Repository cloned; indexing unconfirmed.' : 'GitHub import completed.'));
    } catch (error) {
      const message = error instanceof Error ? error.message : 'GitHub import request failed.';
      setSubmitState('error');
      setStatusMessage(message);
    } finally {
      submitting.current = false;
    }
  };

  const statusClass =
    submitState === 'error'
      ? 'text-red-300 border-red-900/40 bg-red-950/40'
      : (submitState === 'pending' || submitState === 'partial')
        ? 'text-amber-200 border-amber-800/40 bg-amber-950/30'
        : submitState === 'done'
          ? 'text-lime-200 border-lime-900/40 bg-lime-950/30'
          : 'text-zinc-300 border-zinc-800 bg-zinc-900/70';

  return (
    <section className="space-y-4">
      <label className="block space-y-1">
        <span className="text-xs text-zinc-400">{t('Repository URL')}</span>
        <input
          value={repositoryUrl}
          onChange={(event) => setRepositoryUrl(event.target.value)}
          placeholder="https://github.com/org/repo.git"
          className="w-full rounded-lg border border-transparent bg-zinc-900 px-3 py-2 text-sm text-zinc-100 outline-none transition-colors placeholder:text-zinc-500 focus:border-zinc-600"
        />
      </label>

      <label className="block space-y-1">
        <span className="text-xs text-zinc-400">{t('Branch (optional)')}</span>
        <input
          value={branch}
          onChange={(event) => setBranch(event.target.value)}
          placeholder="main"
          className="w-full rounded-lg border border-transparent bg-zinc-900 px-3 py-2 text-sm text-zinc-100 outline-none transition-colors placeholder:text-zinc-500 focus:border-zinc-600"
        />
      </label>

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => {
            void handleImport();
          }}
          disabled={submitState === 'submitting' || pendingProjectDecision}
          className="inline-flex items-center gap-2 rounded-full bg-zinc-100 px-3.5 py-2 text-sm font-medium text-zinc-950 transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-60"
        >
          {submitState === 'submitting' ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <Github className="h-4 w-4" />
          )}
          {t('Request import')}
        </button>
        {!statusMessage && <span className="text-xs text-zinc-500">
          {pendingProjectDecision
            ? t('Close Settings to review approval in the current chat.')
            : t('Approval, if required, remains in the current chat.')}
        </span>}
      </div>

      {statusMessage ? (
        <div role={submitState === 'error' ? 'alert' : 'status'} className={`rounded-xl border px-3 py-2 text-xs ${statusClass}`}>
          {t(statusMessage)}
        </div>
      ) : null}
    </section>
  );
}
