import { useLanguage } from '../language';
import { useEffect, useRef, useState } from 'react';

import { extractErrorMessage } from '../session-payload';

type Snapshot = {
  provider: 'local' | 'openai';
  model: string;
  state: 'missing' | 'package_missing' | 'downloading' | 'ready' | 'error';
  canDownload: boolean;
  canActivate: boolean;
  runtimeReady: boolean;
};

function parseSnapshot(payload: unknown): Snapshot {
  if (!payload || typeof payload !== 'object'
    || !('provider' in payload) || !('model' in payload) || !('state' in payload)) {
    throw new Error('Incomplete embedding status.');
  }
  const { provider, model, state } = payload;
  if ((provider !== 'local' && provider !== 'openai') || typeof model !== 'string' || !model.trim()
    || (state !== 'missing' && state !== 'package_missing' && state !== 'downloading'
      && state !== 'ready' && state !== 'error')) {
    throw new Error('Unknown embedding status.');
  }
  return {
    provider, model, state,
    canDownload: 'can_download' in payload && payload.can_download === true,
    canActivate: 'can_activate' in payload && payload.can_activate === true,
    runtimeReady: 'runtime_ready' in payload && payload.runtime_ready === true,
  };
}

export function EmbeddingNotice() {
  const { t, language } = useLanguage();
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const [busy, setBusy] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const read = useRef<AbortController | null>(null);
  const write = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    read.current = controller;
    void (async () => {
      try {
        const response = await fetch('/ui/api/embeddings/status', { signal: controller.signal });
        const payload: unknown = await response.json();
        if (controller.signal.aborted) return;
        if (!response.ok) throw new Error(extractErrorMessage(payload, 'Unable to check semantic search.'));
        setSnapshot(parseSnapshot(payload));
        setError(null);
      } catch (failure) {
        if (controller.signal.aborted) return;
        setSnapshot(null);
        setError(failure instanceof Error ? failure.message : 'Unable to check semantic search.');
      } finally {
        if (read.current === controller) read.current = null;
      }
    })();
    return () => controller.abort();
  }, [revision]);

  useEffect(() => () => write.current?.abort(), []);

  useEffect(() => {
    if (snapshot?.state !== 'downloading') return;
    const timer = window.setInterval(() => {
      if (!read.current) setRevision((value) => value + 1);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [snapshot?.state]);

  const download = async () => {
    if (write.current || !snapshot) return;
    if (!((snapshot.canDownload && (snapshot.state === 'missing' || snapshot.state === 'error' || snapshot.state === 'package_missing'))
      || (snapshot.canActivate && snapshot.state === 'ready'))) return;
    const controller = new AbortController();
    write.current = controller;
    read.current?.abort();
    setBusy(true);
    try {
      const response = await fetch('/ui/api/embeddings/download', {
        method: 'POST', signal: controller.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: snapshot.model, confirm: true }),
      });
      const payload: unknown = await response.json();
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error(extractErrorMessage(payload, 'Model download failed.'));
      setSnapshot(null);
      setRevision((value) => value + 1);
    } catch (failure) {
      if (controller.signal.aborted) return;
      setSnapshot(null);
      setError(failure instanceof Error ? failure.message : 'Model download failed.');
    } finally {
      if (!controller.signal.aborted) {
        write.current = null;
        setBusy(false);
      }
    }
  };

  if (dismissed || (!snapshot && !error)
    || (snapshot && (snapshot.provider !== 'local' || (snapshot.state === 'ready' && snapshot.runtimeReady)))) return null;

  return (
    <aside aria-label={t("Semantic search availability")} className="flex flex-wrap items-center gap-x-3 gap-y-1 px-4 py-1.5 text-[11px] leading-4 text-zinc-500">
      {snapshot?.state === 'package_missing' && !error ? (
        <p role="status">{t('Semantic search is off. Chat remains available.')} {t('Download installs the pinned library and the model, then enables semantic search.')}</p>
      ) : (
        <p role="status">
          {error ? (language === 'ru' ? 'Не удалось настроить поиск' : 'Unable to check or restore semantic search') + ': ' + t(error)
            : snapshot?.state === 'missing' ? (language === 'ru' ? 'Нет файлов модели поиска ' : 'Missing search model files for ') + snapshot.model + '.'
            : snapshot?.state === 'downloading' ? t('Semantic search model files are downloading.')
            : snapshot?.state === 'ready' ? t('Model files are available, but local semantic search has not been activated in this server process.')
            : t('The local semantic search model could not be loaded.')}
          {' '}{t('Chat remains available.')}
        </p>
      )}
      {snapshot && ['missing', 'ready', 'error', 'package_missing'].includes(snapshot.state) && !snapshot.canDownload && !snapshot.canActivate ? (
        <p className="mt-1 text-xs text-zinc-400">{t("Ask the owner to set up the model on the SlavikAI server.")}</p>
      ) : null}
      <div className="flex flex-wrap items-center gap-2">
        {snapshot && ((snapshot.canDownload && ['missing', 'error', 'package_missing'].includes(snapshot.state))
          || (snapshot.state === 'ready' && snapshot.canActivate)) ? (
          <button type="button" className="rounded-full bg-zinc-800 px-2.5 py-1 text-zinc-100 transition-colors hover:bg-zinc-700 disabled:opacity-40" disabled={busy} onClick={() => { void download(); }}>
            {busy ? t("Starting model setup…") : snapshot.state === 'ready'
              ? t("Activate local model") : snapshot.state === 'error' ? t("Retry model setup") : snapshot.state === 'package_missing' ? t("Install and download") : t("Download model to server")}
          </button>
        ) : null}
        <button type="button" className="rounded-full px-2 py-1 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-40" disabled={busy} onClick={() => setRevision((value) => value + 1)}>{t("Recheck semantic search")}</button>
        <button type="button" className="rounded-full px-2 py-1 text-zinc-500 transition-colors hover:text-zinc-300" onClick={() => setDismissed(true)}>{t("Dismiss notice")}</button>
      </div>
    </aside>
  );
}
