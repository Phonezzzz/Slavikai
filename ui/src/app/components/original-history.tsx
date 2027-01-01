import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { History, X } from 'lucide-react';
import { useLanguage } from '../language';
import { useFocusTrap } from '../use-focus-trap';

type Lane = 'chat' | 'workspace';
type OriginalMessage = {
  message_id: string;
  role: string;
  content: string;
  created_at: string;
  attachmentNames: string[];
};
type Page = { messages: OriginalMessage[]; nextCursor: string | null };
type PageResult = { kind: 'loading' } | { kind: 'error'; status: number | null } | { kind: 'ready'; page: Page };
const PAGE_SIZE = 50;
// The signed server cursor carries a losslessly encoded opaque revision.
const MAX_CURSOR_CHARS = 240;
const buttonClass = 'rounded-lg px-3 py-1.5 text-sm text-zinc-300 hover:bg-zinc-800 disabled:opacity-50';

function parsePage(value: unknown, sessionId: string, lane: Lane): Page {
  if (!value || typeof value !== 'object') throw new Error('Invalid original history response');
  const data = value as Record<string, unknown>;
  if (data.session_id !== sessionId || data.lane !== lane || !Array.isArray(data.messages)
      || data.messages.length > PAGE_SIZE || (data.next_cursor !== null &&
        (typeof data.next_cursor !== 'string' || !data.next_cursor || data.next_cursor.length > MAX_CURSOR_CHARS))) {
    throw new Error('Invalid original history response');
  }
  const messages = data.messages.map((item: unknown): OriginalMessage => {
    if (!item || typeof item !== 'object') throw new Error('Invalid original message');
    const message = item as Record<string, unknown>;
    if (message.lane !== lane || typeof message.message_id !== 'string' || typeof message.role !== 'string'
        || typeof message.content !== 'string' || typeof message.created_at !== 'string') {
      throw new Error('Invalid original message');
    }
    const attachmentNames = Array.isArray(message.attachments) ? message.attachments.flatMap((attachment: unknown) => {
      if (!attachment || typeof attachment !== 'object' || !('name' in attachment) || typeof attachment.name !== 'string') return [];
      return [attachment.name];
    }) : [];
    return { message_id: message.message_id, role: message.role, content: message.content, created_at: message.created_at, attachmentNames };
  });
  if (data.next_cursor !== null && messages.length === 0) throw new Error('Invalid empty continuation');
  return { messages, nextCursor: data.next_cursor as string | null };
}

function messageForStatus(status: number | null): string {
  switch (status) {
    case 401: return 'Authentication required. Sign in, then refresh history.';
    case 404: return 'This chat is unavailable.';
    case 409: return 'History changed or the chat was replaced. Refresh history to start again.';
    case 413: return 'An original message exceeds the server page limit. It is not deleted.';
    case 503: return 'Original history is unavailable on the server.';
    default: return 'Could not load original history. Refresh to try again.';
  }
}

function HistoryPage({ sessionId, lane, cursor, onNext }: { sessionId: string; lane: Lane; cursor: string | null; onNext: (cursor: string) => void }) {
  const { t } = useLanguage();
  const [result, setResult] = useState<PageResult>({ kind: 'loading' });
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    const params = new URLSearchParams({ lane, limit: String(PAGE_SIZE) });
    if (cursor !== null) params.set('cursor', cursor);
    async function read() {
      try {
        const response = await fetch(`/ui/api/sessions/${encodeURIComponent(sessionId)}/history/originals?${params}`, {
          credentials: 'same-origin', cache: 'no-store', signal: controller.signal,
        });
        if (!active) return;
        if (!response.ok) {
          setResult({ kind: 'error', status: response.status });
          return;
        }
        const page = parsePage(await response.json(), sessionId, lane);
        if (!active) return;
        if (page.nextCursor !== null && page.nextCursor === cursor) throw new Error('Invalid repeated continuation');
        setResult({ kind: 'ready', page });
      } catch {
        if (active) setResult({ kind: 'error', status: null });
      }
    }
    void read();
    return () => { active = false; controller.abort(); };
  }, [sessionId, lane, cursor]);

  if (result.kind === 'loading') return <p role="status" className="p-4 text-sm text-zinc-400">{t('Loading original history…')}</p>;
  if (result.kind === 'error') return <p role="alert" className="p-4 text-sm text-amber-300">{result.status !== null ? `HTTP ${result.status}: ` : ''}{t(messageForStatus(result.status))}</p>;
  return <>
    <div className="min-h-0 flex-1 overflow-y-auto p-4" tabIndex={0} aria-label={t('Saved messages')}>
      {result.page.messages.length === 0 ? <p className="text-sm text-zinc-400">{t('No saved messages')}</p> : <ol className="space-y-4">
        {result.page.messages.map((message, index) => <li key={`${message.message_id}:${index}`} className="rounded-lg border border-zinc-800 p-3">
          <div className="mb-2 flex flex-wrap items-baseline gap-2 text-xs text-zinc-400">
            <span className="font-medium text-zinc-200">{message.role === 'user' ? t('User') : message.role === 'assistant' ? 'SlavikAI' : message.role}</span>
            <time>{message.created_at}</time>
          </div>
          <div className="select-text whitespace-pre-wrap break-words text-sm text-zinc-100">{message.content}</div>
          {message.attachmentNames.length > 0 && <p className="mt-2 break-words text-xs text-zinc-400">{t('Attachment names:')} {message.attachmentNames.join(', ')}</p>}
        </li>)}
      </ol>}
    </div>
    {result.page.nextCursor !== null && <div className="flex shrink-0 justify-end border-t border-zinc-800 p-2">
      <button type="button" className={buttonClass} onClick={() => onNext(result.page.nextCursor!)}>{t('Next page')}</button>
    </div>}
  </>;
}

function OriginalHistoryDialog({ sessionId, onClose }: { sessionId: string; onClose: () => void }) {
  const { t } = useLanguage();
  const panel = useRef<HTMLDivElement>(null);
  const [lane, setLane] = useState<Lane>('chat');
  const [page, setPage] = useState({ cursor: null as string | null, number: 1, generation: 0 });
  const restart = () => setPage(current => ({ cursor: null, number: 1, generation: current.generation + 1 }));
  useFocusTrap(true, panel);
  useEffect(() => {
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose(); };
    window.addEventListener('keydown', escape);
    return () => window.removeEventListener('keydown', escape);
  }, [onClose]);
  return createPortal(<div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-3" onClick={onClose}>
    <div ref={panel} role="dialog" aria-modal="true" aria-label={t('Original history')} onClick={event => event.stopPropagation()}
      className="flex h-[min(80dvh,720px)] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-zinc-700 bg-zinc-950 shadow-2xl">
      <div className="flex shrink-0 items-center justify-between border-b border-zinc-800 p-3">
        <h2 className="font-medium text-zinc-100">{t('Original history')}</h2>
        <button type="button" className={buttonClass} aria-label={t('Close original history')} onClick={onClose}><X size={18} /></button>
      </div>
      <div className="shrink-0 p-3">
        <p className="text-xs text-zinc-400">{t('Saved messages, oldest first. Reading them does not add them to the chat or model context.')}</p>
        <div className="mt-2 flex flex-wrap items-center gap-1">
          {(['chat', 'workspace'] as const).map(item => <button key={item} type="button" aria-pressed={lane === item}
            className={`${buttonClass} ${lane === item ? 'bg-zinc-800 text-zinc-100' : ''}`}
            onClick={() => { if (lane !== item) { setLane(item); restart(); } }}>{t(item === 'chat' ? 'Chat' : 'Workspace')}</button>)}
          <span className="ml-auto text-xs text-zinc-400">{t('Page')} {page.number}</span>
          <button type="button" className={buttonClass} onClick={restart}>{t('Refresh history')}</button>
        </div>
      </div>
      <HistoryPage key={`${lane}:${page.generation}:${page.number}`} sessionId={sessionId} lane={lane} cursor={page.cursor}
        onNext={cursor => setPage(current => ({ cursor, number: current.number + 1, generation: current.generation }))} />
    </div>
  </div>, document.body);
}

/** Key this control by selected session; closing or switching unmounts every pending read. */
export function OriginalHistoryControl({ sessionId }: { sessionId: string }) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  return <>
    <button type="button" aria-label={t('Original history')} title={t('Original history')} aria-haspopup="dialog"
      onClick={() => setOpen(true)} className="inline-flex h-8 w-8 items-center justify-center rounded-lg text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100">
      <History size={16} />
    </button>
    {open && <OriginalHistoryDialog sessionId={sessionId} onClose={() => setOpen(false)} />}
  </>;
}
