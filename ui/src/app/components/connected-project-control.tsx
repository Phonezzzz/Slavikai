import { useState } from 'react';
import type { ConnectedCatalog, ConnectedPin, ConnectedProjectCard } from '../connected-projects';
import { resolveConnectedBinding } from '../connected-projects';
import { useLanguage } from '../language';

export function ConnectedProjectControl({ catalog, pin, sessionId, onCreate, onRefresh, error = null, busy = false, focusNew = false }: {
  catalog: ConnectedCatalog | null;
  pin: ConnectedPin;
  sessionId: string | null;
  onCreate: (card: ConnectedProjectCard) => void | Promise<void>;
  onRefresh: () => void | Promise<void>;
  error?: string | null;
  busy?: boolean;
  focusNew?: boolean;
}) {
  const { t } = useLanguage();
  const [selected, setSelected] = useState('');
  const card = resolveConnectedBinding(catalog, pin);
  const selectedCard = catalog?.configured ? catalog.projects.find((item) => item.binding_id === selected) : null;
  return <section aria-label={t('Connected project')} className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-2 text-xs text-zinc-300">
    {pin.kind === 'pinned' ? <div className="flex flex-wrap gap-x-2 gap-y-1 break-all" role="status">
      <strong>{t('Pinned project')}</strong><span>{pin.project_id}</span>
      {card ? <><span>{card.machine_id}</span><span>{card.environment}</span><span>{t(card.state === 'online' ? 'Online (last checked)' : card.state === 'offline' ? 'Offline (last checked)' : 'Unknown')}</span>
        <span title={card.capabilities.join(', ')}>{t('Capabilities')}: {card.capabilities.join(', ') || '—'}</span></>
        : <span className="text-amber-300">{t('Pinned binding unavailable or changed. No computer fallback.')}</span>}
      <span title={pin.binding_id}>{t('Binding')}: {pin.binding_id}</span>
    </div> : sessionId && <p role="status">{t(pin.kind === 'unknown' ? 'Session binding unknown. Execution unavailable.' : 'This session has no connected project. Create a pinned session to work.')}</p>}
    {!catalog && <p role="status">{t('Connected project status unknown.')}</p>}
    {catalog && !catalog.configured && <p role="status">{t('Connected executor unavailable. No computer fallback.')}</p>}
    {error && <p role="alert" className="text-amber-300">{error}</p>}
    <div className="flex flex-wrap items-center gap-2">
      {catalog?.configured ? <>
        <label className="flex flex-wrap items-center gap-2">
          <span>{t('Project for a new session')}</span>
          <select aria-label={t('Project for a new session')} autoFocus={focusNew} className="max-w-full rounded bg-zinc-800 p-1" value={selectedCard ? selected : ''} disabled={busy}
            onChange={(event) => setSelected(event.target.value)}>
            <option value="">{t('Select project')}</option>
            {catalog.projects.map((project) => <option key={project.binding_id} value={project.binding_id}>{project.project_id} · {project.machine_id} · {t(project.state === 'online' ? 'Online (last checked)' : project.state === 'offline' ? 'Offline (last checked)' : 'Unknown')}</option>)}
          </select>
        </label>
        <button type="button" className="rounded bg-zinc-800 px-2 py-1 disabled:opacity-50" disabled={busy || !selectedCard} onClick={() => { if (selectedCard) void onCreate(selectedCard); }}>{t('Create pinned session')}</button>
      </> : null}
      <button type="button" className="underline disabled:opacity-50" disabled={busy} onClick={() => void onRefresh()}>{t('Refresh connected projects')}</button>
    </div>
    {catalog?.configured && !catalog.projects.length && <p>{t('No connected projects are available to this account.')}</p>}
  </section>;
}
