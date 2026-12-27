import { useBrowserSubject } from '../../app/browser-subject';
import { readBrowserHint, writeBrowserHint } from '../../app/session-storage';
import { useEffect, useRef, useState } from 'react';
import { Folder, FolderOpen, X, ArrowUp, ChevronRight } from 'lucide-react';
import {
  fetchWorkspaceBrowse,
  type BrowseResult,
} from './workspace-api';
import { compactPath } from './workspace-helpers';

type ProjectPickerProps = {
  sessionId: string | null;
  sessionHeader: string;
  workspaceRoot: string;
  loading: boolean;
  onApplyRoot: (rootPath: string) => void;
  onClose: () => void;
};

const RECENT_ROOTS_KEY = 'slavik.project-picker.recent-roots';
const MAX_RECENT_ROOTS = 10;

const loadRecentRoots = (subject: string | null): string[] => {
  try {
    const raw = readBrowserHint(subject, RECENT_ROOTS_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((r): r is string => typeof r === 'string').slice(0, MAX_RECENT_ROOTS);
    }
  } catch {
    // ignore
  }
  return [];
};

const saveRecentRoot = (subject: string | null, rootPath: string): void => {
  const current = loadRecentRoots(subject);
  const filtered = current.filter((r) => r !== rootPath);
  const next = [rootPath, ...filtered].slice(0, MAX_RECENT_ROOTS);
  try {
    writeBrowserHint(subject, RECENT_ROOTS_KEY, JSON.stringify(next));
  } catch {
    // ignore
  }
};

export function ProjectPicker({
  sessionId,
  sessionHeader,
  workspaceRoot,
  loading,
  onApplyRoot,
  onClose,
}: ProjectPickerProps) {
  const browserSubject = useBrowserSubject();
  const [browsePath, setBrowsePath] = useState(workspaceRoot || '');
  const [managedRoot, setManagedRoot] = useState<string | null>(null);
  const [readonlyRoot, setReadonlyRoot] = useState<string | null>(null);
  const [migrationRequired, setMigrationRequired] = useState(false);
  const [fileOperations, setFileOperations] = useState<'managed' | 'legacy_read_only' | 'desktop' | null>(null);
  const [browseResult, setBrowseResult] = useState<BrowseResult | null>(null);
  const [browseError, setBrowseError] = useState<string | null>(null);
  const [browseLoading, setBrowseLoading] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [recentRoots] = useState<string[]>(() => loadRecentRoots(browserSubject));
  const listRef = useRef<HTMLDivElement>(null);

  const requestHeaders: Record<string, string> = sessionId
    ? { [sessionHeader]: sessionId }
    : {};

  const loadBrowse = async (path: string) => {
    if (!sessionId) return;
    setBrowseLoading(true);
    setBrowseError(null);
    try {
      const result = await fetchWorkspaceBrowse(path, requestHeaders);
      setBrowseResult(result);
      setBrowsePath(result.path);
      setSelectedIndex(0);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Browse failed.';
      setBrowseError(message);
    } finally {
      setBrowseLoading(false);
    }
  };

  useEffect(() => {
    void loadBrowse(browsePath || '');
  }, []);

  useEffect(() => {
    setManagedRoot(null);
    setReadonlyRoot(null);
    setMigrationRequired(false);
    setFileOperations(null);
    if (!sessionId) return;
    const controller = new AbortController();
    const session = sessionId;
    void fetch('/ui/api/workspace/root', {
      headers: { [sessionHeader]: session }, signal: controller.signal, cache: 'no-store',
    }).then(async response => {
      if (!response.ok) return;
      const data = await response.json() as { session_id?: unknown; managed_root_path?: unknown; readonly_root_path?: unknown; workspace_migration_required?: unknown; file_operations?: unknown };
      if (controller.signal.aborted || data.session_id !== session) return;
      if (typeof data.managed_root_path === 'string') setManagedRoot(data.managed_root_path);
      setMigrationRequired(data.workspace_migration_required === true);
      if (typeof data.readonly_root_path === 'string') setReadonlyRoot(data.readonly_root_path);
      if (data.file_operations === 'managed' || data.file_operations === 'legacy_read_only' || data.file_operations === 'desktop') {
        setFileOperations(data.file_operations);
      }
    }).catch(() => { /* Keep unknown status honest. */ });
    return () => controller.abort();
  }, [sessionId, sessionHeader, workspaceRoot]);

  const filteredEntries = browseResult
    ? browseResult.entries.filter((e) =>
        searchQuery
          ? e.name.toLowerCase().includes(searchQuery.toLowerCase())
          : true,
      )
    : [];

  const handleKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      setSelectedIndex((prev) => Math.min(prev + 1, Math.max(0, filteredEntries.length - 1)));
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      setSelectedIndex((prev) => Math.max(prev - 1, 0));
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const entry = filteredEntries[selectedIndex];
      if (entry) {
        void loadBrowse(entry.path);
      }
    } else if (event.key === 'Escape') {
      onClose();
    }
  };

  useEffect(() => {
    const sel = listRef.current?.querySelector('[data-selected="true"]');
    if (sel) {
      sel.scrollIntoView({ block: 'nearest' });
    }
  }, [selectedIndex]);

  const handleApplyCurrent = () => {
    const root = browsePath.trim();
    if (root) {
      saveRecentRoot(browserSubject, root);
      onApplyRoot(root);
    }
  };

  const handleRecentClick = (recentPath: string) => {
    saveRecentRoot(browserSubject, recentPath);
    onApplyRoot(recentPath);
  };

  const navigateToParent = () => {
    if (browseResult?.parent) {
      void loadBrowse(browseResult.parent);
    }
  };

  const navigateBreadcrumb = (path: string) => {
    void loadBrowse(path);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950 shadow-2xl shadow-black/60"
        onClick={(event) => event.stopPropagation()}
        onKeyDown={handleKeyDown}
        role="dialog"
        aria-label="Project Picker"
      >
        <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-3">
          <h2 className="text-sm font-semibold text-zinc-100">Open Project</h2>
          <button
            onClick={onClose}
            className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-zinc-700/80 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200"
            aria-label="Close"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        {fileOperations !== null ? (
          <div className="border-b border-zinc-800/80 px-4 py-2 text-xs text-zinc-400">
            {fileOperations === 'desktop'
              ? 'Desktop target: host file policy applies. Switch to Agent mode to use managed files.'
              : fileOperations === 'managed'
              ? 'Managed files: Agent can read and make permitted file changes. Process execution requires separate qualification.'
              : 'Selected project is available for inspection only. Agent file changes require the managed workspace; no project files are moved when switching.'}
            {migrationRequired ? (
              <p role="status" className="mt-2 text-amber-300">Both workspace stores contain files. Isolated process execution is unavailable until the workspace migration is resolved. No files have been moved.</p>
            ) : null}
            {readonlyRoot && readonlyRoot !== workspaceRoot ? (
              <button type="button" className="mt-2 block rounded-md border border-zinc-700 px-2 py-1 text-zinc-200"
                disabled={loading} onClick={() => onApplyRoot(readonlyRoot)}>Inspect other saved workspace (read-only)</button>
            ) : null}
            {managedRoot && managedRoot !== workspaceRoot ? (
              <button type="button" className="mt-2 block rounded-md border border-zinc-700 px-2 py-1 text-zinc-200"
                disabled={loading} onClick={() => onApplyRoot(managedRoot)}>Open managed workspace</button>
            ) : null}
          </div>
        ) : null}

        <div className="border-b border-zinc-800/80 px-4 py-2">
          <input
            value={searchQuery}
            onChange={(event) => {
              setSearchQuery(event.target.value);
              setSelectedIndex(0);
            }}
            placeholder="Search directories..."
            className="w-full rounded-md border border-zinc-700/80 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 outline-none placeholder:text-zinc-500 focus:border-zinc-500"
          />
        </div>

        {browseResult && browseResult.breadcrumbs.length > 1 ? (
          <div className="border-b border-zinc-800/80 px-4 py-1.5 flex items-center gap-1 overflow-x-auto">
            {browseResult.breadcrumbs.map((crumb, idx) => (
              <span key={crumb.path} className="flex items-center gap-1 shrink-0">
                {idx > 0 ? (
                  <ChevronRight className="h-3 w-3 text-zinc-500" />
                ) : null}
                <button
                  onClick={() => navigateBreadcrumb(crumb.path)}
                  className="text-xs text-zinc-400 hover:text-zinc-300 truncate max-w-[120px]"
                >
                  {crumb.name}
                </button>
              </span>
            ))}
          </div>
        ) : null}

        <div className="border-b border-zinc-800/80 px-4 py-1.5 flex items-center justify-between">
          <span className="text-xs text-zinc-500">
            {browseLoading
              ? 'Loading...'
              : browsePath
                ? compactPath(browsePath, 50)
                : 'Select directory'}
          </span>
          {browseResult?.parent ? (
            <button
              onClick={navigateToParent}
              className="inline-flex items-center gap-1 rounded-md border border-zinc-700/80 bg-zinc-900 px-2 py-0.5 text-xs text-zinc-300 transition-colors hover:bg-zinc-800"
            >
              <ArrowUp className="h-3 w-3" />
              Parent
            </button>
          ) : null}
        </div>

        {recentRoots.length > 0 && !searchQuery ? (
          <div className="border-b border-zinc-800/80 px-4 py-2">
            <div className="text-[11px] uppercase tracking-wider text-zinc-500 mb-1">Recent</div>
            <div className="flex flex-wrap gap-1">
              {recentRoots.map((recent) => (
                <button
                  key={recent}
                  onClick={() => handleRecentClick(recent)}
                  className="rounded-md border border-zinc-700/80 bg-zinc-900 px-2 py-0.5 text-xs text-zinc-400 transition-colors hover:bg-zinc-800 truncate max-w-[180px]"
                  title={recent}
                >
                  {compactPath(recent, 30)}
                </button>
              ))}
            </div>
          </div>
        ) : null}

        <div ref={listRef} className="max-h-[280px] overflow-auto" data-scrollbar="always">
          {browseError ? (
            <div className="px-4 py-3 text-xs text-red-400">{browseError}</div>
          ) : browseLoading ? (
            <div className="px-4 py-3 text-xs text-zinc-500">Loading...</div>
          ) : filteredEntries.length === 0 ? (
            <div className="px-4 py-3 text-xs text-zinc-500">
              {searchQuery ? 'No matching directories.' : 'Empty directory.'}
            </div>
          ) : (
            filteredEntries.map((entry, idx) => {
              const isSelected = idx === selectedIndex;
              return (
                <button
                  key={entry.path}
                  onClick={() => {
                    void loadBrowse(entry.path);
                  }}
                  onDoubleClick={handleApplyCurrent}
                  data-selected={isSelected ? 'true' : 'false'}
                  className={`flex w-full items-center gap-2 px-4 py-1.5 text-left text-xs transition-colors ${
                    isSelected
                      ? 'bg-zinc-800 text-zinc-300'
                      : 'text-zinc-400 hover:bg-zinc-900'
                  }`}
                >
                  {browsePath === entry.path ? (
                    <FolderOpen className="h-3.5 w-3.5 shrink-0 text-amber-500" />
                  ) : (
                    <Folder className="h-3.5 w-3.5 shrink-0 text-amber-500" />
                  )}
                  <span className="truncate">{entry.name}</span>
                </button>
              );
            })
          )}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-zinc-800/80 px-4 py-3">
          <button
            onClick={onClose}
            className="rounded-md border border-zinc-700/80 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-400 transition-colors hover:bg-zinc-800"
          >
            Cancel
          </button>
          <button
            onClick={handleApplyCurrent}
            disabled={loading || !browsePath}
            className="rounded-md border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs text-zinc-200 transition-colors hover:bg-zinc-700 disabled:opacity-50"
          >
            {loading ? 'Applying...' : 'Open Project'}
          </button>
        </div>
      </div>
    </div>
  );
}
