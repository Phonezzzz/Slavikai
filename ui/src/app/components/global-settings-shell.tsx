import { Settings } from './Settings';
import type { GithubImportContext } from './repository-panel';

type GlobalSettingsShellProps = {
  isOpen: boolean;
  onClose: () => void;
  onSaved: () => void;
  onRefreshModels?: () => Promise<unknown>;
  initialTab?: 'access' | 'api' | null;
  githubImport?: GithubImportContext;
};

export function GlobalSettingsShell({
  isOpen,
  onClose,
  onSaved,
  onRefreshModels,
  initialTab = null,
  githubImport,
}: GlobalSettingsShellProps) {
  return (
    <Settings
      isOpen={isOpen}
      onClose={onClose}
      onSaved={onSaved}
      onRefreshModels={onRefreshModels}
      initialTab={initialTab}
      githubImport={githubImport}
    />
  );
}
