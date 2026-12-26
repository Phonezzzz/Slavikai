import { Settings } from './Settings';

type GlobalSettingsShellProps = {
  isOpen: boolean;
  onClose: () => void;
  onSaved: () => void;
  onRefreshModels?: () => Promise<unknown>;
  initialTab?: 'access' | null;
};

export function GlobalSettingsShell({
  isOpen,
  onClose,
  onSaved,
  onRefreshModels,
  initialTab = null,
}: GlobalSettingsShellProps) {
  return (
    <Settings
      isOpen={isOpen}
      onClose={onClose}
      onSaved={onSaved}
      onRefreshModels={onRefreshModels}
      initialTab={initialTab}
    />
  );
}
