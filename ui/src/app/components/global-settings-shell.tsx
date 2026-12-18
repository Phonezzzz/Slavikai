import { Settings } from './Settings';

type GlobalSettingsShellProps = {
  isOpen: boolean;
  onClose: () => void;
  onSaved: () => void;
  onRefreshModels?: () => Promise<unknown>;
};

export function GlobalSettingsShell({
  isOpen,
  onClose,
  onSaved,
  onRefreshModels,
}: GlobalSettingsShellProps) {
  return (
    <Settings
      isOpen={isOpen}
      onClose={onClose}
      onSaved={onSaved}
      onRefreshModels={onRefreshModels}
    />
  );
}
