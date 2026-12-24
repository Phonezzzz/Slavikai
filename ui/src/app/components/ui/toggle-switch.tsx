export function ToggleSwitch({
  checked,
  disabled = false,
  label,
  onToggle,
}: {
  checked: boolean;
  disabled?: boolean;
  label: string;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={onToggle}
      className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full p-[2px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-500 focus-visible:ring-offset-2 focus-visible:ring-offset-zinc-950 ${
        checked ? 'bg-zinc-200' : 'bg-zinc-700/80'
      } disabled:cursor-not-allowed disabled:opacity-40`}
    >
      <span
        className={`block h-4 w-4 rounded-full shadow-sm transition-all ${
          checked ? 'translate-x-4 bg-zinc-900' : 'translate-x-0 bg-zinc-300'
        }`}
      />
    </button>
  );
}
