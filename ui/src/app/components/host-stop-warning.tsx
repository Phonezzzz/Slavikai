// Unconfirmed host stop (E06): rendered from its own state, separate
// from the general status message, so unrelated operations that clear
// the status (rename, settings, bootstrap/select completion) cannot
// hide the fact that host processes may still be running. Only the
// fact's own rules clear it (settled workflow, new send, session
// change) -- see use-session-transport.
export function HostStopWarningBanner({ message }: { message: string | null }) {
  if (!message) {
    return null;
  }
  return (
    <div
      role="alert"
      className="border-b border-amber-900/60 bg-amber-950/40 px-4 py-2 text-xs text-amber-200"
    >
      {message}
    </div>
  );
}
