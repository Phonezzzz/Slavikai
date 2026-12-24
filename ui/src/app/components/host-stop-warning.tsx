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
      className="bg-amber-950/30 px-4 py-1.5 text-[11px] leading-4 text-amber-200/90"
    >
      {message}
    </div>
  );
}
