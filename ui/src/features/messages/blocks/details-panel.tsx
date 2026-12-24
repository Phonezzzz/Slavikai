import type { ReactNode } from 'react';

type DetailsPanelProps = {
  open: boolean;
  children: ReactNode;
  emptyLabel?: string;
};

export function DetailsPanel({ open, children, emptyLabel = 'No details.' }: DetailsPanelProps) {
  if (!open) {
    return null;
  }
  const hasChildren = Boolean(children);
  return (
    <div className="message-details-panel mt-1 border-l border-zinc-800 py-1 pl-3 pr-0">
      {hasChildren ? children : <div className="message-details-empty">{emptyLabel}</div>}
    </div>
  );
}
