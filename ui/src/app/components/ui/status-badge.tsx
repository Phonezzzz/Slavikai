import type { ReactNode } from 'react';

import { cn } from './utils';

export type StatusTone =
  | 'neutral'
  | 'active'
  | 'waiting'
  | 'success'
  | 'error'
  | 'cancelled';

const TONE_CLASSES: Record<StatusTone, string> = {
  neutral: 'bg-zinc-800/80 text-zinc-300',
  active: 'bg-zinc-100/10 text-zinc-100',
  waiting: 'bg-amber-500/10 text-amber-300',
  success: 'bg-lime-500/10 text-lime-300',
  error: 'bg-rose-500/10 text-rose-300',
  cancelled: 'bg-zinc-800/50 text-zinc-500',
};

const DOT_CLASSES: Record<StatusTone, string> = {
  neutral: 'bg-zinc-400',
  active: 'animate-pulse bg-zinc-100',
  waiting: 'bg-amber-400',
  success: 'bg-lime-400',
  error: 'bg-rose-400',
  cancelled: 'bg-zinc-500',
};

export function StatusBadge({
  tone,
  children,
  dot = true,
  className,
}: {
  tone: StatusTone;
  children: ReactNode;
  dot?: boolean;
  className?: string;
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-medium leading-4',
        TONE_CLASSES[tone],
        className,
      )}
    >
      {dot ? <span className={cn('h-1.5 w-1.5 rounded-full', DOT_CLASSES[tone])} /> : null}
      {children}
    </span>
  );
}
