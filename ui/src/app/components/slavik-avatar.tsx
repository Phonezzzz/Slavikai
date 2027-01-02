import { useEffect, useState } from 'react';
import idleImg from '../../assets/slavik/idle.webp';
import thinkingImg from '../../assets/slavik/thinking.webp';
import codingImg from '../../assets/slavik/coding.webp';
import toolImg from '../../assets/slavik/tool.webp';
import waitingImg from '../../assets/slavik/waiting.webp';
import errorImg from '../../assets/slavik/error.webp';
import doneImg from '../../assets/slavik/done.webp';
import idleClip from '../../assets/slavik/clips/idle.mp4';
import thinkingClip from '../../assets/slavik/clips/thinking.mp4';
import codingClip from '../../assets/slavik/clips/coding.mp4';
import toolClip from '../../assets/slavik/clips/tool.mp4';
import waitingClip from '../../assets/slavik/clips/waiting_approval.mp4';
import errorClip from '../../assets/slavik/clips/error.mp4';
import doneClip from '../../assets/slavik/clips/done.mp4';

export type SlavikAvatarState = 'idle' | 'thinking' | 'coding' | 'tool' | 'waiting' | 'stopping' | 'error' | 'done' | 'unknown';

const STATE_IMAGE: Record<SlavikAvatarState, string> = {
  idle: idleImg, thinking: thinkingImg, coding: codingImg, tool: toolImg,
  waiting: waitingImg, stopping: thinkingImg, error: errorImg, done: doneImg, unknown: waitingImg,
};
const STATE_CLIP: Record<SlavikAvatarState, string> = {
  idle: idleClip, thinking: thinkingClip, coding: codingClip, tool: toolClip,
  waiting: waitingClip, stopping: thinkingClip, error: errorClip, done: doneClip, unknown: waitingClip,
};

export function deriveSlavikAvatarState(input: {
  generationActive: boolean;
  generationCancelling?: boolean;
  toolRunning?: boolean;
  toolError?: boolean;
  waitingApproval?: boolean;
  agentWorking?: boolean;
  // Latest Auto run status from the runtime snapshot. A detached Auto
  // run keeps working while no chat generation is streaming, so the
  // avatar must follow it instead of claiming idle.
  autoStatus?: string | null;
  // A present-but-unreadable runtime fact (unknown task/plan/decision):
  // never present it as idle, the work may still be running.
  runtimeUnknown?: boolean;
}): SlavikAvatarState {
  if (input.toolError) return 'error';
  if (input.waitingApproval || input.autoStatus === 'waiting_approval') return 'waiting';
  if (input.generationCancelling) return 'stopping';
  if (input.toolRunning) return 'tool';
  if (input.autoStatus === 'planning') return 'thinking';
  if (input.autoStatus === 'coding' || input.autoStatus === 'merging' || input.autoStatus === 'running') return 'coding';
  if (input.autoStatus === 'verifying') return 'tool';
  if (input.agentWorking) return 'coding';
  if (input.generationActive) return 'thinking';
  if (input.autoStatus?.startsWith('failed_')) return 'error';
  if (input.runtimeUnknown || input.autoStatus === 'unknown') return 'unknown';
  return 'idle';
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false);
  useEffect(() => {
    if (typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener?.('change', onChange);
    return () => mq.removeEventListener?.('change', onChange);
  }, []);
  return reduced;
}

const STATUS_LABEL: Record<SlavikAvatarState, { en: string; ru: string }> = {
  idle: { en: 'Idle', ru: 'Свободен' },
  thinking: { en: 'Thinking…', ru: 'Думает…' },
  coding: { en: 'Writing…', ru: 'Пишет…' },
  tool: { en: 'Using a tool…', ru: 'Работает с инструментом…' },
  waiting: { en: 'Waiting for approval', ru: 'Ждёт подтверждения' },
  stopping: { en: 'Stopping…', ru: 'Останавливается…' },
  error: { en: 'Something went wrong', ru: 'Что-то пошло не так' },
  done: { en: 'Done', ru: 'Готово' },
  unknown: { en: 'Status unknown', ru: 'Статус неизвестен' },
};

export function slavikAvatarStatusLabel(state: SlavikAvatarState, language: 'en' | 'ru'): string {
  return STATUS_LABEL[state][language];
}

export function SlavikAvatar({ state = 'idle', size = 36, still = false }: { state?: SlavikAvatarState; size?: number; still?: boolean }) {
  const reducedMotion = usePrefersReducedMotion();
  const stillImage = still || reducedMotion || state === 'unknown';
  return (
    <span className="slavik-avatar" data-state={state} data-still={stillImage ? 'true' : undefined} data-testid="slavik-avatar" aria-hidden="true" style={{ width: size, height: size }}>
      {stillImage ? (
        <img src={STATE_IMAGE[state]} alt="" width={size} height={size} draggable={false} />
      ) : (
        <video key={state} src={STATE_CLIP[state]} poster={STATE_IMAGE[state]} width={size} height={size}
          autoPlay muted loop={state !== 'done'} playsInline preload="auto" />
      )}
    </span>
  );
}
