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

export type SlavikAvatarState = 'idle' | 'thinking' | 'coding' | 'tool' | 'waiting' | 'stopping' | 'error' | 'done';

const STATE_IMAGE: Record<SlavikAvatarState, string> = {
  idle: idleImg, thinking: thinkingImg, coding: codingImg, tool: toolImg,
  waiting: waitingImg, stopping: thinkingImg, error: errorImg, done: doneImg,
};
const STATE_CLIP: Record<SlavikAvatarState, string> = {
  idle: idleClip, thinking: thinkingClip, coding: codingClip, tool: toolClip,
  waiting: waitingClip, stopping: thinkingClip, error: errorClip, done: doneClip,
};

export function deriveSlavikAvatarState(input: {
  generationActive: boolean;
  generationCancelling?: boolean;
  toolRunning?: boolean;
  toolError?: boolean;
  waitingApproval?: boolean;
  agentWorking?: boolean;
}): SlavikAvatarState {
  if (input.toolError) return 'error';
  if (input.waitingApproval) return 'waiting';
  if (input.generationCancelling) return 'stopping';
  if (input.toolRunning) return 'tool';
  if (input.agentWorking) return 'coding';
  if (input.generationActive) return 'thinking';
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

export function SlavikAvatar({ state = 'idle', size = 36 }: { state?: SlavikAvatarState; size?: number }) {
  const reducedMotion = usePrefersReducedMotion();
  return (
    <span className="slavik-avatar" data-state={state} data-testid="slavik-avatar" aria-hidden="true" style={{ width: size, height: size }}>
      {reducedMotion ? (
        <img src={STATE_IMAGE[state]} alt="" width={size} height={size} draggable={false} />
      ) : (
        <video key={state} src={STATE_CLIP[state]} poster={STATE_IMAGE[state]} width={size} height={size}
          autoPlay muted loop={state !== 'done'} playsInline preload="auto" />
      )}
    </span>
  );
}
