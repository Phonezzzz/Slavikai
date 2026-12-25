import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { SlavikAvatar, deriveSlavikAvatarState } from '../components/slavik-avatar';

describe('SlavikAvatar', () => {
  it('renders state decoratively', () => {
    render(<SlavikAvatar state="thinking" size={72} />);
    const el = screen.getByTestId('slavik-avatar');
    expect(el.getAttribute('data-state')).toBe('thinking');
    expect(el.getAttribute('aria-hidden')).toBe('true');
  });
  it('derives honest states by priority', () => {
    expect(deriveSlavikAvatarState({ generationActive: false })).toBe('idle');
    expect(deriveSlavikAvatarState({ generationActive: true })).toBe('thinking');
    expect(deriveSlavikAvatarState({ generationActive: true, toolRunning: true })).toBe('tool');
    expect(deriveSlavikAvatarState({ generationActive: true, toolError: true, toolRunning: true })).toBe('error');
    expect(deriveSlavikAvatarState({ generationActive: false, waitingApproval: true })).toBe('waiting');
    expect(deriveSlavikAvatarState({ generationActive: true, generationCancelling: true })).toBe('stopping');
  });
});
