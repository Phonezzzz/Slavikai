import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { WorkspaceAssistantPanel } from '../../features/workspace/workspace-assistant-panel';

afterEach(cleanup);

const base = {
  mode: 'ask' as const, activePlan: null, activeTask: null, autoState: null,
  decision: null, decisionBusy: false, decisionError: null, messages: [],
  terminalPendingText: null,
};

it('shows actual outcome and duration without duplicate start or empty placeholder', () => {
  render(<WorkspaceAssistantPanel {...base} computerEvents={[
    { kind: 'tool_started', call_id: 'a', tool: 'desktop_browser', ts: 1 },
    { kind: 'tool_finished', call_id: 'a', tool: 'desktop_browser', ts: 2, ok: false,
      duration_ms: 1000, error: 'Navigation denied' },
  ]} />);
  expect(screen.getAllByText('desktop_browser')).toHaveLength(1);
  expect(screen.getByText('Failed')).toBeTruthy();
  expect(screen.getByText('1000 ms')).toBeTruthy();
  expect(screen.getByText('Navigation denied')).toBeTruthy();
  expect(screen.queryByText('Nothing running yet.')).toBeNull();
});

it('does not present a missing completion as a successful tool outcome', () => {
  render(<WorkspaceAssistantPanel {...base} computerEvents={[
    { kind: 'tool_started', call_id: 'a', tool: 'desktop_browser', ts: 1 },
  ]} />);
  expect(screen.getByText(/completion not observed/)).toBeTruthy();
  expect(screen.queryByText('Tool returned OK')).toBeNull();
});

it('uses actual generation state before the first tool observation', () => {
  render(<WorkspaceAssistantPanel {...base} generationActive />);
  expect(screen.getByText('Task running')).toBeTruthy();
  expect(screen.queryByText('Nothing running yet.')).toBeNull();
});
