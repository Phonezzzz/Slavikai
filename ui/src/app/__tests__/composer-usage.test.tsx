import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeAll, expect, it, vi } from 'vitest';
import { ComposerUsage } from '../components/composer-usage';
import { Canvas } from '../components/canvas';
import { parseRouteOptionsState } from '../session-payload';

const selected = { provider: 'local', model: 'model-a' };
const usage = { promptTokens: 10, completionTokens: 6, totalTokens: 16 };
const route = (provider: string, model: string, quota: string) => parseRouteOptionsState({ provider, model, usage: { quota } });
const open = () => fireEvent.click(screen.getByRole('button', { name: /Tokens and quota/ }));

afterEach(cleanup);
beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });

it('keeps actual usage behind a compact disclosure and expands only on request', () => {
  render(<ComposerUsage usage={usage} selectedModel={selected} routeState={route('local','model-a','unknown')} providers={[]} />);
  expect(screen.getByRole('button', { name: 'Tokens and quota' }).getAttribute('aria-expanded')).toBe('false');
  expect(screen.queryByText('16')).toBeNull();
  open();
  const view = screen.getByRole('group',{name:'Last reported token usage'});
  expect(within(view).getByText('16')).toBeTruthy();
  expect(within(view).getByText('10')).toBeTruthy();
  expect(within(view).getByText('6')).toBeTruthy();
  expect(screen.getByText('Quota unknown')).toBeTruthy();
  open();
  expect(screen.queryByRole('group',{name:'Last reported token usage'})).toBeNull();
});

it('does not convert missing or partial usage into zero, and renders actual zero distinctly', () => {
  const {rerender} = render(<ComposerUsage usage={null} selectedModel={selected} routeState={null} providers={[]} />);
  open();
  expect(screen.getByText('No token usage has been reported.')).toBeTruthy();
  expect(screen.getByText('Quota unknown')).toBeTruthy();
  rerender(<ComposerUsage usage={{promptTokens:null,completionTokens:0,totalTokens:null}} selectedModel={selected} routeState={null} providers={[]} />);
  const group = screen.getByRole('group',{name:'Last reported token usage'});
  expect(within(group).getAllByText('—')).toHaveLength(2);
  expect(within(group).getByText('0')).toBeTruthy();
});

it('shows only evidence for the selected route; unrelated provider locks and stale route state do not exhaust the chosen quota', () => {
  const {rerender} = render(<ComposerUsage usage={usage} selectedModel={selected} routeState={route('other','model-b','exhausted')}
    providers={[{provider:'other', models:[], error:null, quotaLocked:true}]} />);
  open();
  expect(screen.getByText('Quota unknown')).toBeTruthy();
  rerender(<ComposerUsage usage={usage} selectedModel={selected} routeState={route('local','model-a','exhausted')} providers={[]} />);
  expect(screen.getByText('Quota exhausted')).toBeTruthy();
  rerender(<ComposerUsage usage={usage} selectedModel={selected} routeState={null} providers={[{provider:'local', models:[], error:null, quotaLocked:true}]} />);
  expect(screen.getByText('Quota exhausted')).toBeTruthy();
});

it('has no empty control before model selection and mounts below the composer without altering STOP', () => {
  const {rerender} = render(<ComposerUsage usage={null} selectedModel={null} routeState={null} providers={[]} />);
  expect(screen.queryByRole('button')).toBeNull();
  const cancel = vi.fn(async () => true);
  rerender(<Canvas sessionId="session" messages={[]} generationActive canCancelGeneration onCancelSend={cancel}
    composerDetails={<ComposerUsage usage={usage} selectedModel={selected} routeState={null} providers={[]} />} />);
  const stop = screen.getByRole('button', {name:'Stop generation'});
  const reveal = screen.getByRole('button',{name:'Tokens and quota'});
  expect(stop.compareDocumentPosition(reveal) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  const card = stop.closest('[class*="rounded-[24px]"]');
  expect(card).not.toBeNull();
  expect(card!.contains(reveal)).toBe(false);
  fireEvent.click(stop);
  expect(cancel).toHaveBeenCalledOnce();
});
