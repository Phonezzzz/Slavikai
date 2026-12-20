import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, expect, it, vi } from 'vitest';
import { MobileNavigationPanel } from '../components/mobile-navigation-panel';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function Harness() {
  const [open, setOpen] = useState(false);
  return <>
    <button onClick={() => setOpen(true)}>Open navigation</button>
    <MobileNavigationPanel open={open} onClose={() => setOpen(false)}>
      <button onClick={() => setOpen(false)}>Close navigation</button>
      <button>New chat</button>
    </MobileNavigationPanel>
  </>;
}

it('opens a modal, traps keyboard focus, and restores the opener on Escape', () => {
  render(<Harness />);
  const opener = screen.getByRole('button', { name: 'Open navigation' });
  opener.focus();
  fireEvent.click(opener);
  const dialog = screen.getByRole('dialog', { name: 'Chat navigation' });
  expect(dialog.getAttribute('aria-modal')).toBe('true');
  const close = screen.getByRole('button', { name: 'Close navigation' });
  const last = screen.getByRole('button', { name: 'New chat' });
  expect(document.activeElement).toBe(close);
  fireEvent.keyDown(document, { key: 'Tab', shiftKey: true });
  expect(document.activeElement).toBe(last);
  fireEvent.keyDown(document, { key: 'Tab' });
  expect(document.activeElement).toBe(close);
  fireEvent.keyDown(window, { key: 'Escape' });
  expect(screen.queryByRole('dialog')).toBeNull();
  expect(document.activeElement).toBe(opener);
});

it('dismisses the mobile modal when the layout crosses the desktop breakpoint', () => {
  vi.stubGlobal('innerWidth', 390);
  render(<Harness />);
  fireEvent.click(screen.getByRole('button', { name: 'Open navigation' }));
  fireEvent.resize(window);
  expect(screen.getByRole('dialog')).toBeTruthy();
  vi.stubGlobal('innerWidth', 1024);
  fireEvent.resize(window);
  expect(screen.queryByRole('dialog')).toBeNull();
});
