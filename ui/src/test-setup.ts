class ResizeObserverMock {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}

if (typeof globalThis.ResizeObserver === 'undefined') {
  globalThis.ResizeObserver = ResizeObserverMock as unknown as typeof ResizeObserver;
}

// jsdom has no CSS.escape; the locally bundled Monaco calls it while
// mounting its theme service in component tests.
if (typeof globalThis.CSS === "undefined" || typeof globalThis.CSS.escape !== "function") {
  const cssEscape = (value: string): string => {
    const text = String(value);
    return text.replace(/./gs, (ch, offset: number) => {
      const code = ch.codePointAt(0) ?? 0;
      if (code === 0) return '\uFFFD';
      if (
        (code >= 0x01 && code <= 0x1f) ||
        code === 0x7f ||
        (offset === 0 && code >= 0x30 && code <= 0x39) ||
        (offset === 1 && code >= 0x30 && code <= 0x39 && text[0] === '-')
      ) {
        return `\\${code.toString(16)} `;
      }
      if (offset === 0 && ch === '-' && text.length === 1) return '\\-';
      if (code >= 0x80 || /[a-zA-Z0-9_-]/.test(ch)) return ch;
      return `\\${ch}`;
    });
  };
  globalThis.CSS = {
    ...(globalThis.CSS ?? {}),
    escape: cssEscape,
    supports: () => false,
  } as typeof CSS;
}

// jsdom has no matchMedia; Monaco queries it for theme detection.
if (typeof window !== "undefined" && typeof window.matchMedia !== "function") {
  window.matchMedia = (query: string): MediaQueryList =>
    ({
      matches: false,
      media: query,
      onchange: null,
      addListener: () => {},
      removeListener: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => false,
    }) as MediaQueryList;
}
