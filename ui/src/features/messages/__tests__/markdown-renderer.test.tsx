import { cleanup, render } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { MarkdownRenderer } from '../markdown-renderer';

// Message markdown is untrusted content (model / tool output). An
// external image in it must not auto-load: the load itself leaks the
// viewer's IP, user agent and timing to an arbitrary host chosen by
// the markdown, and an http: image additionally lets the markdown
// make the viewer's browser issue cleartext requests to LAN or
// loopback services. External and relative images render as a
// click-through placeholder link (host visible before the click);
// only data:image and blob: sources -- which cannot reach the
// network -- render inline. The document CSP mirrors this with
// img-src 'self' data: blob: (tests/test_framing_headers_contract.py).
afterEach(() => {
  cleanup();
});

const renderMarkdown = (markdown: string) =>
  render(<MarkdownRenderer context="chat" markdown={markdown} />);

describe('MarkdownRenderer images', () => {
  it('does not auto-load an external https image; placeholder link shows alt and host', () => {
    const { container } = renderMarkdown(
      '![diagram](https://tracker.example/pixel.png)',
    );
    expect(container.querySelector('img')).toBeNull();
    const link = container.querySelector('a');
    expect(link?.getAttribute('href')).toBe(
      'https://tracker.example/pixel.png',
    );
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(link?.getAttribute('rel')).toBe('noopener noreferrer');
    expect(link?.textContent).toContain('diagram');
    expect(link?.textContent).toContain('tracker.example');
  });

  it('does not auto-load an http image (cleartext / LAN / loopback)', () => {
    const { container } = renderMarkdown(
      '![cam](http://192.168.1.1/snapshot.jpg)',
    );
    expect(container.querySelector('img')).toBeNull();
    const link = container.querySelector('a');
    expect(link?.getAttribute('href')).toBe(
      'http://192.168.1.1/snapshot.jpg',
    );
    expect(link?.textContent).toContain('192.168.1.1');
  });

  it('does not auto-load a protocol-relative image', () => {
    const { container } = renderMarkdown('![x](//evil.example/x.png)');
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('a')?.textContent).toContain(
      'evil.example',
    );
  });

  it('does not auto-load a same-origin relative image (no ambient-auth GET)', () => {
    const { container } = renderMarkdown('![x](/private/session-export.png)');
    expect(container.querySelector('img')).toBeNull();
    const link = container.querySelector('a');
    expect(link?.getAttribute('href')).toBe('/private/session-export.png');
    expect(link?.getAttribute('target')).toBe('_blank');
  });

  it('labels an external image without alt text by its host', () => {
    const { container } = renderMarkdown('![](https://cdn.example/a.png)');
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('a')?.textContent).toContain(
      'cdn.example',
    );
  });

  it('renders a data:image source inline', () => {
    const src =
      'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==';
    const { container } = renderMarkdown(`![dot](${src})`);
    const img = container.querySelector('img');
    expect(img?.getAttribute('src')).toBe(src);
    expect(img?.getAttribute('alt')).toBe('dot');
    expect(img?.getAttribute('referrerpolicy')).toBe('no-referrer');
  });

  it('renders a blob: source inline', () => {
    const src = 'blob:https://slavikai.example/550e8400-e29b-41d4-a716-446655440000';
    const { container } = renderMarkdown(`![shot](${src})`);
    expect(container.querySelector('img')?.getAttribute('src')).toBe(src);
  });

  it('does not render a non-image data: source as an image', () => {
    const { container } = renderMarkdown(
      '![x](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)',
    );
    expect(container.querySelector('img')).toBeNull();
    // ...and the src is not re-emitted as a click-through href either:
    // the href protocol allowlist never approved data:.
    expect(container.querySelector('a')).toBeNull();
  });

  it('does not re-emit an obfuscated scheme as a placeholder href', () => {
    const { container } = renderMarkdown(
      '![x](<java\tscript:alert(1)>)',
    );
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('a')).toBeNull();
  });

  it('does not render raw HTML images from markdown', () => {
    const { container } = renderMarkdown(
      '<img src="https://tracker.example/raw.png" alt="raw">',
    );
    expect(container.querySelector('img')).toBeNull();
  });

  it('keeps the outer destination for a linked external image', () => {
    const { container } = renderMarkdown(
      '[![badge](https://img.example/badge.svg)](https://example.com/report)',
    );
    expect(container.querySelector('img')).toBeNull();
    const links = container.querySelectorAll('a');
    expect(links).toHaveLength(1);
    expect(links[0]?.getAttribute('href')).toBe('https://example.com/report');
    expect(links[0]?.textContent).toContain('badge');
    expect(links[0]?.textContent).toContain('img.example');
  });

  it('keeps external links click-only with noopener noreferrer', () => {
    const { container } = renderMarkdown('[site](https://example.com/page)');
    const link = container.querySelector('a');
    expect(link?.getAttribute('href')).toBe('https://example.com/page');
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(link?.getAttribute('rel')).toBe('noopener noreferrer');
  });
});
