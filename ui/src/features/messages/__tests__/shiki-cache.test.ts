import { describe, expect, it } from 'vitest';

import { highlightCodeWithCache } from '../shiki-cache';

// The highlighter runs on shiki's JavaScript regex engine so the
// document CSP needs no wasm eval allowance (script-src 'self').
// Every allowed language must actually highlight (styled spans, not
// the plain-text fallback) in both contexts/themes; a grammar the JS
// engine cannot handle would silently degrade to fallback and this
// test is what catches it.
const SAMPLES: Record<string, string> = {
  bash: 'echo "hi $HOME" | grep -E "a|b" # comment\nfor i in 1 2; do echo $i; done',
  diff: '--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new',
  json: '{"a": [1, 2.5, true, null], "b": "x"}',
  yaml: 'key: value\nlist:\n  - item # c\nnum: 42',
  markdown: '# Title\n\n**bold** [link](https://example.com) `code`\n\n- item',
  python: 'def f(x: int) -> str:\n    return f"{x!r}"  # c\nclass A(B): pass',
  javascript: 'const f = async (x) => { return `v${x}`; }; // c',
  typescript: 'interface A<T> { x: T[] }\nconst y: A<string> = { x: [] };',
  tsx: 'const el = <div className="a">{items.map((i) => <span key={i}>{i}</span>)}</div>;',
  jsx: 'const el = <button onClick={() => go()}>Hi {name}</button>;',
  html: '<!DOCTYPE html><html><body><p class="x">hi</p></body></html>',
  css: '.a:hover { color: #fff; margin: 0 auto; }',
};

describe('highlightCodeWithCache (JavaScript regex engine, no wasm)', () => {
  for (const [language, code] of Object.entries(SAMPLES)) {
    for (const context of ['chat', 'workspace'] as const) {
      it(`highlights ${language} in ${context} context`, async () => {
        const html = await highlightCodeWithCache({ context, code, language });
        expect(html).toContain('<pre');
        // Styled token spans: the plain-text fallback has none of the
        // per-token colors, so this distinguishes real highlighting.
        const styledSpans = html.match(/<span style="color:/g) ?? [];
        expect(styledSpans.length).toBeGreaterThan(2);
      });
    }
  }

  it('falls back to plain text for an unknown language without throwing', async () => {
    const html = await highlightCodeWithCache({
      context: 'chat',
      code: 'plain <text> & symbols',
      language: 'cobol',
    });
    expect(html).toContain('<pre');
    expect(html).not.toContain('<text>');
  });

  it('escapes code content instead of emitting it as markup', async () => {
    const html = await highlightCodeWithCache({
      context: 'chat',
      code: '<script>alert(1)</script>',
      language: 'html',
    });
    expect(html).not.toContain('<script>');
  });
});
