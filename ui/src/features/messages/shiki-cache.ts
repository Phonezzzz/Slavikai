import type { MessageRenderContext } from './types';
import type { LanguageRegistration, ThemeRegistrationAny } from 'shiki/types';

type HighlightRequest = {
  context: MessageRenderContext;
  code: string;
  language: string | null;
};

type HighlighterLike = {
  codeToHtml: (code: string, options: { lang: string; theme: string }) => string;
};

type LanguageDefinition = LanguageRegistration | LanguageRegistration[];

type LanguageKey =
  | 'bash'
  | 'diff'
  | 'json'
  | 'yaml'
  | 'markdown'
  | 'python'
  | 'javascript'
  | 'typescript'
  | 'tsx'
  | 'jsx'
  | 'html'
  | 'css';

type ThemeKey = 'slavikai-neutral';

const FALLBACK_LANGUAGE = 'text';
const FALLBACK_THEME: ThemeKey = 'slavikai-neutral';

const THEME_BY_CONTEXT: Record<MessageRenderContext, ThemeKey> = {
  chat: 'slavikai-neutral',
  workspace: 'slavikai-neutral',
};

const ALLOWED_HIGHLIGHT_LANGS: readonly LanguageKey[] = [
  'bash',
  'diff',
  'json',
  'yaml',
  'markdown',
  'python',
  'javascript',
  'typescript',
  'tsx',
  'jsx',
  'html',
  'css',
] as const;

const AVAILABLE_THEMES: readonly ThemeKey[] = ['slavikai-neutral'] as const;

const ALLOWED_LANGUAGE_SET = new Set<string>([
  ...ALLOWED_HIGHLIGHT_LANGS,
  FALLBACK_LANGUAGE,
]);

const LANGUAGE_ALIASES: Record<string, string> = {
  sh: 'bash',
  shell: 'bash',
  shellscript: 'bash',
  yml: 'yaml',
  md: 'markdown',
  py: 'python',
  js: 'javascript',
  ts: 'typescript',
  txt: 'text',
};

const highlightCache = new Map<string, string>();
let highlighterPromise: Promise<HighlighterLike> | null = null;

const LANGUAGE_LOADERS: Record<LanguageKey, () => Promise<LanguageDefinition>> = {
  bash: () => import('@shikijs/langs/bash').then((module) => module.default),
  diff: () => import('@shikijs/langs/diff').then((module) => module.default),
  json: () => import('@shikijs/langs/json').then((module) => module.default),
  yaml: () => import('@shikijs/langs/yaml').then((module) => module.default),
  markdown: () => import('@shikijs/langs/markdown').then((module) => module.default),
  python: () => import('@shikijs/langs/python').then((module) => module.default),
  javascript: () => import('@shikijs/langs/javascript').then((module) => module.default),
  typescript: () => import('@shikijs/langs/typescript').then((module) => module.default),
  tsx: () => import('@shikijs/langs/tsx').then((module) => module.default),
  jsx: () => import('@shikijs/langs/jsx').then((module) => module.default),
  html: () => import('@shikijs/langs/html').then((module) => module.default),
  css: () => import('@shikijs/langs/css').then((module) => module.default),
};


// Custom achromatic syntax theme: gray ramp for structure, warm amber for
// keywords/constants and warm olive for strings. No blue, teal or violet
// token colors anywhere; red appears only for diff deletions / invalid
// code. Replaces the previous bundled themes, whose blue/violet
// tokens broke the neutral UI and needed CSS recolor hacks in
// messages.css. Background matches the --code-bg token in theme.css;
// messages.css still forces the <pre> background transparent so the
// oled/warm variants show through.
const SLAVIKAI_NEUTRAL_THEME: ThemeRegistrationAny = {
  name: 'slavikai-neutral',
  type: 'dark',
  colors: {
    'editor.background': '#1A1A1A',
    'editor.foreground': '#DEDEDE',
    'editorLineNumber.foreground': '#5A5A5A',
    'editorLineNumber.activeForeground': '#A0A0A0',
    'editorCursor.foreground': '#ECECEC',
    'editor.selectionBackground': '#383838',
    'editor.lineHighlightBackground': '#242424',
    'editorIndentGuide.background1': '#2A2A2A',
    'editorIndentGuide.activeBackground1': '#383838',
    'diffEditor.insertedTextBackground': '#232D17',
    'diffEditor.removedTextBackground': '#3D1713',
  },
  tokenColors: [
    {
      scope: ['comment', 'punctuation.definition.comment'],
      settings: { foreground: '#7A7A7A', fontStyle: 'italic' },
    },
    {
      scope: [
        'keyword',
        'keyword.control',
        'keyword.operator.new',
        'keyword.operator.expression',
        'storage',
        'storage.type',
        'storage.modifier',
        'entity.name.tag',
        'support.type.property-name.css',
      ],
      settings: { foreground: '#D9A441' },
    },
    {
      scope: [
        'string',
        'string.quoted',
        'string.template',
        'markup.inline.raw.string.markdown',
      ],
      settings: { foreground: '#A9C284' },
    },
    {
      scope: [
        'constant.numeric',
        'constant.language',
        'constant.character.escape',
        'support.constant',
        'variable.language',
      ],
      settings: { foreground: '#E4B85C' },
    },
    {
      scope: [
        'entity.name.function',
        'support.function',
        'meta.function-call.generic',
        'variable.function',
      ],
      settings: { foreground: '#F5F5F5', fontStyle: 'bold' },
    },
    {
      scope: [
        'entity.name.type',
        'entity.name.class',
        'entity.name.namespace',
        'support.type',
        'support.class',
        'entity.other.inherited-class',
      ],
      settings: { foreground: '#C8C8C8' },
    },
    {
      scope: [
        'variable',
        'variable.other',
        'variable.parameter',
        'meta.definition.variable',
      ],
      settings: { foreground: '#DEDEDE' },
    },
    {
      scope: [
        'variable.other.property',
        'support.variable.property',
        'entity.other.attribute-name',
        'meta.object-literal.key',
        'support.type.property-name',
      ],
      settings: { foreground: '#C8C8C8' },
    },
    {
      scope: [
        'keyword.operator',
        'punctuation',
        'punctuation.definition',
        'punctuation.separator',
        'meta.brace',
      ],
      settings: { foreground: '#A0A0A0' },
    },
    {
      scope: ['string.regexp', 'constant.other.character-class.regexp'],
      settings: { foreground: '#E58A7E' },
    },
    {
      scope: ['invalid', 'invalid.illegal', 'markup.deleted', 'markup.deleted.diff'],
      settings: { foreground: '#E5534B' },
    },
    {
      scope: ['markup.inserted', 'markup.inserted.diff'],
      settings: { foreground: '#8FAE5D' },
    },
    {
      scope: ['markup.changed', 'markup.changed.diff'],
      settings: { foreground: '#D9A441' },
    },
    {
      scope: [
        'markup.heading',
        'entity.name.section.markdown',
        'markup.heading.markdown',
      ],
      settings: { foreground: '#F5F5F5', fontStyle: 'bold' },
    },
    {
      scope: ['markup.bold'],
      settings: { foreground: '#ECECEC', fontStyle: 'bold' },
    },
    {
      scope: ['markup.italic'],
      settings: { foreground: '#DEDEDE', fontStyle: 'italic' },
    },
    {
      scope: ['markup.underline.link', 'string.other.link'],
      settings: { foreground: '#DEDEDE', fontStyle: 'underline' },
    },
    {
      scope: ['markup.quote'],
      settings: { foreground: '#A0A0A0', fontStyle: 'italic' },
    },
  ],
};

const THEME_LOADERS: Record<ThemeKey, () => Promise<ThemeRegistrationAny>> = {
  'slavikai-neutral': async () => SLAVIKAI_NEUTRAL_THEME,
};

const stableHash = (value: string): string => {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
};

const normalizeLanguage = (language: string | null): string => {
  if (!language) {
    return FALLBACK_LANGUAGE;
  }
  const normalized = language.trim().toLowerCase();
  if (!normalized) {
    return FALLBACK_LANGUAGE;
  }
  const aliased = LANGUAGE_ALIASES[normalized] ?? normalized;
  if (!ALLOWED_LANGUAGE_SET.has(aliased)) {
    return FALLBACK_LANGUAGE;
  }
  return aliased;
};

const normalizeTheme = (context: MessageRenderContext): ThemeKey => {
  const theme = THEME_BY_CONTEXT[context];
  if (theme && AVAILABLE_THEMES.includes(theme)) {
    return theme;
  }
  return FALLBACK_THEME;
};

const loadAllowedLanguages = async (): Promise<LanguageRegistration[]> => {
  const loaded = await Promise.all(ALLOWED_HIGHLIGHT_LANGS.map((key) => LANGUAGE_LOADERS[key]()));
  const flattened: LanguageRegistration[] = [];
  loaded.forEach((entry) => {
    if (Array.isArray(entry)) {
      flattened.push(...entry);
      return;
    }
    flattened.push(entry);
  });
  return flattened;
};

const loadAllowedThemes = async (): Promise<ThemeRegistrationAny[]> => {
  return Promise.all(AVAILABLE_THEMES.map((key) => THEME_LOADERS[key]()));
};

// The JavaScript regex engine, not the wasm one: the wasm engine
// compiles an embedded module, which forced 'wasm-unsafe-eval' into
// the document CSP (script-src). The JS engine needs no wasm, so the
// CSP is script-src 'self' with no eval allowance at all. forgiving
// skips grammar patterns the JS engine cannot express instead of
// failing the whole highlight; the fallback below still covers a
// hard failure. Guard: tests/test_framing_headers_contract.py scans
// ui/src for the wasm engine so it cannot creep back in without
// reopening the CSP decision.
const createViaBundledApi = async (): Promise<HighlighterLike | null> => {
  try {
    const [coreModule, javascriptEngineModule] = await Promise.all([
      import('shiki/core'),
      import('shiki/engine/javascript'),
    ]);

    if (typeof coreModule.createBundledHighlighter !== 'function') {
      return null;
    }

    const factory = coreModule.createBundledHighlighter({
      langs: LANGUAGE_LOADERS,
      themes: THEME_LOADERS,
      engine: () =>
        javascriptEngineModule.createJavaScriptRegexEngine({ forgiving: true }),
    });

    return await factory({
      langs: [...ALLOWED_HIGHLIGHT_LANGS],
      themes: [...AVAILABLE_THEMES],
    });
  } catch {
    return null;
  }
};

const createViaCoreApi = async (): Promise<HighlighterLike | null> => {
  try {
    const [coreModule, javascriptEngineModule, langs, themes] = await Promise.all([
      import('shiki/core'),
      import('shiki/engine/javascript'),
      loadAllowedLanguages(),
      loadAllowedThemes(),
    ]);
    if (typeof coreModule.createHighlighterCore !== 'function') {
      return null;
    }
    return await coreModule.createHighlighterCore({
      langs,
      themes,
      engine: javascriptEngineModule.createJavaScriptRegexEngine({ forgiving: true }),
    });
  } catch {
    return null;
  }
};

const createHighlighter = async (): Promise<HighlighterLike> => {
  const bundled = await createViaBundledApi();
  if (bundled) {
    return bundled;
  }
  const core = await createViaCoreApi();
  if (core) {
    return core;
  }
  throw new Error('Failed to initialize Shiki highlighter from exported API.');
};

const getHighlighter = (): Promise<HighlighterLike> => {
  if (highlighterPromise) {
    return highlighterPromise;
  }
  highlighterPromise = createHighlighter();
  return highlighterPromise;
};

export const highlightCodeWithCache = async ({ context, code, language }: HighlightRequest): Promise<string> => {
  const theme = normalizeTheme(context);
  const normalizedLanguage = normalizeLanguage(language);
  const cacheKey = `${theme}:${normalizedLanguage}:${stableHash(code)}`;
  const cached = highlightCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const highlighter = await getHighlighter();
  try {
    const html = highlighter.codeToHtml(code, {
      lang: normalizedLanguage,
      theme,
    });
    highlightCache.set(cacheKey, html);
    return html;
  } catch {
    const html = highlighter.codeToHtml(code, {
      lang: FALLBACK_LANGUAGE,
      theme: FALLBACK_THEME,
    });
    highlightCache.set(cacheKey, html);
    return html;
  }
};
