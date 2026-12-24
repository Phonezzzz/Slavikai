import { loader } from '@monaco-editor/react';
import * as monaco from 'monaco-editor';
import CssWorker from 'monaco-editor/language/css/css.worker?worker';
import HtmlWorker from 'monaco-editor/language/html/html.worker?worker';
import JsonWorker from 'monaco-editor/language/json/json.worker?worker';
import TsWorker from 'monaco-editor/language/typescript/ts.worker?worker';
import EditorWorker from 'monaco-editor/editor/editor.worker?worker';

// Bundle Monaco locally instead of letting @monaco-editor/loader fetch
// it from a public CDN by default: the editor that runs is the
// monaco-editor version pinned in package.json, served same-origin,
// so the CSP needs no external script/style/font origin. Importing
// this module (the editor pane does, before Editor can mount) is what
// switches the loader from its CDN default to the bundled copy.
globalThis.MonacoEnvironment = {
  getWorker(_workerId: string, label: string): Worker {
    switch (label) {
      case 'json':
        return new JsonWorker();
      case 'css':
      case 'scss':
      case 'less':
        return new CssWorker();
      case 'html':
      case 'handlebars':
      case 'razor':
        return new HtmlWorker();
      case 'typescript':
      case 'javascript':
        return new TsWorker();
      default:
        return new EditorWorker();
    }
  },
};

// Achromatic editor theme: pure grays plus the warm functional accents
// from styles/theme.css (amber keywords, olive strings, warm red errors).
// The bundled vs-dark theme leaks blue tokens/selection into the UI.
monaco.editor.defineTheme('slavikai-achromatic', {
  base: 'vs-dark',
  inherit: true,
  rules: [
    { token: '', foreground: 'C8C8C8', background: '121212' },
    { token: 'comment', foreground: '7A7A7A', fontStyle: 'italic' },
    { token: 'keyword', foreground: 'D9A441' },
    { token: 'keyword.control', foreground: 'D9A441' },
    { token: 'string', foreground: 'A9C284' },
    { token: 'number', foreground: 'E4B85C' },
    { token: 'regexp', foreground: 'E4B85C' },
    { token: 'type', foreground: 'DEDEDE' },
    { token: 'type.identifier', foreground: 'DEDEDE' },
    { token: 'class', foreground: 'DEDEDE' },
    { token: 'function', foreground: 'ECECEC' },
    { token: 'variable', foreground: 'C8C8C8' },
    { token: 'variable.predefined', foreground: 'A0A0A0' },
    { token: 'constant', foreground: 'E4B85C' },
    { token: 'operator', foreground: 'A0A0A0' },
    { token: 'delimiter', foreground: 'A0A0A0' },
    { token: 'tag', foreground: 'D9A441' },
    { token: 'attribute.name', foreground: 'C8C8C8' },
    { token: 'attribute.value', foreground: 'A9C284' },
    { token: 'invalid', foreground: 'E5534B' },
  ],
  colors: {
    'editor.background': '#121212',
    'editor.foreground': '#C8C8C8',
    'editorCursor.foreground': '#ECECEC',
    'editor.lineHighlightBackground': '#1A1A1A',
    'editor.selectionBackground': '#383838',
    'editor.inactiveSelectionBackground': '#2A2A2A',
    'editorLineNumber.foreground': '#5A5A5A',
    'editorLineNumber.activeForeground': '#A0A0A0',
    'editorIndentGuide.background1': '#242424',
    'editorIndentGuide.activeBackground1': '#383838',
    'editorWidget.background': '#1E1E1E',
    'editorWidget.border': '#383838',
    'editorSuggestWidget.background': '#1E1E1E',
    'editorSuggestWidget.border': '#383838',
    'editorSuggestWidget.selectedBackground': '#303030',
    'editorHoverWidget.background': '#1E1E1E',
    'editorHoverWidget.border': '#383838',
    'scrollbarSlider.background': '#38383880',
    'scrollbarSlider.hoverBackground': '#4A4A4A80',
    'scrollbarSlider.activeBackground': '#5A5A5A80',
    'minimap.background': '#121212',
    focusBorder: '#A0A0A0',
    'list.activeSelectionBackground': '#303030',
    'list.hoverBackground': '#242424',
    'input.background': '#191919',
    'input.border': '#383838',
    'button.background': '#303030',
    'button.hoverBackground': '#383838',
    'textLink.foreground': '#ECECEC',
    'textLink.activeForeground': '#F5F5F5',
  },
});

loader.config({ monaco });
