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

loader.config({ monaco });
