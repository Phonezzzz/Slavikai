"""Local Monaco bundle instead of the jsdelivr CDN (E08).

The twenty-fourth slice forced a full resource CSP from an audit of
what the UI loads and left one honest residual: ``@monaco-editor/react``
without a ``loader.config`` loads Monaco itself -- scripts, styles,
the codicon font and blob workers -- from ``cdn.jsdelivr.net`` by
``@monaco-editor/loader`` default, so the CSP had to trust that one
pinned package path in ``script-src``/``style-src``/``font-src`` even
though ``monaco-editor`` is already a bundled dependency (a different
version than the loader default, so the editor that ran was never the
one the lockfile pinned).

Monaco is now bundled locally: one setup module hands the bundled
``monaco-editor`` to the loader and registers the vite ``?worker``
workers, the editor pane imports that setup before ``Editor`` can
mount, and the CSP names no CDN at all.  This guard keeps the class
closed: no CDN host may reappear in ``ui/src`` or in the server CSP,
and the local wiring may not silently disappear (which would fall
back to the loader's CDN default).
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_UI_SRC = _ROOT / "ui" / "src"
_SETUP = _UI_SRC / "features" / "workspace" / "monaco-setup.ts"
_EDITOR_PANE = _UI_SRC / "features" / "workspace" / "workspace-editor-pane.tsx"
_APP_PY = _ROOT / "server" / "http" / "app.py"

_CDN_HOSTS = (
    "cdn.jsdelivr.net",
    "unpkg.com",
    "cdnjs.cloudflare.com",
    "cdn.skypack.dev",
    "esm.sh",
)

_WORKER_IMPORTS = (
    "monaco-editor/editor/editor.worker?worker",
    "monaco-editor/language/json/json.worker?worker",
    "monaco-editor/language/css/css.worker?worker",
    "monaco-editor/language/html/html.worker?worker",
    "monaco-editor/language/typescript/ts.worker?worker",
)


def _ui_sources() -> list[Path]:
    sources = sorted(
        path for path in _UI_SRC.rglob("*") if path.suffix in {".ts", ".tsx"} and path.is_file()
    )
    assert sources, "ui/src scan found no sources -- guard would be vacuous"
    return sources


def test_no_cdn_host_in_ui_sources_or_server_csp() -> None:
    offenders: list[str] = []
    for path in _ui_sources():
        text = path.read_text(encoding="utf-8")
        for host in _CDN_HOSTS:
            # A load needs a URL; a bare mention in a comment loads
            # nothing and must not false-positive the guard.
            if f"//{host}" in text:
                offenders.append(f"{path.relative_to(_ROOT)}: //{host}")
    app_text = _APP_PY.read_text(encoding="utf-8")
    for host in _CDN_HOSTS:
        # A CSP source expression needs no scheme, so the bare host
        # is already an offence in the server policy.
        if host in app_text:
            offenders.append(f"{_APP_PY.relative_to(_ROOT)}: {host}")
    assert not offenders, (
        f"external CDN subresources must not return; bundle locally instead: {offenders}"
    )


def test_monaco_setup_bundles_local_editor_and_workers() -> None:
    assert _SETUP.is_file(), "monaco-setup.ts missing -- loader falls back to CDN"
    text = _SETUP.read_text(encoding="utf-8")
    assert "loader.config({ monaco })" in text
    assert "from 'monaco-editor'" in text or 'from "monaco-editor"' in text
    assert "MonacoEnvironment" in text
    for worker in _WORKER_IMPORTS:
        assert worker in text, f"missing local worker import: {worker}"


def test_editor_pane_imports_monaco_setup() -> None:
    text = _EDITOR_PANE.read_text(encoding="utf-8")
    assert "import './monaco-setup';" in text or 'import "./monaco-setup";' in text
