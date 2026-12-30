from __future__ import annotations

import re
from pathlib import Path

UI_PATH_PATTERN = re.compile(r"""/ui/api[\s\S]*?(?=['"`])""")
PLACEHOLDER_PATTERN = re.compile(r"\$\{[\s\S]*?\}|\{[^}]+\}")
ROUTE_REG_PATTERN = re.compile(
    r'add_(?:get|post|put|patch|delete)\(\s*"(?P<path>/ui/api/[^"]+)"',
)

REQUIRED_CANONICAL_PATHS = {
    "/ui/api/runtime/init",
    "/ui/api/settings",
    "/ui/api/tts/speak",
    "/ui/api/stt/transcribe",
}

LEGACY_FORBIDDEN_PATTERNS = {
    r"(?<!/ui)/api/config\b",
    r"(?<!/ui)/api/tts/speak\b",
    r"(?<!/ui)/api/stt/",
    r"/ui/api/session/policy\b",
    r"/ui/api/workspace/settings\b",
    r"/ui/api/project/command\b",
    r"/ui/api/init\b",
}


def _normalize_path(raw: str) -> str:
    path = re.sub(r"\s+", "", raw).split("?", 1)[0]
    path = PLACEHOLDER_PATTERN.sub("{var}", path)
    path = re.sub(r"/{2,}", "/", path)
    if path.endswith("/") and path != "/":
        path = path[:-1]
    return path


def _extract_ui_paths_from_dir(root: Path) -> set[str]:
    paths: set[str] = set()
    for file_path in root.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix not in {".ts", ".tsx", ".py"}:
            continue
        text = file_path.read_text(encoding="utf-8")
        for match in UI_PATH_PATTERN.finditer(text):
            paths.add(_normalize_path(match.group(0)))
    return paths


def _extract_server_routes() -> set[str]:
    sources = [
        Path("server/http/routes.py"),
        Path("server/http_api.py"),
    ]
    routes: set[str] = set()
    for source in sources:
        if not source.exists():
            continue
        text = source.read_text(encoding="utf-8")
        for match in ROUTE_REG_PATTERN.finditer(text):
            routes.add(_normalize_path(match.group("path")))
    return routes


def _matches_registered_route(path: str, registered: str) -> bool:
    """Match a normalized URL or an actual concrete fixture to the route.

    aiohttp's simple path variables consume one nonempty URL segment;
    escaped slash (%2F) is one encoded segment, not a path separator.
    Static suffixes and the complete segment count must still match.
    """
    pattern = re.escape(registered).replace(re.escape("{var}"), r"[^/]+")
    return re.fullmatch(pattern, path) is not None


def test_route_match_accepts_only_registered_segments() -> None:
    registered = "/ui/api/connected/projects/{var}/sessions"
    assert _matches_registered_route("/ui/api/connected/projects/{var}/sessions", registered)
    assert _matches_registered_route("/ui/api/connected/projects/p%2Fone/sessions", registered)
    assert not _matches_registered_route("/ui/api/connected/projects/p/one/sessions", registered)
    assert not _matches_registered_route("/ui/api/connected/projects//sessions", registered)
    assert not _matches_registered_route("/ui/api/connected/projects/p/reconcile", registered)
    assert not _matches_registered_route("/ui/api/connected/projects/p/sessions/stop", registered)
    assert not _matches_registered_route("/ui/api/{var}", "/ui/api/settings")


def test_ui_endpoints_are_registered_in_server_router() -> None:
    ui_paths = _extract_ui_paths_from_dir(Path("ui/src"))
    server_routes = _extract_server_routes()
    missing = sorted(
        path
        for path in ui_paths
        if not any(_matches_registered_route(path, registered) for registered in server_routes)
    )
    assert missing == [], f"UI uses unregistered API routes: {missing}"


def test_canonical_audio_and_settings_routes_are_registered() -> None:
    server_routes = _extract_server_routes()
    missing = sorted(path for path in REQUIRED_CANONICAL_PATHS if path not in server_routes)
    assert missing == [], f"Canonical UI API routes are missing in server router: {missing}"


def test_legacy_ui_api_paths_are_not_used_in_tracked_sources() -> None:
    sources = [
        Path("ui/src"),
        Path("tests/ui_api"),
        Path("server/http"),
        Path("server/http_api.py"),
    ]
    found: dict[str, list[str]] = {}
    for root in sources:
        if root.is_file():
            file_iter = [root]
        else:
            file_iter = root.rglob("*")
        for file_path in file_iter:
            if not file_path.is_file():
                continue
            if file_path.suffix not in {".ts", ".tsx", ".py"}:
                continue
            text = file_path.read_text(encoding="utf-8")
            for legacy_pattern in LEGACY_FORBIDDEN_PATTERNS:
                if re.search(legacy_pattern, text):
                    found.setdefault(legacy_pattern, []).append(str(file_path))
    assert found == {}, f"Found forbidden legacy API paths: {found}"


def test_workspace_assistant_has_no_composer_entrypoint() -> None:
    panel_source = Path("ui/src/features/workspace/workspace-assistant-panel.tsx").read_text(
        encoding="utf-8",
    )
    forbidden = [
        "Ask agent",
        "workspace-composer-textarea",
        "onSendPayload",
        "onAgentInputChange",
    ]
    found = [marker for marker in forbidden if marker in panel_source]
    assert found == [], f"Workspace assistant still exposes composer markers: {found}"

    app_source = Path("ui/src/app/App.tsx").read_text(encoding="utf-8")
    assert "onSendAgentMessage={transport.handleSendWorkspace}" not in app_source


def test_workspace_chat_routes_are_not_product_paths() -> None:
    server_routes = _extract_server_routes()
    ui_paths = _extract_ui_paths_from_dir(Path("ui/src"))
    workspace_chat_paths = {
        "/ui/api/workspace/send",
        "/ui/api/workspace/events/{var}",
    }
    assert workspace_chat_paths.isdisjoint(server_routes)
    assert workspace_chat_paths.isdisjoint(ui_paths)


def test_workspace_ui_entrypoints_use_computer_copy() -> None:
    sources = {
        Path("ui/src/app/components/history-sidebar.tsx"): [': "Workspace";', ">Workspace<"],
        Path("ui/src/features/workspace/workspace-toolbar.tsx"): ["Open Workspace Root"],
        Path("ui/src/features/workspace/workspace-explorer.tsx"): ["Workspace is empty."],
    }
    found: dict[str, list[str]] = {}
    for source, markers in sources.items():
        text = source.read_text(encoding="utf-8")
        for marker in markers:
            if marker in text:
                found.setdefault(str(source), []).append(marker)
    assert found == {}


def test_computer_panel_does_not_replace_chat_screen() -> None:
    app_source = Path("ui/src/app/App.tsx").read_text(encoding="utf-8")
    assert "{activeView === 'workspace' ? (\n          <WorkspaceSessionScreen" not in app_source
    assert "<ChatSessionScreen" in app_source
    assert "activeView === 'workspace' ? (" in app_source
    assert "<WorkspaceSessionScreen" in app_source
