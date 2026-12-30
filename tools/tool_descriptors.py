from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from shared.models import JSONValue

if TYPE_CHECKING:
    from tools.tool_registry import ToolCapability


@dataclass(frozen=True)
class ToolMetadata:
    description: str
    parameters_schema: dict[str, JSONValue]
    # Tool-level effect class, the same value the registry stores on the
    # descriptor at registration ("read" / "write" / "exec"). None means
    # the spec does not declare it: the registry keeps the
    # registration-time capability, and the specs-based classifier treats
    # the tool as unknown (fail-closed). Declared for the desktop tools,
    # whose effect classification is the single authority for the E05-T03
    # desktop verification channel (see ToolRegistry.classify_call).
    capability: ToolCapability | None = None
    # Operations proven read-only for an operation-dispatched tool. None
    # means the tool is not operation-dispatched: the tool-level
    # capability decides. An operation outside this set is state-changing
    # only when it is a declared operation of the tool (its schema enum);
    # anything else is unknown and fails closed.
    read_only_operations: frozenset[str] | None = None


def _schema(
    properties: dict[str, JSONValue],
    *,
    required: list[str] | None = None,
) -> dict[str, JSONValue]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


TOOL_METADATA: dict[str, ToolMetadata] = {
    "capability_lookup": ToolMetadata(
        capability="read",
        description=(
            "Find instructions in the maintained capability catalog for a new task need "
            "or a tool you do not understand. Use natural language or exact capability id. "
            "References never grant permissions or imply availability."
        ),
        parameters_schema=_schema(
            {
                "query": {
                    "type": "string",
                    "maxLength": 256,
                    "description": "Need or capability id.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Returned next_offset (characters).",
                },
                "max_chars": {"type": "integer", "minimum": 1, "maximum": 5000},
                "expected_sha256": {
                    "type": "string",
                    "description": (
                        "Required with nonzero offset; use returned sha256 and capability id."
                    ),
                },
            },
            required=["query"],
        ),
    ),
    "fs": ToolMetadata(
        description="List, read, or write files inside the general sandbox directory.",
        parameters_schema=_schema(
            {
                "op": {
                    "type": "string",
                    "enum": ["list", "read", "write"],
                    "description": "Filesystem operation to run.",
                },
                "path": {
                    "type": "string",
                    "description": "Path relative to sandbox/.",
                },
                "content": {
                    "type": "string",
                    "description": "Text content for write operations.",
                },
            },
            required=["op"],
        ),
    ),
    "web": ToolMetadata(
        description="Search the web or fetch an http/https URL when runtime web access is enabled.",
        parameters_schema=_schema(
            {
                "query": {
                    "type": "string",
                    "description": "Search query or http/https URL.",
                }
            },
            required=["query"],
        ),
    ),
    "shell": ToolMetadata(
        description="Run one approved shell command inside the configured sandbox.",
        parameters_schema=_schema(
            {
                "command": {
                    "type": "string",
                    "description": "Single shell command allowed by shell policy.",
                }
            },
            required=["command"],
        ),
    ),
    "project": ToolMetadata(
        description="Index or search the sandbox/project vector index.",
        parameters_schema=_schema(
            {
                "cmd": {
                    "type": "string",
                    "enum": ["index", "find"],
                    "description": "Project operation.",
                },
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Command arguments, such as path for index or query terms for find."
                    ),
                },
            },
            required=["cmd"],
        ),
    ),
    "image_analyze": ToolMetadata(
        description="Read image dimensions and metadata from base64 data or a local path.",
        parameters_schema=_schema(
            {
                "base64": {
                    "type": "string",
                    "description": "Base64-encoded image bytes.",
                },
                "path": {
                    "type": "string",
                    "description": "Local image path to analyze.",
                },
            },
        ),
    ),
    "image_generate": ToolMetadata(
        description="Generate one or more images through the configured xAI image provider.",
        parameters_schema=_schema(
            {
                "prompt": {"type": "string", "description": "Image prompt."},
                "size": {
                    "type": "string",
                    "description": "Optional size in WIDTHxHEIGHT format.",
                },
                "width": {"type": "integer", "description": "Optional image width."},
                "height": {"type": "integer", "description": "Optional image height."},
                "n": {"type": "integer", "description": "Number of images, 1..10."},
                "model": {"type": "string", "description": "Optional provider model."},
                "response_format": {
                    "type": "string",
                    "enum": ["b64_json", "url"],
                    "description": "Provider response format.",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional provider aspect ratio hint.",
                },
            },
            required=["prompt"],
        ),
    ),
    "tts": ToolMetadata(
        description="Generate speech audio from text through the configured OpenAI TTS provider.",
        parameters_schema=_schema(
            {
                "text": {"type": "string", "description": "Text to synthesize."},
                "voice": {"type": "string", "description": "Voice name or id."},
                "voice_id": {"type": "string", "description": "Voice id alias."},
                "format": {
                    "type": "string",
                    "enum": ["mp3", "wav"],
                    "description": "Audio output format.",
                },
                "model": {"type": "string", "description": "TTS model."},
            },
            required=["text"],
        ),
    ),
    "stt": ToolMetadata(
        description=(
            "Transcribe an audio file from the caller's own audio area through the STT provider."
        ),
        parameters_schema=_schema(
            {
                "file_path": {
                    "type": "string",
                    "description": "Audio filename in the caller's own audio area (basename).",
                },
                "language": {
                    "type": "string",
                    "description": "Optional language code.",
                },
            },
            required=["file_path"],
        ),
    ),
    "workspace_list": ToolMetadata(
        description=(
            "List bounded files and directories in selected workspace. "
            "Connected executors support limit and next_cursor; legacy local listing does not."
        ),
        parameters_schema=_schema(
            {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to workspace root.",
                },
                "recursive": {"type": "boolean", "description": "Whether to walk subdirectories."},
                "max_depth": {"type": "integer", "description": "Maximum recursive depth."},
                "cursor": {
                    "type": "string",
                    "description": (
                        "Connected executor only: returned next_cursor for the "
                        "same directory; do not invent it."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Connected executor only: top-level page size.",
                },
            },
        ),
    ),
    "workspace_read": ToolMetadata(
        description=(
            "Read a bounded UTF-8 page from the selected workspace. Search first; "
            "use start_line or continue with next_offset and expected_version. "
            "Model reads return at most 4096 bytes."
        ),
        parameters_schema=_schema(
            {
                "path": {
                    "type": "string",
                    "description": "File path relative to workspace root.",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4096,
                    "description": "Page byte cap (model maximum/default 4096).",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Zero-based UTF-8 byte offset (use returned next_offset).",
                },
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "One-based LF line number, mutually exclusive with offset.",
                },
                "max_lines": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum number of lines in this page.",
                },
                "expected_version": {
                    "type": "string",
                    "description": "Exact version returned by previous read; reject if changed.",
                },
            },
            required=["path"],
        ),
    ),
    "workspace_write": ToolMetadata(
        description="Overwrite or create a text file in the selected workspace.",
        parameters_schema=_schema(
            {
                "path": {"type": "string", "description": "File path relative to workspace root."},
                "content": {"type": "string", "description": "Full file content to write."},
            },
            required=["path", "content"],
        ),
    ),
    "workspace_create": ToolMetadata(
        description="Create a new text file in the selected workspace.",
        parameters_schema=_schema(
            {
                "path": {"type": "string", "description": "File path relative to workspace root."},
                "content": {"type": "string", "description": "Initial file content."},
                "overwrite": {
                    "type": "boolean",
                    "description": "Allow replacing an existing file.",
                },
            },
            required=["path"],
        ),
    ),
    "workspace_rename": ToolMetadata(
        description="Rename a workspace file or directory without overwriting an existing target.",
        parameters_schema=_schema(
            {
                "old_path": {"type": "string", "description": "Current workspace-relative path."},
                "new_path": {"type": "string", "description": "New workspace-relative path."},
            },
            required=["old_path", "new_path"],
        ),
    ),
    "workspace_move": ToolMetadata(
        description="Move a workspace file or directory without overwriting an existing target.",
        parameters_schema=_schema(
            {
                "from_path": {"type": "string", "description": "Current workspace-relative path."},
                "to_path": {"type": "string", "description": "New workspace-relative path."},
            },
            required=["from_path", "to_path"],
        ),
    ),
    "workspace_delete": ToolMetadata(
        description="Delete a workspace file or, with recursive=true, a workspace directory.",
        parameters_schema=_schema(
            {
                "path": {"type": "string", "description": "Workspace-relative path to delete."},
                "recursive": {
                    "type": "boolean",
                    "description": "Required for deleting directories.",
                },
            },
            required=["path"],
        ),
    ),
    "workspace_patch": ToolMetadata(
        description="Apply a single-file unified hunk patch to a workspace text file.",
        parameters_schema=_schema(
            {
                "path": {"type": "string", "description": "Workspace-relative file path."},
                "patch": {
                    "type": "string",
                    "description": "Single-file unified hunk patch without diff headers.",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Validate patch without writing.",
                },
            },
            required=["path", "patch"],
        ),
    ),
    "workspace_search": ToolMetadata(
        description="Search workspace file names and text contents for a substring.",
        parameters_schema=_schema(
            {
                "query": {
                    "type": "string",
                    "description": "Case-insensitive substring to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory path relative to workspace root (default: root).",
                },
                "max_matches": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": (
                        "Maximum matches (model default/maximum 20; narrow path/query to refine)."
                    ),
                },
            },
            required=["query"],
        ),
    ),
    "workspace_run": ToolMetadata(
        description=(
            "Run a Python script from the selected workspace. With detached=true, "
            "launch it in the background through the durable process registry and "
            "return its stable process_id (use workspace_poll, workspace_log and "
            "workspace_kill with that id)."
        ),
        parameters_schema=_schema(
            {
                "path": {
                    "type": "string",
                    "description": "Python file path relative to workspace root.",
                },
                "detached": {
                    "type": "boolean",
                    "description": (
                        "Launch in the background and return a stable process_id "
                        "instead of waiting for the script to finish."
                    ),
                },
            },
            required=["path"],
        ),
    ),
    "workspace_poll": ToolMetadata(
        capability="read",
        description=(
            "Read bounded stdout/stderr fragments of a workspace process by byte "
            "offsets. Each stream returns at most 2048 raw bytes per call."
        ),
        parameters_schema=_schema(
            {
                "process_id": {
                    "type": "string",
                    "description": "Stable process_id returned by workspace_run.",
                },
                "stdout_offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Next stdout byte offset (default 0).",
                },
                "stderr_offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Next stderr byte offset (default 0).",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2048,
                    "description": "Maximum raw bytes per stream (default 2048, capped at 2048).",
                },
            },
            required=["process_id"],
        ),
    ),
    "workspace_log": ToolMetadata(
        capability="read",
        description=(
            "Read one bounded stream fragment of a workspace process by byte offset. "
            "At most 2048 raw bytes are returned per call."
        ),
        parameters_schema=_schema(
            {
                "process_id": {
                    "type": "string",
                    "description": "Stable process_id returned by workspace_run.",
                },
                "stream": {
                    "type": "string",
                    "enum": ["stdout", "stderr"],
                    "description": "Output stream to read.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Byte offset in the stream (default 0).",
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2048,
                    "description": "Maximum raw bytes returned (default 2048, capped at 2048).",
                },
            },
            required=["process_id", "stream"],
        ),
    ),
    "workspace_kill": ToolMetadata(
        capability="exec",
        description=(
            "Stop one workspace process by stable process_id. Repeating the call "
            "for a terminal process is idempotent and returns the same state."
        ),
        parameters_schema=_schema(
            {
                "process_id": {
                    "type": "string",
                    "description": "Stable process_id returned by workspace_run.",
                }
            },
            required=["process_id"],
        ),
    ),
    "executor_artifact_observe": ToolMetadata(
        capability="read",
        description=(
            "Read the operator-qualified exact local script command, input/output paths and "
            "hashes, profile hash, and whether an output already exists. No execution. "
            "Use this before running a qualified local command or reviewing an earlier effect."
        ),
        parameters_schema=_schema({}),
    ),
    "executor_artifact_run": ToolMetadata(
        capability="write",
        description=(
            "Execute the exact operator-qualified script from executor_artifact_observe. "
            "Repeat the observed command and profile/input hashes and paths, "
            "with expected_output_sha256=null. "
            "A new output is published once; never overwrite or retry an uncertain operation. "
            "Exact one-time approval required."
        ),
        parameters_schema=_schema(
            {
                "profile_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "command": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 32,
                },
                "input_path": {"type": "string"},
                "output_path": {"type": "string"},
                "expected_input_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "expected_output_sha256": {"type": "null"},
            },
            required=[
                "profile_sha256",
                "command",
                "input_path",
                "output_path",
                "expected_input_sha256",
                "expected_output_sha256",
            ],
        ),
    ),
    "workspace_git_stage": ToolMetadata(
        capability="write",
        description=(
            "Stage exact existing source files on the pinned executor. "
            "First observe git status/diff via workspace_terminal_run and use its "
            "git.snapshot_sha256. Requires one-time approval. No push."
        ),
        parameters_schema=_schema(
            {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 100,
                },
                "expected_snapshot_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            },
            required=["paths", "expected_snapshot_sha256"],
        ),
    ),
    "workspace_git_commit": ToolMetadata(
        capability="write",
        description=(
            "Commit only the exact currently staged files in the pinned executor, "
            "using a fresh observed git.snapshot_sha256. Requires one-time approval. No push."
        ),
        parameters_schema=_schema(
            {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 100,
                },
                "expected_snapshot_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "message": {"type": "string", "minLength": 1, "maxLength": 4096},
            },
            required=["paths", "expected_snapshot_sha256", "message"],
        ),
    ),
    "workspace_terminal_run": ToolMetadata(
        description="Run one approved terminal command in the selected workspace.",
        parameters_schema=_schema(
            {
                "command": {"type": "string", "description": "Approved command to run."},
                "cwd_mode": {
                    "type": "string",
                    "enum": ["session_root", "sandbox"],
                    "description": "Working directory mode.",
                },
            },
            required=["command"],
        ),
    ),
    "desktop_file_search": ToolMetadata(
        capability="read",
        description="Search real host files by approximate name and modification time.",
        parameters_schema=_schema(
            {
                "root": {"type": "string", "description": "Host directory; defaults to home."},
                "query": {"type": "string", "description": "Case-insensitive name fragment."},
                "modified_after": {
                    "type": ["string", "number"],
                    "description": "ISO timestamp or unix timestamp lower bound.",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            }
        ),
    ),
    "desktop_file_read": ToolMetadata(
        capability="read",
        description="Read a UTF-8 text file from the real host after local policy checks.",
        parameters_schema=_schema(
            {"path": {"type": "string", "description": "Absolute or home-relative host path."}},
            required=["path"],
        ),
    ),
    "desktop_file_write": ToolMetadata(
        capability="write",
        description="Atomically create or overwrite a text file on the real host.",
        parameters_schema=_schema(
            {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean", "description": "Required for existing files."},
            },
            required=["path", "content"],
        ),
    ),
    "desktop_file_transfer": ToolMetadata(
        capability="write",
        description="Copy, move, or rename a real host file or directory.",
        parameters_schema=_schema(
            {
                "operation": {"type": "string", "enum": ["copy", "move", "rename"]},
                "source": {"type": "string"},
                "destination": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            required=["operation", "source", "destination"],
        ),
    ),
    "desktop_file_delete": ToolMetadata(
        capability="write",
        description="Move a real host file or directory to the user's trash (recoverable delete).",
        parameters_schema=_schema(
            {"path": {"type": "string", "description": "Host path to move to trash."}},
            required=["path"],
        ),
    ),
    "desktop_archive_extract": ToolMetadata(
        capability="write",
        description=(
            "Safely extract zip or tar archives on the host with traversal and size limits."
        ),
        parameters_schema=_schema(
            {
                "archive": {"type": "string"},
                "destination": {"type": "string"},
            },
            required=["archive", "destination"],
        ),
    ),
    "desktop_shell": ToolMetadata(
        capability="exec",
        description=(
            "Run one real-host command as an argv array without a shell. Shell indirection, "
            "privilege escalation, disk formatting, and bootloader commands are denied."
        ),
        parameters_schema=_schema(
            {
                "argv": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "cwd": {"type": "string"},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
            },
            required=["argv"],
        ),
    ),
    "desktop_clipboard": ToolMetadata(
        capability="exec",
        read_only_operations=frozenset({"read"}),
        description=(
            "Read, write, or clear the real desktop clipboard through the detected Wayland/X11 "
            "backend. Clipboard data may be sensitive and is policy-gated."
        ),
        parameters_schema=_schema(
            {
                "operation": {"type": "string", "enum": ["read", "write", "clear"]},
                "text": {"type": "string"},
            },
            required=["operation"],
        ),
    ),
    "desktop_system_info": ToolMetadata(
        capability="read",
        description=(
            "Return bounded structured host OS, CPU, memory, disks, mounts, network, process, "
            "or safe session information. Prefer this over uname/free/df/ps shell commands."
        ),
        parameters_schema=_schema(
            {
                "operation": {
                    "type": "string",
                    "enum": [
                        "summary",
                        "os",
                        "cpu",
                        "memory",
                        "disks",
                        "mounts",
                        "network",
                        "processes",
                        "session",
                    ],
                },
                "query": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            required=["operation"],
        ),
    ),
    "desktop_process": ToolMetadata(
        capability="exec",
        read_only_operations=frozenset({"list", "find", "inspect", "status", "wait"}),
        description=(
            "Typed process management: list/find/inspect, launch without a shell, status/wait, "
            "or stop a PID using its create_time identity. Prefer this over ps/kill and GUI tools."
        ),
        parameters_schema=_schema(
            {
                "operation": {
                    "type": "string",
                    "enum": [
                        "list",
                        "find",
                        "inspect",
                        "launch",
                        "status",
                        "wait",
                        "terminate",
                        "kill",
                    ],
                },
                "argv": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "cwd": {"type": "string"},
                "pid": {"type": "integer", "minimum": 1},
                "expected_create_time": {"type": "number"},
                "query": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
            },
            required=["operation"],
        ),
    ),
    "desktop_systemd": ToolMetadata(
        capability="exec",
        read_only_operations=frozenset({"status", "logs"}),
        description=(
            "Typed systemd status/logs/start/stop/restart/enable/disable with structured state "
            "and post-action verification. Never construct systemctl shell commands."
        ),
        parameters_schema=_schema(
            {
                "operation": {
                    "type": "string",
                    "enum": ["status", "logs", "start", "stop", "restart", "enable", "disable"],
                },
                "unit": {"type": "string"},
                "scope": {"type": "string", "enum": ["system", "user"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            required=["operation", "unit"],
        ),
    ),
    "desktop_package": ToolMetadata(
        capability="exec",
        read_only_operations=frozenset({"search", "query"}),
        description=(
            "Typed Ubuntu package search/query/install/remove/metadata update. Install/remove "
            "are policy-gated and verified; system upgrade is intentionally unsupported."
        ),
        parameters_schema=_schema(
            {
                "operation": {
                    "type": "string",
                    "enum": ["search", "query", "install", "remove", "update_metadata"],
                },
                "package": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            required=["operation"],
        ),
    ),
    "desktop_session": ToolMetadata(
        capability="exec",
        read_only_operations=frozenset({"capabilities"}),
        description=(
            "Typed desktop/session integration for capability discovery, freedesktop DBus "
            "notifications, and verified session locking. No arbitrary DBus calls."
        ),
        parameters_schema=_schema(
            {
                "operation": {"type": "string", "enum": ["capabilities", "notify", "lock"]},
                "title": {"type": "string"},
                "body": {"type": "string"},
            },
            required=["operation"],
        ),
    ),
    "desktop_open": ToolMetadata(
        capability="exec",
        description="Open an http/https URL or existing host file through Gio/desktop opener.",
        parameters_schema=_schema(
            {"target": {"type": "string", "description": "URL or host file path."}},
            required=["target"],
        ),
    ),
    "desktop_browser": ToolMetadata(
        capability="exec",
        # Read-only here means a pure observation of the browser: the
        # call changes no browser state. ``start`` launches the browser,
        # ``switch_tab`` moves the visible page (bring_to_front), and
        # ``login_handoff`` closes the headless session, reopens the same
        # profile headed and opens the login page — all state-changing
        # (DOT [FINDING] P1 follow-up, E05-T03). A later observation on
        # the same page can verify them; an unconfirmed one fails closed.
        read_only_operations=frozenset({"snapshot", "read", "find", "wait", "tabs"}),
        description=(
            "Semantic Playwright browser automation using DOM/accessibility selectors. Use this "
            "before visual GUI for web pages. Supports tabs, navigation, accessible snapshots, "
            "find/read/click/input/select/submit/wait, and verified downloads. For public URLs "
            "or repository research, open/navigate directly then read/snapshot the content; "
            "do not click controls or clone/execute code for a read-only analysis. "
            "When a site needs "
            "the user's own login (password, MFA), call login_handoff with the login page url: "
            "the same browser profile reopens in a visible window on the user's PC, the run "
            "pauses until the user returns control, and the result is a fresh page snapshot. "
            "Returned control is not proof of login: inspect the snapshot before continuing. "
            "Never ask the user for a password or code in chat. "
            "For click/submit you may declare browser_state {entity_id, selector_type, "
            "selector, name, exact, index, expect{kind: text|count, before?, after}}: the "
            "tool captures the entity state before and after inside the same call, and the "
            "run is DONE only if the declared change is confirmed (text: the status element "
            "inside the single element with that id becomes exactly expect.after and was not "
            "already so; count: the entity appears 0 -> 1). Without a confirmed declaration "
            "a click/submit stays UNVERIFIED."
        ),
        parameters_schema=_schema(
            {
                "operation": {
                    "type": "string",
                    "enum": [
                        "start",
                        "open",
                        "new_tab",
                        "navigate",
                        "snapshot",
                        "read",
                        "find",
                        "click",
                        "input",
                        "select",
                        "submit",
                        "wait",
                        "tabs",
                        "switch_tab",
                        "close_tab",
                        "download",
                        "close",
                        "login_handoff",
                    ],
                },
                "url": {"type": "string"},
                "page_id": {"type": "string"},
                "selector_type": {
                    "type": "string",
                    "enum": ["role", "label", "text", "placeholder", "test_id", "css"],
                },
                "selector": {"type": "string"},
                "name": {"type": "string"},
                "index": {"type": "integer", "minimum": 0},
                "exact": {"type": "boolean"},
                "value": {"type": "string"},
                "state": {"type": "string", "enum": ["attached", "detached", "visible", "hidden"]},
                "destination": {"type": "string"},
                "overwrite": {"type": "boolean"},
                "headless": {"type": "boolean"},
                "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "browser_state": {
                    "type": "object",
                    "description": (
                        "Declared postcondition for click/submit (E02-T10): the state of "
                        "the single element with id=entity_id, captured before/after "
                        "inside the same call. kind=text compares the exact inner_text "
                        "of the selector element inside the entity; kind=count observes "
                        "the entity itself appearing (0 -> 1)."
                    ),
                    "properties": {
                        "entity_id": {"type": "string"},
                        "selector_type": {
                            "type": "string",
                            "enum": ["role", "label", "text", "placeholder", "test_id", "css"],
                        },
                        "selector": {"type": "string"},
                        "name": {"type": "string"},
                        "index": {"type": "integer", "minimum": 0},
                        "exact": {"type": "boolean"},
                        "expect": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": ["text", "count"]},
                                "before": {"type": ["string", "integer"]},
                                "after": {"type": ["string", "integer"]},
                            },
                            "required": ["kind", "after"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["entity_id", "expect"],
                    "additionalProperties": False,
                },
            },
            required=["operation"],
        ),
    ),
    "desktop_gui": ToolMetadata(
        capability="exec",
        read_only_operations=frozenset(
            {"capabilities", "windows", "active_window", "observe", "screenshot"}
        ),
        description=(
            "Last-resort desktop GUI capability. Prefer AT-SPI semantic observe/focus/invoke/"
            "set_text, then screenshot+OCR and coordinate input only when native, typed, shell, "
            "or browser DOM interfaces cannot solve the task."
        ),
        parameters_schema=_schema(
            {
                "operation": {
                    "type": "string",
                    "enum": [
                        "capabilities",
                        "windows",
                        "active_window",
                        "observe",
                        "screenshot",
                        "focus",
                        "invoke",
                        "set_text",
                        "click",
                        "type",
                        "shortcut",
                    ],
                },
                "accessible_path": {"type": "string"},
                "window_id": {"type": "string"},
                "action_name": {"type": "string"},
                "text": {"type": "string"},
                "x": {"type": "integer", "minimum": 0, "maximum": 20000},
                "y": {"type": "integer", "minimum": 0, "maximum": 20000},
                "button": {"type": "string", "enum": ["left", "middle", "right"]},
                "shortcut": {"type": "string"},
                "expected_text": {
                    "type": "string",
                    "description": "Optional text that must appear in the post-action observation.",
                },
                "visual": {"type": "boolean"},
            },
            required=["operation"],
        ),
    ),
    "desktop_verify": ToolMetadata(
        capability="read",
        description="Deterministically verify a host result after state-changing Desktop actions.",
        parameters_schema=_schema(
            {
                "check": {
                    "type": "string",
                    "enum": ["path_exists", "path_missing", "file_contains", "process_running"],
                },
                "path": {"type": "string"},
                "expected": {"type": "string"},
                "pid": {"type": "integer"},
                "expected_create_time": {"type": "number"},
            },
            required=["check"],
        ),
    ),
}


def get_tool_metadata(name: str) -> ToolMetadata:
    return TOOL_METADATA[name]
