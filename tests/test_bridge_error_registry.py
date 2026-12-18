"""DOT P2 #455: the bridge error-code registry is closed and complete.

``stable_bridge_error_code`` used to check only the shape of the
wire string (bounded snake_case), so an unregistered code -- and,
via ``$``, a code with a trailing newline -- travelled into
diagnostics/run_stop payloads, the effect journal and the log. Now
only codes registered in ``REGISTERED_BRIDGE_ERROR_CODES`` pass the
client boundary as themselves; everything else collapses to
``bridge_error``, which every consumer must treat as unknown
outcome, never as a confirmed refusal.

The AST guard below scans every raise site in ``host_bridge/`` so a
new daemon/broker/client code cannot ship unregistered (it would
silently collapse to ``bridge_error`` in production), and no stale
registry entry can linger after its raise site is removed. Dynamic
sites (``exc.code`` re-raises in daemon/diag/process) only propagate
codes already raised at a scanned site.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from core.bridge_effect_recorder import (
    DESKTOP_PRE_DISPATCH_NO_EFFECT_CODES,
    OUTCOME_NO_EFFECT,
    OUTCOME_UNKNOWN,
    REASON_UNCLASSIFIED,
    BridgeEffectRecorder,
)
from host_bridge.client import ERROR_BRIDGE_ERROR, stable_bridge_error_code
from host_bridge.protocol import REGISTERED_BRIDGE_ERROR_CODES
from server.http.common.run_stop import _UNKNOWN_OUTCOME_CODES

_HOST_BRIDGE = Path(__file__).resolve().parent.parent / "host_bridge"
_SNAKE = re.compile(r"[a-z][a-z0-9_]*")
_ERROR_CLASSES = frozenset(
    {
        "BridgeProtocolError",
        "MalformedRequestError",
        "UnsupportedVersionError",
        "InvalidRequestIdError",
        "UnknownFieldError",
        "UnknownCapabilityError",
        "FrameTooLargeError",
        "RequestTimeoutError",
        "ProcessError",
        "FsError",
        "DiagError",
        "DesktopError",
        "BrokerError",
        "BridgeClientError",
    }
)


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for node in tree.body:
        value: ast.expr | None = None
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            value, targets = node.value, list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            value, targets = node.value, [node.target]
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value.value
    return constants


def _codes_from_expr(expr: ast.expr, constants: dict[str, str]) -> set[str]:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return {expr.value} if _SNAKE.fullmatch(expr.value) else set()
    if isinstance(expr, ast.Name) and expr.id in constants:
        value = constants[expr.id]
        return {value} if _SNAKE.fullmatch(value) else set()
    if isinstance(expr, ast.Attribute):
        # Qualified constant: effect.EFFECT_BUILD_FAILED. The
        # module-qualified key wins over the bare name so same-named
        # constants in different modules cannot collide.
        key = f"{expr.value.id}.{expr.attr}" if isinstance(expr.value, ast.Name) else expr.attr
        value = constants.get(key) or constants.get(expr.attr)
        if value:
            return {value} if _SNAKE.fullmatch(value) else set()
    if isinstance(expr, ast.IfExp):
        return _codes_from_expr(expr.body, constants) | _codes_from_expr(expr.orelse, constants)
    return set()


def _codes_from_call_args(call: ast.Call, constants: dict[str, str]) -> set[str]:
    """Code from a call's first positional arg or ``code=`` keyword."""
    codes: set[str] = set()
    args = call.args
    if args and isinstance(args[0], ast.Name) and args[0].id == "self":
        # Direct base call: FsError.__init__(self, "<code>", ...).
        args = args[1:]
    if args:
        codes |= _codes_from_expr(args[0], constants)
    for keyword in call.keywords:
        if keyword.arg == "code":
            codes |= _codes_from_expr(keyword.value, constants)
    return codes


def _error_class_names(trees: dict[Path, ast.Module]) -> set[str]:
    """Known error classes plus every subclass defined in the package,
    and import aliases of either (``FsError as FE``), so a new error
    subclass cannot slip past the guard by not being listed here."""
    classes: list[tuple[str, set[str]]] = []
    imports: list[tuple[str, str | None]] = []
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                bases = {
                    base.id if isinstance(base, ast.Name) else base.attr
                    for base in node.bases
                    if isinstance(base, (ast.Name, ast.Attribute))
                }
                classes.append((node.name, bases))
            elif isinstance(node, ast.ImportFrom):
                imports.extend((alias.name, alias.asname) for alias in node.names)
    names = set(_ERROR_CLASSES)
    changed = True
    while changed:
        changed = False
        for name, bases in classes:
            if name not in names and bases & names:
                names.add(name)
                changed = True
        for name, asname in imports:
            if name in names and asname and asname not in names:
                names.add(asname)
                changed = True
    return names


def _hardcoded_code_classes(trees: dict[Path, ast.Module]) -> set[str]:
    """Error subclasses whose ``__init__`` hardcodes the wire code
    (``super().__init__("<code>", ...)``): at their raise sites the
    first argument is the message, not a code, so scanning it would
    mistake a snake_case message for a code declaration. Their code
    is captured by the class-body scan instead. A subclass that
    inherits such an ``__init__`` without overriding it is hardcoded
    too."""
    directly: set[str] = set()
    defines_init: set[str] = set()
    bases_of: dict[str, set[str]] = {}
    for tree in trees.values():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases_of[node.name] = {
                base.id if isinstance(base, ast.Name) else base.attr
                for base in node.bases
                if isinstance(base, (ast.Name, ast.Attribute))
            }
            for item in node.body:
                if not (isinstance(item, ast.FunctionDef) and item.name == "__init__"):
                    continue
                defines_init.add(node.name)
                for sub in ast.walk(item):
                    if not (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "__init__"
                    ):
                        continue
                    start = (
                        1
                        if sub.args
                        and isinstance(sub.args[0], ast.Name)
                        and sub.args[0].id == "self"
                        else 0
                    )
                    candidates = list(sub.args[start : start + 1]) + [
                        keyword.value for keyword in sub.keywords if keyword.arg == "code"
                    ]
                    if any(
                        isinstance(candidate, ast.Constant)
                        and isinstance(candidate.value, str)
                        and _SNAKE.fullmatch(candidate.value)
                        for candidate in candidates
                    ):
                        directly.add(node.name)
    names = set(directly)
    changed = True
    while changed:
        changed = False
        for name, bases in bases_of.items():
            if name not in names and name not in defines_init and bases & names:
                names.add(name)
                changed = True
    return names


def _scanned_raise_site_codes() -> set[str]:
    trees = {
        path: ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(_HOST_BRIDGE.rglob("*.py"))
    }
    # Module-level string constants across the package (e.g.
    # EFFECT_BUILD_FAILED in effect.py, imported by its raise sites).
    constants: dict[str, str] = {}
    bare: dict[str, set[str]] = {}
    for path, tree in trees.items():
        module = ".".join(path.relative_to(_HOST_BRIDGE).with_suffix("").parts)
        for name, value in _module_string_constants(tree).items():
            constants[f"{module}.{name}"] = value
            constants[f"{path.stem}.{name}"] = value
            bare.setdefault(name, set()).add(value)
    for name, values in bare.items():
        if len(values) == 1:
            constants[name] = values.pop()
    error_classes = _error_class_names(trees)
    hardcoded = _hardcoded_code_classes(trees)
    codes: set[str] = set()
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                # Bare and qualified calls: FsError(...) and
                # protocol.BridgeProtocolError(...).
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else (func.attr if isinstance(func, ast.Attribute) else None)
                )
                if name in error_classes and name not in hardcoded:
                    codes |= _codes_from_call_args(node, constants)
            elif isinstance(node, ast.ClassDef) and node.name in error_classes:
                # Subclass defaults: super().__init__("<code>", ...)
                # or super().__init__(code="<code>", ...). Only
                # __init__ calls: any other call inside the class
                # (logging, helpers) is not a code declaration.
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        for sub in ast.walk(item):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and sub.func.attr == "__init__"
                            ):
                                codes |= _codes_from_call_args(sub, constants)
            elif isinstance(node, ast.Assign):
                # Local selection: code = "a" if cond else "b"
                # (desktop route/portal-denied selection), including
                # tuple unpacking: code, message = "a", "...".
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "code":
                        codes |= _codes_from_expr(node.value, constants)
                    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(
                        node.value, (ast.Tuple, ast.List)
                    ):
                        for element, value in zip(target.elts, node.value.elts, strict=False):
                            if isinstance(element, ast.Name) and element.id == "code":
                                codes |= _codes_from_expr(value, constants)
            elif isinstance(node, ast.AnnAssign):
                # Annotated local selection: code: str = "a" if ...
                if (
                    isinstance(node.target, ast.Name)
                    and node.target.id == "code"
                    and node.value is not None
                ):
                    codes |= _codes_from_expr(node.value, constants)
            elif isinstance(node, ast.NamedExpr):
                # Walrus selection: (code := "a" if cond else "b").
                if isinstance(node.target, ast.Name) and node.target.id == "code":
                    codes |= _codes_from_expr(node.value, constants)
    return codes


def test_every_raise_site_code_is_registered() -> None:
    scanned = _scanned_raise_site_codes()
    assert len(scanned) > 80, "AST scan found suspiciously few codes"
    assert scanned <= REGISTERED_BRIDGE_ERROR_CODES, (
        "unregistered bridge error codes at raise sites: "
        f"{sorted(scanned - REGISTERED_BRIDGE_ERROR_CODES)}"
    )


def test_registry_has_no_stale_entries() -> None:
    scanned = _scanned_raise_site_codes()
    assert REGISTERED_BRIDGE_ERROR_CODES <= scanned, (
        f"registered codes with no raise site: {sorted(REGISTERED_BRIDGE_ERROR_CODES - scanned)}"
    )
    assert ERROR_BRIDGE_ERROR not in REGISTERED_BRIDGE_ERROR_CODES


@pytest.mark.parametrize("code", sorted(REGISTERED_BRIDGE_ERROR_CODES))
def test_every_registered_code_passes_the_boundary(code: str) -> None:
    assert stable_bridge_error_code(code) == code


@pytest.mark.parametrize(
    "raw",
    [
        "totally_new_code",
        "principal_required\n",
        "bridge_error\n",
        "Has Caps",
        "",
        None,
        42,
    ],
)
def test_unregistered_code_collapses_to_bridge_error(raw: object) -> None:
    assert stable_bridge_error_code(raw) == ERROR_BRIDGE_ERROR


def test_bridge_error_fallback_passes_as_itself() -> None:
    assert stable_bridge_error_code(ERROR_BRIDGE_ERROR) == ERROR_BRIDGE_ERROR


def test_consumer_branch_sets_only_name_registered_codes() -> None:
    allowed = REGISTERED_BRIDGE_ERROR_CODES | {ERROR_BRIDGE_ERROR}
    assert _UNKNOWN_OUTCOME_CODES <= allowed
    assert ERROR_BRIDGE_ERROR in _UNKNOWN_OUTCOME_CODES
    assert DESKTOP_PRE_DISPATCH_NO_EFFECT_CODES <= allowed


def test_broker_codes_are_unknown_outcome_for_run_stop() -> None:
    # E03-T11 broker seam: registering the broker codes must not
    # turn a lost/timed-out broker answer into a confirmed STOP
    # refusal at the run_stop boundary (before registration they
    # collapsed to bridge_error, which is unknown there).
    for code in (
        "broker_outcome_unknown",
        "broker_timeout",
        "broker_unavailable",
        "cul_exited",
        "cul_protocol",
        "cul_timeout",
        "systemctl_failed",
    ):
        assert code in REGISTERED_BRIDGE_ERROR_CODES
        assert code in _UNKNOWN_OUTCOME_CODES


def test_journal_classifies_bridge_error_as_unknown_not_no_effect() -> None:
    outcome, reason = BridgeEffectRecorder._classify_error(
        ERROR_BRIDGE_ERROR,
        "unregistered wire code",
        capability="host.process.stop",
        is_retry=False,
    )
    assert outcome == OUTCOME_UNKNOWN
    assert reason == REASON_UNCLASSIFIED
    # Contrast: a registered pre-mutation refusal still proves
    # no_effect, so the collapse does not blur real refusals.
    outcome, _ = BridgeEffectRecorder._classify_error(
        "unknown_capability",
        "no such capability",
        capability="host.process.stop",
        is_retry=False,
    )
    assert outcome == OUTCOME_NO_EFFECT


def test_guard_discovers_subclasses_and_aliases() -> None:
    # Gemini #460: a new error subclass or an import alias must not
    # slip past the AST guard by not being listed in _ERROR_CLASSES.
    tree = ast.parse(
        "from host_bridge.fs import FsError as FE\n"
        "class MyNewError(FsError):\n    pass\n"
        "class DeeperError(MyNewError):\n    pass\n"
    )
    names = _error_class_names({Path("synthetic.py"): tree})
    assert {"FE", "MyNewError", "DeeperError"} <= names


def test_guard_reads_keyword_and_qualified_constant_codes() -> None:
    # Gemini #460 round 2: code="..." keyword form and qualified
    # constants (effect.EFFECT_BUILD_FAILED) must be scanned too.
    constants = {"EFFECT_BUILD_FAILED": "effect_build_failed"}
    qualified = ast.parse("FsError(effect.EFFECT_BUILD_FAILED, 'x')").body[0].value
    assert _codes_from_expr(qualified.args[0], constants) == {"effect_build_failed"}
    keyword = ast.parse("FsError(code='brand_new_code', message='x')").body[0].value
    assert _codes_from_expr(keyword.keywords[0].value, constants) == {"brand_new_code"}
