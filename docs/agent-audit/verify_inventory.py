#!/usr/bin/env python3
"""Read-only catalog audit; not a runtime loader or a CI gate.

Run from the repository root: python docs/agent-audit/verify_inventory.py
No application imports, auth, network, state writes or optional packages.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "docs/agent/inventory.json"


def parse(path: str) -> ast.Module:
    return ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=path)


def assignment(tree: ast.AST, name: str) -> ast.expr:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and ast.unparse(node.target) == name
            and node.value is not None
        ):
            return node.value
        if isinstance(node, ast.Assign) and any(
            ast.unparse(target) == name for target in node.targets
        ):
            return node.value
    raise ValueError(f"no assignment {name}")


def named_function(tree: ast.AST, name: str) -> ast.FunctionDef:
    return next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name
    )


def keyword(node: ast.Call, key: str, default: str) -> str:
    return next((ast.unparse(arg.value) for arg in node.keywords if arg.arg == key), default)


def text(node: ast.AST) -> str:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ValueError(f"nonliteral declaration: {ast.unparse(node)}")
    return node.value


def bool_expr(node: ast.Call, key: str, default: bool) -> bool:
    value = keyword(node, key, str(default))
    if value not in {"True", "False"}:
        raise ValueError(f"nonliteral {key}: {value}")
    return value == "True"


def source_snapshot() -> dict[str, Any]:
    agent_path = "core/agent.py"
    agent = parse(agent_path)
    body = named_function(agent, "_register_tools")
    config = parse("config/tools_config.py")
    config_defaults = ast.literal_eval(assignment(config, "DEFAULT_TOOLS_STATE"))
    fallback_defaults = ast.literal_eval(assignment(agent, "DEFAULT_TOOLS"))
    chat = assignment(agent, "CHAT_EXPOSED_READ_TOOLS")
    if not isinstance(chat, ast.Call) or len(chat.args) != 1:
        raise ValueError("chat-exposed set changed")
    chat_exposed = ast.literal_eval(chat.args[0])
    meta = assignment(parse("tools/tool_descriptors.py"), "TOOL_METADATA")
    if not isinstance(meta, ast.Dict):
        raise ValueError("descriptor shape changed")
    metadata = {text(k): v for k, v in zip(meta.keys, meta.values, strict=True) if k is not None}
    records: dict[str, dict[str, Any]] = {}

    def add(name: str, record: dict[str, Any]) -> None:
        if name in records:
            raise ValueError(f"duplicate registration {name}")
        records[name] = record

    def direct(node: ast.Call, path: str, scope: str) -> None:
        name = text(node.args[0])
        enabled = keyword(node, "enabled", "True")
        add(
            name,
            {
                "source": f"{path}:{node.lineno}",
                "scope": scope,
                "registration": "direct",
                "enabled_expression": enabled,
                "capability_expression": keyword(node, "capability", "exec"),
                "risk_classes_expression": keyword(node, "risk_classes", "None"),
                "execution_targets_expression": keyword(node, "execution_targets", "{'sandbox'}"),
                "availability_probe_expression": keyword(node, "availability", "None"),
                "model_exposed_static": bool_expr(node, "model_exposed", True),
                "confirmed_decision_only": bool_expr(node, "confirmed_decision_only", False),
                "chat_exposed_static": bool_expr(node, "chat_exposed", False),
                "descriptor_metadata": name in metadata,
            },
        )

    for node in ast.walk(body):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        fn = ast.unparse(node.func)
        if fn == "register_tool" and isinstance(node.args[0], ast.Constant):
            name = text(node.args[0])
            add(
                name,
                {
                    "source": f"{agent_path}:{node.lineno}",
                    "scope": "agent",
                    "registration": "helper",
                    "enabled_expression": keyword(node, "enabled", "True"),
                    "capability_expression": keyword(node, "capability", "TOOL_METADATA"),
                    "risk_classes_expression": keyword(node, "risk_classes", "None"),
                    "execution_targets_expression": keyword(
                        node, "execution_targets", "{'sandbox'}"
                    ),
                    "availability_probe_expression": keyword(node, "availability", "None"),
                    "model_exposed_static": bool_expr(node, "model_exposed", True),
                    "confirmed_decision_only": False,
                    "chat_exposed_static": name in chat_exposed,
                    "descriptor_metadata": name in metadata,
                },
            )
        elif fn == "self.tool_registry.register" and isinstance(node.args[0], ast.Constant):
            direct(node, agent_path, "agent")
    desktop = assignment(body, "desktop_tools")
    if not isinstance(desktop, ast.List):
        raise ValueError("desktop list shape changed")
    for node in desktop.elts:
        if not isinstance(node, ast.Tuple) or len(node.elts) != 3:
            raise ValueError("desktop tuple shape changed")
        name = text(node.elts[0])
        descriptor = metadata[name]
        if not isinstance(descriptor, ast.Call):
            raise ValueError(f"descriptor shape changed: {name}")
        add(
            name,
            {
                "source": f"{agent_path}:{node.lineno}",
                "scope": "agent",
                "registration": "desktop tuple loop",
                "enabled_expression": "True",
                "capability_expression": keyword(descriptor, "capability", "TOOL_METADATA"),
                "risk_classes_expression": ast.unparse(node.elts[2]),
                "execution_targets_expression": "{'desktop'}",
                "availability_probe_expression": "None",
                "model_exposed_static": True,
                "confirmed_decision_only": False,
                "chat_exposed_static": name in chat_exposed,
                "descriptor_metadata": True,
            },
        )
    memory_path = "memory/management.py"
    for node in ast.walk(parse(memory_path)):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.registry.register":
            direct(node, memory_path, "request-scoped memory management")
    for record in records.values():
        enabled = record["enabled_expression"]
        if enabled in {"True", "False"}:
            default = enabled == "True"
            fallback = default
        elif enabled == "self._connected_dispatch is not None":
            # Conditional pinned executor only; disabled in unbound default.
            default = fallback = False
        else:
            expr = ast.parse(enabled, mode="eval").body
            if not isinstance(expr, ast.Call) or ast.unparse(expr.func) != "self.tools_enabled.get":
                raise ValueError(f"unrecognized enabled expression: {enabled}")
            key = text(expr.args[0])
            default_value = ast.literal_eval(expr.args[1])
            default = config_defaults.get(key, default_value)
            fallback = fallback_defaults.get(key, default_value)
        record["enabled_default_config_static"] = default
        record["enabled_default_fallback_static"] = fallback

    routes = []
    for node in ast.walk(parse("server/http/routes.py")):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if ast.unparse(node.func.value) != "app.router" or not node.func.attr.startswith("add_"):
            continue
        method = node.func.attr[4:].upper()
        if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise ValueError(f"new route registration shape {method}")
        routes.append(
            {
                "method": method,
                "path": text(node.args[0]),
                "handler": ast.unparse(node.args[1]),
                "source": f"server/http/routes.py:{node.lineno}",
            }
        )
    # Explicit device WSS lane is conditional on the configured executor, not a browser route.
    executor_path = "server/connected_executor.py"
    for node in ast.walk(named_function(parse(executor_path), "register_routes")):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "app.router.add_get":
            routes.append(
                {
                    "method": "GET",
                    "path": text(node.args[0]),
                    "handler": ast.unparse(node.args[1]),
                    "source": f"{executor_path}:{node.lineno}",
                    "condition": "explicit connected executor config; effects enabled; device PoP",
                }
            )

    # The only extra literal registration in app.py is conditional built assets.
    static_routes = []
    for node in ast.walk(parse("server/http/app.py")):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "app.router.add_static":
            static_routes.append(
                {"path": text(node.args[0]), "source": f"server/http/app.py:{node.lineno}"}
            )

    bridge = parse("host_bridge/protocol.py")
    bridge_tuple = assignment(bridge, "CAPABILITIES")
    if not isinstance(bridge_tuple, ast.Tuple):
        raise ValueError("host bridge registry changed shape")
    bridge_names = [text(assignment(bridge, ast.unparse(n))) for n in bridge_tuple.elts]
    broker = next(
        n
        for n in parse("host_bridge/broker.py").body
        if isinstance(n, ast.ClassDef) and n.name == "BrokerCapability"
    )
    broker_names = [text(n.value) for n in broker.body if isinstance(n, ast.Assign)]
    manifest = json.loads(
        (ROOT / "skills/_generated/skills.manifest.json").read_text(encoding="utf-8")
    )
    skills = [
        {
            k: s.get(k)
            for k in (
                "id",
                "path",
                "version",
                "supporting",
                "deprecated",
                "dependencies",
                "requires",
                "entrypoints",
                "content_hash",
            )
        }
        for s in manifest["skills"]
    ]
    return {
        "agent_tools": [{"name": name, **r} for name, r in sorted(records.items())],
        "descriptor_names": sorted(metadata),
        "chat_exposed_names": sorted(chat_exposed),
        "config_default_tools_state": config_defaults,
        "agent_fallback_default_tools": fallback_defaults,
        "http_routes": sorted(routes, key=lambda x: (x["path"], x["method"])),
        "http_static_routes": static_routes,
        "bridge_protocol_capabilities": sorted(bridge_names),
        "broker_protocol_capabilities": sorted(broker_names),
        "active_manifest_version": manifest["manifest_version"],
        "active_manifest_entries": sorted(skills, key=lambda x: x["id"]),
    }


def fingerprint(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def verify() -> None:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    current = source_snapshot()
    saved = catalog["source_snapshot"]
    errors = []
    for key in sorted(set(saved) | set(current)):
        if saved.get(key) != current.get(key):
            errors.append(f"source drift: {key}")
    caps = catalog["capabilities"]
    ids = {c["id"] for c in caps}
    if len(caps) != len(ids):
        errors.append("duplicate capability id")
    docs = {c["doc"] for c in caps}
    expected_docs = {
        str(p.relative_to(ROOT)) for p in (ROOT / "docs/agent/capabilities").glob("*.md")
    }
    if docs != expected_docs or len(docs) != len(caps):
        errors.append("capability file coverage mismatch")
    tool_names = {r["name"] for r in current["agent_tools"]}
    assignments = [name for c in caps for name in c["tools"]]
    if set(assignments) != tool_names or len(assignments) != len(tool_names):
        errors.append(
            f"tool coverage missing={sorted(tool_names - set(assignments))} "
            f"extra={sorted(set(assignments) - tool_names)} "
            f"duplicates={len(assignments) - len(set(assignments))}"
        )
    by_tool = catalog["tool_document_map"]
    if set(by_tool) != tool_names or any(v not in ids for v in by_tool.values()):
        errors.append("tool_document_map coverage mismatch")
    for c in caps:
        doc = ROOT / c["doc"]
        if not doc.is_file():
            errors.append(f"missing doc {c['doc']}")
            continue
        if not doc.read_text(encoding="utf-8").startswith(f"---\nid: {c['id']}\n"):
            errors.append(f"frontmatter id mismatch: {doc.name}")
        if any(by_tool.get(n) != c["id"] for n in c["tools"]):
            errors.append(f"tool map conflict: {c['id']}")
        for name in c["related_tools"]:
            if name not in tool_names:
                errors.append(f"unknown related tool {name}: {c['id']}")
        for related in c["related_docs"]:
            if not (ROOT / related).is_file():
                errors.append(f"missing related_doc {related}: {c['id']}")
        for category in ("code", "tests"):
            for ref in c["evidence"][category]:
                path = ref.split(":", 1)[0]
                if not (ROOT / path).is_file():
                    errors.append(f"missing evidence {ref}: {c['id']}")
    route_keys = {f"{r['method']} {r['path']}" for r in current["http_routes"]}
    routes = catalog["http_document_map"]
    if set(routes) != route_keys or any(not v or not set(v) <= ids for v in routes.values()):
        errors.append(
            f"HTTP route coverage missing={sorted(route_keys - set(routes))} "
            f"extra={sorted(set(routes) - route_keys)}"
        )
    for source_key, map_key in [
        ("bridge_protocol_capabilities", "bridge_document_map"),
        ("broker_protocol_capabilities", "broker_document_map"),
    ]:
        m = catalog[map_key]
        if set(m) != set(current[source_key]) or any(
            not v or not set(v) <= ids for v in m.values()
        ):
            errors.append(f"{map_key} coverage mismatch")
    skill_map = catalog["skill_document_map"]
    if set(skill_map) != {s["id"] for s in current["active_manifest_entries"]} or any(
        not set(v) <= ids for v in skill_map.values()
    ):
        errors.append("skill manifest coverage mismatch")
    for point in catalog["entrypoints"]:
        if not (ROOT / point["source"]).is_file() or not set(point["capabilities"]) <= ids:
            errors.append(f"entrypoint not mapped: {point}")
    for path, digest in catalog["source_fingerprints_sha256"].items():
        if not (ROOT / path).is_file() or fingerprint(path) != digest:
            errors.append(f"cited source changed: {path}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(
        f"PASS: {len(tool_names)} registered names; {len(route_keys)} explicit method/path pairs; "
        f"{len(current['http_static_routes'])} conditional static mounts; "
        f"{len(catalog['bridge_document_map'])} Host Bridge / "
        f"{len(catalog['broker_document_map'])} broker wire capabilities; "
        f"{len(skill_map)} manifest entries; {len(caps)} capability docs; "
        f"{len(catalog['source_fingerprints_sha256'])} cited source fingerprints."
    )
    print("Static coverage and drift check only; not a live availability or effect proof.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--print-snapshot"]:
        print(json.dumps(source_snapshot(), ensure_ascii=False, indent=2))
    elif not sys.argv[1:]:
        verify()
    else:
        raise SystemExit("usage: verify_inventory.py [--print-snapshot]")
