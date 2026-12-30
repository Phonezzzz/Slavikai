"""Precise AST distinction between inbound/server and upstream client codings."""

import ast


def is_catalog_upstream_encoding_read(relative: str, tree: ast.AST, literal: ast.Constant) -> bool:
    """Recognize only the one bounded, non-decompressing client response read.

    This is not a module allowlist: any second literal, a write, a request
    header read or a different receiver/context is still a contract failure.
    """
    if relative != "server/http/common/connected_model_catalog.py":
        return False
    exact = ast.dump(ast.parse('response.headers.getall("Content-Encoding", [])', mode="eval").body)
    callers = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.args
        and node.args[0] is literal
        and ast.dump(node) == exact
    ]
    if len(callers) != 1:
        return False
    call = callers[0]
    owners = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name == "discover_connected_model"
        and call in ast.walk(node)
    ]
    if len(owners) != 1:
        return False

    def option_false(expr: ast.Call, name: str) -> bool:
        return any(
            kw.arg == name and isinstance(kw.value, ast.Constant) and kw.value.value is False
            for kw in expr.keywords
        )

    response_contexts = []
    for node in ast.walk(owners[0]):
        if not isinstance(node, ast.AsyncWith) or call not in ast.walk(node):
            continue
        for item in node.items:
            expr, target = item.context_expr, item.optional_vars
            if (
                isinstance(expr, ast.Call)
                and isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Name)
                and expr.func.value.id == "client"
                and expr.func.attr == "get"
                and option_false(expr, "allow_redirects")
                and isinstance(target, ast.Name)
                and target.id == "response"
            ):
                response_contexts.append(node)
    if len(response_contexts) != 1:
        return False
    client_contexts = [
        item
        for node in ast.walk(owners[0])
        if isinstance(node, ast.AsyncWith) and response_contexts[0] in ast.walk(node)
        for item in node.items
        if isinstance(item.context_expr, ast.Call)
        and isinstance(item.context_expr.func, ast.Name)
        and item.context_expr.func.id == "ClientSession"
        and option_false(item.context_expr, "auto_decompress")
        and isinstance(item.optional_vars, ast.Name)
        and item.optional_vars.id == "client"
    ]
    return len(client_contexts) == 1
