from __future__ import annotations

import base64
import binascii
import math
import re

import yaml

_MERGE_TAG = "tag:yaml.org,2002:merge"
_MAPPING_TAG = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

# Same depth bound as llm.strict_json: skill front matter, the skills
# schema and candidate fingerprints nest far shallower, and unbounded
# nesting escapes typed error paths as RecursionError. The expanded
# budgets count an aliased subtree once per reference: anchors share
# objects at construction, so a small alias bomb (``&a`` reused ten
# times per level) only explodes when a consumer expands it (repr,
# dump, JSON) far from this boundary.
_MAX_DEPTH = 100
_MAX_EXPANDED_NODES = 100_000
_MAX_EXPANDED_STRING_CHARS = 1_000_000
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate explicit mapping keys.

    PyYAML silently keeps the last value, so a duplicated key (e.g.
    two ``risk:`` lines in skill front matter, or two ``fingerprint:``
    lines in a candidate) would ship whichever came last instead of
    failing. YAML merge keys (``<<: *anchor``) keep their standard
    semantics via ``flatten_mapping``: merged pairs fill in defaults,
    an explicit key overrides a merged one, and in a merge sequence
    earlier sources win over later ones. A second merge key in one
    mapping is a duplicate and is rejected.
    """

    def flatten_mapping(self, node: yaml.MappingNode) -> None:
        # Own flatten (PyYAML semantics) counting pairs actually
        # copied, cumulatively across the whole document. An
        # estimate cannot model re-entrant self-merge: flattening
        # a !!set node that merges itself and then a predecessor
        # doubles its pair list per level while any cycle-aware
        # estimate stays linear. Counting the real copies bounds
        # every entry point (plain mapping, !!set value, siblings).
        merge: list[tuple[yaml.Node, yaml.Node]] = []
        index = 0
        while index < len(node.value):
            key_node, value_node = node.value[index]
            if key_node.tag == _MERGE_TAG:
                del node.value[index]
                if isinstance(value_node, yaml.MappingNode):
                    self.flatten_mapping(value_node)
                    self._spend_flatten_pairs(len(value_node.value))
                    merge.extend(value_node.value)
                elif isinstance(value_node, yaml.SequenceNode):
                    submerge: list[list[tuple[yaml.Node, yaml.Node]]] = []
                    for subnode in value_node.value:
                        if not isinstance(subnode, yaml.MappingNode):
                            raise yaml.constructor.ConstructorError(
                                "while constructing a mapping",
                                node.start_mark,
                                "expected a mapping for merging, but found " + subnode.id,
                                subnode.start_mark,
                            )
                        self.flatten_mapping(subnode)
                        # Spend immediately: a repeated alias of an
                        # already-flattened source rescans its whole
                        # pair list on every flatten call, so deferring
                        # the spend past the loop leaves scan cost
                        # unbounded by the budget.
                        self._spend_flatten_pairs(len(subnode.value))
                        submerge.append(subnode.value)
                    submerge.reverse()
                    for pairs in submerge:
                        merge.extend(pairs)
                else:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "expected a mapping or list of mappings for merging, "
                        "but found " + value_node.id,
                        value_node.start_mark,
                    )
            elif key_node.tag == "tag:yaml.org,2002:value":
                key_node.tag = "tag:yaml.org,2002:str"
                index += 1
            else:
                index += 1
        if merge:
            node.value = merge + node.value

    def _spend_flatten_pairs(self, count: int) -> None:
        spent = getattr(self, "_flatten_pairs_spent", 0) + count
        self._flatten_pairs_spent = spent
        if spent > _MAX_EXPANDED_NODES:
            raise yaml.YAMLError("YAML expanded size too large")


def _construct_unique_mapping(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    cached = loader.constructed_objects.get(node)
    if isinstance(cached, dict):
        return cached
    result: dict[object, object] = {}
    # Register before validating merge sources or filling, so cyclic
    # merges and recursive anchors resolve to this mapping instead of
    # recursing forever.
    loader.constructed_objects[node] = result
    explicit_count = sum(1 for key_node, _ in node.value if key_node.tag != _MERGE_TAG)
    merge_values = [value for key_node, value in node.value if key_node.tag == _MERGE_TAG]
    if len(merge_values) > 1:
        raise yaml.YAMLError("duplicate key in mapping: '<<'")
    for merge_value in merge_values:
        _validate_merge_source(loader, merge_value, deep=deep)
    loader.flatten_mapping(node)
    # flatten_mapping prepends merged pairs; the explicit pairs form
    # the suffix. Provenance by position, not node identity: an
    # explicit key may alias the very key node a merged pair carries.
    split = len(node.value) - explicit_count
    merged: dict[object, object] = {}
    explicit: dict[object, object] = {}
    for index, (key_node, value_node) in enumerate(node.value):
        key = loader.construct_object(key_node, deep=True)
        _require_hashable(key)
        if index >= split:
            if key in explicit:
                # Never repr the key: an alias-bomb key expands
                # exponentially in the error string itself.
                label = key if isinstance(key, str) and len(key) <= 64 else type(key).__name__
                raise yaml.YAMLError(f"duplicate key in mapping: {label!r}")
            explicit[key] = loader.construct_object(value_node, deep=deep)
        else:
            # flatten_mapping orders merged pairs so that the last
            # pair seen for a key is the winner (earlier merge
            # sources override later ones).
            merged[key] = loader.construct_object(value_node, deep=deep)
    result.update(merged)
    result.update(explicit)
    return result


def _validate_merge_source(loader: yaml.SafeLoader, node: yaml.Node, *, deep: bool) -> None:
    # Construct plain mapping sources through the unique constructor
    # so duplicate keys inside an inline merge source are rejected
    # even though flatten_mapping would only copy its pairs. Other
    # tags (e.g. !!set) keep their own constructor and cache entry;
    # anything that is not a mapping or a flat sequence of mappings
    # is left for flatten_mapping to reject.
    if isinstance(node, yaml.MappingNode) and node.tag == _MAPPING_TAG:
        _construct_unique_mapping(loader, node, deep=deep)
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            if isinstance(item, yaml.MappingNode) and item.tag == _MAPPING_TAG:
                _construct_unique_mapping(loader, item, deep=deep)


def _require_hashable(key: object) -> None:
    try:
        hash(key)
    except TypeError:
        raise yaml.YAMLError(f"unhashable key in mapping: {type(key).__name__}") from None


def _construct_strict_binary(loader: yaml.SafeLoader, node: yaml.Node) -> bytes:
    # PyYAML's decodebytes silently ignores non-alphabet characters,
    # so !!binary "!!!" becomes b"" instead of an error.
    value = loader.construct_scalar(node)  # type: ignore[arg-type]
    compact = "".join(value.split())
    try:
        return base64.b64decode(compact.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError):
        raise yaml.YAMLError("invalid !!binary value") from None


def _reject_sexagesimal(loader: yaml.SafeLoader, node: yaml.Node) -> str:
    value = loader.construct_scalar(node)  # type: ignore[arg-type]
    if ":" in value:
        # PyYAML's sexagesimal loop is quadratic in the bigint size;
        # front matter/schema never need base-60 numbers.
        raise yaml.YAMLError("sexagesimal YAML number not supported")
    return value


def _construct_strict_int(loader: yaml.SafeLoader, node: yaml.Node) -> int:
    _reject_sexagesimal(loader, node)
    value = yaml.SafeLoader.construct_yaml_int(loader, node)  # type: ignore[arg-type]
    if value.bit_length() > 63:
        # Int hash is not cached and collides modulo 2**61-1: huge
        # or crafted int keys merged many times make insertion
        # quadratic, work the expanded-size budget cannot see
        # after keys collapse. Front matter ints are small.
        raise yaml.YAMLError("YAML integer too large")
    return value


def _construct_strict_float(loader: yaml.SafeLoader, node: yaml.Node) -> float:
    _reject_sexagesimal(loader, node)
    return yaml.SafeLoader.construct_yaml_float(loader, node)  # type: ignore[arg-type]


def _construct_strict_null(loader: yaml.SafeLoader, node: yaml.Node) -> None:
    value = loader.construct_scalar(node)  # type: ignore[arg-type]
    if value not in ("", "~", "null", "Null", "NULL"):
        raise yaml.YAMLError("invalid !!null value")
    return None


_UniqueKeyLoader.add_constructor(_MAPPING_TAG, _construct_unique_mapping)
_UniqueKeyLoader.add_constructor("tag:yaml.org,2002:binary", _construct_strict_binary)
_UniqueKeyLoader.add_constructor("tag:yaml.org,2002:int", _construct_strict_int)
_UniqueKeyLoader.add_constructor("tag:yaml.org,2002:float", _construct_strict_float)
_UniqueKeyLoader.add_constructor("tag:yaml.org,2002:null", _construct_strict_null)


def _validate_constructed(value: object) -> None:
    # Iterative with explicit enter/exit markers: the constructed
    # graph may nest deeper than the recursion limit and may contain
    # cycles (recursive anchors), which count once on the path
    # instead of descending forever.
    nodes = 0
    string_chars = 0
    path: set[int] = set()
    stack: list[tuple[object, int, bool]] = [(value, 0, False)]
    while stack:
        current, depth, exiting = stack.pop()
        if exiting:
            path.discard(id(current))
            continue
        nodes += 1
        if nodes > _MAX_EXPANDED_NODES:
            raise yaml.YAMLError("YAML expanded size too large")
        if isinstance(current, str):
            string_chars += len(current)
            if string_chars > _MAX_EXPANDED_STRING_CHARS:
                raise yaml.YAMLError("YAML expanded size too large")
            if _LONE_SURROGATE.search(current):
                raise yaml.YAMLError("lone surrogate in YAML string")
        elif isinstance(current, (bytes, bytearray)):
            # !!binary expands at the consumer exactly like a string.
            string_chars += len(current)
            if string_chars > _MAX_EXPANDED_STRING_CHARS:
                raise yaml.YAMLError("YAML expanded size too large")
        elif isinstance(current, int):
            # A huge hex/octal int bypasses the decimal digit limit;
            # its decimal repr explodes (or fails) at the consumer.
            string_chars += (current.bit_length() + 7) // 8
            if string_chars > _MAX_EXPANDED_STRING_CHARS:
                raise yaml.YAMLError("YAML expanded size too large")
        elif isinstance(current, float):
            if not math.isfinite(current):
                raise yaml.YAMLError("non-finite YAML number")
        elif isinstance(current, (dict, list, tuple, set, frozenset)):
            if depth >= _MAX_DEPTH:
                raise yaml.YAMLError("YAML nesting too deep")
            if id(current) in path:
                continue
            path.add(id(current))
            stack.append((current, depth, True))
            if isinstance(current, dict):
                children: list[object] = []
                for key, child in current.items():
                    children.append(key)
                    children.append(child)
            else:
                children = list(current)
            stack.extend((child, depth + 1, False) for child in children)


def load_yaml_unique(text: str) -> object:
    """Parse YAML, rejecting duplicate explicit mapping keys.

    Also rejects what the strict JSON boundary rejects: non-finite
    numbers (``.nan``/``.inf``), lone surrogates and nesting deeper
    than ``_MAX_DEPTH``, plus alias-expanded size over budget.
    Construction failures that PyYAML surfaces as bare
    ``RecursionError``/``ValueError`` (deep nesting, an integer past
    the conversion digit limit) become ``yaml.YAMLError`` so typed
    error paths (candidate fingerprint fail-closed, lint) keep
    working instead of crashing past them.
    """
    if len(text) > _MAX_EXPANDED_STRING_CHARS:
        raise yaml.YAMLError("YAML expanded size too large")
    try:
        parsed = yaml.load(text, Loader=_UniqueKeyLoader)
    except RecursionError:
        raise yaml.YAMLError("YAML nesting too deep") from None
    except (
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        OverflowError,
    ):
        # SafeLoader constructors surface malformed scalars as bare
        # exceptions (!!bool maybe -> KeyError, !!int "" ->
        # IndexError, !!timestamp garbage -> AttributeError,
        # !!map [1] -> TypeError, sexagesimal overflow ->
        # OverflowError), past typed YAMLError error paths.
        raise yaml.YAMLError("invalid YAML scalar value") from None
    _validate_constructed(parsed)
    return parsed
