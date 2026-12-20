from __future__ import annotations

import yaml

_MERGE_TAG = "tag:yaml.org,2002:merge"


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate explicit mapping keys.

    PyYAML silently keeps the last value, so a duplicated key (e.g.
    two ``risk:`` lines in skill front matter, or two ``fingerprint:``
    lines in a candidate) would ship whichever came last instead of
    failing. YAML merge keys (``<<: *anchor``) keep their standard
    semantics: merged pairs fill in defaults, an explicit key
    overrides a merged one, and in a merge sequence earlier sources
    win over later ones.
    """


def _construct_unique_mapping(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[object, object]:
    cached = loader.constructed_objects.get(node)
    if isinstance(cached, dict):
        return cached
    result: dict[object, object] = {}
    # Register before filling so recursive anchors resolve to this
    # mapping instead of recursing forever.
    loader.constructed_objects[node] = result
    merged: dict[object, object] = {}
    explicit: dict[object, object] = {}
    for key_node, value_node in node.value:
        if key_node.tag == _MERGE_TAG:
            for key, value in _merged_pairs(loader, value_node, deep=deep):
                merged.setdefault(key, value)
            continue
        key = loader.construct_object(key_node, deep=True)
        _require_hashable(key)
        if key in explicit:
            raise yaml.YAMLError(f"duplicate key in mapping: {key!r}")
        explicit[key] = loader.construct_object(value_node, deep=deep)
    result.update(merged)
    result.update(explicit)
    return result


def _merged_pairs(
    loader: yaml.SafeLoader, node: yaml.Node, *, deep: bool
) -> list[tuple[object, object]]:
    if isinstance(node, yaml.MappingNode):
        return list(_construct_unique_mapping(loader, node, deep=deep).items())
    if isinstance(node, yaml.SequenceNode):
        pairs: list[tuple[object, object]] = []
        for item in node.value:
            pairs.extend(_merged_pairs(loader, item, deep=deep))
        return pairs
    raise yaml.YAMLError("merge key value must be a mapping or sequence of mappings")


def _require_hashable(key: object) -> None:
    try:
        hash(key)
    except TypeError:
        raise yaml.YAMLError(f"unhashable key in mapping: {key!r}") from None


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_yaml_unique(text: str) -> object:
    """Parse YAML, rejecting duplicate explicit mapping keys."""
    return yaml.load(text, Loader=_UniqueKeyLoader)
