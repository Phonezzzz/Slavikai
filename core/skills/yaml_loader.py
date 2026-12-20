from __future__ import annotations

import yaml

_MERGE_TAG = "tag:yaml.org,2002:merge"
_MAPPING_TAG = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG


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
                raise yaml.YAMLError(f"duplicate key in mapping: {key!r}")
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
        raise yaml.YAMLError(f"unhashable key in mapping: {key!r}") from None


_UniqueKeyLoader.add_constructor(_MAPPING_TAG, _construct_unique_mapping)


def load_yaml_unique(text: str) -> object:
    """Parse YAML, rejecting duplicate explicit mapping keys."""
    return yaml.load(text, Loader=_UniqueKeyLoader)
