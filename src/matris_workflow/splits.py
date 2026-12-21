"""Group related observations before assigning any development or evaluation records."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from hashlib import sha256
from math import isfinite
from numbers import Integral
from typing import Any

from .manifest import canonical, require, token

# A recipe or chemical composition is a class, not a shared source.
_FIELDS = {
    "trajectory_id": "trajectory", "trajectory_group": "trajectory",
    "initial_structure_id": "initial_structure", "initial_configuration_id": "initial_structure",
    "initial_geometry_id": "initial_structure", "batch_id": "batch", "source_batch_id": "batch",
    "geometry_id": "geometry",
}


def source_groups(record):
    """Normalize EXTXYZ scalar and inventory group IDs to typed identities."""
    groups = set()
    for field, dimension in _FIELDS.items():
        if field in record:
            value = record[field]
            require(isinstance(value, str) and value.strip() or isinstance(value, Integral) and not isinstance(value, bool),
                    f"Invalid split group {field}")
            groups.add((dimension, str(value).strip()))
    extra = record.get("split_groups", [])
    require(isinstance(extra, list), "Invalid split groups")
    for pair in extra:
        require(isinstance(pair, list) and len(pair) == 2 and pair[0] in _FIELDS.values()
                and isinstance(pair[1], str) and pair[1].strip(), "Invalid split group entry")
        groups.add((pair[0], pair[1].strip()))
    return groups


def register_groups(observed, groups, split):
    """Check group ownership even when the frame has no label or inventory row yet."""
    for key in groups:
        require(observed.setdefault(key, split) == split, f"Cross-split {key[0]}: {key[1]}")


def validate_groups(inventory):
    """No edge may cross splits, so no path of overlapping groups may cross them either."""
    observed = {}
    for name in ("branches", "replay", "development", "evaluation"):
        split = "train" if name in ("branches", "replay") else name
        for row in inventory.get(name, []):
            register_groups(observed, source_groups(row), split)


def grouped_split(records: Sequence[Mapping[str, Any]], *, seed: int = 0,
                  development_fraction: float = .15, evaluation_fraction: float = .15) -> dict[str, list[str]]:
    """Assign entire connected provenance components. Fail when three splits are impossible."""
    require(type(seed) is int and 0 <= seed < 2**64, "Invalid split seed")
    require(all(type(v) in (int, float) and isfinite(v) and 0 < v < 1
                for v in (development_fraction, evaluation_fraction))
            and development_fraction + evaluation_fraction < 1, "Invalid split fractions")
    parent, owners = {}, {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for record in records:
        require(isinstance(record, Mapping), "Expected split metadata objects")
        key = token(record.get("id"))
        identities = source_groups(record)
        require(key not in parent and any(d != "geometry" for d, _ in identities),
                f"Duplicate ID or missing trajectory, initial structure or batch for {key}")
        parent[key] = key
        for identity in identities:
            parent[find(key)] = find(owners.setdefault(identity, key))
    components = defaultdict(list)
    for key in sorted(parent):
        components[find(key)].append(key)
    require(len(components) >= 3, "Need at least three independent source groups")
    targets = {"train": 1 - development_fraction - evaluation_fraction,
               "development": development_fraction, "evaluation": evaluation_fraction}
    parts = {name: [] for name in targets}
    ordered = sorted(components.values(), key=lambda ids: (-len(ids), sha256(canonical([seed, ids])).digest()))
    for index, ids in enumerate(ordered):
        empty = [name for name in targets if not parts[name]]
        choices = empty if len(empty) == len(ordered) - index else targets
        winner = max(choices, key=lambda name: targets[name] * len(parent) - len(parts[name]))
        parts[winner].extend(ids)
    return {name: sorted(keys) for name, keys in parts.items()}
