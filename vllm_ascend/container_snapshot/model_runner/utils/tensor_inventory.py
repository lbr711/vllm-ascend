# SPDX-License-Identifier: Apache-2.0
"""Pack and validate tensor paths and aliases for both snapshot inventories."""


def pack_tensor_inventory(live: dict) -> dict:
    tensors, aliases, seen = {}, {}, {}
    for path, tensor in live.items():
        if id(tensor) in seen:
            aliases[path] = seen[id(tensor)]
        else:
            seen[id(tensor)] = path
            tensors[path] = tensor.detach()
    return {"version": 1, "tensors": tensors, "aliases": aliases}


def validate_tensor_inventory(live: dict, state: dict) -> dict:
    if state["version"] != 1:
        raise ValueError("Unsupported snapshot tensor inventory version")
    saved = state["tensors"]
    aliases = state["aliases"]
    if mismatch := live.keys() ^ (saved.keys() | aliases.keys()):
        raise ValueError(f"Snapshot tensor inventory differs at {next(iter(mismatch))}")
    for path, source in aliases.items():
        if source not in saved or live[path] is not live[source]:
            raise ValueError(f"Snapshot tensor alias mismatch: {path}")
    if len({id(live[path]) for path in saved}) != len(saved):
        raise ValueError("Previously independent snapshot tensors now alias each other")
    for path, tensor in saved.items():
        if live[path].shape != tensor.shape or live[path].dtype != tensor.dtype:
            raise ValueError(f"Snapshot tensor shape/dtype mismatch: {path}")
    return {path: live[path] for path in saved}
