# SPDX-License-Identifier: Apache-2.0
"""Inventory model-owned tensors before request/KV-cache allocation.

Only Python attribute storage and builtin containers are inspected. Properties,
native handles and arbitrary Python objects are not traversed. Runtime constants
use the same alias and validation rules but have a separate lifetime.
"""

from typing import NamedTuple

import torch
from torch import nn


class _SharedEngram(NamedTuple):
    ranks: tuple[int, ...]
    rank_in_group: int
    names: tuple[str, ...]


def capture_tensor_inventory(model: nn.Module) -> None:
    """Record paths, not copies, to non-state_dict tensors after weight loading.

    Keep every alias path for validation, but save each tensor object only once.
    Private attributes, nonpersistent buffers and nested list/tuple/dict values
    are included. Do not register buffers or change the model's state_dict ABI.
    """
    registered = {id(t) for t in model.parameters()}
    shared_ids = set()
    shared_group = None
    for module in model.modules():
        registered.update(id(t) for k, t in module._buffers.items() if k not in module._non_persistent_buffers_set)
        # Device pointer tables belong to this process, not the shared checkpoint.
        # Exclude aliases too, even if another module references the same table.
        pointer_tensors = getattr(module, "snapshot_pointer_tensors", None)
        if pointer_tensors is not None:
            registered.update(id(t) for t in pointer_tensors())
        shared_parameters = getattr(module, "snapshot_shared_engram_parameters", None)
        if shared_parameters is not None:
            group, params = shared_parameters()
            if params:
                if group is None or (shared_group is not None and group is not shared_group):
                    raise RuntimeError("Shared Engram tables must belong to the same local group")
                shared_group = group
                shared_ids.update(id(param) for param in params)
    model._snapshot_shared_engram = None
    if shared_group is not None:
        # state_dict includes every alias of a tied parameter.
        names = tuple(name for name, param in model.named_parameters(remove_duplicate=False) if id(param) in shared_ids)
        # Save the group identity, not its process-local communication handles.
        model._snapshot_shared_engram = _SharedEngram(tuple(shared_group.ranks), shared_group.rank_in_group, names)
    paths = []

    def visit(value, path, ancestors):
        if isinstance(value, torch.Tensor):
            # Attention modules have empty KV-cache placeholders at load time.
            # Those acquire request storage later and must not be checkpointed.
            if value.numel() and id(value) not in registered:
                if any(not isinstance(key, (str, int)) for _, key in path[3:]):
                    raise TypeError(f"Unsupported snapshot tensor container key: {path}")
                paths.append(path)
            return
        if id(value) in ancestors:
            return
        ancestors = ancestors | {id(value)}
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, path + (("key", index),), ancestors)
        elif isinstance(value, dict):
            for key, child in value.items():
                visit(child, path + (("key", key),), ancestors)

    for name, module in model.named_modules():
        for owner_name, owner in (("module", module), ("impl", getattr(module, "impl", None))):
            if owner is None:
                continue
            for attribute, value in vars(owner).items():
                if attribute in ("_modules", "_parameters", "_snapshot_tensor_paths", "_snapshot_shared_engram"):
                    continue
                visit(value, (name, owner_name, attribute), set())
    model._snapshot_tensor_paths = tuple(paths)


def inventory_tensors(model: nn.Module) -> dict:
    """Resolve original paths against the live model, preserving tensor aliases."""
    modules = dict(model.named_modules())
    tensors = {}
    for path in model._snapshot_tensor_paths:
        name, owner_name, attribute, *steps = path
        owner = modules[name]
        if owner_name == "impl":
            owner = owner.impl
        value = vars(owner)[attribute]
        for _, key in steps:
            value = value[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Snapshot model tensor was removed or replaced by a non-tensor: {path}")
        tensors[path] = value
    return tensors


def checkpoint_state(model: nn.Module) -> dict:
    """Exclude shared host weights from peer files, not from the live state_dict."""
    state = model.state_dict()
    shared = model._snapshot_shared_engram
    checkpoint = {"state_dict": state, "inventory": inventory_state(model)}
    if shared is not None and shared.rank_in_group != 0:
        for name in shared.names:
            del state[name]
        checkpoint["omitted_shared_parameters"] = shared.names
    return checkpoint


def validate_checkpoint(model: nn.Module, checkpoint: dict, path: str) -> dict:
    """Check reused files against the live shard, including changes in local DP ownership."""
    if "inventory" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint lacks tensor inventory; regenerate it in a new directory: {path}")
    shared = model._snapshot_shared_engram
    state = checkpoint["state_dict"]
    if "omitted_shared_parameters" in checkpoint:
        omitted = checkpoint["omitted_shared_parameters"]
        if (
            shared is None
            or shared.rank_in_group == 0
            or omitted != shared.names
            or not state.keys().isdisjoint(omitted)
        ):
            raise ValueError(f"Checkpoint shared parameter ownership changed; regenerate it in a new directory: {path}")
    elif shared is not None:
        for name in shared.names:
            param = model.get_parameter(name)
            if (
                name not in state
                or state[name].device.type != "cpu"
                or state[name].shape != param.shape
                or state[name].dtype != param.dtype
            ):
                raise ValueError(f"Missing or incompatible shared parameter {name}: {path}")
    return validate_inventory(model, checkpoint["inventory"])


def inventory_state(model: nn.Module) -> dict:
    """Produce a weights-only-loadable payload with explicit alias information."""
    return pack_tensor_inventory(inventory_tensors(model))


def pack_tensor_inventory(live: dict) -> dict:
    tensors, aliases, seen = {}, {}, {}
    for path, tensor in live.items():
        if id(tensor) in seen:
            aliases[path] = seen[id(tensor)]
        else:
            seen[id(tensor)] = path
            tensors[path] = tensor.detach()
    return {"version": 1, "tensors": tensors, "aliases": aliases}


def validate_inventory(model: nn.Module, state: dict) -> dict:
    """Reject incompatible checkpoints before changing any tensor contents."""
    return validate_tensor_inventory(inventory_tensors(model), state)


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
