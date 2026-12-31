# SPDX-License-Identifier: Apache-2.0

"""Dispatch lifecycle hooks on model modules and their backend implementations."""

from collections.abc import Iterable, Iterator

import torch
import torch.nn as nn

from vllm_ascend.container_snapshot import protocols
from vllm_ascend.container_snapshot.model_runner.model_inventory import inventory_tensors


def _iter_modules_and_impls(models: Iterable[nn.Module | None]) -> Iterator[object]:
    """Yield each model module followed by its backend implementation."""
    visited_ids: set[int] = set()
    for model in models:
        if model is None:
            continue
        for module in model.modules():
            for item in (module, getattr(module, "impl", None)):
                if item is None or id(item) in visited_ids:
                    continue
                visited_ids.add(id(item))
                yield item


@torch.inference_mode()
def reset_modules_runtime_state(models: Iterable[nn.Module | None]) -> int:
    """Reset runtime state held by target and drafter model modules.

    Hooks on a module and its backend implementation are dispatched centrally.
    Shared objects are reset only once. Lazy buffers created in an inference
    forward must also be updated under inference mode during restore.
    """
    reset_count = 0
    for item in _iter_modules_and_impls(models):
        # Cache storage belongs to the layer; its layout belongs to the backend.
        # Dispatch once per owning layer, not once per shared implementation.
        impl = getattr(item, "impl", None)
        if isinstance(impl, protocols.SupportsKVCacheConstantRefresh):
            impl.refresh_kv_cache_constants(item)

        # Count an owner once even if several of its resources need refreshing.
        updated = False
        if isinstance(item, protocols.SupportsParallelGroupRebind):
            item.rebind_parallel_groups()
            updated = True
        if isinstance(item, protocols.SupportsDevicePointerRefresh):
            item.refresh_device_pointers()
            updated = True
        if isinstance(item, protocols.SupportsInferenceStateReset):
            item.reset_inference_state()
            updated = True
        reset_count += updated
    return reset_count


@torch.inference_mode()
def restore_model_non_checkpoint_state(model: nn.Module) -> None:
    """Restore model-owned constants and lazy tensors after checkpoint loading.

    Constants hooks also repair external cache references. Lazy tensor hooks
    receive checkpoint coverage so they do not rebuild already restored values.
    Request state and native resources are handled by their own lifecycle.
    """
    restored_tensor_ids = {id(t) for t in model.parameters()}
    for module in model.modules():
        restored_tensor_ids.update(
            id(t) for name, t in module._buffers.items() if name not in module._non_persistent_buffers_set
        )
    if hasattr(model, "_snapshot_tensor_paths"):
        restored_tensor_ids.update(id(t) for t in inventory_tensors(model).values())
    for item in _iter_modules_and_impls((model,)):
        if isinstance(item, protocols.SupportsConstantRefresh):
            item.refresh_constants()
        if isinstance(item, protocols.SupportsLazyTensorRefresh):
            item.refresh_lazy_tensors(skip_tensor_ids=restored_tensor_ids)
