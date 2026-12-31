# SPDX-License-Identifier: Apache-2.0
"""Optional lifecycle capabilities of Ascend inference components.

Callers choose the operations and ordering for their lifecycle. Implementations
own the state, preserve live tensor aliases and must tolerate repeated calls
at a quiescent boundary. Do not add no-op methods to unrelated components.
"""

from typing import Protocol, runtime_checkable

import torch.nn as nn


@runtime_checkable
class SupportsConstantRefresh(Protocol):
    """Recompute constants or reconnect references to their backing tables."""

    def refresh_constants(self) -> None: ...


@runtime_checkable
class SupportsLazyTensorRefresh(Protocol):
    """Refresh existing lazy tensors, excluding values already supplied by the caller."""

    def refresh_lazy_tensors(self, *, skip_tensor_ids: set[int] | frozenset[int] = frozenset()) -> None: ...


@runtime_checkable
class SupportsKVCacheConstantRefresh(Protocol):
    """Refill static data in each owning layer's allocated KV cache."""

    def refresh_kv_cache_constants(self, layer: nn.Module) -> None: ...


@runtime_checkable
class SupportsParallelGroupRebind(Protocol):
    """Reconnect references after parallel groups have been created."""

    def rebind_parallel_groups(self) -> None: ...


@runtime_checkable
class SupportsHCCLGroupRefresh(Protocol):
    """Resolve dispatcher communicator names from live HCCL groups."""

    def refresh_hccl_group(self) -> None: ...


@runtime_checkable
class SupportsDevicePointerRefresh(Protocol):
    """Rebuild device addresses after their backing storage is ready."""

    def refresh_device_pointers(self) -> None: ...


@runtime_checkable
class SupportsInferenceStateReset(Protocol):
    """Reset per-request and cross-request inference state to idle."""

    def reset_inference_state(self) -> None: ...
