# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Invalidate process-local kernel caches and recapture ACL graphs."""

import sys

from vllm.logger import logger


def reset_triton_kernel_caches() -> None:
    """Discard restored Triton launchers that may retain stale NPU handles."""
    from triton.runtime import Autotuner, Heuristics, JITFunction

    seen: set[int] = set()

    def reset_kernel(kernel) -> None:
        if id(kernel) in seen:
            return
        seen.add(id(kernel))
        if isinstance(kernel, JITFunction):
            # Triton Ascend 3.2.2 uses cache; newer runtimes use device_caches.
            # Clear in place to preserve the defaultdict's device-cache factory.
            if hasattr(kernel, "device_caches"):
                kernel.device_caches.clear()
            elif hasattr(kernel, "cache"):
                kernel.cache.clear()
            else:
                raise RuntimeError("Unsupported Triton JIT cache layout during snapshot restore")
        elif isinstance(kernel, Autotuner):
            kernel.cache.clear()
            reset_kernel(kernel.fn)
        elif isinstance(kernel, Heuristics):
            reset_kernel(kernel.fn)

    for module_name, module in tuple(sys.modules.items()):
        if not module_name.startswith(("vllm_ascend.", "vllm.")) or module is None:
            continue
        for obj in vars(module).values():
            reset_kernel(obj)


def recapture_graph(worker) -> None:
    if worker.model_config.enforce_eager:
        logger.debug(
            "[snapshot][worker] graph recapture skipped: rank=%s reason=enforce_eager",
            worker.rank,
        )
        return

    from vllm_ascend.compilation.acl_graph import clear_all_aclgraph_entries, clear_graph_params_for_recapture
    from vllm_ascend.container_snapshot.model_runner.runner_lifecycle import reset_graph_managers

    clear_all_aclgraph_entries()
    clear_graph_params_for_recapture()
    reset_graph_managers(worker.model_runner)
    worker.model_runner.capture_model()
