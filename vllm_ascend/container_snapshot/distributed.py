# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Restore the worker network and rebuild parallel groups and their consumers."""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager

from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    reset_group_name_registry,
)
from vllm.logger import logger
from vllm.utils.network_utils import get_distributed_init_method, get_ip

from vllm_ascend.container_snapshot import protocols

_HCCL_TEARDOWN_ENABLED = False


@contextmanager
def snapshot_hccl_teardown(enabled: bool) -> Iterator[None]:
    """Enable snapshot-specific HCCL teardown for the current cleanup."""
    global _HCCL_TEARDOWN_ENABLED
    previous = _HCCL_TEARDOWN_ENABLED
    _HCCL_TEARDOWN_ENABLED = enabled
    try:
        yield
    finally:
        _HCCL_TEARDOWN_ENABLED = previous


def is_snapshot_hccl_teardown_enabled() -> bool:
    return _HCCL_TEARDOWN_ENABLED


def cleanup_dist_env_for_snapshot(shutdown_ray: bool = False) -> None:
    """Clear distributed state before rebuilding it after restore."""
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_group_name_registry()
    if shutdown_ray:
        import ray

        ray.shutdown()


def resolve_worker_ip() -> str:
    # Resolve on each worker's node, bypassing the checkpoint's VLLM_HOST_IP.
    local_ip = get_ip(force=True)
    if local_ip in ("", "0.0.0.0", "::"):
        raise RuntimeError("Unable to resolve local worker IP for snapshot restore")
    return local_ip


def update_worker_network(worker, local_ip: str, data_parallel_master_ip: str) -> None:
    os.environ["HCCL_IF_IP"] = local_ip
    worker.vllm_config.parallel_config.data_parallel_master_ip = data_parallel_master_ip
    logger.info(
        "[snapshot][worker] network configuration updated: rank=%s local_ip=%s data_parallel_master_ip=%s",
        worker.rank,
        local_ip,
        data_parallel_master_ip,
    )


def destroy_parallel_groups(worker) -> None:
    from vllm_ascend.distributed.parallel_state import destroy_ascend_model_parallel

    snapshot_enabled = worker.vllm_config.snapshot_config is not None
    with snapshot_hccl_teardown(snapshot_enabled):
        if worker.vllm_config.parallel_config.pipeline_parallel_size > 1:
            from vllm_ascend.container_snapshot.pipeline import destroy_pipeline_runtime

            destroy_pipeline_runtime(worker)
        destroy_ascend_model_parallel()
        cleanup_dist_env_for_snapshot()


def rebuild_parallel_groups(worker) -> None:
    import torch.distributed as dist

    # DEBUG level triggers a known torchair bug, so keep INFO level.
    dist.set_debug_level(dist.DebugLevel.INFO)

    rebuild_time_start = time.time()

    parallel_config = worker.vllm_config.parallel_config
    master_ip = parallel_config.data_parallel_master_ip
    # Independent single-node DP replicas have a local TP/PP rank zero.
    if parallel_config.data_parallel_size == 1 and parallel_config.nnodes == 1:
        master_ip = get_ip(force=True)
    if not master_ip or master_ip in ("0.0.0.0", "::"):
        raise RuntimeError("Unable to resolve master IP for distributed init method")
    resume_ports = parallel_config._snapshot_data_parallel_port_list
    if not resume_ports:
        raise RuntimeError("Snapshot world-group resume port is not configured")
    worker.distributed_init_method = get_distributed_init_method(master_ip, resume_ports[-1])
    logger.info(
        "[snapshot][port] rebuilding worker global distributed group: master=%s:%d",
        master_ip,
        resume_ports[-1],
    )

    with set_current_vllm_config(worker.vllm_config):
        worker._init_worker_distributed_environment()
        _refresh_parallel_group_consumers()
    logger.info(
        "[snapshot][parallel] group rebuild completed: rank=%s duration=%.2f s",
        worker.rank,
        time.time() - rebuild_time_start,
    )


def _refresh_parallel_group_consumers() -> None:
    """Rebind MMRS and MoE after group initialization, while the worker config is active."""
    from vllm.distributed.parallel_state import get_dp_group, get_ep_group

    from vllm_ascend.distributed.parallel_state import get_mc2_group
    from vllm_ascend.ops.fused_moe.moe_comm_method import _MoECommMethods
    from vllm_ascend.ops.snapshot_mmrs import refresh_mmrs_tp_group

    refresh_mmrs_tp_group()
    moe_owners: dict[int, object] = {}
    for comm_method in _MoECommMethods.values():
        moe_owners[id(comm_method)] = comm_method
        moe_config = getattr(comm_method, "moe_config", None)
        if moe_config is not None:
            moe_config.tp_group = get_tp_group()
            moe_config.dp_group = get_dp_group()
            if moe_config.ep_size > 1:
                moe_config.ep_group = get_ep_group()
                moe_config.mc2_group = get_mc2_group()

        dispatcher = getattr(comm_method, "token_dispatcher", None)
        if dispatcher is None or id(dispatcher) in moe_owners:
            continue
        moe_owners[id(dispatcher)] = dispatcher
        if isinstance(dispatcher, protocols.SupportsHCCLGroupRefresh):
            dispatcher.refresh_hccl_group()

    for owner in moe_owners.values():
        if isinstance(owner, protocols.SupportsConstantRefresh):
            owner.refresh_constants()
        if isinstance(owner, protocols.SupportsInferenceStateReset):
            owner.reset_inference_state()
