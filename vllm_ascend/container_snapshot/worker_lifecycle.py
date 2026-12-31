# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Orchestrate worker suspend, checkpoint unlock and container restore."""

import gc

import torch

from vllm_ascend.container_snapshot.acl_runtime import call_aclrt_snapshot_api
from vllm_ascend.container_snapshot.compilation import recapture_graph, reset_triton_kernel_caches
from vllm_ascend.container_snapshot.distributed import (
    destroy_parallel_groups,
    rebuild_parallel_groups,
    resolve_worker_ip,
    update_worker_network,
)
from vllm_ascend.container_snapshot.kv_transfer import (
    activate_deferred_kv_pool,
    prepare_kv_transfer_for_restore,
    rebuild_kv_transfer_endpoint,
)
from vllm_ascend.container_snapshot.model_runner.checkpoint import dump_model_runner
from vllm_ascend.container_snapshot.model_runner.restore import restore_model_runner
from vllm_ascend.container_snapshot.model_runner.runtime_inventory import capture_runtime_tensors
from vllm_ascend.container_snapshot.timing import timed_worker_operation


def suspend_worker(worker, model_save_path: str | None = None) -> None:
    if worker.vllm_config.parallel_config.pipeline_parallel_size > 1:
        from vllm_ascend.container_snapshot.pipeline import prepare_pipeline_for_snapshot

        prepare_pipeline_for_snapshot(worker)

    with timed_worker_operation(worker, "suspend"):
        dump_model_runner(worker.model_runner, model_save_path)
        torch.npu.synchronize()
        capture_runtime_tensors(worker.model_runner)
        gc.collect()
        call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessLock")
        call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessBackup")


def unlock_worker(worker) -> None:
    call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessUnlock")
    activate_deferred_kv_pool(worker)


def resume_worker(
    worker,
    data_parallel_master_ip: str,
    model_path: str | None = None,
    new_engine_id: str | None = None,
) -> None:
    local_ip = resolve_worker_ip()
    with timed_worker_operation(worker, "resume"):
        call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessRestore")
        call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessUnlock")
        reset_triton_kernel_caches()
        update_worker_network(worker, local_ip, data_parallel_master_ip)

        # Old HCCL QPs must release their references before KV transport frees
        # the shared RDMA context. Finish both teardowns before creating groups.
        destroy_parallel_groups(worker)
        prepare_kv_transfer_for_restore(worker)
        rebuild_parallel_groups(worker)

        restore_model_runner(worker.model_runner, model_path)
        recapture_graph(worker)
        rebuild_kv_transfer_endpoint(worker, local_ip, new_engine_id)
