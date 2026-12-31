# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Handle worker KV endpoints and deferred pool activation."""

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group


def activate_deferred_kv_pool(worker) -> None:
    """Continue serving in the original worker after checkpoint unlock."""
    if worker.vllm_config.snapshot_config.defer_kv_pool and has_kv_transfer_group():
        get_kv_transfer_group().activate_deferred_kv_pool()


def _get_transfer_connector(worker):
    config = worker.vllm_config.kv_transfer_config
    if config is None or not (config.is_kv_producer or config.is_kv_consumer):
        return None
    return get_kv_transfer_group() if has_kv_transfer_group() else None


def prepare_kv_transfer_for_restore(worker) -> None:
    connector = _get_transfer_connector(worker)
    if connector is not None:
        connector.prepare_for_snapshot_restore()


def rebuild_kv_transfer_endpoint(worker, local_ip: str, new_engine_id: str | None = None) -> None:
    connector = _get_transfer_connector(worker)
    if connector is None:
        return
    connector.rebuild_kv_transfer_endpoint(local_ip, new_engine_id)
    if worker.vllm_config.snapshot_config.defer_kv_pool:
        connector.activate_deferred_kv_pool()
