# SPDX-License-Identifier: Apache-2.0
"""Keep process-local HCCL names out of reusable MMRS graphs."""

from functools import cache, lru_cache

import torch
import torch_npu
from vllm.distributed import get_tp_group
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.device.device_op import DeviceOperator


@lru_cache(maxsize=1)
def _tp_hcom(group) -> str:
    backend = group.device_group._get_backend(torch.device("npu"))
    return backend.get_hccl_comm_name(group.rank_in_group)


def refresh_mmrs_tp_group() -> None:
    # Establish the new communicator before ACL graph capture, only if used.
    if _tp_hcom.cache_info().currsize:
        _tp_hcom(get_tp_group())


def _mmrs(x: torch.Tensor, weight: torch.Tensor, world_size: int, kimi: bool) -> torch.Tensor:
    group = get_tp_group()
    if group.world_size != world_size:
        raise RuntimeError(f"MMRS TP size changed from {world_size} to {group.world_size}")
    hcom = _tp_hcom(group)
    if kimi:
        output, _ = torch_npu.npu_quant_mm_reduce_scatter(
            x, weight, hcom, world_size, reduce_op="sum", comm_mode="ai_cpu"
        )
        return output
    return DeviceOperator.npu_mm_reduce_scatter_base(x, weight, hcom, world_size, reduce_op="sum")


def _mmrs_fake(x: torch.Tensor, weight: torch.Tensor, world_size: int, kimi: bool) -> torch.Tensor:
    return x.new_empty((x.shape[0] // world_size, weight.shape[1]))


@cache
def prepare_snapshot_mmrs() -> None:
    _tp_hcom(get_tp_group())
    direct_register_custom_op(
        op_name="ascend_snapshot_mmrs",
        op_func=_mmrs,
        fake_impl=_mmrs_fake,
        dispatch_key="PrivateUse1",
    )
