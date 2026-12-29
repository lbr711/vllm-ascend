# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Protocol

import torch
import torch_npu

from vllm_ascend.quantization.nz import fp4_nz_for_dtype
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


class _TensorCopyStrategy(Protocol):
    def supports(self, tensor: torch.Tensor) -> bool: ...

    def copy(self, dst: torch.Tensor, cpu_tensor: torch.Tensor) -> None: ...


class _W4A8V1NZPackedCopyStrategy:
    """Copy the msModelSlim W4A8_DYNAMIC v1.0.0 packed layout."""

    def supports(self, tensor: torch.Tensor) -> bool:
        # Match the destination storage layout handled by this strategy.
        return (
            tensor.dtype == torch.int32
            and tensor.device.type == "npu"
            and int(torch_npu.get_npu_format(tensor)) == ACL_FORMAT_FRACTAL_NZ
        )

    def copy(self, dst: torch.Tensor, cpu_tensor: torch.Tensor) -> None:
        if cpu_tensor.dtype != torch.int32:
            raise RuntimeError(f"W4A8 v1 NZ weight restore expects int32 cpu tensor, got {cpu_tensor.dtype}")
        if cpu_tensor.shape != dst.shape:
            raise RuntimeError(
                f"W4A8 v1 NZ weight shape mismatch: cpu {tuple(cpu_tensor.shape)} vs dst {tuple(dst.shape)}"
            )

        # The checkpoint stores the int32 view in ND layout. Rebuild the
        # original int8 FRACTAL_NZ storage before copying it into dst.
        cpu_i8 = cpu_tensor.contiguous().view(torch.int8)
        tmp = torch.empty(cpu_i8.shape, dtype=torch.int8, device=dst.device)
        tmp.copy_(cpu_i8)
        tmp = torch_npu.npu_format_cast(tmp, ACL_FORMAT_FRACTAL_NZ)
        dst.view(torch.int8).copy_(tmp)


class _Int8NZCopyStrategy:
    """Stage INT8 weights on the NPU before converting to the destination layout."""

    def supports(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.dtype == torch.int8
            and tensor.device.type == "npu"
            and int(torch_npu.get_npu_format(tensor)) == ACL_FORMAT_FRACTAL_NZ
        )

    def copy(self, dst: torch.Tensor, cpu_tensor: torch.Tensor) -> None:
        if cpu_tensor.dtype != torch.int8 or cpu_tensor.shape != dst.shape:
            # Preserve copy_ conversion and broadcasting for non-matching inputs.
            dst.copy_(cpu_tensor)
            return

        staged = torch.empty(cpu_tensor.shape, dtype=torch.int8, device=dst.device)
        staged.copy_(cpu_tensor.contiguous())
        nz = torch_npu.npu_format_cast(staged, ACL_FORMAT_FRACTAL_NZ)
        dst.copy_(nz)


class _TransposedMXFP4NZCopyStrategy:
    """Restore MXFP4 weights prepared by an NZ cast followed by a last-two-axis transpose."""

    def supports(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.device.type == "npu"
            and tensor.dtype in (torch.uint8, torch.float4_e2m1fn_x2)
            and not tensor.is_contiguous()
            and torch_npu.get_npu_format(tensor) == torch_npu.Format.FRACTAL_NZ_C0_16
        )

    def copy(self, dst: torch.Tensor, cpu_tensor: torch.Tensor) -> None:
        if cpu_tensor.device.type != "cpu" or cpu_tensor.dtype != dst.dtype or cpu_tensor.shape != dst.shape:
            raise ValueError(f"MXFP4 NZ restore expects a CPU tensor of dtype {dst.dtype} and shape {tuple(dst.shape)}")
        if dst.ndim not in (2, 3) or dst.storage_offset() != 0:
            raise ValueError("MXFP4 NZ restore expects a full transposed matrix or expert batch at offset zero")

        base = dst.transpose(-1, -2)
        # An offset-zero prefix can also be contiguous after undoing the transpose.
        # Check the logical base descriptor, not numel vs storage size (NZ can have padding).
        storage_base = torch_npu._C._tensor_construct_from_storage(dst.untyped_storage())
        if not base.is_contiguous() or base.shape != storage_base.shape or base.stride() != storage_base.stride():
            raise ValueError("MXFP4 NZ destination is not the last-two-axis transpose of its full storage base")

        # Stage packed bytes without numerically converting FP4. Cast *before* the
        # transpose, exactly as in process_weights_after_loading, then write through the base alias.
        packed = cpu_tensor.transpose(-1, -2).view(torch.uint8).contiguous()
        nz = fp4_nz_for_dtype(dst.dtype).cast(packed.to(dst.device).view(dst.dtype))
        if (
            torch_npu.get_npu_format(nz) != torch_npu.get_npu_format(base)
            or nz.shape != base.shape
            or nz.stride() != base.stride()
            or nz.dtype != base.dtype
            or torch_npu.get_storage_size(nz) != torch_npu.get_storage_size(base)
        ):
            raise RuntimeError("MXFP4 NZ cast did not reproduce the destination storage layout")
        base.copy_(nz)


class _DirectCopyStrategy:
    """Copy tensors that do not require layout reconstruction."""

    def supports(self, tensor: torch.Tensor) -> bool:
        return True

    def copy(self, dst: torch.Tensor, cpu_tensor: torch.Tensor) -> None:
        dst.copy_(cpu_tensor)


_TENSOR_COPY_STRATEGIES: tuple[_TensorCopyStrategy, ...] = (
    _W4A8V1NZPackedCopyStrategy(),
    _Int8NZCopyStrategy(),
    _TransposedMXFP4NZCopyStrategy(),
    _DirectCopyStrategy(),
)


def copy_checkpoint_tensor(dst: torch.Tensor, cpu_tensor: torch.Tensor) -> None:
    for strategy in _TENSOR_COPY_STRATEGIES:
        if strategy.supports(dst):
            strategy.copy(dst, cpu_tensor)
            return
    raise RuntimeError(f"No copy strategy for tensor with dtype={dst.dtype}, device={dst.device}")
