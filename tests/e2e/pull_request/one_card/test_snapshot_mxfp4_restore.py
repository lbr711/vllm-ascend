# SPDX-License-Identifier: Apache-2.0
"""Round-trip the transposed NZ expert layout through the actual snapshot file on 950."""

import acl
import pytest
import torch
import torch_npu

from vllm_ascend.container_snapshot.model_runner_lifecycle.module_lifecycle import dump_state_dict, restore_state_dict
from vllm_ascend.quantization.nz import fp4_nz_for_dtype
from vllm_ascend.utils import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="requires Ascend 950 MXFP4")


def _storage_bytes(tensor):
    # No format conversion: compare the bytes that the expert kernel actually reads.
    torch.npu.synchronize()
    size = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
    host = torch.empty(size, dtype=torch.uint8, device="cpu")
    assert acl.rt.memcpy(host.data_ptr(), size, tensor.data_ptr(), size, 2) == 0  # DEVICE_TO_HOST
    return host


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float4_e2m1fn_x2])
def test_restore_mxfp4_expert_storage_in_place(tmp_path, dtype):
    packed = torch.randint(256, (2, 64, 128), dtype=torch.uint8, generator=torch.Generator().manual_seed(17))

    def make_layer(data):
        base = fp4_nz_for_dtype(dtype).cast(data.npu().view(dtype))
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(base.transpose(-1, -2), requires_grad=False)
        assert torch_npu.get_npu_format(layer.weight) == torch_npu.Format.FRACTAL_NZ_C0_16
        return layer

    source = make_layer(packed)
    path = str(tmp_path / "mxfp4.pth")
    dump_state_dict(source, path)
    saved = torch.load(path, map_location="cpu", mmap=True)["weight"]
    assert torch.equal(saved.view(torch.uint8), packed.transpose(-1, -2))

    dest = make_layer(torch.zeros_like(packed))
    alias = dest.weight.detach()
    expected = _storage_bytes(source.weight)
    assert not torch.equal(_storage_bytes(alias), expected)
    restore_state_dict(dest, path, "model")
    assert alias.data_ptr() == dest.weight.data_ptr() and dest.weight.stride() == source.weight.stride()
    assert torch_npu.get_npu_format(dest.weight) == torch_npu.get_npu_format(source.weight)
    assert torch.equal(_storage_bytes(alias), expected)
