# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch_npu

from vllm_ascend.container_snapshot.model_runner_lifecycle.h2d_copy import (
    _Int8NZCopyStrategy,
    _TransposedMXFP4NZCopyStrategy,
    _W4A8V1NZPackedCopyStrategy,
)
from vllm_ascend.container_snapshot.model_runner_lifecycle.module_lifecycle import restore_state_dict
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))
        self.register_buffer("scale", torch.zeros(2))


def test_restore_state_dict_copies_parameters_and_buffers(tmp_path) -> None:
    path = tmp_path / "model.pth"
    torch.save(
        {
            "weight": torch.tensor([1.0, 2.0]),
            "scale": torch.tensor([3.0, 4.0]),
        },
        path,
    )
    model = _Model()

    restore_state_dict(model, str(path), "model")

    torch.testing.assert_close(model.weight, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(model.scale, torch.tensor([3.0, 4.0]))


def test_restore_state_dict_rejects_missing_checkpoint(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Snapshot checkpoint does not exist"):
        restore_state_dict(_Model(), str(tmp_path / "missing.pth"), "model")


@patch(
    "vllm_ascend.container_snapshot.model_runner_lifecycle.h2d_copy.torch_npu.npu_format_cast",
    side_effect=lambda tensor, _: tensor,
)
def test_w4a8_v1_nz_packed_strategy_copies_bytes(mock_format_cast) -> None:
    src = torch.tensor([[0x01020304, -1]], dtype=torch.int32)
    dst = torch.zeros_like(src)

    _W4A8V1NZPackedCopyStrategy().copy(dst, src)

    torch.testing.assert_close(dst, src)
    mock_format_cast.assert_called_once()


def test_w4a8_v1_nz_packed_strategy_rejects_mismatched_state() -> None:
    dst = torch.zeros((1, 2), dtype=torch.int32)
    strategy = _W4A8V1NZPackedCopyStrategy()

    with pytest.raises(RuntimeError, match="expects int32"):
        strategy.copy(dst, torch.zeros((1, 2), dtype=torch.int16))
    with pytest.raises(RuntimeError, match="shape mismatch"):
        strategy.copy(dst, torch.zeros((2, 2), dtype=torch.int32))


@patch(
    "vllm_ascend.container_snapshot.model_runner_lifecycle.h2d_copy.torch_npu.npu_format_cast",
    side_effect=lambda t, _: t,
)
def test_int8_nz_strategy_stages_noncontiguous_weights(mock_cast) -> None:
    src = torch.arange(6, dtype=torch.int8).reshape(3, 2).T
    dst = torch.zeros(src.shape, dtype=torch.int8)
    _Int8NZCopyStrategy().copy(dst, src)
    torch.testing.assert_close(dst, src)
    staged, _ = mock_cast.call_args.args
    assert staged.is_contiguous()
    assert staged.data_ptr() != dst.data_ptr()


def test_int8_nz_strategy_preserves_broadcast_and_conversion() -> None:
    dst = torch.zeros(3, dtype=torch.int8)
    _Int8NZCopyStrategy().copy(dst, torch.tensor([2], dtype=torch.int32))
    torch.testing.assert_close(dst, torch.full_like(dst, 2))


@pytest.mark.parametrize("shape", [(5, 8), (2, 5, 8)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float4_e2m1fn_x2])
@torch.inference_mode()
def test_mxfp4_restore_uses_original_cast_order_and_preserves_alias(monkeypatch, shape, dtype):
    base = torch.zeros(shape, dtype=torch.uint8).view(dtype)
    dst = base.transpose(-1, -2)
    packed = torch.arange(base.numel(), dtype=torch.uint8).reshape(shape)
    # A checkpoint need not have the same strides as the destination.
    src = packed.transpose(-1, -2).contiguous().view(dtype)
    monkeypatch.setattr(torch_npu._C, "_tensor_construct_from_storage", lambda _: base)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 50, raising=False)
    monkeypatch.setattr(torch_npu, "get_storage_size", torch.numel, raising=False)

    pointer = dst.data_ptr()
    with patch.object(torch_npu, "npu_format_cast", side_effect=lambda t, *args, **kwargs: t) as cast:
        for _ in range(2):
            base.view(torch.uint8).zero_()
            _TransposedMXFP4NZCopyStrategy().copy(dst, src)
            assert dst.data_ptr() == pointer
            assert torch.equal(base.view(torch.uint8), packed)
    (staged, fmt), kwargs = cast.call_args
    assert fmt == ACL_FORMAT_FRACTAL_NZ
    assert staged.dtype == dtype and staged.is_contiguous()
    assert kwargs == {
        "customize_dtype": torch.float8_e4m3fn,
        "input_dtype": torch_npu.float4_e2m1fn_x2 if dtype == torch.uint8 else dtype,
    }
    assert torch.equal(staged.view(torch.uint8), packed)


def test_mxfp4_strategy_only_selects_noncontiguous_nz_c0_16(monkeypatch):
    strategy = _TransposedMXFP4NZCopyStrategy()
    tensor = Mock(device=SimpleNamespace(type="npu"), dtype=torch.uint8)
    tensor.is_contiguous.return_value = False
    monkeypatch.setattr(torch_npu, "Format", SimpleNamespace(FRACTAL_NZ_C0_16=50), raising=False)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 29, raising=False)
    assert not strategy.supports(tensor)
    monkeypatch.setattr(torch_npu, "get_npu_format", lambda _: 50)
    assert strategy.supports(tensor)
    tensor.is_contiguous.return_value = True
    assert not strategy.supports(tensor)
    tensor.is_contiguous.return_value = False
    tensor.dtype = torch.float8_e4m3fn
    assert not strategy.supports(tensor)


def test_mxfp4_restore_rejects_partial_storage_and_wrong_cast(monkeypatch):
    base = torch.zeros(4, 8, dtype=torch.uint8)
    monkeypatch.setattr(torch_npu._C, "_tensor_construct_from_storage", lambda _: base)
    for view in (base[:2].T, base[1:].T, base[:, ::2].T):
        with pytest.raises(ValueError, match="offset zero|full storage base"):
            _TransposedMXFP4NZCopyStrategy().copy(view, torch.ones_like(view))
    with pytest.raises(ValueError, match="dtype"):
        _TransposedMXFP4NZCopyStrategy().copy(base.T, base.T.float())
    monkeypatch.setattr(
        torch_npu, "get_npu_format", lambda t: 50 if t.data_ptr() == base.data_ptr() else 29, raising=False
    )
    with (
        patch.object(torch_npu, "npu_format_cast", side_effect=lambda t, *args, **kwargs: t),
        pytest.raises(RuntimeError, match="destination storage layout"),
    ):
        _TransposedMXFP4NZCopyStrategy().copy(base.T, torch.ones_like(base.T))
    assert torch.count_nonzero(base) == 0
