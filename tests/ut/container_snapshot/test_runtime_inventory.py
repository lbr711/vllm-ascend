# SPDX-License-Identifier: Apache-2.0
"""CPU tests for worker-local runtime tensor recovery."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.container_snapshot.model_runner_lifecycle.runtime_inventory import (
    capture_runtime_tensors,
    restore_runtime_tensors,
)


@pytest.fixture
def runner():
    with torch.inference_mode():
        shared = torch.tensor([[1, 1], [1, -1]], dtype=torch.bfloat16)
        nested = SimpleNamespace(snapshot_tensor_fields=("hadamard",), hadamard=shared)
        builder = SimpleNamespace(
            snapshot_tensor_fields=("hadamard",),
            hadamard=shared,
            snapshot_metadata_builders=(nested,),
            slot_mapping=torch.ones(3),
        )
        group = SimpleNamespace(kernel_block_offsets=torch.arange(3), metadata_builders=[builder])
        replay = SimpleNamespace(snapshot_tensor_fields=("_ones",), _ones=torch.ones(3))
        return SimpleNamespace(
            block_tables=SimpleNamespace(dcp_sharded=torch.tensor([False, True]), block_table_ptrs=torch.ones(2)),
            model_state=SimpleNamespace(snapshot_metadata_builders=(replay,)),
            speculator=None,
            sampler=None,
            rejection_sampler=None,
            sparse_kv_offload_manager=None,
            attn_groups=[[group]],
        )


def test_missing_runtime_inventory_requires_new_container_snapshot(runner):
    with pytest.raises(RuntimeError, match="recreate the container snapshot"):
        restore_runtime_tensors(runner)


@torch.inference_mode()
def test_runtime_inventory_is_local_deduplicated_and_in_place(runner):
    group = runner.attn_groups[0][0]
    builder = group.metadata_builders[0]
    replay = runner.model_state.snapshot_metadata_builders[0]
    capture_runtime_tensors(runner)
    state = runner._snapshot_runtime_inventory
    assert len(state["tensors"]) == 4
    assert len(state["aliases"]) == 1
    original = builder.hadamard
    address = original.data_ptr()
    for _ in range(2):
        original.zero_()
        group.kernel_block_offsets.zero_()
        replay._ones.zero_()
        runner.block_tables.block_table_ptrs.zero_()
        builder.slot_mapping.zero_()
        restore_runtime_tensors(runner)
        assert builder.hadamard is original is builder.snapshot_metadata_builders[0].hadamard
        assert original.data_ptr() == address
        assert original.tolist() == [[1, 1], [1, -1]]
        assert group.kernel_block_offsets.tolist() == [0, 1, 2]
        assert replay._ones.all()
        assert not runner.block_tables.block_table_ptrs.any()
        assert not builder.slot_mapping.any()


@pytest.mark.parametrize("change", ["alias", "shape", "missing", "dtype"])
@torch.inference_mode()
def test_runtime_inventory_rejects_drift_before_any_copy(runner, change):
    capture_runtime_tensors(runner)
    group = runner.attn_groups[0][0]
    if change == "alias":
        group.metadata_builders[0].hadamard = group.metadata_builders[0].hadamard.clone()
    elif change == "shape":
        group.kernel_block_offsets = torch.arange(4)
    elif change == "missing":
        group.kernel_block_offsets = None
    else:
        group.kernel_block_offsets = group.kernel_block_offsets.float()
    runner.block_tables.dcp_sharded.zero_()
    with pytest.raises(ValueError, match="Snapshot tensor"):
        restore_runtime_tensors(runner)
    assert not runner.block_tables.dcp_sharded.any()


def test_draft_and_sampler_constants(runner, monkeypatch):
    def stub(path, name, base=SimpleNamespace):
        cls = type(name, (base,), {})
        monkeypatch.setitem(sys.modules, f"vllm.v1.worker.gpu.{path}", SimpleNamespace(**{name: cls}))
        return cls

    draft = stub("spec_decode.speculator", "DraftModelSpeculator")
    dflash = stub("spec_decode.dflash.speculator", "DFlashSpeculator", draft)
    dspark = stub("spec_decode.dspark.speculator", "DSparkSpeculator", dflash)
    stub("spec_decode.standalone_ar.speculator", "StandaloneARSpeculator", draft)
    stub("spec_decode.xpress.speculator", "XPressSpeculator", dflash)
    sampler = stub("sample.sampler", "Sampler")
    rejection = stub("spec_decode.rejection_sampler", "RejectionSampler")
    draft_offsets = torch.arange(4)
    runner.speculator = dspark(
        max_model_len_gpu=torch.tensor(1234),
        sample_col=torch.tensor([0, 1, 0, 1]),
        _step_cols=torch.arange(2),
        _anchor_idx=torch.tensor([0, 3]),
        _d2t_scatter_index=torch.tensor([5, 1]),
        model_state=runner.model_state,
        attn_groups=[[SimpleNamespace(kernel_block_offsets=draft_offsets, metadata_builders=[])]],
    )
    budget = SimpleNamespace(
        enabled=True,
        reasoning_start_token_ids=torch.tensor([1]),
        natural_reasoning_end_token_ids=torch.tensor([2]),
        reasoning_end_token_ids=torch.tensor([3]),
    )
    runner.sampler = sampler(thinking_budget_state=budget)
    runner.rejection_sampler = rejection(synthetic_conditional_rates=torch.tensor([0.7]))
    capture_runtime_tensors(runner)
    for owner in (runner.speculator, budget, runner.rejection_sampler):
        for value in vars(owner).values():
            if isinstance(value, torch.Tensor):
                value.zero_()
    draft_offsets.zero_()
    restore_runtime_tensors(runner)
    assert draft_offsets.tolist() == [0, 1, 2, 3]
    assert runner.speculator.max_model_len_gpu.item() == 1234
    assert runner.speculator.sample_col.tolist() == [0, 1, 0, 1]
    assert runner.speculator._step_cols.tolist() == [0, 1]
    assert runner.speculator._anchor_idx.tolist() == [0, 3]
    assert runner.speculator._d2t_scatter_index.tolist() == [5, 1]
    assert budget.reasoning_start_token_ids.item() == 1
    assert budget.natural_reasoning_end_token_ids.item() == 2
    assert budget.reasoning_end_token_ids.item() == 3
    assert runner.rejection_sampler.synthetic_conditional_rates.item() == pytest.approx(0.7)
