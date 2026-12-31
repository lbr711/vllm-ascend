# SPDX-License-Identifier: Apache-2.0
"""Worker-local constants finalized after model loading, not model weights.

Only declared fields are saved. Request scratch, lazy caches and address or
rank tables must be reset or rebuilt by their owners, never copied from CRIU.
"""

import torch

from vllm_ascend.container_snapshot.model_runner_lifecycle.tensor_inventory import (
    pack_tensor_inventory,
    validate_tensor_inventory,
)


def _attention_owners(runner):
    yield "target", runner
    if runner.speculator is not None:
        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

        if isinstance(runner.speculator, DraftModelSpeculator):
            yield "draft", runner.speculator


def _attention_groups(owner):
    for groups in owner.attn_groups:
        yield from groups


def metadata_builders(runner):
    """Both inventory and runtime reset must visit the same builders."""
    for _, owner in _attention_owners(runner):
        for group in _attention_groups(owner):
            for builder in group.metadata_builders:
                yield builder
                yield from getattr(builder, "snapshot_metadata_builders", ())
        yield from getattr(owner.model_state, "snapshot_metadata_builders", ())


def _draft_fields(speculator):
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator
    from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

    # The effective length can change during auto-fit.
    yield "max_model_len_gpu"
    if isinstance(speculator, StandaloneARSpeculator):
        yield "arange_gpu"
    if isinstance(speculator, DFlashSpeculator):
        yield "sample_col"
    if isinstance(speculator, (DSparkSpeculator, XPressSpeculator)):
        yield "_anchor_idx"
    if isinstance(speculator, DSparkSpeculator):
        yield "_step_cols"
        yield "_d2t_scatter_index"


def _runtime_tensors(runner) -> dict[str, torch.Tensor]:
    tensors = {}

    def collect(prefix, owner, fields):
        for name in fields:
            tensor = getattr(owner, name)
            if tensor is None:
                continue
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Expected a runtime tensor at {prefix}.{name}")
            tensors[f"{prefix}.{name}"] = tensor

    collect("block_tables", runner.block_tables, ("dcp_sharded",))
    for label, owner in _attention_owners(runner):
        if owner is not runner:
            collect(label, owner, _draft_fields(owner))
        state = owner.model_state
        collect(f"{label}.model_state", state, getattr(state, "snapshot_tensor_fields", ()))
        for i, group in enumerate(_attention_groups(owner)):
            collect(f"{label}.group.{i}", group, ("kernel_block_offsets",))
    for i, builder in enumerate(metadata_builders(runner)):
        collect(f"builder.{i}", builder, getattr(builder, "snapshot_tensor_fields", ()))

    if runner.sampler is not None:
        from vllm.v1.worker.gpu.sample.sampler import Sampler

        if isinstance(runner.sampler, Sampler) and runner.sampler.thinking_budget_state.enabled:
            collect(
                "thinking_budget",
                runner.sampler.thinking_budget_state,
                ("reasoning_start_token_ids", "natural_reasoning_end_token_ids", "reasoning_end_token_ids"),
            )
    if runner.rejection_sampler is not None:
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        if isinstance(runner.rejection_sampler, RejectionSampler):
            collect("rejection_sampler", runner.rejection_sampler, ("synthetic_conditional_rates",))
    return tensors


@torch.inference_mode()
def capture_runtime_tensors(runner) -> None:
    """Keep independent CPU copies in this worker's container image only."""
    state = pack_tensor_inventory(_runtime_tensors(runner))
    state["tensors"] = {path: tensor.to("cpu", copy=True) for path, tensor in state["tensors"].items()}
    runner._snapshot_runtime_inventory = state


@torch.inference_mode()
def restore_runtime_tensors(runner) -> None:
    state = getattr(runner, "_snapshot_runtime_inventory", None)
    if state is None:
        raise RuntimeError("Missing runtime tensor inventory; recreate the container snapshot")
    destinations = validate_tensor_inventory(_runtime_tensors(runner), state)
    for path, tensor in destinations.items():
        tensor.copy_(state["tensors"][path])
