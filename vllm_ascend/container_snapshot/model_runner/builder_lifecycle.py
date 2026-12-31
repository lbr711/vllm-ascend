# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Enumerate attention builders and restore per-builder and shared state."""

import torch

from vllm_ascend.container_snapshot import protocols


def attention_owners(runner):
    yield "target", runner
    if runner.speculator is not None:
        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

        if isinstance(runner.speculator, DraftModelSpeculator):
            yield "draft", runner.speculator


def attention_groups(owner):
    for groups in owner.attn_groups:
        yield from groups


def metadata_builders(runner):
    """Both inventory and runtime reset must visit the same builders."""
    for _, owner in attention_owners(runner):
        for group in attention_groups(owner):
            for builder in group.metadata_builders:
                yield builder
                yield from getattr(builder, "snapshot_metadata_builders", ())
        yield from getattr(owner.model_state, "snapshot_metadata_builders", ())


@torch.inference_mode()
def restore_metadata_builders(runner) -> None:
    """Refresh each builder or mask once, then reconnect target-only buffers."""
    builders = list(metadata_builders(runner))
    builders_and_masks = builders + [
        builder.attn_mask_builder for builder in builders if hasattr(builder, "attn_mask_builder")
    ]
    seen_ids: set[int] = set()
    for builder_or_mask in builders_and_masks:
        if id(builder_or_mask) in seen_ids:
            continue
        seen_ids.add(id(builder_or_mask))
        if isinstance(builder_or_mask, protocols.SupportsInferenceStateReset):
            builder_or_mask.reset_inference_state()
        if isinstance(builder_or_mask, protocols.SupportsConstantRefresh):
            builder_or_mask.refresh_constants()

    if runner.pcp_manager is not None:
        from vllm_ascend.worker.v2.utils import prepare_v41_source_rope

        # Per-builder refresh splits shared SWA buffers. Reuse the target's
        # cold-start grouping before graph capture fixes their addresses.
        prepare_v41_source_rope(runner)
