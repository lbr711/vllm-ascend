# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadataBuilder
from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder
from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater


def test_gdn_reset_invalidates_graph_and_layout_caches():
    builder = AscendGDNAttentionMetadataBuilder.__new__(AscendGDNAttentionMetadataBuilder)
    builder.supports_update_block_table = True
    builder._decode_layout_key = (1,)
    builder._decode_layout_metadata = object()
    builder._spec_state_view = torch.empty(1)
    builder.mamba_aligned_state_indices = torch.empty(1)
    builder.graph_state_updater = updater = GDNGraphStateUpdater()
    updater._signature = (1,)
    updater._pointers = torch.empty(1)
    updater._buffers = (object(),)

    for _ in range(2):
        builder.reset_runtime_state_after_snapshot_restore()
        assert builder._decode_layout_key is None
        assert builder._decode_layout_metadata is None
        assert builder._spec_state_view is None
        assert builder.mamba_aligned_state_indices is None
        assert builder.graph_state_updater._signature is None
        assert builder.graph_state_updater._pointers is None
        assert builder.graph_state_updater._buffers is None


def test_gdn_recoverssm_reset_does_not_opt_into_aligned_index_precompute():
    builder = AscendGDNRecoverSSMMetadataBuilder.__new__(AscendGDNRecoverSSMMetadataBuilder)
    builder.supports_update_block_table = False
    builder._decode_layout_metadata = object()
    builder._context = object()
    builder._ones = ones = torch.ones(2, dtype=torch.int32)

    builder.reset_runtime_state_after_snapshot_restore()

    assert builder._decode_layout_metadata is None
    assert builder._context is None
    assert not hasattr(builder, "mamba_aligned_state_indices")
    assert not hasattr(builder, "graph_state_updater")
    assert builder._ones is ones


@pytest.mark.parametrize("builder_cls", [Glm5NextRecoverSSMMetadataBuilder, AscendKimiKDARecoverSSMMetadataBuilder])
def test_kda_reset_drops_commit_context_and_index_view(builder_cls):
    builder = builder_cls.__new__(builder_cls)
    builder.recoverssm_context = object()
    builder.mamba_aligned_state_indices = torch.empty(1)
    builder.recoverssm_num_accepted_tokens = ones = torch.ones(2, dtype=torch.int32)

    builder.reset_runtime_state_after_snapshot_restore()

    assert builder.recoverssm_context is None
    assert builder.mamba_aligned_state_indices is None
    assert builder.recoverssm_num_accepted_tokens is ones
