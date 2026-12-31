from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.context_parallel.dsa_cp import AscendDSAPCPImpl, AscendDSAPCPMetadataBuilder
from vllm_ascend.attention.dsa_v1 import AscendDSAMetadataBuilder
from vllm_ascend.attention.sfa_v1 import SMLA_DEFAULT_SINK_VALUE, AscendSFAImpl, AscendSFAMetadataBuilder
from vllm_ascend.container_snapshot.model_runner_lifecycle.restore import _reset_metadata_builders
from vllm_ascend.container_snapshot.model_runner_lifecycle.runtime_inventory import metadata_builders


def test_smla_sinks_restored_in_place():
    builder = AscendSFAMetadataBuilder.__new__(AscendSFAMetadataBuilder)
    state = SimpleNamespace(
        use_smla=True,
        block_table_buffer=torch.ones(2),
        metadata_buffer=torch.ones(2),
        length_buffer=torch.ones(2),
        sinks=torch.zeros(4),
    )
    builder.nope_states = {0: state, 1: SimpleNamespace(use_smla=False, block_table_buffer=torch.ones(2))}
    address = state.sinks.data_ptr()
    for _ in range(2):
        state.sinks.zero_()
        builder.reset_inference_state()
        torch.testing.assert_close(state.sinks, torch.full((4,), SMLA_DEFAULT_SINK_VALUE))
        assert state.sinks.data_ptr() == address


def test_pcp_builder_restores_local_and_global_metadata():
    builder = AscendDSAPCPMetadataBuilder.__new__(AscendDSAPCPMetadataBuilder)
    builder._global_metadata_builder = SimpleNamespace(reset_inference_state=Mock())
    group = SimpleNamespace(metadata_builders=[builder, builder])
    runner = SimpleNamespace(attn_groups=[[group]], speculator=None, model_state=None)
    with patch.object(AscendDSAMetadataBuilder, "reset_inference_state") as local:
        _reset_metadata_builders(list(metadata_builders(runner)))
    local.assert_called_once_with()
    builder._global_metadata_builder.reset_inference_state.assert_called_once_with()


@pytest.mark.parametrize("impl_cls", [AscendDSAPCPImpl, AscendSFAImpl])
def test_parallel_projection_rebinds_groups(impl_cls):
    impl = impl_cls.__new__(impl_cls)
    impl._parallel_o_proj = Mock()
    if impl_cls is AscendSFAImpl:
        impl.topk_indices_buffer = None
        impl.preprocess_type = None
    with (
        patch(f"{impl_cls.__module__}.get_pcp_group") as pcp,
        patch(f"{impl_cls.__module__}.get_tp_group") as tp,
    ):
        impl.rebind_parallel_groups()
    impl._parallel_o_proj.bind_parallel_groups.assert_called_once_with(group=pcp.return_value, tp_group=tp.return_value)
    impl._parallel_o_proj.reset_inference_state.assert_not_called()
    impl.reset_inference_state()
    impl._parallel_o_proj.reset_inference_state.assert_called_once_with()
