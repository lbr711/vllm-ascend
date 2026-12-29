import torch

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolMetadataBuilder, Glm5NextKPoolIndexerBackend
from vllm_ascend.container_snapshot.model_runner_lifecycle.module_lifecycle import dump_state_dict, restore_state_dict
from vllm_ascend.container_snapshot.model_runner_lifecycle.tensor_inventory import capture_tensor_inventory


def test_kpool_builder_discards_per_step_metadata_before_recapture():
    builder = AscendIndexerKPoolMetadataBuilder.__new__(AscendIndexerKPoolMetadataBuilder)
    builder._metadata_buffers = {123: (torch.ones(4),)}
    builder._write_metadata_buffers = {123: torch.ones(4)}
    builder._captured_state_tables = {(1, 2, 3): torch.ones(4)}
    builder._state_table_scratch = {1: torch.ones(4)}
    builder._state_table_shapes = {1: (2, 2)}
    builder.reset_runtime_state_after_snapshot_restore()
    builder.reset_runtime_state_after_snapshot_restore()
    assert builder._metadata_buffers == {}
    assert builder._write_metadata_buffers == {}
    assert builder._captured_state_tables == {}
    assert builder._state_table_scratch == {}
    assert builder._state_table_shapes == {}


def test_kpool_indexer_restores_derived_weights_in_place(tmp_path):
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    torch.nn.Module.__init__(backend)
    backend.head_dim = 2
    backend.wk_weights_proj = torch.nn.Linear(3, 4, bias=False)
    backend._head_weight_f32 = None
    backend.process_weights_after_loading()
    capture_tensor_inventory(backend)
    weight = backend._head_weight_f32
    original = weight.clone()
    path = str(tmp_path / "kpool.pth")
    dump_state_dict(backend, path)
    for _ in range(2):
        weight.zero_()
        restore_state_dict(backend, path, "kpool")
        assert backend._head_weight_f32 is weight
        torch.testing.assert_close(weight, original)


def test_kpool_indexer_clears_topk_buffer_after_restore():
    backend = Glm5NextKPoolIndexerBackend.__new__(Glm5NextKPoolIndexerBackend)
    backend.topk_indices_buffer = torch.zeros((2, 4), dtype=torch.int32)

    backend.reset_runtime_state_after_snapshot_restore()

    assert torch.all(backend.topk_indices_buffer == -1)
