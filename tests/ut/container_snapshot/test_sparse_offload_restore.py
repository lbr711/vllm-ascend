# SPDX-License-Identifier: Apache-2.0
"""Sparse KV lifecycle with a CPU stand-in for the MemFabric pool."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.container_snapshot.test_baseline_restore import HOOK, load_nodes

MANAGER = "distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py"


@pytest.mark.parametrize("rank", [0, 1])
@torch.inference_mode()
def test_shared_pool_rebinds_before_capture(rank):
    events = []
    ns = {
        "Base": object,
        "torch": torch,
        "offload": SimpleNamespace(uninitialize=lambda: events.append("release")),
        "empty_aligned_int8_cpu_tensors": lambda sizes: [torch.empty(n, dtype=torch.int8) for n in sizes],
    }
    load_nodes(MANAGER, ["SparseKVOffloadManager"], ns, {HOOK, "_bind_copy_sfa_bases"})
    manager = ns["SparseKVOffloadManager"]()
    manager.tp_rank = rank
    manager.max_num_reqs = 2
    manager.use_fused_copy_sfa = True
    manager.use_fused_overlap = False
    manager.offload_layer_names = ["layer"]
    manager._initialize_host_pool = lambda: events.append("init")
    k, v = (torch.ones(2, width, dtype=torch.bfloat16) for width in (4, 2))
    manager.k_caches_cpu, manager.v_caches_cpu = [k], [v]
    manager.topk_buffers_k, manager.topk_buffers_v = [torch.ones_like(k)], [torch.ones_like(v)]
    layer = SimpleNamespace(impl=Mock())
    manager.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"layer": layer}))

    def bind():
        events.append("bind")
        if rank:
            manager.k_caches_cpu, manager.v_caches_cpu = [torch.empty_like(k)], [torch.empty_like(v)]
        manager._bind_copy_sfa_bases()

    manager._bind_offload_buffers = bind
    for iteration in (1, 2):
        group = SimpleNamespace(barrier=lambda: events.append("barrier"))
        ns["get_tp_group"] = Mock(return_value=group)
        old = [t.detach() for t in (manager.k_caches_cpu[0], manager.v_caches_cpu[0])]
        manager.reset_runtime_state_after_snapshot_restore()
        assert manager.tp_group is group
        assert events == ["barrier", "release", "barrier", "init", "bind"]
        events.clear()
        if not rank:
            assert manager.k_caches_cpu[0] is k and manager.v_caches_cpu[0] is v
        current = [manager.k_caches_cpu[0], manager.v_caches_cpu[0]]
        assert [t.shape for t in current] == [(2, 4), (2, 2)]
        assert manager.copy_sfa_host_bases[0].flatten().tolist() == [t.data_ptr() for t in current]
        assert all(t.data_ptr() != prev.data_ptr() for t, prev in zip(current, old))
        assert layer.impl.bind_copy_sfa_kv_cache.call_count == iteration
        layer.impl.bind_copy_sfa_kv_cache.assert_called_with(manager, "layer")


@torch.inference_mode()
def test_warmed_selection_tables_rebind_membership_and_reset_owners():
    ns = {"Base": type("Base", (), {HOOK: lambda self: None}), "torch": torch}
    load_nodes("attention/sfa_kv_offload.py", ["AscendSFAKVOffloadImpl"], ns, {HOOK})
    impl = ns["AscendSFAKVOffloadImpl"]()
    impl.use_fused_copy_sfa = False
    impl._fused_overlap_selection_capacity = (2, 1, 1, 3)
    table = impl.selection_kv_block_table = torch.zeros(2, 3, dtype=torch.int32)
    impl.selection_kv_block_status = torch.zeros(2)
    impl.fused_overlap_last_req_ids = torch.ones(2)
    for _ in range(2):
        membership = torch.empty(2, 4)
        ns["get_sparse_kv_offload_manager"] = Mock(
            return_value=SimpleNamespace(fused_overlap_membership_map=membership)
        )
        impl.reset_runtime_state_after_snapshot_restore()
        assert impl.selection_membership_map is membership
        assert impl.selection_kv_block_table is table
        assert table.flatten().tolist() == list(range(6))
        assert (impl.selection_kv_block_status == -1).all() and (impl.fused_overlap_last_req_ids == -1).all()
