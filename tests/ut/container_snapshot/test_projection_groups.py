# SPDX-License-Identifier: Apache-2.0
"""Exercise restore against replaced process groups without importing NPU backends."""

from collections.abc import Iterable, Iterator
from functools import cache, lru_cache
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tests.ut.container_snapshot.test_baseline_restore import load_nodes


@pytest.mark.parametrize("qkv,gate", [(True, True), (False, True), (True, False), (False, False)])
def test_kda_projection_groups(qkv, gate):
    ns = {
        "Base": torch.nn.Module,
        "Iterable": Iterable,
        "Iterator": Iterator,
        "torch": torch,
        "nn": torch.nn,
        "get_qkv_iproj_tp_group": lambda: tp,
        "get_gproj_tp_group": lambda: tp,
        "get_pcp_group": lambda: pcp,
    }
    load_nodes("models/glm5next/kda.py", ["Glm5NextLinearAttention"], ns, {"rebind_parallel_groups"})
    load_nodes("ops/kimi_kda.py", ["AscendKimiK3DeltaAttention"], ns, {"rebind_parallel_groups"})
    load_nodes(
        "container_snapshot/model_runner_lifecycle/module_lifecycle.py",
        ["_iter_modules_and_impls", "reset_modules_runtime_state"],
        ns,
    )
    glm = ns["Glm5NextLinearAttention"]()
    glm.projection_tp = SimpleNamespace(group=object()) if qkv else None
    glm.in_proj_qkvbfg_a = SimpleNamespace()
    kimi = ns["AscendKimiK3DeltaAttention"]()
    kimi.pcp_group = None
    kimi.qkv_layout = SimpleNamespace(group=object() if qkv else None) if qkv or gate else None
    if qkv or gate:
        kimi.gate_layout = SimpleNamespace(group=object() if gate else None)
    kimi.in_proj_qkvgfab = SimpleNamespace()
    kimi.b_proj = SimpleNamespace()
    kimi.g_proj = SimpleNamespace()
    for _ in range(2):
        tp, pcp = object(), object()
        assert ns["reset_modules_runtime_state"]((glm, kimi, glm)) == 2
        assert glm.pcp_group is pcp
        assert kimi.pcp_group is None
        if qkv:
            assert glm.projection_tp.group is glm.in_proj_qkvbfg_a.tp_group is tp
            assert kimi.qkv_layout.group is kimi.b_proj.tp_group is kimi.in_proj_qkvgfab.tp_group is tp
        elif gate:
            assert kimi.qkv_layout.group is None
        if gate:
            assert kimi.gate_layout.group is kimi.g_proj.tp_group is tp
        elif qkv:
            assert kimi.gate_layout.group is None


def test_dsa_gate_closure_and_shared_expert_rebind():
    ns = {
        "Base": object,
        "HeadParallelColumnLinear": torch.nn.Linear,
        "get_gproj_tp_group": lambda: group,
        "get_shared_expert_tp_group": lambda: group,
        "_make_dsa_gate_projection": lambda proj, tp, heads, dim: lambda: (tp, heads, dim),
    }
    load_nodes("models/kimi_k3/kimi_k3.py", ["AscendKimiDSAAttention"], ns, {"rebind_parallel_groups"})
    load_nodes("ops/fused_moe/shared_experts.py", ["AscendSharedExperts"], ns, {"rebind_parallel_groups"})
    dsa = ns["AscendKimiDSAAttention"]()
    dsa.impl = SimpleNamespace()
    dsa.num_heads, dsa.v_head_dim = 8, 128
    shared = ns["AscendSharedExperts"]()
    shared.finegrained_tp_group = None
    dsa.rebind_parallel_groups()
    shared.rebind_parallel_groups()
    assert not hasattr(dsa.impl, "begin_gate")
    assert shared.finegrained_tp_group is None
    dsa.g_proj = torch.nn.Linear(2, 2)
    shared.finegrained_tp_group = object()
    for _ in range(2):
        group = object()
        dsa.rebind_parallel_groups()
        shared.rebind_parallel_groups()
        assert dsa.g_proj.tp_group is shared.finegrained_tp_group is group
        assert dsa.impl.begin_gate() == (group, 8, 128)


def test_snapshot_mmrs_graph_uses_live_tp_group():
    calls = []

    class Group:
        world_size = 2
        rank_in_group = 0

        def __init__(self, name):
            self.device_group = SimpleNamespace(_get_backend=lambda device: self)
            self.get_hccl_comm_name = Mock(return_value=name)

    def fused(x, weight, hcom, size, **kwargs):
        calls.append((hcom, kwargs))
        return (x @ weight)[: x.size(0) // size]

    ns = {
        "torch": SimpleNamespace(Tensor=torch.Tensor, device=lambda name: name),
        "cache": cache,
        "lru_cache": lru_cache,
        "direct_register_custom_op": Mock(),
        "get_tp_group": lambda: group,
        "DeviceOperator": SimpleNamespace(npu_mm_reduce_scatter_base=fused),
        "torch_npu": SimpleNamespace(
            npu_quant_mm_reduce_scatter=lambda *args, **kwargs: (fused(*args, **kwargs), None)
        ),
    }
    load_nodes(
        "ops/snapshot_mmrs.py",
        ["_tp_hcom", "refresh_mmrs_tp_group", "_mmrs", "_mmrs_fake", "prepare_snapshot_mmrs"],
        ns,
    )
    group = Group("original")
    ns["refresh_mmrs_tp_group"]()
    group.get_hccl_comm_name.assert_not_called()
    for _ in range(2):
        ns["prepare_snapshot_mmrs"]()
    ns["direct_register_custom_op"].assert_called_once()
    registration = ns["direct_register_custom_op"].call_args.kwargs
    op = torch.library.custom_op("snapshot_test::mmrs", registration["op_func"], mutates_args=())
    op.register_fake(registration["fake_impl"])
    ns["torch"].ops = SimpleNamespace(vllm=SimpleNamespace(ascend_snapshot_mmrs=torch.ops.snapshot_test.mmrs))
    ns["Base"] = object
    load_nodes("compilation/passes/mm_reduce_scatter_fusion_pass.py", ["_MatmulReduceScatterPattern"], ns, {"_mmrs"})
    pattern = ns["_MatmulReduceScatterPattern"]()
    pattern.tp_size = 2
    x, weight = torch.randn(8, 4), torch.randn(3, 4)
    pattern.vllm_config = SimpleNamespace(snapshot_config=None)
    pattern.hcom_name = "ordinary"
    pattern._mmrs(x, weight)
    assert calls == [("ordinary", {"reduce_op": "sum"})]
    pattern.vllm_config.snapshot_config = object()
    graph = make_fx(lambda x, w: pattern._mmrs(x, w), tracing_mode="fake")(x, weight)
    assert "original" not in graph.code
    for name in ("first", "second"):
        group = Group(name)
        ns["refresh_mmrs_tp_group"]()
        group.get_hccl_comm_name.assert_called_once_with(0)
        torch.testing.assert_close(graph(x, weight), (x @ weight.t())[:4])
        op(x, weight.t(), 2, True)
        assert calls[-2:] == [(name, {"reduce_op": "sum"}), (name, {"reduce_op": "sum", "comm_mode": "ai_cpu"})]
        group.get_hccl_comm_name.assert_called_once_with(0)
    with pytest.raises(RuntimeError, match="MMRS TP size changed"):
        op(x, weight.t(), 4, False)


@pytest.mark.parametrize("kimi", [True, False])
def test_layer_mmrs_passes_padded_input_without_static_hcom(kimi):
    mmrs = Mock(return_value=object())
    ns = {
        "Base": object,
        "torch": SimpleNamespace(
            Tensor=torch.Tensor,
            nn=torch.nn,
            ops=SimpleNamespace(vllm=SimpleNamespace(ascend_snapshot_mmrs=SimpleNamespace(default=mmrs))),
        ),
        "F": torch.nn.functional,
        "logger": SimpleNamespace(info_once=lambda _: None),
    }
    x, weight = torch.randn(7, 4), torch.randn(3, 4)
    op = SimpleNamespace(
        layer=SimpleNamespace(weight=weight),
        tp_size=2,
        world_size=2,
        snapshot_enabled=True,
        quant_method=object(),
        get_input_parallel=lambda x: x,
        _can_fuse=lambda x, weight: True,
    )
    if kimi:
        load_nodes("ops/linear_op.py", ["KimiOProjMMReduceScatterOp"], ns, {"apply_impl"})
        result, bias = ns["KimiOProjMMReduceScatterOp"].apply_impl(op, x)
        assert bias is None
    else:
        load_nodes("ops/mmrs.py", ["SequenceParallelMMReduceScatterOp"], ns, {"_run_fused"})
        result = ns["SequenceParallelMMReduceScatterOp"]._run_fused(op, x)
    assert result is mmrs.return_value
    padded, matrix, size, variant = mmrs.call_args.args
    torch.testing.assert_close(padded, torch.nn.functional.pad(x, (0, 0, 0, 1)))
    torch.testing.assert_close(matrix, weight.t())
    assert size == 2 and variant is kimi
