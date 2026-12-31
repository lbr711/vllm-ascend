# SPDX-License-Identifier: Apache-2.0
"""Host pointer tables are process-local, even when checkpoint storage is shared."""

import ctypes
from collections.abc import Iterable, Iterator
from types import SimpleNamespace

import pytest
import torch

from tests.ut.container_snapshot.test_baseline_restore import HOOK, load_nodes
from vllm_ascend.container_snapshot.model_runner_lifecycle.tensor_inventory import (
    capture_tensor_inventory,
    inventory_tensors,
)


@pytest.fixture(scope="module")
def hooks():
    ns = {
        "Base": torch.nn.Module,
        "nn": torch.nn,
        "torch": torch,
        "Iterable": Iterable,
        "Iterator": Iterator,
        "ctypes": ctypes,
        "CHUNK_ROWS": 2,
        "SharedUvaBuffer": type("SharedUvaBuffer", (), {}),
    }
    load_nodes(
        "container_snapshot/model_runner_lifecycle/module_lifecycle.py",
        ["_iter_modules_and_impls", "reset_modules_runtime_state"],
        ns,
    )
    load_nodes("models/deepseek_v41/engram/npu.py", ["restore_host_uva_tables"], ns)
    for path, cls in (
        ("deepseek_v41/engram/embedding", "AscendParallelEngramEmbedding"),
        ("deepseek_v41/model", "DeepseekV41Model"),
        ("qwen4_exp/ple_embedding", "AscendPLEHostEmbedding"),
        ("qwen4_exp/model", "AscendQwen4ExpModel"),
    ):
        load_nodes(f"models/{path}.py", [cls], ns, methods=[HOOK, "snapshot_pointer_tensors"])
    return ns


def _embedding(hooks):
    module = hooks["AscendParallelEngramEmbedding"]()
    module._remote_reader = module._shared_pool_client = None
    module.local_vmm = False
    module._codes_uva = module._scales_uva = None
    module._shared_group = None
    return module


@pytest.mark.parametrize("ple", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_host_table_address_rebuilt_in_place(hooks, monkeypatch, ple, shared):
    group = SimpleNamespace(ranks=[0, 1]) if shared else None
    monkeypatch.setitem(hooks, "get_engram_dp_group", lambda: group)
    layer = hooks["AscendPLEHostEmbedding"]() if ple else _embedding(hooks)
    layer._shared_group = SimpleNamespace(ranks=[0, 1]) if shared else None
    layer.weight = torch.nn.Parameter(torch.zeros(3, 4), requires_grad=False)
    table = hooks["SharedUvaBuffer"]() if shared else SimpleNamespace()
    table.tensor = layer.weight.detach()
    table.pointer = ctypes.c_void_p(table.tensor.data_ptr())
    table.row_bytes = 16
    with torch.inference_mode():
        table.ptrs = torch.zeros(2, dtype=torch.int64)
    name = "_host_table" if ple else "_codes_uva"
    setattr(layer, name, table)
    layer.register_buffer(name + "_ptrs", table.ptrs, persistent=False)
    layer.alias = [table.ptrs]
    layer.register_buffer("constant", torch.ones(1), persistent=False)
    pointer = table.ptrs.data_ptr()

    def query(host, output, flags):
        assert host.value == layer.weight.data_ptr() and flags == 0
        output._obj.value = device_base
        return 0

    table.lib = SimpleNamespace(aclrtHostGetDevicePointer=query)
    capture_tensor_inventory(layer)
    assert list(inventory_tensors(layer).values()) == [layer.constant]
    for device_base in (4096, 8192):
        hooks["reset_modules_runtime_state"]((layer,))
        assert table.ptrs.tolist() == [device_base, device_base + 32]
        assert table.ptrs is layer.alias[0] is getattr(layer, name + "_ptrs")
        assert table.ptrs.data_ptr() == pointer
        if shared:
            assert layer._shared_group is table.group is group
    table.lib.aclrtHostGetDevicePointer = lambda *_: 1
    with pytest.raises(RuntimeError, match="aclrtHostGetDevicePointer"):
        hooks["reset_modules_runtime_state"]((layer,))


def test_ple_refreshes_etp_for_local_embedding_layers(hooks, monkeypatch):
    etp = object()
    monkeypatch.setitem(hooks, "get_etp_group", lambda: etp)
    model = hooks["AscendQwen4ExpModel"]()
    host = hooks["AscendPLEHostEmbedding"]()
    device = SimpleNamespace(parallel_group=object())
    model.layers = [
        None,
        SimpleNamespace(ple=None),
        SimpleNamespace(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=host))),
        SimpleNamespace(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=device))),
        None,
    ]
    model.start_layer, model.end_layer = 1, 4
    hooks["reset_modules_runtime_state"]((model,))
    assert host.parallel_group is device.parallel_group is etp


@pytest.mark.parametrize(
    ("field", "backend"), [("_remote_reader", "HIXL"), ("_shared_pool_client", "MemFabric"), ("local_vmm", "VMM")]
)
def test_unrecoverable_engram_backings_rejected_before_snapshot(hooks, field, backend):
    layer = _embedding(hooks)
    capture_tensor_inventory(layer)  # The default device-backed path remains supported.
    setattr(layer, field, True)
    with pytest.raises(ValueError, match=backend):
        capture_tensor_inventory(layer)


def test_restore_engram_recapture_inputs_and_events(hooks):
    model = hooks["DeepseekV41Model"]()
    model.has_engram = True
    model._engram_graph_events = {3: object()}
    model._engram_prepare_stream = model._engram_capture_stream = model._engram_capture_events = object()
    values = torch.ones(3, 4)
    mask = torch.ones(3, dtype=torch.bool)
    model._engram_input_buffers = ({0: values}, mask)
    hooks["reset_modules_runtime_state"]((model,))
    assert not model._engram_graph_events
    assert model._engram_prepare_stream is model._engram_capture_stream is model._engram_capture_events is None
    assert not values.any() and not mask.any()
