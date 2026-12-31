# SPDX-License-Identifier: Apache-2.0
"""Host pointer tables are process-local, even when checkpoint storage is shared."""

import ctypes
import sys
from collections.abc import Iterable, Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.container_snapshot.test_baseline_restore import load_nodes
from tests.ut.container_snapshot.test_tensor_inventory import checkpoint_namespace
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
        "_HOST_OFFLOAD_PARAMS": (("weight", "_codes_uva"), ("weight_scale_inv", "_scales_uva")),
    }
    load_nodes(
        "container_snapshot/model_runner_lifecycle/module_lifecycle.py",
        ["_iter_modules_and_impls", "reset_modules_runtime_state"],
        ns,
    )
    load_nodes("models/deepseek_v41/engram/npu.py", ["rebind_uva_group", "refresh_host_uva_pointers"], ns)
    for path, cls in (
        ("deepseek_v41/engram/embedding", "AscendParallelEngramEmbedding"),
        ("deepseek_v41/model", "DeepseekV41Model"),
        ("qwen4_exp/ple_embedding", "AscendPLEHostEmbedding"),
        ("qwen4_exp/model", "AscendQwen4ExpModel"),
    ):
        load_nodes(
            f"models/{path}.py",
            [cls],
            ns,
            methods=[
                "rebind_parallel_groups",
                "refresh_device_pointers",
                "reset_inference_state",
                "snapshot_pointer_tensors",
                "snapshot_shared_engram_parameters",
            ],
        )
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
    group = SimpleNamespace(ranks=[0, 1], rank_in_group=0) if shared else None
    monkeypatch.setitem(hooks, "get_engram_dp_group", lambda: group)
    layer = hooks["AscendPLEHostEmbedding"]() if ple else _embedding(hooks)
    layer._shared_group = SimpleNamespace(ranks=[0, 1], rank_in_group=0) if shared else None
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

    table.lib = SimpleNamespace(aclrtHostGetDevicePointer=Mock(side_effect=query))
    layer.rebind_parallel_groups()
    table.lib.aclrtHostGetDevicePointer.assert_not_called()
    if shared:
        assert layer._shared_group is table.group is group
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


def test_uva_group_change_stops_before_pointer_refresh(hooks, monkeypatch):
    layer = _embedding(hooks)
    layer._shared_group = SimpleNamespace(ranks=[0, 1])
    monkeypatch.setitem(hooks, "get_engram_dp_group", lambda: SimpleNamespace(ranks=[0, 2]))
    layer.refresh_device_pointers = Mock()
    with pytest.raises(RuntimeError, match="Engram sharing group changed"):
        hooks["reset_modules_runtime_state"]((layer,))
    layer.refresh_device_pointers.assert_not_called()


def _shared_model(hooks, group, weight, scale=None):
    model = torch.nn.Module()
    model.private = torch.nn.Parameter(torch.tensor([float(group.rank_in_group)]), requires_grad=False)
    layer = model.embed = _embedding(hooks)
    layer._shared_group = group
    for name, attr, value in (("weight", "_codes_uva", weight), ("weight_scale_inv", "_scales_uva", scale)):
        if value is not None:
            table = hooks["SharedUvaBuffer"]()
            table.tensor = value
            table.ptrs = torch.ones(1, dtype=torch.int64)
            setattr(layer, attr, table)
            setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    capture_tensor_inventory(model)
    return model


@pytest.mark.parametrize("ranks", [[0, 1], [8, 9], [5, 7]])
@pytest.mark.parametrize("quantized", [False, True])
def test_one_engram_writer_per_local_group(hooks, monkeypatch, tmp_path, ranks, quantized):
    dispatch, copies = checkpoint_namespace(monkeypatch)
    weight = torch.ones(4, 4, dtype=torch.int8 if quantized else torch.bfloat16)
    scale = torch.ones(4, 1) if quantized else None
    models = []
    gather = Mock()
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    for index, rank in enumerate(ranks):
        old = SimpleNamespace(ranks=ranks, rank_in_group=index)
        model = _shared_model(hooks, old, weight, scale)
        path = str(tmp_path / f"{rank}.pth")
        dispatch["dump_state_dict"](model, path)
        saved = torch.load(path, weights_only=True)
        assert set(saved["state_dict"]) == (set(model.state_dict()) if index == 0 else {"private"})
        assert not saved["inventory"]["tensors"]
        assert "embed.weight" in model.state_dict()
        models.append((model, path))
    for _ in range(2):
        copies.clear()
        weight.zero_()
        if quantized:
            scale.zero_()
        for index, (model, path) in enumerate(models):
            new = SimpleNamespace(ranks=ranks, rank_in_group=index, world_size=len(ranks), cpu_group=object())
            monkeypatch.setitem(
                sys.modules, "vllm.distributed", SimpleNamespace(get_engram_dp_group=Mock(return_value=new))
            )
            model.private.fill_(-1)
            dispatch["restore_state_dict"](model, path, "model")
            assert model.private.item() == index
            assert model.embed.weight.data_ptr() == weight.data_ptr()
            assert gather.call_args.kwargs["group"] is new.cpu_group
        assert weight.eq(1).all() and copies.count(weight.data_ptr()) == 1
        if quantized:
            assert scale.eq(1).all() and copies.count(scale.data_ptr()) == 1


def test_engram_checkpoint_reuse_and_restore_errors(hooks, monkeypatch, tmp_path):
    dispatch, copies = checkpoint_namespace(monkeypatch)
    weight = torch.ones(4, 4)
    group = SimpleNamespace(ranks=[8, 9], rank_in_group=1, world_size=2, cpu_group=object())
    peer = _shared_model(hooks, group, weight)
    path = str(tmp_path / "peer.pth")
    dispatch["dump_state_dict"](peer, path)
    dispatch["dump_state_dict"](peer, path)
    owner = _shared_model(hooks, SimpleNamespace(ranks=[9, 10], rank_in_group=0), weight)
    with pytest.raises(ValueError, match="ownership changed"):
        dispatch["dump_state_dict"](owner, path)

    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_engram_dp_group=lambda: group))
    gather = Mock()
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="sharing group changed"):
        dispatch["restore_state_dict"](owner, path, "model")
    gather.assert_not_called()

    # Old peer checkpoints contain a full table. They must not overwrite the leader's result.
    saved = torch.load(path, weights_only=True)
    del saved["omitted_shared_parameters"]
    saved["state_dict"]["embed.weight"] = torch.zeros_like(weight)
    torch.save(saved, path)
    dispatch["dump_state_dict"](peer, path)
    dispatch["restore_state_dict"](peer, path, "model")
    assert weight.eq(1).all() and weight.data_ptr() not in copies

    def owner_failed(errors, error, group):
        errors[0] = "owner failed"

    gather.side_effect = owner_failed
    with pytest.raises(RuntimeError, match="owner failed"):
        dispatch["restore_state_dict"](peer, path, "model")
    gather.side_effect = None
    with pytest.raises(FileNotFoundError):
        dispatch["restore_state_dict"](peer, path + ".missing", "model")
    assert "FileNotFoundError" in gather.call_args.args[1]


def test_engram_checkpoint_rejects_incomplete_owner_and_detached_alias(hooks, monkeypatch, tmp_path):
    dispatch, _ = checkpoint_namespace(monkeypatch)
    weight = torch.ones(4, 4)
    group = SimpleNamespace(ranks=[8, 9], rank_in_group=0, world_size=2, cpu_group=object())
    model = _shared_model(hooks, group, weight, torch.ones(4, 1))
    path = str(tmp_path / "owner.pth")
    dispatch["dump_state_dict"](model, path)
    saved = torch.load(path, weights_only=True)
    del saved["state_dict"]["embed.weight_scale_inv"]
    torch.save(saved, path)
    with pytest.raises(ValueError, match="embed.weight_scale_inv"):
        dispatch["dump_state_dict"](model, path)
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(get_engram_dp_group=lambda: group))
    monkeypatch.setattr(torch.distributed, "all_gather_object", Mock())
    weight.zero_()
    with pytest.raises(ValueError, match="embed.weight_scale_inv"):
        dispatch["restore_state_dict"](model, path, "model")
    assert not weight.any()
    model.embed.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="no longer aliases"):
        capture_tensor_inventory(model)


def test_engram_peer_omits_tied_names_but_not_private_parameters(hooks, monkeypatch, tmp_path):
    dispatch, _ = checkpoint_namespace(monkeypatch)
    group = SimpleNamespace(ranks=[8, 9], rank_in_group=1)
    peer = _shared_model(hooks, group, torch.ones(4, 4))
    peer.tied = peer.embed.weight
    private = peer.local = _embedding(hooks)
    private._codes_uva = SimpleNamespace(ptrs=torch.ones(1))
    private.weight = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
    capture_tensor_inventory(peer)
    path = str(tmp_path / "peer.pth")
    dispatch["dump_state_dict"](peer, path)
    assert set(torch.load(path, weights_only=True)["state_dict"]) == {"private", "local.weight"}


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
    prepare_stream = model._engram_prepare_stream = object()
    capture_stream = model._engram_capture_stream = object()
    capture_events = model._engram_capture_events = (object(), {0: object()})
    values = torch.ones(3, 4)
    mask = torch.ones(3, dtype=torch.bool)
    model._engram_input_buffers = ({0: values}, mask)
    hooks["reset_modules_runtime_state"]((model,))
    assert not model._engram_graph_events
    assert model._engram_prepare_stream is prepare_stream
    assert model._engram_capture_stream is capture_stream
    assert model._engram_capture_events is capture_events
    assert not values.any() and not mask.any()
