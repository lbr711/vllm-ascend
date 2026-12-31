from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from vllm_ascend.container_snapshot.model_runner import checkpoint, restore
from vllm_ascend.container_snapshot.model_runner.module_lifecycle import (
    reset_modules_runtime_state,
    restore_model_non_checkpoint_state,
)


class _TopKHolder(torch.nn.Module):
    def __init__(self, buffer: torch.Tensor) -> None:
        super().__init__()
        self.topk_indices_buffer = buffer

    def reset_inference_state(self) -> None:
        self.topk_indices_buffer.fill_(-1)


class _BackendSpecificReloadTarget:
    def __init__(self) -> None:
        self.reloaded = False
        self.runtime_reset = False

    def refresh_lazy_tensors(self, *, skip_tensor_ids=frozenset()) -> None:
        self.reloaded = True

    def reset_inference_state(self) -> None:
        self.runtime_reset = True


class _ImplHolder(torch.nn.Module):
    def __init__(self, impl: object) -> None:
        super().__init__()
        self.impl = impl


class _FailingReloadTarget:
    def refresh_lazy_tensors(self, *, skip_tensor_ids=frozenset()) -> None:
        raise RuntimeError("restore failed")


def _make_runner(model, drafter_model):
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8, pipeline_parallel_size=1, prefill_context_parallel_size=1
            ),
            model_config=SimpleNamespace(model="/models/test-model"),
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_config=object()),
        dp_size=2,
        dp_rank=1,
        device=torch.device("cpu"),
        kv_block_zeroer=None,
        get_model=lambda: model,
        get_draft_model=lambda: drafter_model,
    )


def test_dump_model_runner_dumps_target_and_drafter(tmp_path):
    model = torch.nn.Module()
    drafter_model = torch.nn.Module()
    runner = _make_runner(model, drafter_model)

    with (
        patch.object(checkpoint, "get_tp_group") as tp_group,
        patch.object(checkpoint, "dump_state_dict") as dump,
    ):
        tp_group.return_value.rank_in_group = 3
        checkpoint.dump_model_runner(runner, str(tmp_path))

    assert dump.call_count == 2
    assert dump.call_args_list[0].args[0] is model
    assert str(dump.call_args_list[0].args[1]).endswith("model_ckpt.1tp3.pth")
    assert dump.call_args_list[1].args[0] is drafter_model
    assert str(dump.call_args_list[1].args[1]).endswith("model_ckpt_drafter.1tp3.pth")


def test_restore_model_runner_restores_target_and_drafter(tmp_path):
    model = torch.nn.Module()
    drafter_model = torch.nn.Module()
    runner = _make_runner(model, drafter_model)

    with (
        patch.object(checkpoint, "get_tp_group") as tp_group,
        patch.object(restore, "_restore_model_checkpoint") as restore_one,
        patch.object(restore, "_restore_model_runner_runtime_state") as restore_runtime,
    ):
        tp_group.return_value.rank_in_group = 3
        restore.restore_model_runner(runner, str(tmp_path))

    assert restore_one.call_count == 2
    assert restore_one.call_args_list[0].args[0] is model
    assert restore_one.call_args_list[0].args[2] == "model"
    assert restore_one.call_args_list[1].args[0] is drafter_model
    assert restore_one.call_args_list[1].args[2] == "drafter"
    restore_runtime.assert_called_once_with(runner)


def test_restore_model_runner_runtime_state_runs_all_phases(monkeypatch):
    model, draft = torch.nn.Module(), torch.nn.Module()
    runner = _make_runner(model, draft)
    phases = Mock()
    for name in (
        "restore_runtime_tensors",
        "rebind_rotary_caches",
        "reset_moe_padding_cache",
        "restore_runner_state",
        "restore_speculator_state",
        "restore_metadata_builders",
        "rebuild_kvpp",
        "reset_modules_runtime_state",
    ):
        monkeypatch.setattr(restore, name, getattr(phases, name))

    restore._restore_model_runner_runtime_state(runner)

    assert phases.mock_calls == [
        call.restore_runtime_tensors(runner),
        call.rebind_rotary_caches(model),
        call.reset_moe_padding_cache(),
        call.restore_runner_state(runner),
        call.restore_speculator_state(runner),
        call.restore_metadata_builders(runner),
        call.rebuild_kvpp(runner),
        call.reset_modules_runtime_state((model, draft)),
    ]


def test_reset_target_and_drafter_modules():
    shared_topk = torch.full((4, 8), 23, dtype=torch.int32)
    model = _TopKHolder(shared_topk)
    model.child = _TopKHolder(shared_topk)
    backend = _BackendSpecificReloadTarget()
    model.backend = _ImplHolder(backend)
    drafter = _TopKHolder(shared_topk)

    reset_modules_runtime_state((model, drafter))

    assert torch.all(shared_topk == -1)
    assert backend.runtime_reset


def test_reload_derived_weights_uses_backend_specific_hook():
    target = _BackendSpecificReloadTarget()

    restore_model_non_checkpoint_state(_ImplHolder(target))

    assert target.reloaded


def test_module_lifecycle_dispatches_module_before_impl():
    calls = []
    impl = SimpleNamespace(reset_inference_state=lambda: calls.append("impl"))
    module = _ImplHolder(impl)
    module.reset_inference_state = lambda: calls.append("module")

    reset_modules_runtime_state((module,))

    assert calls == ["module", "impl"]


def test_reload_derived_weights_propagates_failure():
    with pytest.raises(RuntimeError, match="restore failed"):
        restore_model_non_checkpoint_state(_ImplHolder(_FailingReloadTarget()))
