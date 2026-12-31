# SPDX-License-Identifier: Apache-2.0

import os
import sys
import types
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest


@pytest.fixture
def npu_worker_cls():
    torch_npu = sys.modules.setdefault("torch_npu", types.ModuleType("torch_npu"))
    atb_ops = types.ModuleType("torch_npu.op_plugin.atb._atb_ops")
    atb_ops._register_atb_extensions = MagicMock()  # type: ignore[attr-defined]
    op_plugin = types.ModuleType("torch_npu.op_plugin")
    op_plugin.atb = types.SimpleNamespace(_atb_ops=atb_ops)  # type: ignore[attr-defined]
    profiler = types.ModuleType("torch_npu.profiler")
    profiler.dynamic_profile = MagicMock()  # type: ignore[attr-defined]
    sys.modules["torch_npu.op_plugin"] = op_plugin
    sys.modules["torch_npu.op_plugin.atb"] = op_plugin.atb  # type: ignore[assignment]
    sys.modules["torch_npu.op_plugin.atb._atb_ops"] = atb_ops
    sys.modules["torch_npu.profiler"] = profiler
    torch_npu.op_plugin = op_plugin  # type: ignore[attr-defined]
    torch_npu.profiler = profiler  # type: ignore[attr-defined]

    sys.modules.pop("vllm_ascend.worker.worker", None)
    from vllm_ascend.worker.worker import NPUWorker

    return NPUWorker


@pytest.fixture
def worker(npu_worker_cls):
    with patch.object(npu_worker_cls, "__init__", lambda self, **kwargs: None):
        worker = npu_worker_cls()
    worker.rank = 0
    worker.model_runner = MagicMock()
    worker.model_config = SimpleNamespace(enforce_eager=False)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeLayerwiseConnector",
            is_kv_producer=False,
            is_kv_consumer=True,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            data_parallel_size=2,
            nnodes=1,
            data_parallel_master_ip="1.1.1.1",
            _snapshot_data_parallel_port_list=[29502],
        ),
        snapshot_config=SimpleNamespace(defer_kv_pool=False),
    )
    worker.distributed_init_method = "tcp://127.0.0.1:29500"
    return worker


def test_get_acl_rt_lib_uses_cached_instance(monkeypatch):
    from vllm_ascend.container_snapshot import acl_runtime

    cached = MagicMock()
    monkeypatch.setattr(acl_runtime, "_ACL_RT_LIB", cached)

    assert acl_runtime._get_acl_rt_lib() is cached


def test_worker_snapshot_methods_delegate(worker):
    with (
        patch("vllm_ascend.container_snapshot.worker_lifecycle.suspend_worker") as suspend,
        patch("vllm_ascend.container_snapshot.worker_lifecycle.resume_worker") as resume,
        patch("vllm_ascend.container_snapshot.worker_lifecycle.unlock_worker") as unlock,
    ):
        worker.suspend("/tmp/model")
        worker.resume("10.0.0.3", "/tmp/model", "engine-id")
        worker.device_unlock()

    suspend.assert_called_once_with(worker, "/tmp/model")
    resume.assert_called_once_with(worker, "10.0.0.3", "/tmp/model", "engine-id")
    unlock.assert_called_once_with(worker)


def test_snapshot_suspend_runs_npu_snapshot_sequence(worker):
    events = []
    with (
        patch(
            "vllm_ascend.container_snapshot.worker_lifecycle.dump_model_runner",
            side_effect=lambda *_: events.append("dump"),
        ) as dump_model,
        patch(
            "vllm_ascend.container_snapshot.worker_lifecycle.torch.npu.synchronize",
            side_effect=lambda: events.append("synchronize"),
        ) as synchronize,
        patch(
            "vllm_ascend.container_snapshot.worker_lifecycle.capture_runtime_tensors",
            side_effect=lambda _: events.append("capture"),
        ) as capture,
        patch(
            "vllm_ascend.container_snapshot.worker_lifecycle.gc.collect",
            side_effect=lambda: events.append("gc"),
        ) as collect,
        patch(
            "vllm_ascend.container_snapshot.worker_lifecycle.call_aclrt_snapshot_api",
            side_effect=lambda _, api: events.append(api),
        ) as call_aclrt,
    ):
        from vllm_ascend.container_snapshot.worker_lifecycle import suspend_worker

        suspend_worker(worker, "/tmp/model")

    dump_model.assert_called_once_with(worker.model_runner, "/tmp/model")
    synchronize.assert_called_once_with()
    capture.assert_called_once_with(worker.model_runner)
    collect.assert_called_once_with()
    assert call_aclrt.call_args_list == [
        call(worker, "aclrtSnapShotProcessLock"),
        call(worker, "aclrtSnapShotProcessBackup"),
    ]
    assert events == [
        "dump",
        "synchronize",
        "capture",
        "gc",
        "aclrtSnapShotProcessLock",
        "aclrtSnapShotProcessBackup",
    ]


def test_snapshot_suspend_stops_when_npu_synchronize_fails(worker):
    with (
        patch("vllm_ascend.container_snapshot.worker_lifecycle.dump_model_runner"),
        patch(
            "vllm_ascend.container_snapshot.worker_lifecycle.torch.npu.synchronize",
            side_effect=RuntimeError("synchronize failed"),
        ),
        patch("vllm_ascend.container_snapshot.worker_lifecycle.gc.collect") as collect,
        patch("vllm_ascend.container_snapshot.worker_lifecycle.call_aclrt_snapshot_api") as call_aclrt,
        pytest.raises(RuntimeError, match="synchronize failed"),
    ):
        from vllm_ascend.container_snapshot.worker_lifecycle import suspend_worker

        suspend_worker(worker, "/tmp/model")

    collect.assert_not_called()
    call_aclrt.assert_not_called()


def test_snapshot_resume_runs_npu_restore_phases(worker):
    from vllm_ascend.container_snapshot import worker_lifecycle as lifecycle

    phases = MagicMock()
    with (
        patch("vllm_ascend.container_snapshot.distributed.get_ip", return_value="10.0.0.2") as get_ip,
        patch.object(lifecycle, "call_aclrt_snapshot_api", phases.aclrt),
        patch.object(lifecycle, "reset_triton_kernel_caches", phases.reset_kernel_caches),
        patch.object(lifecycle, "update_worker_network", phases.update_network),
        patch.object(lifecycle, "destroy_parallel_groups", phases.destroy_parallel),
        patch.object(lifecycle, "prepare_kv_transfer_for_restore", phases.prepare_kv),
        patch.object(lifecycle, "rebuild_parallel_groups", phases.rebuild_parallel),
        patch.object(lifecycle, "restore_model_runner", phases.restore_model),
        patch.object(lifecycle, "recapture_graph", phases.recapture_graph),
        patch.object(lifecycle, "rebuild_kv_transfer_endpoint", phases.rebuild_kv),
    ):
        lifecycle.resume_worker(worker, "10.0.0.3", "/tmp/model", "engine-id")

    get_ip.assert_called_once_with(force=True)
    assert phases.mock_calls == [
        call.aclrt(worker, "aclrtSnapShotProcessRestore"),
        call.aclrt(worker, "aclrtSnapShotProcessUnlock"),
        call.reset_kernel_caches(),
        call.update_network(worker, "10.0.0.2", "10.0.0.3"),
        call.destroy_parallel(worker),
        call.prepare_kv(worker),
        call.rebuild_parallel(worker),
        call.restore_model(worker.model_runner, "/tmp/model"),
        call.recapture_graph(worker),
        call.rebuild_kv(worker, "10.0.0.2", "engine-id"),
    ]


@pytest.mark.parametrize("cache_field", ["cache", "device_caches"])
def test_reset_triton_kernel_caches(cache_field):
    from vllm_ascend.container_snapshot.compilation import reset_triton_kernel_caches

    class FakeJITFunction:
        def __init__(self):
            setattr(self, cache_field, defaultdict(dict, {0: {"compiled": object()}}))

    class FakeAutotuner:
        def __init__(self):
            self.cache = MagicMock()
            self.fn = FakeJITFunction()

    class FakeHeuristics:
        def __init__(self):
            self.fn = FakeJITFunction()

    kernel = FakeJITFunction()
    tuned_kernel = FakeAutotuner()
    heuristic_kernel = FakeHeuristics()
    nested_kernel = FakeHeuristics()
    nested_kernel.fn = FakeAutotuner()
    upstream_module = types.ModuleType("vllm.test_snapshot_kernels")
    upstream_module.kernel = nested_kernel
    module = types.ModuleType("vllm_ascend.test_snapshot_kernels")
    module.kernel = kernel
    module.kernel_alias = kernel
    module.tuned_kernel = tuned_kernel
    module.heuristic_kernel = heuristic_kernel
    triton_runtime = types.ModuleType("triton.runtime")
    triton_runtime.JITFunction = FakeJITFunction
    triton_runtime.Autotuner = FakeAutotuner
    triton_runtime.Heuristics = FakeHeuristics
    jit_kernels = [kernel, tuned_kernel.fn, heuristic_kernel.fn, nested_kernel.fn.fn]
    caches = [getattr(item, cache_field) for item in jit_kernels]

    with patch.dict(
        sys.modules,
        {"triton.runtime": triton_runtime, module.__name__: module, upstream_module.__name__: upstream_module},
    ):
        reset_triton_kernel_caches()
        reset_triton_kernel_caches()

    for item, cache in zip(jit_kernels, caches):
        assert getattr(item, cache_field) is cache
        assert not cache
        assert cache[0] == {}  # Device cache can be initialized again after restore.
    assert tuned_kernel.cache.clear.call_count == 2
    assert nested_kernel.fn.cache.clear.call_count == 2


def test_reset_triton_kernel_caches_rejects_unknown_layout():
    from vllm_ascend.container_snapshot.compilation import reset_triton_kernel_caches

    class UnknownJITFunction:
        pass

    module = types.ModuleType("vllm_ascend.test_snapshot_kernels")
    module.kernel = UnknownJITFunction()
    triton_runtime = types.ModuleType("triton.runtime")
    triton_runtime.JITFunction = UnknownJITFunction
    triton_runtime.Autotuner = type("Autotuner", (), {})
    triton_runtime.Heuristics = type("Heuristics", (), {})
    with (
        patch.dict(sys.modules, {"triton.runtime": triton_runtime, module.__name__: module}),
        pytest.raises(RuntimeError, match="Unsupported Triton JIT cache layout"),
    ):
        reset_triton_kernel_caches()


def test_call_aclrt_snapshot_api_invokes_aclrt_library(worker):
    from vllm_ascend.container_snapshot.acl_runtime import call_aclrt_snapshot_api

    mock_api = MagicMock(return_value=0)
    mock_lib = MagicMock()
    mock_lib.aclrtSnapShotProcessLock = mock_api

    with patch("vllm_ascend.container_snapshot.acl_runtime._get_acl_rt_lib", return_value=mock_lib):
        call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessLock")

    mock_api.assert_called_once()


def test_call_aclrt_snapshot_api_raises_on_runtime_failure(worker):
    from vllm_ascend.container_snapshot.acl_runtime import call_aclrt_snapshot_api

    mock_lib = MagicMock()
    mock_lib.aclrtSnapShotProcessLock = MagicMock(return_value=1)

    with (
        patch("vllm_ascend.container_snapshot.acl_runtime._get_acl_rt_lib", return_value=mock_lib),
        pytest.raises(RuntimeError, match="aclrtSnapShotProcessLock status=1"),
    ):
        call_aclrt_snapshot_api(worker, "aclrtSnapShotProcessLock")


@pytest.mark.parametrize("snapshot_config", [object(), None])
def test_parallel_group_clean_up_destroys_parallel_and_dist_env(worker, snapshot_config):
    from vllm_ascend.container_snapshot.distributed import destroy_parallel_groups

    worker.vllm_config.snapshot_config = snapshot_config
    with (
        patch("vllm_ascend.distributed.parallel_state.destroy_ascend_model_parallel") as mock_destroy,
        patch("vllm_ascend.container_snapshot.distributed.cleanup_dist_env_for_snapshot") as mock_cleanup,
        patch("vllm_ascend.container_snapshot.distributed.snapshot_hccl_teardown") as teardown,
    ):
        destroy_parallel_groups(worker)

    teardown.assert_called_once_with(snapshot_config is not None)
    mock_destroy.assert_called_once()
    mock_cleanup.assert_called_once()


def test_rebuild_parallel_group_after_snapshot_restore_updates_init_method(worker):
    from vllm_ascend.container_snapshot.distributed import rebuild_parallel_groups

    worker.vllm_config.parallel_config.data_parallel_master_ip = "10.0.0.1"
    tp_group = object()
    dp_group = object()
    ep_group = object()
    mc2_group = object()
    moe_config = SimpleNamespace(ep_size=2)
    dispatcher = SimpleNamespace(
        refresh_hccl_group=MagicMock(),
        refresh_constants=MagicMock(),
    )
    comm_method = SimpleNamespace(moe_config=moe_config, token_dispatcher=dispatcher, reset_inference_state=MagicMock())

    with (
        patch("torch.distributed.set_debug_level"),
        patch("vllm_ascend.container_snapshot.distributed.destroy_parallel_groups") as cleanup_parallel,
        patch.object(worker, "_init_worker_distributed_environment") as mock_init,
        patch("vllm_ascend.container_snapshot.distributed.set_current_vllm_config") as mock_ctx,
        patch.dict(
            "vllm_ascend.ops.fused_moe.moe_comm_method._MoECommMethods",
            {"all2allv": comm_method},
            clear=True,
        ),
        patch("vllm_ascend.container_snapshot.distributed.get_tp_group", return_value=tp_group),
        patch("vllm.distributed.parallel_state.get_dp_group", return_value=dp_group),
        patch("vllm.distributed.parallel_state.get_ep_group", return_value=ep_group),
        patch("vllm_ascend.distributed.parallel_state.get_mc2_group", return_value=mc2_group),
    ):
        mock_ctx.return_value.__enter__ = MagicMock()
        mock_ctx.return_value.__exit__ = MagicMock(return_value=False)
        calls = []
        mock_init.side_effect = lambda: calls.append("init")
        rebuild_parallel_groups(worker)

    assert worker.distributed_init_method == "tcp://10.0.0.1:29502"
    assert worker.vllm_config.parallel_config._snapshot_data_parallel_port_list == [29502]
    mock_init.assert_called_once_with()
    cleanup_parallel.assert_not_called()
    assert calls == ["init"]
    assert moe_config.tp_group is tp_group
    assert moe_config.dp_group is dp_group
    assert moe_config.ep_group is ep_group
    assert moe_config.mc2_group is mc2_group
    dispatcher.refresh_hccl_group.assert_called_once_with()
    dispatcher.refresh_constants.assert_called_once_with()
    comm_method.reset_inference_state.assert_called_once_with()


def test_update_worker_network_after_snapshot_restore_updates_env_and_master_ip(worker, monkeypatch):
    from vllm_ascend.container_snapshot.distributed import update_worker_network

    monkeypatch.delenv("HCCL_IF_IP", raising=False)
    update_worker_network(worker, "10.0.0.8", "10.0.0.9")

    assert os.environ["HCCL_IF_IP"] == "10.0.0.8"
    assert worker.vllm_config.parallel_config.data_parallel_master_ip == "10.0.0.9"


@pytest.mark.parametrize("connector", ["MooncakeLayerwiseConnector", "MooncakeHybridConnector"])
def test_rebuild_kv_transfer_endpoint_after_snapshot_restore_delegates_to_connector(worker, connector):
    from vllm_ascend.container_snapshot.kv_transfer import rebuild_kv_transfer_endpoint

    worker.vllm_config.kv_transfer_config.kv_connector = connector
    rebuild = MagicMock()
    kv_group = SimpleNamespace(rebuild_kv_transfer_endpoint=rebuild)

    with (
        patch("vllm_ascend.container_snapshot.kv_transfer.has_kv_transfer_group", return_value=True),
        patch("vllm_ascend.container_snapshot.kv_transfer.get_kv_transfer_group", return_value=kv_group),
    ):
        rebuild_kv_transfer_endpoint(worker, "10.0.0.8", None)

    rebuild.assert_called_once_with("10.0.0.8", None)


def test_deferred_pool_activates_after_unlock_or_endpoint_rebuild(worker):
    from vllm_ascend.container_snapshot import kv_transfer, worker_lifecycle

    worker.vllm_config.snapshot_config.defer_kv_pool = True
    calls = []
    connector = SimpleNamespace(
        activate_deferred_kv_pool=lambda: calls.append("activate"),
        rebuild_kv_transfer_endpoint=lambda *_: calls.append("rebuild"),
    )
    with (
        patch.object(kv_transfer, "has_kv_transfer_group", return_value=True),
        patch.object(kv_transfer, "get_kv_transfer_group", return_value=connector),
        patch.object(worker_lifecycle, "call_aclrt_snapshot_api", side_effect=lambda *_: calls.append("unlock")),
    ):
        worker_lifecycle.unlock_worker(worker)
        kv_transfer.rebuild_kv_transfer_endpoint(worker, "10.0.0.8", "new")
    assert calls == ["unlock", "activate", "rebuild", "activate"]


def test_unlock_failure_does_not_activate_deferred_kv_pool(worker):
    from vllm_ascend.container_snapshot import worker_lifecycle

    worker.vllm_config.snapshot_config.defer_kv_pool = True
    with (
        patch.object(worker_lifecycle, "call_aclrt_snapshot_api", side_effect=RuntimeError("unlock failed")),
        patch.object(worker_lifecycle, "activate_deferred_kv_pool") as activate,
        pytest.raises(RuntimeError, match="unlock failed"),
    ):
        worker_lifecycle.unlock_worker(worker)

    activate.assert_not_called()


def test_recapture_graph_clears_and_recaptures(worker):
    from vllm_ascend.container_snapshot.compilation import recapture_graph

    calls = MagicMock()
    with (
        patch("vllm_ascend.compilation.acl_graph.clear_all_aclgraph_entries") as mock_clear_entries,
        patch("vllm_ascend.compilation.acl_graph.clear_graph_params_for_recapture") as mock_clear_params,
        patch(
            "vllm_ascend.container_snapshot.model_runner.runner_lifecycle.reset_graph_managers"
        ) as reset_graph_managers,
    ):
        calls.attach_mock(mock_clear_entries, "clear_entries")
        calls.attach_mock(mock_clear_params, "clear_params")
        calls.attach_mock(reset_graph_managers, "reset_managers")
        calls.attach_mock(worker.model_runner.capture_model, "capture")
        recapture_graph(worker)

    mock_clear_entries.assert_called_once()
    mock_clear_params.assert_called_once()
    reset_graph_managers.assert_called_once_with(worker.model_runner)
    assert [call[0] for call in calls.mock_calls] == [
        "clear_entries",
        "clear_params",
        "reset_managers",
        "capture",
    ]


def test_recapture_graph_eager_skips_manager_reset(worker):
    from vllm_ascend.container_snapshot.compilation import recapture_graph

    worker.model_config.enforce_eager = True
    with (
        patch("vllm_ascend.compilation.acl_graph.clear_all_aclgraph_entries") as clear_entries,
        patch("vllm_ascend.container_snapshot.model_runner.runner_lifecycle.reset_graph_managers") as reset,
    ):
        recapture_graph(worker)
    clear_entries.assert_not_called()
    reset.assert_not_called()
    worker.model_runner.capture_model.assert_not_called()
