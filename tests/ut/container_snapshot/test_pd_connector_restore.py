# SPDX-License-Identifier: Apache-2.0
"""Exercise the PD restore hooks with CPU-only endpoint doubles."""

import threading
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.ut.container_snapshot.test_baseline_restore import load_nodes, make_snapshot_kv_worker

P2P = "distributed/kv_transfer/kv_p2p"
RESTORE = {"prepare_for_snapshot_restore", "rebuild_kv_transfer_endpoint"}


@pytest.mark.parametrize("producer", [True, False])
def test_layerwise_rotates_worker_identity(producer):
    worker, *_ = make_snapshot_kv_worker("layerwise", producer)
    worker.rebuild_kv_transfer_endpoint("new-ip", "new-id")
    assert worker.local_engine_id == worker.engine_id == worker.vllm_config.kv_transfer_config.engine_id == "new-id"


@pytest.mark.parametrize("bind_error", [True, False])
def test_d2rh_listener_binds_before_ready_and_stops(bind_error):
    sock = Mock()
    sock.poll.side_effect = lambda *_: listener._stop_event.wait(0.01)
    bind = Mock(side_effect=OSError("bind") if bind_error else None, return_value=nullcontext(sock))
    ns = {
        "threading": threading,
        "get_ip": lambda: "old",
        "make_zmq_path": lambda _, host, port: (host, port),
        "zmq_ctx": bind,
        "zmq": SimpleNamespace(ROUTER=1, POLLIN=1, Socket=object),
        "logger": Mock(),
        "LISTENER_TIMEOUT_SECONDS": 2,
        "LISTENER_POLL_MS": 10,
    }
    load_nodes(f"{P2P}/mooncake_d2rh_connector.py", ["_D2RHListener"], ns)
    listener = ns["_D2RHListener"]("test", 1234, True)
    listener.run_busy_loop = listener._wait_for_message
    if bind_error:
        with pytest.raises(RuntimeError, match="Failed to bind"):
            listener.start_after_restore("new")
    else:
        listener.start_after_restore("new")
        assert listener.is_alive()
        listener.stop_for_snapshot()
    bind.assert_called_once_with(1, ("new", 1234))
    assert not listener.is_alive()


def test_d2rh_scheduler_rebinds_ready_listener_on_restored_host():
    ns = {"Base": object}
    cls = "MooncakeConnectorScheduler"
    load_nodes(f"{P2P}/mooncake_connector.py", [cls], ns, RESTORE)
    ns["Base"] = ns[cls]
    load_nodes(f"{P2P}/mooncake_d2rh_connector.py", [cls], ns, RESTORE)
    scheduler = ns[cls]()
    scheduler.kv_role = "kv_consumer"
    scheduler.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace())
    old = scheduler.listeningthread = Mock(spec=["stop_for_snapshot"])
    scheduler._create_host_listener = Mock(return_value=Mock(spec=["start_after_restore"]))
    scheduler.rebuild_kv_transfer_endpoint("new-ip", "new-id")
    old.stop_for_snapshot.assert_called_once()
    scheduler.listeningthread.start_after_restore.assert_called_once_with("new-ip")
    assert scheduler.side_channel_host == scheduler.local_host == "new-ip"
    assert scheduler.engine_id == "new-id"


def test_d2rh_keeps_host_arena_and_rebinds_both_hops():
    base, manager, *_ = make_snapshot_kv_worker("normal", False)
    ns = {"Base": object, "CPU_STAGING_ENGINE_ID": "cpu", "CPU_STAGING_HANDSHAKE_PORT": 0}
    path = f"{P2P}/mooncake_d2rh_connector.py"
    load_nodes(path, ["KVCacheRecvingThread"], ns, {"bind_cpu_staging"})
    recv = ns["KVCacheRecvingThread"]()
    recv.local_handshake_port = 7
    recv.remote_metadata_lock = threading.Lock()
    recv.kv_caches_base_addr = defaultdict(dict, {"engine": {7: [[4096]]}})
    recv.remote_te_port = defaultdict(dict)
    recv.remote_block_size_scale = defaultdict(dict)
    recv.remote_block_stride_per_addr = defaultdict(dict)
    recv.remote_kv_group2layeridx = defaultdict(dict)
    recv.cpu_kv_caches_base_addr = [[8192]]
    recv.cpu_block_size_scale = [[2]]
    recv.cpu_block_stride_per_addr = [[8]]
    recv.kv_group2layeridx = {0: "layer"}
    ns["Base"] = type(base)
    load_nodes(f"{P2P}/mooncake_connector.py", ["MooncakeConnectorWorker"], ns, {"_sync_engine_id_after_snapshot"})
    ns["Base"] = ns["MooncakeConnectorWorker"]
    ns["logger"] = Mock()
    load_nodes(path, ["MooncakeConnectorWorker"], ns, RESTORE)
    worker = ns["MooncakeConnectorWorker"]()
    worker.__dict__.update(vars(base))
    del worker._sync_engine_id_after_snapshot
    worker.kv_role = "kv_consumer"
    worker.kv_recv_thread = recv
    worker._registered_regions = SimpleNamespace(ptrs=[4096, 8192], lengths=[128, 256])
    old = worker.d2rh_thread = Mock(spec=["stop_for_snapshot"])
    worker._create_d2rh_thread = Mock(return_value=Mock(spec=["start_after_restore"]))
    worker.prepare_for_snapshot_restore()
    worker.rebuild_kv_transfer_endpoint("new-ip", "new-id")
    old.stop_for_snapshot.assert_called_once()
    manager.register_buffer.assert_called_once_with([4096, 8192], [128, 256])
    assert recv.engine is worker.engine
    assert recv.cpu_host == worker.xfer_handshake_metadata.local_ip == "new-ip"
    assert recv.kv_caches_base_addr == {"new-id": {7: [[4096]]}, "cpu": {0: [[8192]]}}
    assert recv.remote_te_port["cpu"][0] == worker.te_rpc_port
    assert recv.remote_block_size_scale["cpu"][0] is recv.cpu_block_size_scale
    assert recv.remote_block_stride_per_addr["cpu"][0] is recv.cpu_block_stride_per_addr
    assert recv.remote_kv_group2layeridx["cpu"][0] is recv.kv_group2layeridx
    worker.d2rh_thread.start_after_restore.assert_called_once_with("new-ip")


def test_sfa_scheduler_advertises_new_host_and_engine():
    ns = {"Base": object}
    load_nodes(f"{P2P}/sfa_pd_rd2h/connector.py", ["SfaRemoteD2HConnector"], ns, RESTORE)
    connector = ns["SfaRemoteD2HConnector"]()
    connector.connector_scheduler = SimpleNamespace()
    connector._kv_transfer_config = SimpleNamespace()
    connector.is_consumer = True
    connector.rebuild_kv_transfer_endpoint("new-ip", "new-id")
    assert connector.connector_scheduler.side_channel_host == "new-ip"
    assert connector.connector_scheduler.engine_id == "new-id"


@pytest.mark.parametrize("producer", [True, False])
def test_sfa_requires_stopped_threads_before_reset_and_reregistration(producer):
    events = []
    backend = SimpleNamespace(destroy=lambda: events.append("destroy"), unInitialize=lambda: events.append("uninit"))
    ns = {"Base": object, "Any": object, "threading": threading, "MEMFABRIC_ROLE_PREFILL": "Prefill"}
    path = "distributed/kv_transfer/utils/memfabric_transfer_engine.py"
    load_nodes(path, ["MemfabricBackend", "GlobalMemfabricTE"], ns, {"__init__", "shutdown", "reset"})
    manager = ns["global_memfabric_te"] = ns["GlobalMemfabricTE"]()
    manager._engine = ns["MemfabricBackend"](backend, 1234)
    manager._is_buffer_registered = True
    name = "SFAPDRD2HProducerWorker" if producer else "SFAPDRD2HConsumerWorker"
    load_nodes(f"{P2P}/sfa_pd_rd2h/worker.py", [name], ns, {"prepare_for_snapshot_restore", "shutdown"})
    load_nodes(f"{P2P}/sfa_pd_rd2h/connector.py", ["SfaRemoteD2HConnector"], ns, RESTORE)
    connector = ns["SfaRemoteD2HConnector"]()
    worker = connector.connector_worker = ns[name]()
    connector._kv_transfer_config = SimpleNamespace()
    connector.connector_scheduler = None
    connector.is_producer = producer
    connector._snapshot_kv_caches = {"kv": object()}
    worker.engine = manager._engine
    thread = Mock(spec=["stop", "is_alive"])
    setattr(worker, "kv_send_layer_thread" if producer else "_mf_read_thread", thread)
    thread.is_alive.side_effect = [True, False]
    worker.init_transfer_engine = lambda: events.append("create")
    worker.register_kv_caches = lambda caches: events.append(caches)
    with pytest.raises(RuntimeError, match="did not stop"):
        connector.prepare_for_snapshot_restore()
    assert events == []
    connector.prepare_for_snapshot_restore()
    connector.rebuild_kv_transfer_endpoint("new-ip", "new-id")
    assert worker.side_channel_host == "new-ip"
    assert connector._kv_transfer_config.engine_id == "new-id"
    assert manager._engine is None and not manager._is_buffer_registered
    assert events == ["destroy", "uninit"] + (["create"] if producer else []) + [connector._snapshot_kv_caches]
