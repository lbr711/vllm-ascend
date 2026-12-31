# SPDX-License-Identifier: Apache-2.0

"""Save and restore per-rank model checkpoints, including shared Engram weights."""

import ctypes
import fcntl
import gc
import os
import time

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.logger import logger

from vllm_ascend.container_snapshot.model_runner.model_inventory import inventory_state, validate_inventory
from vllm_ascend.container_snapshot.model_runner.utils.h2d_copy import copy_checkpoint_tensor


def model_checkpoint_path(runner, path: str, *, drafter: bool = False) -> str:
    parallel = runner.vllm_config.parallel_config
    tp_size = parallel.tensor_parallel_size
    model_name = runner.vllm_config.model_config.model.rstrip("/").rsplit("/", 1)[-1]
    directory = f"{model_name}_dp{runner.dp_size}_tp{tp_size}"
    rank_in_group = get_tp_group().rank_in_group
    rank = f"{runner.dp_rank}tp{rank_in_group}"
    if parallel.pipeline_parallel_size > 1:
        directory += f"_pp{parallel.pipeline_parallel_size}"
        rank += f"pp{get_pp_group().rank_in_group}"
    if parallel.prefill_context_parallel_size > 1:
        directory += f"_pcp{parallel.prefill_context_parallel_size}"
        rank += f"pcp{get_pcp_group().rank_in_group}"
    prefix = "model_ckpt_drafter" if drafter else "model_ckpt"
    return os.path.join(path, "snapshot_weight", directory, f"{prefix}.{rank}.pth")


def dump_model_runner(runner, path: str = "/mnt") -> None:
    model_path = model_checkpoint_path(runner, path)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    dump_state_dict(runner.get_model(), model_path)
    # The drafter owns a separate model and derived tensors, so it cannot share
    # the target model's checkpoint file.
    drafter_model = runner.get_draft_model()
    if drafter_model is not None:
        dump_state_dict(
            drafter_model,
            model_checkpoint_path(runner, path, drafter=True),
        )


def checkpoint_state(model: nn.Module) -> dict:
    """Exclude shared host weights from peer files, not from the live state_dict."""
    state = model.state_dict()
    shared = model._snapshot_shared_engram
    checkpoint = {"state_dict": state, "inventory": inventory_state(model)}
    if shared is not None and shared.rank_in_group != 0:
        for name in shared.names:
            del state[name]
        checkpoint["omitted_shared_parameters"] = shared.names
    return checkpoint


def validate_checkpoint(model: nn.Module, checkpoint: dict, path: str) -> dict:
    """Check reused files against the live shard, including changes in local DP ownership."""
    if "inventory" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint lacks tensor inventory; regenerate it in a new directory: {path}")
    shared = model._snapshot_shared_engram
    state = checkpoint["state_dict"]
    if "omitted_shared_parameters" in checkpoint:
        omitted = checkpoint["omitted_shared_parameters"]
        if (
            shared is None
            or shared.rank_in_group == 0
            or omitted != shared.names
            or not state.keys().isdisjoint(omitted)
        ):
            raise ValueError(f"Checkpoint shared parameter ownership changed; regenerate it in a new directory: {path}")
    elif shared is not None:
        for name in shared.names:
            param = model.get_parameter(name)
            if (
                name not in state
                or state[name].device.type != "cpu"
                or state[name].shape != param.shape
                or state[name].dtype != param.dtype
            ):
                raise ValueError(f"Missing or incompatible shared parameter {name}: {path}")
    return validate_inventory(model, checkpoint["inventory"])


def dump_state_dict(model: nn.Module, path: str) -> None:
    has_inventory = hasattr(model, "_snapshot_tensor_paths")

    # Keep the lock file: unlinking it could let writers lock different inodes.
    with open(f"{path}.lock", "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if os.path.exists(path):
            if has_inventory:
                saved = torch.load(path, map_location="cpu", mmap=True)
                validate_checkpoint(model, saved, path)
            logger.debug(
                "[snapshot][checkpoint] dump skipped: path=%s reason=already_exists",
                path,
            )
            return

        start = time.time()
        state = checkpoint_state(model) if has_inventory else model.state_dict()
        torch.save(state, path)
    gc.collect()
    torch.npu.empty_cache()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception as e:
        logger.warning(
            "[snapshot][checkpoint] malloc trim failed: error=%s",
            e,
        )

    logger.info(
        "[snapshot][checkpoint] dump completed: path=%s model_type=%s duration=%.4f s",
        path,
        type(model).__name__,
        time.time() - start,
    )


@torch.inference_mode()
def restore_state_dict(model: nn.Module, path: str, label: str) -> None:
    shared = getattr(model, "_snapshot_shared_engram", None)
    if shared is None:
        _restore_state_dict(model, path, label)
        return

    from vllm.distributed import get_engram_dp_group

    group = get_engram_dp_group()
    if group is None or tuple(group.ranks) != shared.ranks or group.rank_in_group != shared.rank_in_group:
        raise RuntimeError("Engram sharing group changed during container snapshot restore")

    # Peers must not read shared weights before the leader finishes copying them.
    # Report local failures to the group so other ranks do not wait indefinitely.
    error = None
    try:
        _restore_state_dict(model, path, label)
    except Exception as exc:
        error = exc
    errors = [None] * group.world_size
    torch.distributed.all_gather_object(errors, repr(error) if error is not None else None, group=group.cpu_group)
    if error is not None:
        raise error
    if any(errors):
        raise RuntimeError(f"Engram shared checkpoint restore failed: {errors}")


def _restore_state_dict(model: nn.Module, path: str, label: str) -> None:
    has_inventory = hasattr(model, "_snapshot_tensor_paths")

    if not os.path.exists(path):
        logger.error(
            "[snapshot][checkpoint] restore failed: model=%s path=%s reason=not_found",
            label,
            path,
        )
        raise FileNotFoundError(f"Snapshot checkpoint does not exist: {path}")

    start = time.time()
    state_dict = torch.load(path, map_location="cpu", mmap=True)
    inventory = None
    if has_inventory:
        destinations = validate_checkpoint(model, state_dict, path)
        inventory = state_dict["inventory"]
        shared = model._snapshot_shared_engram
        if shared is not None and shared.rank_in_group != 0 and "omitted_shared_parameters" not in state_dict:
            # Legacy full peer files are readable, but only the leader can refill the shared storage.
            for name in shared.names:
                del state_dict["state_dict"][name]
        state_dict = state_dict["state_dict"]
    restored = 0
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    for name, cpu_tensor in state_dict.items():
        if name in parameters:
            copy_checkpoint_tensor(parameters[name].data, cpu_tensor)
            restored += 1
        if name in buffers:
            copy_checkpoint_tensor(buffers[name].data, cpu_tensor)
            restored += 1
    if inventory is not None:
        for name, tensor in destinations.items():
            copy_checkpoint_tensor(tensor, inventory["tensors"][name])
    logger.info(
        "[snapshot][checkpoint] restore completed: model=%s path=%s tensors=%d/%d duration=%.4f s",
        label,
        path,
        restored,
        len(state_dict),
        time.time() - start,
    )
