# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Order checkpoint and runtime restoration before graph recapture."""

import torch
import torch.nn as nn

from vllm_ascend.container_snapshot.model_runner.builder_lifecycle import restore_metadata_builders
from vllm_ascend.container_snapshot.model_runner.checkpoint import model_checkpoint_path, restore_state_dict
from vllm_ascend.container_snapshot.model_runner.module_lifecycle import (
    reset_modules_runtime_state,
    restore_model_non_checkpoint_state,
)
from vllm_ascend.container_snapshot.model_runner.runner_lifecycle import rebuild_kvpp, restore_runner_state
from vllm_ascend.container_snapshot.model_runner.runtime_inventory import restore_runtime_tensors
from vllm_ascend.container_snapshot.model_runner.speculator_lifecycle import restore_speculator_state
from vllm_ascend.ops.fused_moe.moe_utils import reset_moe_padding_cache
from vllm_ascend.ops.rotary_embedding import rebind_rotary_caches


def _restore_model_checkpoint(model: nn.Module, model_save_path: str, label: str) -> None:
    restore_state_dict(model, model_save_path, label)
    restore_model_non_checkpoint_state(model)


def restore_model_runner(runner, path: str = "/mnt") -> None:
    model = runner.get_model()
    _restore_model_checkpoint(model, model_checkpoint_path(runner, path), "model")
    drafter_model = runner.get_draft_model()
    if drafter_model is not None:
        _restore_model_checkpoint(drafter_model, model_checkpoint_path(runner, path, drafter=True), "drafter")

    _restore_model_runner_runtime_state(runner)


def _restore_model_runner_runtime_state(runner) -> None:
    restore_runtime_tensors(runner)
    rebind_rotary_caches(runner.get_model())
    reset_moe_padding_cache()

    with torch.inference_mode():
        restore_runner_state(runner)
        restore_speculator_state(runner)
        restore_metadata_builders(runner)
        rebuild_kvpp(runner)

    reset_modules_runtime_state((runner.get_model(), runner.get_draft_model()))
    # Zeroers retain device-resident address/stride tables, not just KV views.
    # Rebuild only when cold start constructed one, before any kernel consumes it.
    if runner.kv_block_zeroer is not None:
        runner._init_kv_zero_meta()
    if runner.vllm_config.parallel_config.pipeline_parallel_size > 1:
        from vllm_ascend.container_snapshot.pipeline import restore_pipeline_runtime

        restore_pipeline_runtime(runner)
