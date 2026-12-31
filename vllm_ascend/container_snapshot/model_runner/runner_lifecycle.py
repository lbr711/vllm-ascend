# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Restore Model Runner V2 buffers and rebuild runner-owned resources."""

import torch

from vllm_ascend.container_snapshot import protocols


def reset_input_buffers(buffers) -> None:
    for name in (
        "input_ids",
        "positions",
        "is_padding",
        "query_start_loc",
        "seq_lens",
        "dcp_local_seq_lens",
    ):
        getattr(buffers, name).zero_()


def _reset_staged_tensor(buffer) -> None:
    buffer.gpu.zero_()
    buffer.clear_staged_writes()


def _reset_request_state(state) -> None:
    # Snapshot creation is an idle-service operation, not request migration.
    # Preserve the RequestState object: sampler/PCP helpers also reference it.
    if state.num_reqs:
        raise RuntimeError("Snapshot restore requires an empty Model Runner V2 request state")
    for name in ("all_token_ids", "total_len", "num_computed_tokens"):
        _reset_staged_tensor(getattr(state, name))
    for name in ("prompt_len", "prefill_len"):
        buffer = getattr(state, name)
        buffer.cpu.zero_()
        buffer.copy_to_uva()
    state.num_computed_prefill_tokens.fill(0)
    state.num_computed_tokens_np.fill(0)
    state.max_seq_len.fill(0)
    state.last_sampled_tokens.zero_()
    state.draft_tokens.zero_()
    state.next_prefill_tokens.zero_()


def _reset_block_tables(tables) -> None:
    for table in tables.block_tables:
        _reset_staged_tensor(table)
    tables.num_blocks.cpu.zero_()
    tables.num_blocks.copy_to_uva()
    for table in tables.input_block_tables:
        table.zero_()
    tables.slot_mappings.fill_(-1)
    # These tensors contain device addresses and layout constants, not request
    # data. Rebuild them instead of zeroing them like the block IDs above.
    tables.init_block_table_layout_tensors()


@torch.inference_mode()
def reset_model_state(model_state) -> None:
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    if isinstance(model_state, DefaultModelState):
        # Capture reads these buffers without running per-request preparation.
        # They are separate from runner.input_buffers and model RoPE caches.
        if model_state.rope_state is not None:
            rope = model_state.rope_state
            rope.positions.zero_()
            rope.prefill_positions.clear_staged_writes()
            rope.prefill_delta.cpu.zero_()
            rope.prefill_delta.copy_to_uva()
        if model_state.supports_mm_inputs:
            model_state.encoder_runner.inputs_embeds.zero_()
        elif model_state.prompt_embeds_state is not None:
            model_state.inputs_embeds.zero_()
        if model_state.prompt_embeds_state is not None:
            prompt = model_state.prompt_embeds_state
            prompt.gpu_tensors.clear()
            for buffer in (prompt.embeds_ptrs, prompt.mask_ptrs, prompt.embeds_lens):
                buffer.cpu.zero_()
                buffer.copy_to_uva()
    if isinstance(model_state, protocols.SupportsInferenceStateReset):
        model_state.reset_inference_state()


def _reload_warmed_kernels(registry) -> None:
    # Some registered kernels (e.g. KDA state copy) keep compiled executors
    # outside Triton's device cache. Reload only previously used specializations.
    for kernel in registry._registrations:
        if kernel._compiled_cache:
            keys = tuple(kernel._compiled_cache)
            kernel._compiled_cache.clear()
            kernel.compile_many(keys)


def _rebuild_pcp_manager(runner) -> None:
    from vllm.v1.worker.gpu import pcp_manager
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    # PCP stores local block-table pointer arrays and per-batch restore indices.
    # Reuse its cold-start constructor, then reconnect the shared consumers.
    runner.pcp_manager = pcp_manager.maybe_build_pcp_manager(
        runner.vllm_config,
        runner.device,
        runner.supports_mm_inputs,
        runner.block_tables,
        cls=runner.pcp_manager_cls,
    )
    if runner.pcp_manager is not None:
        runner.pcp_manager.set_runner_state(runner.vllm_config, runner.kv_cache_config, runner.input_buffers)
        runner.model_state.pcp_manager = runner.pcp_manager
        if isinstance(runner.speculator, DraftModelSpeculator):
            runner.pcp_manager.set_speculator(runner.speculator)
            runner.speculator.pcp_manager = runner.pcp_manager


def restore_runner_state(runner) -> None:
    """Restore idle inputs and tables before reconnecting the PCP consumers."""
    _reload_warmed_kernels(runner.jit_warmup_registry)
    runner.execute_model_state = None
    _reset_request_state(runner.req_states)
    reset_input_buffers(runner.input_buffers)
    runner.input_buffers.seq_lens_cpu.zero_()
    runner.num_computed_tokens_cpu.zero_()
    _reset_block_tables(runner.block_tables)
    if runner.sparse_kv_offload_manager is not None:
        runner.sparse_kv_offload_manager.rebuild_host_pool()
    runner.reset_encoder_cache()
    reset_model_state(runner.model_state)
    # A restored idle runner has no outstanding D2H copy or grammar request.
    drafts = runner.draft_tokens_handler
    drafts._draft_tokens_by_req.clear()
    drafts._deferred_req_ids = None
    drafts._copy_pending = False
    _rebuild_pcp_manager(runner)


def rebuild_kvpp(runner) -> None:
    if runner.kvpp.scheduler is None:
        return

    from vllm_ascend.worker.v2.kvpp import KVPPRuntime

    runner.kvpp.scheduler._prefetch_executor.shutdown(wait=True)
    runner.kvpp = KVPPRuntime.create_from_kv_cache(
        vllm_config=runner.vllm_config,
        kv_cache_config=runner.kv_cache_config,
        static_forward_context=runner.compilation_config.static_forward_context,
    )
    runner.model_state.kvpp_runtime = runner.kvpp


def reset_graph_managers(runner) -> None:
    """Drop Model Runner V2 graph handles after the ACL Graph pool reset."""
    from vllm_ascend.compilation import acl_graph
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

    # Manager constructors register new objects, so drop all three old
    # registrations once, before constructing either target or draft managers.
    acl_graph._graph_params = None
    acl_graph._draft_graph_params = None
    acl_graph._draft_graph_prefill_params = None

    if runner.model_state.supports_mm_inputs:
        # EncoderRunner owns a separate graph pool and shared IO buffers.
        # reset_encoder_cache() only invalidates cached request outputs.
        runner.model_state.encoder_runner.clear()

    manager = runner.cudagraph_manager
    runner.cudagraph_manager = ModelAclGraphManager(
        runner.vllm_config,
        runner.device,
        manager.cudagraph_mode,
        runner.vllm_config.get_decode_cudagraph_query_lens(runner.decode_query_len),
        runner,
        lora_capture_cases=manager.lora_capture_cases,
        varlen_decode=manager.varlen_decode,
        ubatch_runner=manager.ubatch_runner,
    )
    if runner.fast_prefill is not None:
        # This helper dispatches through the manager, not through the runner.
        runner.fast_prefill.cudagraph_manager = runner.cudagraph_manager
    if runner.speculator is not None:
        runner.speculator.init_cudagraph_manager(manager.cudagraph_mode)
