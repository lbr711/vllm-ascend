# SPDX-License-Identifier: Apache-2.0
"""Restore draft-model state before attention metadata and graph capture."""

from vllm_ascend.container_snapshot.model_runner.runner_lifecycle import reset_input_buffers, reset_model_state


def restore_speculator_state(runner) -> None:
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    speculator = runner.speculator
    if not isinstance(speculator, DraftModelSpeculator):
        return

    _reset_speculator(speculator, runner.get_model())
    if runner.batch_sharder is not None:
        runner.batch_sharder.draft_logits = speculator.draft_logits
    if speculator.model_state is not runner.model_state:
        reset_model_state(speculator.model_state)


def _reset_speculator(speculator, target_model) -> None:
    from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import AutoRegressiveSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.extract_hidden_states import ExtractHiddenStatesSpeculator
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import MultiModuleMTPSpeculator

    reset_input_buffers(speculator.input_buffers)
    for name in ("idx_mapping", "temperature", "seeds", "draft_tokens"):
        getattr(speculator, name).zero_()
    speculator.draft_is_prefilling.zero_()
    speculator.draft_token_confidence_probs.zero_()
    if speculator.acceptance_estimator is not None:
        from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import OnlineAcceptanceEstimator

        speculator.acceptance_estimator = OnlineAcceptanceEstimator(
            speculator.max_num_reqs, speculator.num_speculative_steps, speculator.device
        )
    if speculator.draft_logits is not None:
        # Recreate the logits and their TP row/owner maps together.
        speculator._init_draft_logits(target_model)
    speculator.input_batch = None

    if isinstance(speculator, (AutoRegressiveSpeculator, MultiModuleMTPSpeculator)):
        _reset_ar_buffers(speculator)
    if isinstance(speculator, (DFlashSpeculator, ExtractHiddenStatesSpeculator)):
        speculator.hidden_states.zero_()
    if isinstance(speculator, DFlashSpeculator):
        _reset_dflash_buffers(speculator)


def _reset_ar_buffers(speculator) -> None:
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import MultiModuleMTPSpeculator
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import StandaloneARSpeculator
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

    speculator.current_draft_step.zero_()
    speculator.last_token_indices.zero_()
    if isinstance(speculator, StandaloneARSpeculator):
        speculator.expanded_input_ids.zero_()
        speculator.expanded_positions.zero_()
    if isinstance(speculator, (TargetDependentARSpeculator, MultiModuleMTPSpeculator)):
        speculator.input_buffers.seq_lens_cpu.zero_()
        speculator.hidden_states.zero_()
        if speculator.inputs_embeds is not None:
            speculator.inputs_embeds.zero_()
    if isinstance(speculator, TargetDependentARSpeculator):
        speculator.sample_src_positions.zero_()
    if isinstance(speculator, MultiModuleMTPSpeculator):
        speculator.draft_input_id_overrides.fill_(-1)


def _reset_dflash_buffers(speculator) -> None:
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if speculator._aux_staging is not None:
        speculator._aux_staging.zero_()
    if speculator._num_rejected is not None:
        speculator._num_rejected.zero_()
    speculator.context_positions.zero_()
    speculator.sample_indices.zero_()
    speculator.sample_pos.zero_()
    speculator.sample_idx_mapping.fill_(-1)
    speculator._context_slot_mappings.fill_(-1)
    if isinstance(speculator, DFlash2Speculator):
        speculator.candidate_sampler.scores.zero_()
        speculator.candidate_sampler.cached_candidate_ids.zero_()
    if isinstance(speculator, DSparkSpeculator) and speculator._draft_scatter_buf is not None:
        speculator._draft_scatter_buf.fill_(float("-inf"))
