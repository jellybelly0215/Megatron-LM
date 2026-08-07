# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import contextlib
from megatron.core import parallel_state
from megatron.core.pipeline_parallel.zbv_schedule import build_zbv_schedule
from .hybrid_cp_schedule import hybrid_context_parallel_forward_backward
from megatron.core.pipeline_parallel.zb_graph import build_zb_schedule
from megatron.core.zbpp_utils import WeightGradStore
from .combined_1f1b import (
    combined_1f1b_schedule_for_interleaved_pipelining,
    combined_1f1b_schedule_for_no_pipelining,
)
from megatron.core.utils import (
    drain_embedding_wgrad_compute,
    get_attr_wrapped_model,
    get_model_config,
    get_model_type,
    nvtx_range_pop,
    nvtx_range_push,
)
from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler
from megatron.core.transformer.enums import CudaGraphScope
from megatron.core.transformer.cuda_graphs import create_cudagraphs, set_current_microbatch
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.multimodule_communicator import MultiModulePipelineCommunicator
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
import torch.distributed as _dist
from torch.autograd.variable import Variable
import torch
from typing import Callable, Dict, Iterator, List, Optional, Union
from functools import partial
import os


def _pp_schedule(config):
    return getattr(config, 'pipeline_schedule', None) or os.environ.get('PIPELINE_SCHEDULE', '1f1b')


_TRACE = []


def _trace(kind, mb, chunk):
    if os.environ.get('PP_TRACE'):
        _TRACE.append((parallel_state.get_pipeline_model_parallel_rank(
        ), kind, int(mb), int(chunk or 0)))


# Cached (pg_fwd, pg_bwd). new_group() is collective over the default group, so
# it must be called by every rank in the same order -> build once, reuse.
_ZB_DIR_GROUPS = None


def _zb_dir_groups(p2p_communicator, config):
    """Two NCCL communicators: one per pipeline direction.

    A single PG serialises F and B on its internal NCCL stream, which deadlocks
    the asymmetric ZB warmup once a payload is large enough to need rendezvous.
    Splitting by direction gives each chain its own stream; each PG then sees a
    matched FIFO order (F order is identical across ranks, B runs in mb order),
    and both chains are rooted at a send-only rank, so no cycle can form.
    """
    global _ZB_DIR_GROUPS
    if _ZB_DIR_GROUPS is not None:
        return _ZB_DIR_GROUPS

    pp_group = p2p_communicator.pp_group
    ranks = torch.distributed.get_process_group_ranks(pp_group)
    pg_fwd = torch.distributed.new_group(ranks)
    pg_bwd = torch.distributed.new_group(ranks)

    dev = torch.cuda.current_device()
    dt = config.pipeline_dtype
    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank

    def _warm(pg, fwd):
        # NCCL creates a peer connection lazily inside ncclGroupEnd(), and that
        # setup blocks until the peer posts the matching op. Warm each pg in the
        # direction it is actually used, or the first real op deadlocks there.
        ops = []
        if fwd:
            if not is_first:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
            if not is_last:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
        else:
            if not is_last:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
            if not is_first:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
        if ops:
            for r in _dist.batch_isend_irecv(ops):
                r.wait()
        torch.cuda.synchronize()

    _warm(pg_fwd, True)
    _warm(pg_bwd, False)
    _ZB_DIR_GROUPS = (pg_fwd, pg_bwd)
    return _ZB_DIR_GROUPS


# Cached {(chunk, fwd): pg} for ZB-V. Four independent chains; see _zbv_pred.
_ZBV_DIR_GROUPS = None


def _zbv_pred(chunk, fwd):
    """True  -> this chain flows low->high rank  (send next, recv prev)
       False -> this chain flows high->low rank  (send prev, recv next)

    chunk0 runs rank0->rank p-1 in forward, chunk1 runs the other way, so the
    wire direction is the XNOR of (chunk is 0) and (this is a forward pass).
    """
    return (chunk == 0) == fwd


def _zbv_dir_groups(p2p_communicator, config):
    """One NCCL communicator per (chunk, direction) chain.

    chunk0-F and chunk1-B share the r -> r+1 wire (and chunk0-B / chunk1-F share
    r -> r-1). On one communicator they would cross-match AND serialise on the
    PG's internal NCCL stream. Four groups keep each chain independent.
    """
    global _ZBV_DIR_GROUPS
    if _ZBV_DIR_GROUPS is not None:
        return _ZBV_DIR_GROUPS

    pp_group = p2p_communicator.pp_group
    ranks = torch.distributed.get_process_group_ranks(pp_group)
    groups = {}
    # new_group() is collective over the default group: same order on every rank.
    for chunk in (0, 1):
        for fwd in (True, False):
            groups[(chunk, fwd)] = torch.distributed.new_group(ranks)

    dev = torch.cuda.current_device()
    dt = config.pipeline_dtype
    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank

    def _warm(pg, pred):
        # NCCL connects a peer pair lazily inside ncclGroupEnd(), and that connect
        # blocks until the peer posts the matching op. Warm each pg in the exact
        # direction it will be used or the first real op wedges there.
        ops = []
        if pred:
            if not is_first:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
            if not is_last:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
        else:
            if not is_last:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
            if not is_first:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
        if ops:
            for r in _dist.batch_isend_irecv(ops):
                r.wait()
        torch.cuda.synchronize()

    for (chunk, fwd), pg in groups.items():
        _warm(pg, _zbv_pred(chunk, fwd))

    import os as _os
    if _os.environ.get('ZBV_DEBUG') == '1':
        _r = torch.distributed.get_rank()
        for (chunk, fwd), pg in groups.items():
            print(f"[PG rank{_r}] key=(c{chunk},fwd={fwd}) name={pg.group_name}",
                  flush=True)

    _ZBV_DIR_GROUPS = groups
    return _ZBV_DIR_GROUPS


# Types
Shape = Union[List[int], torch.Size]


def get_forward_backward_func(pp_size: Optional[int] = None, vp_size: Optional[int] = None):
    """Retrieves the appropriate forward_backward function given the
    configuration of parallel_state.

    Returns a function that will perform all of the forward and
    backward passes of the model given the pipeline model parallel
    world size and virtual pipeline model parallel world size in the
    global parallel_state.

    Note that if using sequence parallelism, the sequence length component of
    the tensor shape is updated to original_sequence_length /
    tensor_model_parallel_world_size.

    The function returned takes the following arguments:

    forward_step_func (required): A function that takes a data
        iterator and a model as its arguments and return the model's
        forward output and the loss function. The loss function should
        take one torch.Tensor and return a torch.Tensor of loss and a
        dictionary of string -> torch.Tensor.

        A third argument, checkpoint_activations_microbatch, indicates
        that the activations for this microbatch should be
        checkpointed. A None value for this argument indicates that
        the default from the configuration should be used. This is
        used when the
        num_microbatches_with_partial_activation_checkpoints is used.

        For example:

        def loss_func(loss_mask, output_tensor):
            losses = output_tensor.float()
            loss_mask = loss_mask.view(-1).float()
            loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

            # Reduce loss for logging.
            averaged_loss = average_losses_across_data_parallel_group([loss])

            return loss, {'lm loss': averaged_loss[0]}

        def forward_step(data_iterator, model):
            data, loss_mask = next(data_iterator)
            output = model(data)
            return output, partial(loss_func, loss_mask)


        forward_backward_func(forward_step_func=forward_step, ...)


    data_iterator (required): an iterator over the data, will be
        passed as is to forward_step_func. Expected to be a list of
        iterators in the case of interleaved pipeline parallelism.

    model (required): the actual model. Expected to be a list of modules in the case of interleaved
        pipeline parallelism. Must be a (potentially wrapped) megatron.core.models.MegatronModule.

    num_microbatches (int, required):
        The number of microbatches to go through

    seq_length (int, required): Sequence length of the current global batch. If this is a dual-stack
        transformer, this is the encoder's sequence length. This is ignored if variable_seq_lengths
        in the config is True. Otherwise, each microbatch in the current global batch size must use
        this sequence length.

    micro_batch_size (int, required): The number of sequences in a microbatch.

    decoder_seq_length (int, optional): The sequence length for the decoder in a dual-stack
        transformer. This is ignored for a single-stack transformer.

    forward_only (optional, default = False): Perform only the forward step.

    collect_non_loss_data (optional, bool, default=False): TODO.

    first_val_step (bool, optional): Is the first step of the validation phase. Used by
        Transformer Engine modules to only update their fp8 weights only on the first validation
        step.

    adjust_tensor_shapes_fn (Callable, optional): A function that adjusts the receive and send
        tensor shapes. Only applicable in forward_backward_pipelining_without_interleaving for now.
        Takes in a list of receive shapes and a list of send shapes and returns the adjusted
        respective list of shapes. Thus it is not used in the other forward-backward functions
        which have different shape handling.

    force_all_reduce (bool, optional): If true, force use of all-reduce for gradient reduction
        instead of reduce-scatter (if using distributed optimizer) in this iteration to ensure all
        data-parallel ranks have fully reduced gradients. This is useful for easier wgrad saving
        (can just inspect DP replica 0 to get full set of wgrads for entire model).

    Args:
        pp_size (Optional[int]): Pipeline model parallel size to use.
        vp_size (Optional[int]): Virtual pipeline model parallel size to use.
            If both pp_size and vp_size are None, both values fall back to parallel_state.
            Otherwise, provided values are used as-is and None is treated as an explicit input.

    """
    if pp_size is None and vp_size is None:
        pp_size = parallel_state.get_pipeline_model_parallel_world_size()
        vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

    if pp_size > 1:
        _sched = os.environ.get('PIPELINE_SCHEDULE', '1f1b')
        if _sched == 'hanayo':
            forward_backward_func = forward_backward_hanayo_pipelining
        elif _sched == 'dualpipev':
            forward_backward_func = forward_backward_dualpipev_pipelining
        elif _sched == 'bitpipe':
            forward_backward_func = forward_backward_bitpipe_pipelining
        elif _sched == 'chimera':
            forward_backward_func = forward_backward_chimera_pipelining
        elif _sched == 'tessel_x':
            # SAME executor as chimera: same placement, same 2 chunks, same
            # wire directions, same replica all-reduce. Only the node ORDER
            # differs, and the executor is comm-node-driven.
            forward_backward_func = forward_backward_chimera_pipelining
        elif _sched in ('zb_h1', 'zb_h2'):
            forward_backward_func = partial(
                forward_backward_zb_pipelining, zb_policy=_sched)
        elif _sched == 'dynapipe_wfc':
            forward_backward_func = partial(
                forward_backward_zb_pipelining, zb_policy=_sched)
        elif _sched == '1f1b_bw':
            forward_backward_func = partial(
                forward_backward_zb_pipelining, zb_policy=_sched)
        elif _sched == 'zb_v':
            forward_backward_func = forward_backward_zbv_pipelining
        elif _sched in ('v_min', 'v_half'):
            forward_backward_func = partial(forward_backward_vshape_pipelining,
                                            zbv_mem_setup=_sched)
        elif vp_size is not None:
            forward_backward_func = forward_backward_pipelining_with_interleaving
        else:
            forward_backward_func = forward_backward_pipelining_without_interleaving

        # Falling through to a stock executor is the zb_h2/zb_h2_exec failure mode:
        # a different schedule runs, nothing errors, the measurement is silently
        # wrong. Assert instead of trusting the chain above.
        assert not (
            _sched in ('zb_h1', 'zb_h2', 'zb_v', 'v_min',
                       'v_half', 'chimera', 'tessel_x', 'bitpipe', 'dualpipev', 'hanayo', 'dynapipe_wfc', '1f1b_bw')
            and forward_backward_func in (
                forward_backward_pipelining_with_interleaving,
                forward_backward_pipelining_without_interleaving)
        ), (f"PIPELINE_SCHEDULE={_sched!r} fell through to the stock executor "
            f"({forward_backward_func.__name__}); its custom routing branch is missing")
    else:
        forward_backward_func = forward_backward_no_pipelining
    return forward_backward_func


def deallocate_output_tensor(out, deallocate_pipeline_outputs=False):
    '''Pseudo-deallocate (i.e., set to scalar) the output tensor's '.data' field.

    This method should be called right after the output tensor has been
    sent to the next pipeline stage. At this point, the output tensor is
    only useful for its '.grad_fn' field, and not its '.data'.

    Supports multiple formats:
    - torch.Tensor: Deallocates the tensor directly
    - List[Tensor]: Recursively deallocates each element
    - Dict[str, Tensor]: Recursively deallocates each value (for multi-module pipelines)
    '''
    if (out is None) or (not deallocate_pipeline_outputs):
        return

    # Handle dict format (multi-module pipelines)
    if isinstance(out, dict):
        for value in out.values():
            deallocate_output_tensor(value, deallocate_pipeline_outputs)
        return

    # Handle list format
    if isinstance(out, list):
        for item in out:
            deallocate_output_tensor(item, deallocate_pipeline_outputs)
        return

    # Base case: deallocate tensor
    assert isinstance(
        out, torch.Tensor), "expected Tensor, found %s." % type(out).__name__
    assert out._base is None, "counter-productive to free a view of another tensor."
    out.data = torch.empty((1,), device=out.device, dtype=out.dtype)


def custom_backward(output, grad_output):
    '''Directly call C++ autograd engine.

    To make the 'deallocate_output_tensor' (above) optimization work, the C++
    autograd engine must be called directly, bypassing Pytorch's
    torch.autograd.backward. Pytorch's 'backward' checks that the output and
    grad have the same shape, while C++'s 'backward' does not.
    '''

    assert output.numel() == 1, "output should be pseudo-'freed' in schedule, to optimize memory"
    assert isinstance(output, torch.Tensor), "output == '%s'." % type(
        output).__name__
    assert isinstance(grad_output, (torch.Tensor, type(None))), (
        "grad_output == '%s'." % type(grad_output).__name__
    )

    # Handle scalar output
    if grad_output is None:
        assert output.numel() == 1, "implicit grad requires scalar output."
        grad_output = torch.ones_like(
            output, memory_format=torch.preserve_format)

    # Call c++ engine [ see torch/csrc/autograd/python_engine.cpp ]
    Variable._execution_engine.run_backward(
        tensors=(output,),
        grad_tensors=(grad_output,),
        keep_graph=False,
        create_graph=False,
        inputs=tuple(),
        allow_unreachable=True,
        accumulate_grad=True,
    )


def forward_step_calc_loss(
    model,
    output_tensor,
    loss_func,
    config,
    vp_stage,
    collect_non_loss_data,
    num_microbatches,
    forward_data_store,
    cp_group_size=None,
    is_last_stage=None,
):
    """Calculate the loss and number of tokens for forward_step()"""

    from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler

    model_vp_stage = getattr(model, "vp_stage", None)
    if vp_stage is not None and model_vp_stage is not None:
        assert (
            vp_stage == model_vp_stage
        ), f"vp_stage ({vp_stage}) doesn't match model_vp_stage ({model_vp_stage})"

    if cp_group_size is None and is_last_stage is None:
        # fallback to parallel state
        cp_group_size = parallel_state.get_context_parallel_world_size()
        is_last_stage = parallel_state.is_pipeline_last_stage(
            ignore_virtual=False, vp_stage=vp_stage
        )
    else:
        assert is_last_stage is not None, "is_last_stage must be provided"
        if is_last_stage:
            assert cp_group_size is not None, "cp_group_size must be provided on last stage"

    num_tokens = torch.tensor(0, dtype=torch.int)
    if is_last_stage:
        if loss_func is None:
            forward_data_store.append(output_tensor)
        elif not collect_non_loss_data:
            outputs = loss_func(output_tensor)
            if len(outputs) == 3:
                output_tensor, num_tokens, loss_reduced = outputs
                if not config.calculate_per_token_loss:
                    # Protect against division by zero when all tokens are masked
                    #   in a microbatch.
                    output_tensor /= torch.clamp(num_tokens, min=1)
                    output_tensor /= num_microbatches
            else:
                # preserve legacy loss averaging behavior (ie, over the number of microbatches)
                assert len(outputs) == 2
                output_tensor, loss_reduced = outputs
                output_tensor *= cp_group_size
                output_tensor /= num_microbatches
            forward_data_store.append(loss_reduced)
        else:
            data = loss_func(output_tensor, non_loss_data=True)
            forward_data_store.append(data)

    if config.timers is not None:
        config.timers('forward-compute').stop()

    # Set the loss scale for the auxiliary loss of the MoE layer.
    # Since we use a trick to do backward on the auxiliary loss, we need to set the scale
    # explicitly.
    if hasattr(config, 'num_moe_experts') and config.num_moe_experts is not None:
        # Calculate the loss scale based on the grad_scale_func if available, else default to 1.
        loss_scale = (
            config.grad_scale_func(torch.ones(1, device=output_tensor.device))
            if config.grad_scale_func is not None
            else torch.ones(1, device=output_tensor.device)
        )
        # Set the loss scale
        if config.calculate_per_token_loss:
            MoEAuxLossAutoScaler.set_loss_scale(loss_scale)
        else:
            cp_size_for_scaling = cp_group_size if cp_group_size is not None else 1
            MoEAuxLossAutoScaler.set_loss_scale(
                loss_scale * cp_size_for_scaling / num_microbatches)

    # Set the loss scale for Multi-Token Prediction (MTP) loss.
    if hasattr(config, 'mtp_num_layers') and config.mtp_num_layers is not None:
        # Calculate the loss scale based on the grad_scale_func if available, else default to 1.
        loss_scale = (
            config.grad_scale_func(torch.ones(1, device=output_tensor.device))
            if config.grad_scale_func is not None
            else torch.ones(1, device=output_tensor.device)
        )
        # Set the loss scale
        if config.calculate_per_token_loss:
            MTPLossAutoScaler.set_loss_scale(loss_scale)
        else:
            MTPLossAutoScaler.set_loss_scale(loss_scale / num_microbatches)

    return output_tensor, num_tokens


def forward_step(
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    input_tensor,
    forward_data_store,
    config,
    cp_group_size,
    collect_non_loss_data=False,
    checkpoint_activations_microbatch=None,
    is_first_microbatch=False,
    current_microbatch=None,
    vp_stage=None,
    is_last_stage=True,
):
    """Forward step for passed-in model.

    If it is the first stage, the input tensor is obtained from the data_iterator.
    Otherwise, the passed-in input_tensor is used.

    Args:
        forward_step_func (callable):
            The forward step function for the model that takes the
            data iterator as the first argument, and model as the second.
            This user's forward step is expected to output a tuple of two elements:

                1. The output object from the forward step. This output object needs to be a
                    tensor or some kind of collection of tensors. The only hard requirement
                    for this object is that it needs to be acceptible as input into the second
                    function.
                2. A function to reduce (optionally) the output from the forward step. This
                    could be a reduction over the loss from the model, it could be a function that
                    grabs the output from the model and reformats, it could be a function that just
                    passes through the model output. This function must have one of the following
                    patterns, and depending on the pattern different things happen internally:

                        a. A tuple of reduced loss and some other data. Note that in this case
                            the first argument is divided by the number of global microbatches,
                            assuming it is a loss, so that the loss is stable as a function of
                            the number of devices the step is split across.
                        b. A triple of reduced loss, number of tokens, and some other data. This
                            is similar to case (a), but the loss is further averaged across the
                            number of tokens in the batch. If the user is not already averaging
                            across the number of tokens, this pattern is useful to use.
                        c. Any arbitrary data the user wants (eg a dictionary of tensors, a list
                            of tensors, etc in the case of inference). To trigger case 3 you need
                            to specify `collect_non_loss_data=True` and you may also want to
                            specify `forward_only=True` in the call to the parent forward_backward
                            function.
        data_iterator (iterator):
            The data iterator.
        model (nn.Module):
            The model to perform the forward step on.
        num_microbatches (int):
            The number of microbatches.
        input_tensor (Tensor or list[Tensor]):
            The input tensor(s) for the forward step.
        forward_data_store (list):
            The list to store the forward data. If you go down path 2.a or
            2.b for the return of your forward reduction function then this will store only the
            final dimension of the output, for example the metadata output by the loss function.
            If you go down the path of 2.c then this will store the entire output of the forward
            reduction function applied to the model output.
        config (object):
            The configuration object.
        collect_non_loss_data (bool, optional):
            Whether to collect non-loss data. Defaults to False.
            This is the path to use if you want to collect arbitrary output from the model forward,
            such as with inference use cases. Defaults to False.
        checkpoint_activations_microbatch (int, optional):
            The microbatch to checkpoint activations.
            Defaults to None.
        is_first_microbatch (bool, optional):
            Whether it is the first microbatch. Defaults to False.
        current_microbatch (int, optional):
            The current microbatch. Defaults to None.
        vp_stage (int, optional):
            The virtual pipeline stage. Defaults to None.
        is_last_stage (bool, optional):
            Whether it is the last stage. Defaults to True.
            Also considering virtual stages.
            In case of PP/VPP, is_last_stage/is_vp_last_stage.

    Returns:
        Tensor or list[Tensor]: The output object(s) from the forward step.
        Tensor: The number of tokens.
    """
    from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler

    if config.timers is not None:
        config.timers('forward-compute', log_level=2).start()

    if is_first_microbatch and hasattr(model, 'set_is_first_microbatch'):
        model.set_is_first_microbatch()
    if current_microbatch is not None:
        set_current_microbatch(model, current_microbatch)

    unwrap_output_tensor = False
    if not isinstance(input_tensor, list):
        input_tensor = [input_tensor]
        unwrap_output_tensor = True

    set_input_tensor = get_attr_wrapped_model(model, "set_input_tensor")
    set_input_tensor(input_tensor)

    if config.enable_autocast:
        context_manager = torch.autocast("cuda", dtype=config.autocast_dtype)
    else:
        context_manager = contextlib.nullcontext()
    with context_manager:
        if checkpoint_activations_microbatch is None:
            output_tensor, loss_func = forward_step_func(data_iterator, model)
        else:
            output_tensor, loss_func = forward_step_func(
                data_iterator, model, checkpoint_activations_microbatch
            )
    output_tensor, num_tokens = forward_step_calc_loss(
        model,
        output_tensor,
        loss_func,
        config,
        vp_stage,
        collect_non_loss_data,
        num_microbatches,
        forward_data_store,
        cp_group_size,
        is_last_stage,
    )
    _trace('F', current_microbatch, vp_stage)

    if unwrap_output_tensor:
        return output_tensor, num_tokens
    return [output_tensor], num_tokens


def backward_step(input_tensor, output_tensor, output_tensor_grad, config):
    """Backward step through passed-in output tensor.

    If last stage, output_tensor_grad is None, otherwise gradient of loss
    with respect to stage's output tensor.

    Returns gradient of loss with respect to input tensor (None if first stage)."""

    # NOTE: This code currently can handle at most one skip connection. It
    # needs to be modified slightly to support arbitrary numbers of skip
    # connections.

    if config.timers is not None:
        config.timers('backward-compute', log_level=2).start()

    # Retain the grad on the input_tensor.
    unwrap_input_tensor_grad = False
    if not isinstance(input_tensor, list):
        input_tensor = [input_tensor]
        unwrap_input_tensor_grad = True
    for x in input_tensor:
        if x is not None:
            x.retain_grad()

    if not isinstance(output_tensor, list):
        output_tensor = [output_tensor]
    if not isinstance(output_tensor_grad, list):
        output_tensor_grad = [output_tensor_grad]

    # Backward pass.
    if output_tensor_grad[0] is None and config.grad_scale_func is not None:
        output_tensor[0] = config.grad_scale_func(output_tensor[0])

    # In multi-modal models like VLM, some batches may not have images.
    # When no image is present, the vision encoder (as a separate pipeline stage)
    # will not participate in the computation.
    # This results in a tensor that does not require gradients.
    # In such cases, we intentionally skip the backward pass while preserving zero gradients.
    if output_tensor[0].requires_grad:
        if config.deallocate_pipeline_outputs:
            custom_backward(output_tensor[0], output_tensor_grad[0])
        else:
            torch.autograd.backward(
                output_tensor[0], grad_tensors=output_tensor_grad[0])

    # Collect the grad of the input_tensor.
    input_tensor_grad = [None]
    if input_tensor is not None:
        input_tensor_grad = []
        for x in input_tensor:
            if x is None:
                input_tensor_grad.append(None)
            else:
                input_tensor_grad.append(x.grad)

    if unwrap_input_tensor_grad:
        input_tensor_grad = input_tensor_grad[0]

    if config.timers is not None:
        config.timers('backward-compute').stop()

    return input_tensor_grad


def backward_step_multimodule(
    input_tensor: Dict[str, torch.Tensor],
    output_tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
    output_tensor_grad: Optional[Dict[str, torch.Tensor]],
    config,
    language_model_module_name: str,
) -> Dict[str, torch.Tensor]:
    """Backward step for multi-module pipelines.

    In multi-module pipelines, tensors are organized as dictionaries with
    module names as keys. Each module's backward pass is performed independently.
    """
    # Retain gradients on all input tensors.
    for module_name, tensor in input_tensor.items():
        if isinstance(tensor, list):
            tensor = tensor[0]
        if tensor is not None:
            tensor.retain_grad()

    # Last stage: output_tensor is a scalar loss from the language model.
    # Associate it with the language_model_module_name.
    if not isinstance(output_tensor, dict):
        output_tensor = {language_model_module_name: output_tensor}

    # Handle output_tensor_grad: None (last stage) or dict (intermediate stages).
    if not output_tensor_grad:
        output_tensor_grad = {key: None for key in output_tensor.keys()}

    # Apply grad scaling if needed (for last stage only).
    for module_name in output_tensor.keys():
        if output_tensor_grad[module_name] is None and config.grad_scale_func is not None:
            output_tensor[module_name] = config.grad_scale_func(
                output_tensor[module_name])

    # Perform backward pass for each module.
    for module_name in output_tensor.keys():
        output_tensor_module = output_tensor[module_name]
        output_tensor_grad_module = output_tensor_grad[module_name]

        # In multi-modal models like VLM, some batches may not have images.
        # In such cases, skip backward while preserving zero gradients.
        if output_tensor_module is not None and output_tensor_module.requires_grad:
            if config.deallocate_pipeline_outputs:
                custom_backward(output_tensor_module,
                                output_tensor_grad_module)
            else:
                torch.autograd.backward(
                    output_tensor_module, grad_tensors=output_tensor_grad_module
                )

    # Collect gradients for input tensors.
    input_tensor_grad = {}
    for module_name, tensor in input_tensor.items():
        if isinstance(tensor, list):
            tensor = tensor[0]
        if tensor is None:
            input_tensor_grad[module_name] = None
        else:
            input_tensor_grad[module_name] = tensor.grad

    return input_tensor_grad


def check_first_val_step(first_val_step, forward_only, cond):
    """Check if it is the first validation step."""
    if (first_val_step is not None) and forward_only:
        return first_val_step and cond
    else:
        return cond


def forward_backward_no_pipelining(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,  # unused
    micro_batch_size: int,  # unused
    decoder_seq_length: Optional[int] = None,  # unused
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,  # unused
    p2p_communicator: Optional[P2PCommunicator] = None,  # unused
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run forward and backward passes with no pipeline parallelism"""

    if pg_collection is None:
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.cp = cp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.pp = pp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )

    elif pg_collection is not None:
        assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
        assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"

    if isinstance(model, list):
        assert len(
            model) == 1, "non-pipeline-parallel schedule does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]
    assert (
        adjust_tensor_shapes_fn is None
    ), "adjust_tensor_shapes_fn is not supported for non-pipeline-parallel schedule"

    config = get_model_config(model)
    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext

    model_type = get_model_type(model)

    forward_data_store = []
    input_tensor, output_tensor_grad = None, None
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    if config.overlap_moe_expert_parallel_comm and not forward_only:
        forward_data_store, total_num_tokens = combined_1f1b_schedule_for_no_pipelining(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            output_tensor_grad,
            forward_data_store,
            config,
            collect_non_loss_data,
            first_val_step,
            forward_only,
            no_sync_func,
            total_num_tokens,
            partial(check_first_val_step, first_val_step, forward_only),
        )
    elif config.hybrid_context_parallel:
        forward_data_store, total_num_tokens = hybrid_context_parallel_forward_backward(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            output_tensor_grad,
            forward_data_store,
            config,
            collect_non_loss_data,
            first_val_step,
            forward_only,
            no_sync_func,
            total_num_tokens,
            check_first_val_step,
            model_type,
        )
    else:
        with no_sync_func():
            for i in range(num_microbatches - 1):
                output_tensor, num_tokens = forward_step(
                    forward_step_func,
                    data_iterator,
                    model,
                    num_microbatches,
                    input_tensor,
                    forward_data_store,
                    config,
                    pg_collection.cp.size(),
                    collect_non_loss_data,
                    is_first_microbatch=check_first_val_step(
                        first_val_step, forward_only, i == 0),
                    current_microbatch=i,
                )
                total_num_tokens += num_tokens
                if not forward_only:
                    backward_step(input_tensor, output_tensor,
                                  output_tensor_grad, config)
        # Run computation for last microbatch out of context handler (want to
        # synchronize gradients).
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            pg_collection.cp.size(),
            collect_non_loss_data,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, num_microbatches == 1
            ),
            current_microbatch=num_microbatches - 1,
        )

        total_num_tokens += num_tokens

        if not forward_only:
            backward_step(input_tensor, output_tensor,
                          output_tensor_grad, config)

    if config.finalize_model_grads_func is not None and not forward_only:
        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism and layernorm all-reduce for sequence parallelism).
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        off_interface.reset()

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if (
        hasattr(config, 'cuda_graph_impl')
        and config.cuda_graph_impl == "local"
        and CudaGraphScope.full_iteration not in config.cuda_graph_scope
    ):
        create_cudagraphs()

    return forward_data_store


def clear_embedding_activation_buffer(config, model, is_last_stage):
    """Clear embedding activation buffer."""

    if is_last_stage and config.defer_embedding_wgrad_compute:
        if isinstance(model, list):
            embedding_module = get_attr_wrapped_model(
                model[-1], 'post_process', return_model_obj=True
            )
        else:
            embedding_module = get_attr_wrapped_model(
                model, 'post_process', return_model_obj=True)

        # Need to ensure no stray activations exists in this buffer
        embedding_module.embedding_activation_buffer.clear()

        return embedding_module
    else:
        return None


def finish_embedding_wgrad_compute(config, embedding_module, is_last_stage, tp_group):
    """Finish embedding wgrad compute."""
    if is_last_stage and config.defer_embedding_wgrad_compute:
        embedding_activation_buffer = embedding_module.embedding_activation_buffer
        grad_output_buffer = embedding_module.grad_output_buffer
        weight = (
            embedding_module.output_layer.weight
            if embedding_module.share_embeddings_and_output_weights
            else embedding_module.shared_embedding_or_output_weight()
        )

        drain_embedding_wgrad_compute(
            config, embedding_activation_buffer, grad_output_buffer, weight, tp_group
        )


def get_pp_rank_microbatches(
    num_microbatches,
    num_model_chunks,
    microbatch_group_size_per_vp_stage,
    forward_only=False,
    overlap_moe_expert_parallel_comm=False,
    p2p_communicator: Optional[P2PCommunicator] = None,
):
    """Get the number of total, warmup, and remaining microbatches in PP scheduling."""
    if p2p_communicator is not None:
        pipeline_parallel_size = p2p_communicator.pp_group.size()
        pipeline_parallel_rank = p2p_communicator.pp_group.rank()
        virtual_pipeline_parallel_size = p2p_communicator.virtual_pipeline_model_parallel_size
    else:
        pipeline_parallel_size = parallel_state.get_pipeline_model_parallel_world_size()
        pipeline_parallel_rank = parallel_state.get_pipeline_model_parallel_rank()
        virtual_pipeline_parallel_size = (
            parallel_state.get_virtual_pipeline_model_parallel_world_size()
        )

    total_num_microbatches = num_microbatches * num_model_chunks
    are_all_microbatches_in_warmup = False

    if forward_only:
        num_warmup_microbatches = total_num_microbatches
    elif pipeline_parallel_size > 1:
        if virtual_pipeline_parallel_size is None:
            # forward_backward_pipelining_without_interleaving
            num_warmup_microbatches = pipeline_parallel_size - pipeline_parallel_rank - 1
        else:
            # forward_backward_pipelining_with_interleaving
            # Run (num_model_chunks-1)*microbatch_group_size_per_vp_stage on
            # all workers, followed by more microbatches after depending on
            # stage ID (more forward passes for earlier stages, later stages can
            # immediately start with 1F1B).
            num_warmup_microbatches = (
                pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
            num_warmup_microbatches += (num_model_chunks - 1) * \
                microbatch_group_size_per_vp_stage
            # When enabling overlap_moe_expert_parallel_comm, we schedule one extra micro-batch
            # forward step before the 1f1b stages. This is needed to ensure the forward
            # and backward computations are independent in all 1f1b steps.
            if overlap_moe_expert_parallel_comm:
                num_warmup_microbatches = num_warmup_microbatches + 1
    else:
        # forward_backward_no_pipelining
        # This path is only used for cuda graph capturing compatibility for the PP=1 case.
        num_warmup_microbatches = 0

    if num_warmup_microbatches >= total_num_microbatches:
        num_warmup_microbatches = total_num_microbatches
        are_all_microbatches_in_warmup = True
    num_microbatches_remaining = total_num_microbatches - num_warmup_microbatches

    return (
        total_num_microbatches,
        are_all_microbatches_in_warmup,
        num_warmup_microbatches,
        num_microbatches_remaining,
    )


def get_schedule_table(num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage):
    """Get the schedule table for PP scheduling."""
    schedule_table = []
    for min_microbatch_id_in_group in range(
        0, num_microbatches, microbatch_group_size_per_vp_stage
    ):
        if min_microbatch_id_in_group + microbatch_group_size_per_vp_stage >= num_microbatches:
            # Construct schedule for the last microbatch group
            schedule_table.extend(
                [
                    (microbatch_id, model_chunk_id)
                    for model_chunk_id in range(num_model_chunks)
                    for microbatch_id in range(min_microbatch_id_in_group, num_microbatches)
                ]
            )
        else:
            # Construct schedule for other microbatch groups
            schedule_table.extend(
                [
                    (microbatch_id, model_chunk_id)
                    for model_chunk_id in range(num_model_chunks)
                    for microbatch_id in range(
                        min_microbatch_id_in_group,
                        min_microbatch_id_in_group + microbatch_group_size_per_vp_stage,
                    )
                ]
            )
    return schedule_table


def forward_backward_pipelining_with_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,  # unused
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run interleaved 1F1B schedule (model split into model chunks), with
    communication between pipeline stages as needed.

    Returns dictionary with losses if the last stage, empty dict otherwise."""

    # Convention used in this function:
    # num_microbatches for number of microbatches per pipeline stage;
    # num_model_chunks for virtual pipeline size;
    # then total_num_microbatches = num_microbatches * num_model_chunks.
    # Their corresponding index variables are
    # microbatch_id in [0, num_microbatches)
    # model_chunk_id in [0, num_model_chunks)
    # virtual_microbatch_id in [0, total_num_microbatches)

    config = get_model_config(model[0])
    if _pp_schedule(config) == 'looped_bfs':
        config.microbatch_group_size_per_vp_stage = num_microbatches
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)

        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.cp = cp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.pp = pp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )

    elif p2p_communicator is not None and pg_collection is not None:
        model_type = get_model_type(model[0])
        assert hasattr(p2p_communicator,
                       'config'), "p2p_communicator must have a config"
        assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
        assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()
    else:
        raise ValueError(
            "Invalid combination of p2p_communicator, pg_collection"
            " provide none or provide all the process groups"
        )

    assert isinstance(
        model, list), "interleaved pipeline parallelism expected model chunking"
    assert all(isinstance(chunk, torch.nn.Module)
               for chunk in model), "invalid model chunking"
    assert isinstance(
        data_iterator, list
    ), "interleaved pipeline parallelism expected each model chunk to have a data iterator"
    assert (
        adjust_tensor_shapes_fn is None
    ), "adjust_tensor_shapes_fn is not supported for interleaved pipeline parallelism"

    if config.overlap_p2p_comm and config.batch_p2p_comm:
        raise ValueError(
            "Can not use both overlap_p2p_comm and batch_p2p_comm")

    # Needed only when gradients are finalized in M-Core
    if config.finalize_model_grads_func is not None and not forward_only:
        # vp is ignored for clear_embedding_activation_buffer
        embedding_module = clear_embedding_activation_buffer(
            config, model, is_pp_last_stage(p2p_communicator.pp_group)
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):

        def multi_no_sync():
            stack = contextlib.ExitStack()
            for model_chunk_no_sync_func in config.no_sync_func:
                stack.enter_context(model_chunk_no_sync_func())
            return stack

        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    if config.grad_sync_func is not None and not isinstance(config.grad_sync_func, list):
        config.grad_sync_func = [config.grad_sync_func for _ in model]

    if config.param_sync_func is not None and not isinstance(config.param_sync_func, list):
        config.param_sync_func = [config.param_sync_func for _ in model]

    # Disable config.grad_sync_func and config.param_sync_func if only running forward passes.
    # They will be re-enabled at the end of this function.
    grad_sync_func, param_sync_func = None, None
    if forward_only:
        grad_sync_func, param_sync_func = config.grad_sync_func, config.param_sync_func
        config.grad_sync_func, config.param_sync_func = None, None

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Model chunk IDs with synchronized grads
    synchronized_model_chunks = set()

    input_tensors = [[] for _ in range(len(model))]
    output_tensors = [[] for _ in range(len(model))]
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    forward_data_store = []
    output_tensor_grads = None
    if not forward_only:
        output_tensor_grads = [[] for _ in range(len(model))]
    else:
        output_tensor_grads = None

    pipeline_parallel_size = p2p_communicator.pp_group.size()
    pipeline_parallel_rank = p2p_communicator.pp_group.rank()

    if (
        config.microbatch_group_size_per_vp_stage > num_microbatches
        or config.microbatch_group_size_per_vp_stage < pipeline_parallel_size
    ):
        msg = (
            'The number of contiguous micro-batches in a virtual pipeline stage'
            f'should range in [PP={pipeline_parallel_size} , M={num_microbatches}]'
        )
        raise ValueError(msg)

    # If the final micro-batch group has fewer micro-batches than pipeline-parallel size,
    # the pipeline will have dependency bubbles.
    final_microbatch_group_size = num_microbatches % config.microbatch_group_size_per_vp_stage
    if 0 < final_microbatch_group_size < pipeline_parallel_size:
        msg = 'The remainder of M (the total micro-batches) divided by N (number of '
        msg += 'contiguous micro-batches in a virtual pipeline stage) should be 0, '
        msg += 'or larger than or equal to the pipeline-parallel size, but it is '
        msg += f'{final_microbatch_group_size}. '
        msg += 'Otherwise, it introduces dependency bubbles in the pipeline '
        msg += 'and reduces throughput.'
        raise RuntimeError(msg)

    model_type = get_model_type(model[0])

    tensor_shape = [seq_length, micro_batch_size, config.hidden_size]
    tensor_shape[0] = tensor_shape[0] // cp_group.size()
    if config.sequence_parallel:
        tensor_shape[0] = tensor_shape[0] // tp_group.size()

    # Compute number of warmup and remaining microbatches.
    # seems only used for vpp
    num_model_chunks = len(model)
    (
        total_num_microbatches,
        are_all_microbatches_in_warmup,
        num_warmup_microbatches,
        num_microbatches_remaining,
    ) = get_pp_rank_microbatches(
        num_microbatches,
        num_model_chunks,
        config.microbatch_group_size_per_vp_stage,
        forward_only=forward_only,
        overlap_moe_expert_parallel_comm=config.overlap_moe_expert_parallel_comm,
        p2p_communicator=p2p_communicator,
    )

    if _pp_schedule(config) == 'looped_bfs':
        num_warmup_microbatches = total_num_microbatches
        are_all_microbatches_in_warmup = True
        num_microbatches_remaining = 0

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations.
    # Micro-batches with the ids less than 'num_microbatches_with_partial_activation_checkpoints'
    # checkpoint partial Transformer layers (or skip checkpointing) and
    # the rest of micro-batches within a window of micro-batches checkpoint
    # all Transformer layers. The window of micro-batches is set by the maximum
    # outstanding backpropagations and becomes smaller at later pipeline stages.
    # Please refer the appendix C in https://arxiv.org/pdf/2205.05198.pdf
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    # Synchronize params for first two model chunks
    if config.param_sync_func is not None:
        config.param_sync_func[0](model[0].parameters())
        config.param_sync_func[1](model[1].parameters())

    # Create a tunable schedule lookup table.
    # The schedule lookup table uses the virtual_microbatch_id to find the corresponding
    # microbatch_id and model_chunk_id. For example, the tunable schedule table for
    # PP2 N3M5 with VP2 is constructed as below:
    # virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
    # microbatch_id         | 0 1 2 0 1 2 3 4 3 4
    # model_chunk_id        | 0 0 0 1 1 1 0 0 1 1
    schedule_table = get_schedule_table(
        num_microbatches, len(model), config.microbatch_group_size_per_vp_stage
    )

    # Decouple individual lookup table for microbatch_id and model_chunk_id.
    # For example, the micro-batch table for PP2 N3M5 with VP2 is
    # virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
    # microbatch_id         | 0 1 2 0 1 2 3 4 3 4
    # Similarly, the model chunk table is
    # virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
    # model_chunk_id        | 0 0 0 1 1 1 0 0 1 1
    # Both tables are indexed with virtual_microbatch_id.
    microbatch_id_table, model_chunk_id_table = zip(*schedule_table)

    def get_model_chunk_id(virtual_microbatch_id, forward):
        """Helper method to get the model chunk ID given the iteration number."""
        model_chunk_id = model_chunk_id_table[virtual_microbatch_id %
                                              total_num_microbatches]
        if not forward:
            model_chunk_id = num_model_chunks - model_chunk_id - 1
        return model_chunk_id

    def get_microbatch_id_in_model_chunk(iteration_id, forward):
        """Helper method to get the microbatch_id within model chunk given the iteration number."""
        assert forward
        microbatch_id_in_model_chunk = microbatch_id_table[iteration_id]
        return microbatch_id_in_model_chunk

    def num_released_microbatches(virtual_microbatch_id, model_chunk_id):
        """Helper method to count number of released (i.e. popped from input_tensors)
        microbatches for a model chunk."""
        if forward_only:  # Micro-batch is released after forward prop.
            return model_chunk_id_table[:virtual_microbatch_id].count(model_chunk_id)
        else:  # Micro-batch is released after backward prop.
            # Zero backward prop in warmup.
            if virtual_microbatch_id < num_warmup_microbatches:
                return 0
            else:
                backward_microbatch_id = virtual_microbatch_id - num_warmup_microbatches
                model_chunk_id = num_model_chunks - model_chunk_id - 1
                return model_chunk_id_table[:backward_microbatch_id].count(model_chunk_id)

    def is_first_microbatch_for_model_chunk(virtual_microbatch_id: int) -> bool:
        """Check if an iteration is the first for a model chunk."""
        if virtual_microbatch_id < total_num_microbatches:
            return microbatch_id_table[virtual_microbatch_id] == 0
        else:
            return False

    def is_last_microbatch_for_model_chunk(virtual_microbatch_id: int) -> bool:
        """Check if an iteration is the last for a model chunk."""
        if virtual_microbatch_id < total_num_microbatches:
            return microbatch_id_table[virtual_microbatch_id] == num_microbatches - 1
        else:
            return False

    def recv_tensor_from_previous_stage(virtual_microbatch_id, forward):
        """Determine if peers are sending, and where in data structure
        to put received tensors.
        Return a boolean if the pipeline stage expects to recv from peers, and the
        corresponding model_chunk_id for the received tensor.
        """
        recv = True
        # The leading pipeline stage is the first rank in fwd and the last rank in bwd.
        is_leading_pipeline_stage = (
            is_pp_first_stage(p2p_communicator.pp_group)
            if forward
            else is_pp_last_stage(p2p_communicator.pp_group)
        )

        last_model_chunk = (num_model_chunks - 1) if forward else 0

        if is_leading_pipeline_stage:
            # The leading pipeline stage is ahead of the ending pipeline stage
            # (i.e. last rank in fwd and first rank in bwd) by (pipeline_parallel_size - 1).
            # Let's consider bwd as an example with PP 4:
            #       0 1 2 3 ...
            #     0 1 2 3 ...
            #   0 1 2 3 ...
            # 0 1 2 3 ...
            if virtual_microbatch_id < (pipeline_parallel_size - 1):
                # The ending stage has not produced any tensors, so no recv will be initiated.
                recv = False
                next_model_chunk_id = get_model_chunk_id(
                    virtual_microbatch_id + 1, forward)
            else:
                # Find the model chunk of the aligned microbatches in the ending stage.
                # For example, microbatch 0 in the ending stage is aligned with microbatch 3
                # in the leading stage.
                next_model_chunk_id = get_model_chunk_id(
                    virtual_microbatch_id -
                    (pipeline_parallel_size - 1), forward
                )
            # Last model chunk in the final stage does not produce tensors.
            if next_model_chunk_id == last_model_chunk:
                recv = False
            if forward:
                # Model chunk id increases in forward.
                next_model_chunk_id += 1
            else:
                # Model chunk id decreases in backward.
                next_model_chunk_id -= 1
        else:
            next_model_chunk_id = get_model_chunk_id(
                virtual_microbatch_id + 1, forward)

        return recv, next_model_chunk_id

    def forward_step_helper_preprocess(virtual_microbatch_id, model_chunk_id, microbatch_id):
        """Preprocess for forward_step_helper"""
        # launch param synchronization for next model chunk
        # Note: Asynchronous communication tends to slow down compute.
        # To reduce idling from mismatched microbatch times, we launch
        # asynchronous communication at the same time across the
        # pipeline-parallel group.
        if config.param_sync_func is not None:
            param_sync_virtual_microbatch_id = virtual_microbatch_id + pipeline_parallel_rank
            if (
                param_sync_virtual_microbatch_id < total_num_microbatches
                and is_first_microbatch_for_model_chunk(param_sync_virtual_microbatch_id)
            ):
                param_sync_chunk_id = (
                    get_model_chunk_id(
                        param_sync_virtual_microbatch_id, forward=True) + 1
                )
                if 1 < param_sync_chunk_id < num_model_chunks:
                    config.param_sync_func[param_sync_chunk_id](
                        model[param_sync_chunk_id].parameters()
                    )

        # forward step
        if _is_vp_first_stage(vp_stage=model_chunk_id) and is_pp_first_stage(pp_group):
            if len(input_tensors[model_chunk_id]) == len(output_tensors[model_chunk_id]):
                input_tensors[model_chunk_id].append(None)

        # For non-depth-first pipeline schedules, the first rank would buffer multiple received
        # activation tensors for a model chunk until accessed during warmup.
        # This input buffering is needed to overlap the computation with the receipt of
        # the next inputs. To index the proper buffered inputs for forword_step, we use
        # microbatch_id offset with number of released microbatches that have completed backprop.
        offset = num_released_microbatches(
            virtual_microbatch_id, model_chunk_id)
        input_tensor = input_tensors[model_chunk_id][microbatch_id - offset]

        return input_tensor

    def forward_step_helper_postprocess(model_chunk_id, output_tensor, num_tokens):
        """Postprocess for forward_step_helper"""
        output_tensors[model_chunk_id].append(output_tensor)

        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        # If forward-only, no need to save tensors for a backward pass.
        if forward_only:
            # Release the tensor that have completed forward step.
            input_tensors[model_chunk_id].pop(0)
            output_tensors[model_chunk_id].pop()

        return

    def forward_step_helper(virtual_microbatch_id, checkpoint_activations_microbatch):
        """Helper method to run forward step with model split into chunks"""
        model_chunk_id = get_model_chunk_id(
            virtual_microbatch_id, forward=True)
        microbatch_id = get_microbatch_id_in_model_chunk(
            virtual_microbatch_id, forward=True)

        input_tensor = forward_step_helper_preprocess(
            virtual_microbatch_id, model_chunk_id, microbatch_id
        )

        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator[model_chunk_id],
            model[model_chunk_id],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(
                first_val_step,
                forward_only,
                is_first_microbatch_for_model_chunk(virtual_microbatch_id),
            ),
            current_microbatch=microbatch_id,
            vp_stage=model_chunk_id,
            is_last_stage=_is_vp_last_stage(
                vp_stage=model_chunk_id) and is_pp_last_stage(pp_group),
        )

        forward_step_helper_postprocess(
            model_chunk_id, output_tensor, num_tokens)

        return output_tensor

    def backward_step_helper_preprocess(virtual_microbatch_id, model_chunk_id):
        """Preprocess for backward_step_helper"""
        # launch grad synchronization (default)
        if config.grad_sync_func is None and is_last_microbatch_for_model_chunk(
            virtual_microbatch_id
        ):
            enable_grad_sync()
            synchronized_model_chunks.add(model_chunk_id)

        # pylint: disable=E0606
        if _is_vp_last_stage(vp_stage=model_chunk_id) and is_pp_last_stage(pp_group):
            if len(output_tensor_grads[model_chunk_id]) == 0:
                output_tensor_grads[model_chunk_id].append(None)
        input_tensor = input_tensors[model_chunk_id].pop(0)
        output_tensor = output_tensors[model_chunk_id].pop(0)
        output_tensor_grad = output_tensor_grads[model_chunk_id].pop(0)

        return input_tensor, output_tensor, output_tensor_grad

    def backward_step_helper_postprocess(virtual_microbatch_id):
        """Postprocess for backward_step_helper"""
        # launch grad synchronization (custom grad sync)
        # Note: Asynchronous communication tends to slow down compute.
        # To reduce idling from mismatched microbatch times, we launch
        # asynchronous communication at the same time across the
        # pipeline-parallel group.
        if config.grad_sync_func is not None:
            grad_sync_virtual_microbatch_id = virtual_microbatch_id - pipeline_parallel_rank
            if grad_sync_virtual_microbatch_id >= 0 and is_last_microbatch_for_model_chunk(
                grad_sync_virtual_microbatch_id
            ):
                grad_sync_chunk_id = get_model_chunk_id(
                    grad_sync_virtual_microbatch_id, forward=False
                )
                enable_grad_sync()
                config.grad_sync_func[grad_sync_chunk_id](
                    model[grad_sync_chunk_id].parameters())
                synchronized_model_chunks.add(grad_sync_chunk_id)
        disable_grad_sync()

    def backward_step_helper(virtual_microbatch_id):
        """Helper method to run backward step with model split into chunks"""
        nonlocal output_tensor_grads
        model_chunk_id = get_model_chunk_id(
            virtual_microbatch_id, forward=False)
        _trace('B', microbatch_id_table[virtual_microbatch_id %
               total_num_microbatches], model_chunk_id)

        input_tensor, output_tensor, output_tensor_grad = backward_step_helper_preprocess(
            virtual_microbatch_id, model_chunk_id
        )

        input_tensor_grad = backward_step(
            input_tensor, output_tensor, output_tensor_grad, config)

        backward_step_helper_postprocess(virtual_microbatch_id)

        return input_tensor_grad

    def forward_backward_helper_wrapper(
        f_virtual_microbatch_id=None,
        b_virtual_microbatch_id=None,
        pre_forward=None,
        pre_backward=None,
        post_forward=None,
        post_backward=None,
        checkpoint_activations_microbatch=None,
    ):
        """
        wrap forward_helper, backward_helper, and combined_forward_backward_helper in a unified way
        """
        if config.overlap_moe_expert_parallel_comm and not forward_only:  # Combined 1F1B path
            return combined_1f1b_schedule_for_interleaved_pipelining(
                config,
                forward_step_func,
                data_iterator,
                model,
                num_microbatches,
                forward_data_store,
                forward_step_helper_preprocess,
                forward_step_helper_postprocess,
                backward_step_helper_preprocess,
                backward_step_helper_postprocess,
                get_microbatch_id_in_model_chunk,
                get_model_chunk_id,
                partial(check_first_val_step, first_val_step, forward_only),
                is_first_microbatch_for_model_chunk,
                collect_non_loss_data,
                f_virtual_microbatch_id=f_virtual_microbatch_id,
                b_virtual_microbatch_id=b_virtual_microbatch_id,
                pre_forward=pre_forward,
                pre_backward=pre_backward,
                post_forward=post_forward,
                post_backward=post_backward,
            )
        else:  # Conventional interleaved 1F1B path
            forward_output_tensor = None
            backward_input_tensor_grad = None
            # forward pass
            if f_virtual_microbatch_id is not None:
                forward_model_chunk_id = get_model_chunk_id(
                    f_virtual_microbatch_id, forward=True)
                if pre_forward is not None:
                    pre_forward()
                forward_output_tensor = forward_step_helper(
                    f_virtual_microbatch_id, checkpoint_activations_microbatch
                )
                if post_forward is not None:
                    forward_output_tensor = post_forward(forward_output_tensor)

            # Backward pass.
            if b_virtual_microbatch_id is not None:
                backward_model_chunk_id = get_model_chunk_id(
                    b_virtual_microbatch_id, forward=False)
                if pre_backward is not None:
                    pre_backward()
                backward_input_tensor_grad = backward_step_helper(
                    b_virtual_microbatch_id)
                if post_backward is not None:
                    backward_input_tensor_grad = post_backward(
                        backward_input_tensor_grad)
            return forward_output_tensor, backward_input_tensor_grad

    # ==============================main logic=========================================
    _is_vp_first_stage = partial(
        is_vp_first_stage, vp_size=config.virtual_pipeline_model_parallel_size
    )
    _is_vp_last_stage = partial(
        is_vp_last_stage, vp_size=config.virtual_pipeline_model_parallel_size
    )
    pp_group = p2p_communicator.pp_group

    # Run warmup forward passes.
    nvtx_range_push(suffix="warmup")
    input_tensors[0].append(
        p2p_communicator.recv_forward(
            tensor_shape, _is_vp_first_stage(
                vp_stage=0) and is_pp_first_stage(pp_group)
        )
    )

    fwd_wait_handles = None
    fwd_wait_recv_handles = None
    bwd_wait_handles = None
    bwd_wait_recv_handles = None
    if is_pp_first_stage(p2p_communicator.pp_group):
        fwd_recv_buffer_size = (
            config.microbatch_group_size_per_vp_stage - pipeline_parallel_size + 1
        )
    else:
        fwd_recv_buffer_size = 1
    if is_pp_last_stage(p2p_communicator.pp_group):
        bwd_recv_buffer_size = (
            config.microbatch_group_size_per_vp_stage - pipeline_parallel_size + 1
        )
    else:
        bwd_recv_buffer_size = 1
    fwd_recv_buffer = [None] * fwd_recv_buffer_size
    bwd_recv_buffer = [None] * bwd_recv_buffer_size
    recv_prev_wait_handles = []
    send_next_wait_handle = None
    send_prev_wait_handle = None
    recv_next_wait_handles = []

    for k in range(num_warmup_microbatches):
        cur_model_chunk_id = get_model_chunk_id(k, forward=True)

        if config.overlap_p2p_comm_warmup_flush:
            if (
                not (
                    _is_vp_first_stage(
                        vp_stage=cur_model_chunk_id) and is_pp_first_stage(pp_group)
                )
                and k != 0
            ):
                assert recv_prev_wait_handles, (
                    f'pp rank {pipeline_parallel_rank}, iteration {k},'
                    'should have registered recv handle'
                )
                recv_prev_wait_handle = recv_prev_wait_handles.pop(0)
                recv_prev_wait_handle.wait()

        # Determine if tensor should be received from previous stage.
        recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(
            k, forward=True)

        # No receive in last iteration when recv iteration k+1.
        if k == (total_num_microbatches - 1):
            recv_prev = False

        # Prefetch recv for iteration k+1 for non-first ranks.
        if config.overlap_p2p_comm_warmup_flush and not is_pp_first_stage(
            p2p_communicator.pp_group
        ):
            fwd_recv_buffer[k % fwd_recv_buffer_size], fwd_wait_recv_handles = (
                p2p_communicator.send_forward_recv_forward(
                    output_tensor=None,  # No output_tensor to send.
                    recv_prev=recv_prev,
                    tensor_shape=tensor_shape,
                    overlap_p2p_comm=True,
                )
            )

            if fwd_wait_recv_handles:
                recv_prev_wait_handles.append(
                    fwd_wait_recv_handles.pop("recv_prev"))

        # Decide to checkpoint all layers' activations of the current micro-batch.
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                k % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        output_tensor, _ = forward_backward_helper_wrapper(
            f_virtual_microbatch_id=k,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
        )

        # Don't send tensor downstream if on last stage.
        if _is_vp_last_stage(vp_stage=cur_model_chunk_id) and is_pp_last_stage(pp_group):
            output_tensor = None

        # Send and receive tensors as appropriate (send tensors computed
        # in this iteration; receive tensors for next iteration).
        if not config.overlap_p2p_comm_warmup_flush:
            if (
                k == (num_warmup_microbatches - 1)
                and not config.overlap_p2p_comm
                and not forward_only
                and not are_all_microbatches_in_warmup
            ):
                input_tensor_grad = None
                recv_next = True
                if is_pp_last_stage(p2p_communicator.pp_group):
                    recv_next = False
                (input_tensor, output_tensor_grad) = (
                    p2p_communicator.send_forward_backward_recv_forward_backward(
                        output_tensor,
                        input_tensor_grad,
                        recv_prev=recv_prev,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                    )
                )
                output_tensor_grads[num_model_chunks -
                                    1].append(output_tensor_grad)
            else:
                input_tensor = p2p_communicator.send_forward_recv_forward(
                    output_tensor, recv_prev=recv_prev, tensor_shape=tensor_shape
                )
            if recv_prev:
                input_tensors[next_forward_model_chunk_id].append(input_tensor)
            deallocate_output_tensor(
                output_tensor, config.deallocate_pipeline_outputs)
        else:
            if not is_pp_first_stage(p2p_communicator.pp_group):
                # Send only since recv prefetched.
                _, fwd_wait_handles = p2p_communicator.send_forward_recv_forward(
                    output_tensor, recv_prev=False, tensor_shape=tensor_shape, overlap_p2p_comm=True
                )
            else:  # No prefetch for first rank, so both send and recv initiated.
                fwd_recv_buffer[k % fwd_recv_buffer_size], fwd_wait_handles = (
                    p2p_communicator.send_forward_recv_forward(
                        output_tensor,
                        recv_prev=recv_prev,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
            if send_next_wait_handle is not None:
                send_next_wait_handle.wait()
            if fwd_wait_handles is not None:
                send_next_wait_handle = (
                    fwd_wait_handles.pop(
                        "send_next") if "send_next" in fwd_wait_handles else None
                )
                if "recv_prev" in fwd_wait_handles:
                    recv_prev_wait_handles.append(
                        fwd_wait_handles.pop("recv_prev"))

            deallocate_output_tensor(
                output_tensor, config.deallocate_pipeline_outputs)
            if recv_prev:
                input_tensors[next_forward_model_chunk_id].append(
                    fwd_recv_buffer[k % fwd_recv_buffer_size]
                )
                fwd_recv_buffer[(k + 1) % fwd_recv_buffer_size] = None

        if config.overlap_p2p_comm:
            if (
                k == (num_warmup_microbatches - 1)
                and not forward_only
                and not are_all_microbatches_in_warmup
            ):
                input_tensor_grad = None
                recv_next = True
                if is_pp_last_stage(p2p_communicator.pp_group):
                    recv_next = False

                (bwd_recv_buffer[-1], bwd_wait_handles) = (
                    p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
                if send_prev_wait_handle is not None:
                    send_prev_wait_handle.wait()
                if bwd_wait_handles is not None:
                    send_prev_wait_handle = (
                        bwd_wait_handles.pop("send_prev")
                        if "send_prev" in bwd_wait_handles
                        else None
                    )
                    if "recv_next" in bwd_wait_handles:
                        recv_next_wait_handles.append(
                            bwd_wait_handles.pop("recv_next"))

                if recv_next:
                    output_tensor_grads[num_model_chunks -
                                        1].append(bwd_recv_buffer[-1])
    nvtx_range_pop(suffix="warmup")

    # Run 1F1B in steady state.
    nvtx_range_push(suffix="steady")
    for k in range(num_microbatches_remaining):
        # Forward pass.
        forward_k = k + num_warmup_microbatches

        # Decide to checkpoint all layers' activations of the current micro-batch.
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                forward_k % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        cur_model_chunk_id = get_model_chunk_id(forward_k, forward=True)
        if config.overlap_p2p_comm:

            backward_k = k

            # Sync forward recv
            def pp_pre_forward(vp_stage=None):
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(forward_k, forward=True)
                if not (_is_vp_first_stage(vp_stage=vp_stage) and is_pp_first_stage(pp_group)):
                    if config.overlap_p2p_comm_warmup_flush:
                        assert recv_prev_wait_handles, (
                            f'pp rank {pipeline_parallel_rank}, fwd iteration {forward_k}, '
                            'should have registered recv handle'
                        )
                        recv_prev_wait_handle = recv_prev_wait_handles.pop(0)
                        recv_prev_wait_handle.wait()
                    else:
                        if recv_prev_wait_handles is not None and recv_prev_wait_handles:
                            recv_prev_wait_handle = recv_prev_wait_handles.pop(
                                0)
                            recv_prev_wait_handle.wait()

                deallocate_output_tensor(
                    output_tensor, config.deallocate_pipeline_outputs)

            # Async forward send / receive
            def pp_post_forward(output_tensor, vp_stage=None):
                nonlocal send_next_wait_handle
                nonlocal fwd_recv_buffer
                nonlocal fwd_wait_handles
                nonlocal recv_prev_wait_handles
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(forward_k, forward=True)
                # Last virtual stage no activation tensor to send.
                if _is_vp_last_stage(vp_stage=vp_stage) and is_pp_last_stage(pp_group):
                    output_tensor = None

                recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(
                    forward_k, forward=True
                )

                # If last iteration, don't receive; we already received one extra
                # before the start of the for loop.
                if k == (num_microbatches_remaining - 1):
                    recv_prev = False

                # Send activation tensor to the next stage and receive activation tensor from the
                # previous stage
                fwd_recv_buffer[forward_k % fwd_recv_buffer_size], fwd_wait_handles = (
                    p2p_communicator.send_forward_recv_forward(
                        output_tensor,
                        recv_prev=recv_prev,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
                if send_next_wait_handle is not None:
                    send_next_wait_handle.wait()
                if fwd_wait_handles is not None:
                    send_next_wait_handle = (
                        fwd_wait_handles.pop("send_next")
                        if "send_next" in fwd_wait_handles
                        else None
                    )
                    if "recv_prev" in fwd_wait_handles:
                        recv_prev_wait_handles.append(
                            fwd_wait_handles.pop("recv_prev"))
                # assert fwd_wait_handles is not None

                # Put input_tensor and output_tensor_grad in data structures in the
                # right location.
                if recv_prev:
                    input_tensors[next_forward_model_chunk_id].append(
                        fwd_recv_buffer[forward_k % fwd_recv_buffer_size]
                    )
                    fwd_recv_buffer[(forward_k + 1) %
                                    fwd_recv_buffer_size] = None

                return output_tensor

            # Sync backward recv
            def pp_pre_backward(vp_stage=None):
                nonlocal recv_next_wait_handles
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(backward_k, forward=False)
                if not (_is_vp_last_stage(vp_stage=vp_stage) and is_pp_last_stage(pp_group)):
                    if config.overlap_p2p_comm_warmup_flush:
                        assert recv_next_wait_handles, (
                            f'pp rank {pipeline_parallel_rank}, bwd iteration {backward_k}, '
                            'should have registered recv next handle'
                        )
                        recv_next_wait_handle = recv_next_wait_handles.pop(0)
                        recv_next_wait_handle.wait()
                    else:
                        if recv_next_wait_handles is not None and recv_next_wait_handles:
                            recv_next_wait_handle = recv_next_wait_handles.pop(
                                0)
                            recv_next_wait_handle.wait()

            # Async backward send / receive
            def pp_post_backward(input_tensor_grad, vp_stage=None):
                nonlocal send_prev_wait_handle
                nonlocal bwd_wait_handles
                nonlocal recv_next_wait_handles
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(backward_k, forward=False)
                # First virtual stage no activation gradient tensor to send.
                if _is_vp_first_stage(vp_stage=vp_stage) and is_pp_first_stage(pp_group):
                    input_tensor_grad = None

                recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(
                    backward_k, forward=False
                )

                (bwd_recv_buffer[backward_k % bwd_recv_buffer_size], bwd_wait_handles) = (
                    p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
                if send_prev_wait_handle is not None:
                    send_prev_wait_handle.wait()
                if bwd_wait_handles is not None:
                    send_prev_wait_handle = (
                        bwd_wait_handles.pop("send_prev")
                        if "send_prev" in bwd_wait_handles
                        else None
                    )
                    if "recv_next" in bwd_wait_handles:
                        recv_next_wait_handles.append(
                            bwd_wait_handles.pop("recv_next"))

                # Put input_tensor and output_tensor_grad in data structures in the
                # right location.

                if recv_next:
                    output_tensor_grads[next_backward_model_chunk_id].append(
                        bwd_recv_buffer[backward_k % bwd_recv_buffer_size]
                    )
                    bwd_recv_buffer[(backward_k + 1) %
                                    bwd_recv_buffer_size] = None
                return input_tensor_grad

            output_tensor, input_tensor_grad = forward_backward_helper_wrapper(
                f_virtual_microbatch_id=forward_k,
                b_virtual_microbatch_id=backward_k,
                pre_forward=pp_pre_forward,
                pre_backward=pp_pre_backward,
                post_forward=pp_post_forward,
                post_backward=pp_post_backward,
                checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            )

        else:  # No p2p overlap.
            backward_k = k
            output_tensor, input_tensor_grad = forward_backward_helper_wrapper(
                f_virtual_microbatch_id=forward_k,
                b_virtual_microbatch_id=backward_k,
                checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            )
            # Send output_tensor and input_tensor_grad, receive input_tensor
            # and output_tensor_grad.

            # Determine if current stage has anything to send in either direction,
            # otherwise set tensor to None.
            forward_model_chunk_id = get_model_chunk_id(
                forward_k, forward=True)
            if _is_vp_last_stage(vp_stage=forward_model_chunk_id) and is_pp_last_stage(pp_group):
                output_tensor = None

            backward_model_chunk_id = get_model_chunk_id(
                backward_k, forward=False)
            if _is_vp_first_stage(vp_stage=backward_model_chunk_id) and is_pp_first_stage(pp_group):
                input_tensor_grad = None

            recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(
                forward_k, forward=True
            )

            recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(
                backward_k, forward=False
            )

            # If last iteration, don't receive; we already received one extra
            # before the start of the for loop.
            if k == (num_microbatches_remaining - 1):
                recv_prev = False

            # Communicate tensors.
            (input_tensor, output_tensor_grad) = (
                p2p_communicator.send_forward_backward_recv_forward_backward(
                    output_tensor,
                    input_tensor_grad,
                    recv_prev=recv_prev,
                    recv_next=recv_next,
                    tensor_shape=tensor_shape,
                )
            )
            deallocate_output_tensor(
                output_tensor, config.deallocate_pipeline_outputs)
            # Put input_tensor and output_tensor_grad in data structures in the
            # right location.
            if recv_prev:
                input_tensors[next_forward_model_chunk_id].append(input_tensor)
            if recv_next:
                output_tensor_grads[next_backward_model_chunk_id].append(
                    output_tensor_grad)

    deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
    nvtx_range_pop(suffix="steady")

    # Run cooldown backward passes (flush out pipeline) for the last model chunk.
    nvtx_range_push(suffix="cooldown")
    curr_vp_stage = config.virtual_pipeline_model_parallel_size - 1
    if not forward_only:
        if bwd_wait_handles is not None:
            for bwd_wait_handle in bwd_wait_handles.values():
                bwd_wait_handle.wait()

        if are_all_microbatches_in_warmup:
            output_tensor_grads[num_model_chunks - 1].append(
                p2p_communicator.recv_backward(
                    tensor_shape,
                    is_last_stage=(
                        _is_vp_last_stage(
                            vp_stage=curr_vp_stage) and is_pp_last_stage(pp_group)
                    ),
                )
            )
        for k in range(num_microbatches_remaining, total_num_microbatches):
            cur_model_chunk_id = get_model_chunk_id(k, forward=False)
            if (
                not (_is_vp_last_stage(vp_stage=cur_model_chunk_id)
                     and is_pp_last_stage(pp_group))
                and k != 0
            ):
                if config.overlap_p2p_comm_warmup_flush:
                    assert recv_next_wait_handles, (
                        f'pp rank {pipeline_parallel_rank}, backward iteration {k}, '
                        'should have registered recv next handle'
                    )
                    recv_next_wait_handle = recv_next_wait_handles.pop(0)
                    recv_next_wait_handle.wait()
                else:
                    if recv_next_wait_handles is not None and recv_next_wait_handles:
                        recv_next_wait_handle = recv_next_wait_handles.pop(0)
                        recv_next_wait_handle.wait()

            recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(
                k, forward=False
            )

            if k == (total_num_microbatches - 1):
                recv_next = False

            # Prefetch recv for backward iteration k+1 for non last ranks.
            if config.overlap_p2p_comm_warmup_flush and not is_pp_last_stage(
                p2p_communicator.pp_group
            ):
                bwd_recv_buffer[k % bwd_recv_buffer_size], bwd_wait_recv_handles = (
                    p2p_communicator.send_backward_recv_backward(
                        # No input_tensor_grad to send.
                        input_tensor_grad=None,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )

                if bwd_wait_recv_handles:
                    recv_next_wait_handles.append(
                        bwd_wait_recv_handles.pop("recv_next"))

            _, input_tensor_grad = forward_backward_helper_wrapper(
                b_virtual_microbatch_id=k)

            # First virtual stage no activation gradient tensor to send.
            if _is_vp_first_stage(vp_stage=cur_model_chunk_id) and is_pp_first_stage(pp_group):
                input_tensor_grad = None

            if config.overlap_p2p_comm_warmup_flush:
                if not is_pp_last_stage(p2p_communicator.pp_group):
                    _, bwd_wait_handles = p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad,
                        recv_next=False,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                else:
                    bwd_recv_buffer[k % bwd_recv_buffer_size], bwd_wait_handles = (
                        p2p_communicator.send_backward_recv_backward(
                            input_tensor_grad,
                            recv_next=recv_next,
                            tensor_shape=tensor_shape,
                            overlap_p2p_comm=True,
                        )
                    )

                if send_prev_wait_handle is not None:
                    send_prev_wait_handle.wait()
                if bwd_wait_handles is not None:
                    send_prev_wait_handle = (
                        bwd_wait_handles.pop("send_prev")
                        if "send_prev" in bwd_wait_handles
                        else None
                    )
                    if "recv_next" in bwd_wait_handles:
                        recv_next_wait_handles.append(
                            bwd_wait_handles.pop("recv_next"))
                if recv_next:
                    output_tensor_grads[next_backward_model_chunk_id].append(
                        bwd_recv_buffer[k % bwd_recv_buffer_size]
                    )
                    bwd_recv_buffer[(k + 1) % bwd_recv_buffer_size] = None

            else:
                output_tensor_grad = p2p_communicator.send_backward_recv_backward(
                    input_tensor_grad, recv_next=recv_next, tensor_shape=tensor_shape
                )

                if recv_next:
                    output_tensor_grads[next_backward_model_chunk_id].append(
                        output_tensor_grad)

        if send_prev_wait_handle is not None:
            send_prev_wait_handle.wait()

        # Launch any remaining grad reductions.
        enable_grad_sync()
        if config.grad_sync_func is not None:
            for model_chunk_id in range(num_model_chunks):
                if model_chunk_id not in synchronized_model_chunks:
                    config.grad_sync_func[model_chunk_id](
                        model[model_chunk_id].parameters())
                    synchronized_model_chunks.add(model_chunk_id)
    nvtx_range_pop(suffix="cooldown")

    nvtx_range_push(suffix="misc")
    assert (
        not recv_prev_wait_handles
    ), 'recv_prev_wait_handles should be cleared at the end of a step'
    assert (
        not recv_next_wait_handles
    ), 'recv_next_wait_handles should be cleared at the end of a step'

    if config.finalize_model_grads_func is not None and not forward_only:

        # If defer_embedding_wgrad_compute is enabled we need to do the
        # weight gradient GEMM's here.
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )

        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).

        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        off_interface.reset()
    # Restore config.grad_sync_func and config.param_sync_func.
    if forward_only:
        config.grad_sync_func, config.param_sync_func = grad_sync_func, param_sync_func

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if (
        hasattr(config, 'cuda_graph_impl')
        and config.cuda_graph_impl == "local"
        and CudaGraphScope.full_iteration not in config.cuda_graph_scope
    ):
        create_cudagraphs()
    nvtx_range_pop(suffix="misc")

    return forward_data_store


def get_tensor_shapes(
    *,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: int,
    config,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """Determine tensor shapes for pipeline communication.

    Returns [()] for variable_seq_lengths mode (shapes exchanged dynamically),
    or computed shapes for fixed sequence length mode.
    """
    tensor_shapes = []

    if config.variable_seq_lengths:
        # Shapes exchanged dynamically during P2P communication
        tensor_shapes.append(())
        return tensor_shapes

    # Fixed sequence lengths - compute shape
    effective_seq_length = decoder_seq_length if decoder_seq_length is not None else seq_length
    effective_seq_length = effective_seq_length // cp_group.size()

    if config.sequence_parallel:
        effective_seq_length = effective_seq_length // tp_group.size()

    tensor_shapes.append(
        (effective_seq_length, micro_batch_size, config.hidden_size))
    return tensor_shapes


def forward_backward_pipelining_without_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[
        Union[ProcessGroupCollection, MultiModuleProcessGroupCollection]
    ] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run non-interleaved 1F1B schedule, with communication between pipeline
    stages. Returns dictionary with losses if the last stage, empty dict otherwise."""

    if isinstance(model, list):
        assert (
            len(model) == 1
        ), "non-interleaved pipeline-parallel schedule does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-interleaved pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    if config.overlap_p2p_comm:
        raise ValueError(
            "Non-interleaved pipeline parallelism does not support overlapping p2p communication"
        )

    tp_group, cp_group, cp_size = None, None, None

    # Determine if this is a multi-module pipeline
    # (used for validation and backward function selection)
    is_multimodule = isinstance(pg_collection, MultiModuleProcessGroupCollection) or isinstance(
        p2p_communicator, MultiModulePipelineCommunicator
    )

    if p2p_communicator is None and pg_collection is None:
        # Default: single-module with parallel_state groups
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()

        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )

    elif p2p_communicator is not None and pg_collection is not None:
        assert hasattr(p2p_communicator,
                       'config'), "p2p_communicator must have a config"

        if is_multimodule:
            # Multi-module: use language model's CP size for loss scaling
            if not config.variable_seq_lengths:
                raise ValueError(
                    "config.variable_seq_lengths=True required for multi-module pipelines"
                )
            if pg_collection.has_language_model():
                cp_size = pg_collection.get_language_model_cp_size()
            else:
                # Encoder-only ranks should not use CP loss scaling.
                cp_size = None

        elif isinstance(pg_collection, ProcessGroupCollection):
            # Single-module: extract tp/cp groups and cp_size
            assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
            assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"
            tp_group = pg_collection.tp
            cp_group = pg_collection.cp
            cp_size = cp_group.size()

        else:
            raise TypeError(
                f"pg_collection must be ProcessGroupCollection or "
                f"MultiModuleProcessGroupCollection, got {type(pg_collection)}"
            )
    else:
        raise ValueError(
            "Provide both p2p_communicator and pg_collection, or neither")

    # Needed only when gradients are finalized in M-Core
    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Compute number of warmup microbatches.
    num_warmup_microbatches = p2p_communicator.total_stages - \
        p2p_communicator.current_stage - 1
    num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)
    num_microbatches_remaining = num_microbatches - num_warmup_microbatches

    if _pp_schedule(config) == 'gpipe':
        num_warmup_microbatches = num_microbatches
        num_microbatches_remaining = 0

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations.
    # Micro-batches with the ids less than 'num_microbatches_with_partial_activation_checkpoints'
    # checkpoint partial Transformer layers (or skip checkpointing) and
    # the rest of micro-batches within a window of micro-batches checkpoint
    # all Transformer layers. The window of micro-batches is set by the maximum
    # outstanding backpropagations and becomes smaller at later pipeline stages.
    # Please refer the appendix C in https://arxiv.org/pdf/2205.05198.pdf
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    # Select backward function based on whether multi-module or single-module
    if is_multimodule:
        backward_func = partial(
            backward_step_multimodule,
            language_model_module_name=pg_collection.language_model_module_name,
        )
    else:
        backward_func = backward_step

    recv_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    send_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    if adjust_tensor_shapes_fn is not None:
        recv_tensor_shapes, send_tensor_shapes = adjust_tensor_shapes_fn(
            recv_tensor_shapes, send_tensor_shapes
        )

    # Input, output tensors only need to be saved when doing backward passes
    input_tensors = None
    output_tensors = None
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    if not forward_only:
        input_tensors = []
        output_tensors = []
    forward_data_store = []

    # Run warmup forward passes.
    for i in range(num_warmup_microbatches):
        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                i % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        input_tensor = p2p_communicator.recv_forward(
            recv_tensor_shapes, p2p_communicator.is_pp_first_stage
        )
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, i == 0),
            current_microbatch=i,
            is_last_stage=p2p_communicator.is_pp_last_stage,
        )
        p2p_communicator.send_forward(
            output_tensor, p2p_communicator.is_pp_last_stage)
        total_num_tokens += num_tokens

        if not forward_only:
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(
                output_tensor, config.deallocate_pipeline_outputs)

    # Before running 1F1B, need to receive first forward tensor.
    # If all microbatches are run in warmup / cooldown phase, then no need to
    # receive this tensor here.
    if num_microbatches_remaining > 0:
        input_tensor = p2p_communicator.recv_forward(
            recv_tensor_shapes, p2p_communicator.is_pp_first_stage
        )

    # Run 1F1B in steady state.
    for i in range(num_microbatches_remaining):
        last_iteration = i == (num_microbatches_remaining - 1)

        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                (i + num_warmup_microbatches) % max_outstanding_backprops
            ) >= config.num_microbatches_with_partial_activation_checkpoints
        else:
            checkpoint_activations_microbatch = None

        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, (i == 0) and (
                    num_warmup_microbatches == 0)
            ),
            current_microbatch=i + num_warmup_microbatches,
            is_last_stage=p2p_communicator.is_pp_last_stage,
        )
        total_num_tokens += num_tokens

        if forward_only:
            p2p_communicator.send_forward(
                output_tensor, p2p_communicator.is_pp_last_stage)
            if not last_iteration:
                input_tensor = p2p_communicator.recv_forward(
                    recv_tensor_shapes, p2p_communicator.is_pp_first_stage
                )
        else:
            output_tensor_grad = p2p_communicator.send_forward_recv_backward(
                output_tensor, send_tensor_shapes, p2p_communicator.is_pp_last_stage
            )

            # Add input_tensor and output_tensor to end of list.
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(
                output_tensor, config.deallocate_pipeline_outputs)

            # Pop input_tensor and output_tensor from the start of the list for
            # the backward pass.
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            # Enable grad sync for the last microbatch in the batch if the full
            # backward pass completes in the 1F1B stage.
            if num_warmup_microbatches == 0 and last_iteration:
                if config.grad_sync_func is None or p2p_communicator.is_pp_first_stage:
                    enable_grad_sync()

            input_tensor_grad = backward_func(
                input_tensor, output_tensor, output_tensor_grad, config
            )

            if last_iteration:
                input_tensor = None
                p2p_communicator.send_backward(
                    input_tensor_grad, p2p_communicator.is_pp_first_stage
                )
            else:
                input_tensor = p2p_communicator.send_backward_recv_forward(
                    input_tensor_grad, recv_tensor_shapes, p2p_communicator.is_pp_first_stage
                )
            _trace('B', i, 0)

    # Run cooldown backward passes.
    if not forward_only:
        for i in range(num_warmup_microbatches):

            # Enable async grad reduction in the last backward pass
            # Note: If grad sync function is provided, only enable
            # async grad reduction in first pipeline stage. Other
            # pipeline stages do grad reduction during pipeline
            # bubble.
            if i == num_warmup_microbatches - 1:
                if config.grad_sync_func is None or p2p_communicator.is_pp_first_stage:
                    enable_grad_sync()

            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            output_tensor_grad = p2p_communicator.recv_backward(
                send_tensor_shapes, p2p_communicator.is_pp_last_stage
            )

            input_tensor_grad = backward_func(
                input_tensor, output_tensor, output_tensor_grad, config
            )

            p2p_communicator.send_backward(
                input_tensor_grad, p2p_communicator.is_pp_first_stage)
            _trace('B', num_microbatches_remaining + i, 0)

        # Launch any remaining grad reductions.
        if no_sync_context is not None:
            enable_grad_sync()
            if config.grad_sync_func is not None:
                config.grad_sync_func(model.parameters())

    if config.finalize_model_grads_func is not None and not forward_only:

        # If defer_embedding_wgrad_compute is enabled we need to do the
        # weight gradient GEMM's here.
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )

        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        off_interface.reset()

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if (
        hasattr(config, 'cuda_graph_impl')
        and config.cuda_graph_impl == "local"
        and CudaGraphScope.full_iteration not in config.cuda_graph_scope
    ):
        create_cudagraphs()

    return forward_data_store

# ============================================================================
# ZB-H1/H2 support (appended). 기존 4개 policy 코드와 독립.
# 통신/연산 프리미티브는 위에 정의된 forward_step / backward_step /
# p2p_communicator / get_tensor_shapes 등을 그대로 공유 (fairness).
# WeightGradStore, build_zb_schedule는 파일 상단 import에서 가져옴.
# ============================================================================


def backward_step_input(input_tensor, output_tensor, output_tensor_grad, config, chunk=0):
    """ZB의 B 패스: dgrad만 계산하고 wgrad는 WeightGradStore 큐로 지연.

    split_bw=True 컨텍스트 안에서 기존 backward_step을 그대로 호출하면,
    layers.py의 fusion backward가 dgrad(grad_input)는 즉시 계산하고
    wgrad GEMM은 (weight, pre_func, func) 튜플로 cache에 적재한다.
    backward 종료 후 flush로 이 microbatch의 cache를 chunk 큐에 1엔트리로 넣는다.

    Returns: input_tensor_grad (다음 stage로 보낼 activation gradient).
    """
    with WeightGradStore.set_split_bw(True):
        input_tensor_grad = backward_step(
            input_tensor, output_tensor, output_tensor_grad, config
        )
    WeightGradStore.flush(chunk=chunk)
    return input_tensor_grad


def backward_step_weight(chunk=0):
    """ZB의 W 패스: 큐에서 한 microbatch치 deferred wgrad GEMM 실행.

    pop이 func(*pre_func(async_op=False))를 호출하여 weight.main_grad에 누적.
    FIFO이므로 W 실행 순서 == B flush 순서.
    """
    WeightGradStore.pop(chunk=chunk)


def forward_backward_zb_pipelining(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
    zb_policy: str = 'zb_h1',
):
    """ZB-H1/H2 schedule executor (PP>1, VP=1, single chunk).

    노드별 단독 send/recv. W는 통신 없음. wgrad는 WeightGradStore로 deferred.
    기존 forward_backward_pipelining_without_interleaving과 동일한 셋업/프리미티브 사용.
    """

    if isinstance(model, list):
        assert len(model) == 1, "ZB-H1/H2 executor expects single model chunk"
        model = model[0]
    if isinstance(data_iterator, list):
        assert len(data_iterator) == 1
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    if config.overlap_p2p_comm:
        raise ValueError(
            "ZB-H1/H2 executor does not support overlap_p2p_comm (initial version)")

    # ---- 셋업: without_interleaving과 동일 (fairness) ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()

        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        assert hasattr(p2p_communicator,
                       'config'), "p2p_communicator must have a config"
        assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
        assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    # finalize 준비
    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # tensor shape: without_interleaving과 동일 산식
    recv_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length, micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length, config=config,
        tp_group=tp_group, cp_group=cp_group,
    )
    send_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length, micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length, config=config,
        tp_group=tp_group, cp_group=cp_group,
    )

    # ---- 스케줄 생성 ----
    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    nodes = build_zb_schedule(zb_policy, pp_size, num_microbatches)[rank]

    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage

    # FIFO 버퍼 (1F1B와 동일 자료구조)
    input_tensors = []
    output_tensors = []
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    WeightGradStore.reset()  # iteration 시작 시 클린 (queue lazy-init은 첫 flush에서)

    # ---- 방향별 통신 (P2PCommunicator 우회) ----
    # P2PCommunicator는 모든 op를 pp_group 하나로 보내고 즉시 wait+synchronize한다.
    # ZB의 비대칭 warmup에서는 그게 rank2의 F send와 rank3의 B send를 같은 NCCL
    # 내부 스트림에 직렬화시켜 데드락을 만든다(>=12.6MB, rendezvous 필요 시).
    # 방향별 PG로 나누면 두 체인이 독립적으로 진행된다.
    pg_fwd, pg_bwd = _zb_dir_groups(p2p_communicator, config)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    assert len(
        recv_tensor_shapes) == 1, "ZB-H1/H2 executor assumes a single pipeline tensor"
    tshape = recv_tensor_shapes[0]

    n_F = sum(1 for t, _ in nodes if t == 'F')
    n_B = sum(1 for t, _ in nodes if t == 'B')
    recv_f, recv_b = [], []      # [(tensor, handle)] — in-flight irecv
    posted = {'f': 0, 'b': 0}
    sends = []                   # [(handle, tensor)] — in-flight isend

    def _recv_buf():
        return torch.empty(tshape, requires_grad=True, device=dev, dtype=config.pipeline_dtype)

    def _post_irecv(src, pg, q):
        t = _recv_buf()
        # Post only. Calling wait() here would bind us to the transfer and
        # recreate the very serialisation this split removes.
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.irecv, t, src, pg)])[0]
        q.append((t, h))

    def _need_recv_f():
        # Post the forward irecv only at the node that consumes it. A recv
        # posted early spins on the GPU until the data lands, occupying SMs the
        # forward compute needs -- with 4 ranks all spinning, nothing advances.
        # The direction split (pg_fwd/pg_bwd) is what prevents the deadlock, so
        # no lookahead is required.
        if (not is_first) and posted['f'] < n_F and len(recv_f) < 1:
            _post_irecv(prev_rank, pg_fwd, recv_f)
            posted['f'] += 1

    def _need_recv_b():
        if (not is_last) and (not forward_only) and posted['b'] < n_B and len(recv_b) < 1:
            _post_irecv(next_rank, pg_bwd, recv_b)
            posted['b'] += 1

    def _post_isend(t, dst, pg):
        if isinstance(t, list):
            t = t[0]
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.isend, t, dst, pg)])[0]
        # Hold a reference until the transfer retires. ProcessGroupNCCL calls
        # recordStream on the send tensor, so deallocate_output_tensor may still
        # drop its storage immediately: the allocator defers reuse until the NCCL
        # stream passes. That keeps peak memory identical to the blocking version.
        sends.append((h, t))

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    # ---- 메인 루프 ----
    f_count = 0  # is_first_microbatch 판정용
    for (typ, mb) in nodes:

        if typ == 'F':
            if is_first:
                input_tensor = None
            else:
                _need_recv_f()
                t, h = recv_f.pop(0)
                h.wait()
                input_tensor = t
            output_tensor, num_tokens = forward_step(
                forward_step_func,
                data_iterator,
                model,
                num_microbatches,
                input_tensor,
                forward_data_store,
                config,
                cp_group_size=cp_size,
                collect_non_loss_data=collect_non_loss_data,
                checkpoint_activations_microbatch=None,
                is_first_microbatch=check_first_val_step(
                    first_val_step, forward_only, f_count == 0
                ),
                current_microbatch=mb,
                is_last_stage=is_last,
            )
            f_count += 1
            total_num_tokens += num_tokens
            if not is_last:
                _post_isend(output_tensor, next_rank, pg_fwd)

            if not forward_only:
                input_tensors.append(input_tensor)
                output_tensors.append(output_tensor)
            deallocate_output_tensor(
                output_tensor, config.deallocate_pipeline_outputs)

        elif typ == 'B':
            if forward_only:
                continue
            if is_last:
                output_tensor_grad = None
            else:
                _need_recv_b()
                t, h = recv_b.pop(0)
                h.wait()
                output_tensor_grad = t
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)
            input_tensor_grad = backward_step_input(
                input_tensor, output_tensor, output_tensor_grad, config, chunk=0
            )
            if not is_first:
                _post_isend(input_tensor_grad, prev_rank, pg_bwd)

        elif typ == 'W':
            if forward_only:
                continue
            backward_step_weight(chunk=0)

        else:
            raise ValueError(f"unknown ZB node type {typ}")

        _prune_sends()

    # 잔여 send 회수 (여기서 wait 해야 다음 iteration의 버퍼 재사용이 안전)
    for h, _t in sends:
        h.wait()
    sends.clear()
    assert not recv_f and not recv_b, (
        f"unconsumed recvs: fwd={len(recv_f)} bwd={len(recv_b)}"
    )

    # ---- 정합성 가드 ----
    if not forward_only:
        WeightGradStore.assert_empty()

    # ---- grad sync / finalize ----
    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            config.grad_sync_func(model.parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store


def _zbv_direction(node):
    """통신 노드 → ('SEND'|'RECV', 'NEXT'|'PREV')"""
    t = node.type.value
    kind = 'SEND' if 'SEND' in t else 'RECV'
    d = str(node.comm_direction)
    direction = 'NEXT' if d.endswith('NEXT') else 'PREV'
    return kind, direction


def forward_backward_zbv_pipelining(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
    zbv_mem_setup: str = 'min',
):
    """ZB-V schedule executor (PP>1, VP=2, V-shape).

    model은 2개 chunk의 list. 통신 노드는 스케줄에 명시됨 → 배치 flush로 발행.
    """
    assert isinstance(model, list) and len(model) == 2, \
        "ZB-V expects exactly 2 model chunks (VP=2)"
    assert isinstance(data_iterator, list) and len(data_iterator) == 2, \
        "ZB-V expects 2 data iterators"

    config = get_model_config(model[0])

    # ---- 셋업 ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        assert hasattr(p2p_communicator, 'config')
        assert hasattr(pg_collection, 'tp')
        assert hasattr(pg_collection, 'cp')
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        def multi_no_sync():
            stack = contextlib.ExitStack()
            for f in config.no_sync_func:
                stack.enter_context(f())
            return stack
        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    tensor_shape = (seq_length // cp_size,
                    micro_batch_size, config.hidden_size)
    if config.sequence_parallel:
        tensor_shape = (
            tensor_shape[0] // tp_group.size(), tensor_shape[1], tensor_shape[2])

    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    nodes = build_zbv_schedule(pp_size, num_microbatches, zbv_mem_setup)[rank]

    # ---- 디버그 로그 (ZBV_DEBUG=1일 때만) ----
    import sys as _sys
    _dbg = os.environ.get('ZBV_DEBUG') == '1'

    def _log(msg):
        if _dbg:
            print(f"[ZBV rank{rank}] {msg}", file=_sys.stderr, flush=True)

    _log(f"start: pp_size={pp_size} M={num_microbatches} nodes={len(nodes)}")

    # ---- 버퍼 ----
    input_tensors = [[], []]
    output_tensors = [[], []]
    # V꼭짓점: chunk0 out -> chunk1 in (rank p-1)
    local_send_forward_buffer = []
    # V꼭짓점: chunk1 grad -> chunk0 grad (rank p-1)
    local_send_backward_buffer = []
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    WeightGradStore.reset()

    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage

    def vp_first(chunk):
        return chunk == 0 and is_first

    def vp_last(chunk):
        return chunk == 1 and is_first          # V자: loss는 stage0/chunk1

    # ---- 통신: chain(chunk, direction)별 독립 communicator, F/B 시점에 inline ----
    # 스케줄의 SEND_*/RECV_* 노드는 no-op으로 흘린다. RECV를 노드 위치에서 미리
    # 걸면 recv 커널이 데이터 도착까지 GPU에서 spin 하며 SM을 점유해 forward
    # compute가 진행을 못 한다(4 rank 전부 100% util, 진도 0). 데드락은 chain 분리가
    # 막아주므로 lookahead가 필요 없다 — 소비하는 노드에서 recv, 생성하는 노드에서 send.
    pgs = _zbv_dir_groups(p2p_communicator, config)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    # [(handle, tensor)] — in-flight isend
    sends = []

    def _recv_now(chunk, fwd):
        pred = _zbv_pred(chunk, fwd)
        src = prev_rank if pred else next_rank
        t = torch.empty(tensor_shape, requires_grad=True, device=dev,
                        dtype=config.pipeline_dtype)
        h = _dist.batch_isend_irecv(
            [_dist.P2POp(_dist.irecv, t, src, pgs[(chunk, fwd)])]
        )[0]
        _log(f"    recv chunk={chunk} fwd={fwd} src={src}")
        h.wait()
        return [t]

    def _send_now(t, chunk, fwd):
        pred = _zbv_pred(chunk, fwd)
        dst = next_rank if pred else prev_rank
        x = t[0] if isinstance(t, list) else t
        # autocast가 output을 fp32로 되돌리는 경우가 있다(특히 V꼭짓점 chunk1).
        # recv buffer는 pipeline_dtype이므로 send 직전 캐스팅이 필요하다. 캐스팅본을
        # 보내고 deallocate는 호출부가 원본에 하여 backward용 객체 정체성을 지킨다.
        s = x if x.dtype == config.pipeline_dtype else x.to(
            config.pipeline_dtype)
        h = _dist.batch_isend_irecv(
            [_dist.P2POp(_dist.isend, s, dst, pgs[(chunk, fwd)])]
        )[0]
        _log(f"    send chunk={chunk} fwd={fwd} dst={dst}")
        # ProcessGroupNCCL이 send 텐서에 recordStream을 걸어두므로 호출부가 곧바로
        # deallocate 해도 allocator가 NCCL 스트림 통과 전까지 메모리를 재사용하지
        # 않는다 (H1/H2에서 wgrad bit-identity로 검증됨).
        sends.append((h, s))

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    # ---- F / B / W ----
    f_count = [0, 0]

    def do_forward(node):
        chunk, mb = node.chunk, node.microbatch
        if vp_first(chunk):
            input_tensor = None             # first stage: forward_step이 data_iterator에서
        elif is_last and chunk == 1:
            input_tensor = local_send_forward_buffer.pop(0)   # V꼭짓점 로컬
        else:
            input_tensor = _recv_now(chunk, True)

        if _dbg and vp_last(chunk):
            print(f"[LOSS rank{rank}] enter forward_step mb={mb}",
                  file=_sys.stderr, flush=True)
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator[chunk],
            model[chunk],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, f_count[chunk] == 0
            ),
            current_microbatch=mb,
            vp_stage=chunk,
            is_last_stage=vp_last(chunk),
        )
        if _dbg and vp_last(chunk):
            print(f"[LOSS rank{rank}] done forward_step mb={mb} loss={output_tensor}",
                  file=_sys.stderr, flush=True)
        f_count[chunk] += 1
        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        orig = output_tensor[0] if isinstance(
            output_tensor, list) else output_tensor
        if vp_last(chunk):
            pass                            # loss: send 없음, deallocate 없음
        elif is_last and chunk == 0:
            # V꼭짓점: chunk0 out -> chunk1 in (로컬). p2p는 보통 인접 stage 사이의
            # autograd graph를 끊는데 여기선 로컬 전달이라 수동 detach가 필요하다
            # (안 하면 chunk1 backward가 chunk0의 saved tensor를 해제해버린다).
            # chunk1의 backward는 bwd_handoff로 chunk0 backward를 seed한다.
            # 다른 rank의 chunk1은 bf16 recv buffer를 입력으로 받으므로 로컬 handoff도
            # pipeline_dtype로 맞춰야 rank p-1의 chunk1만 fp32로 도는 일이 없다.
            detached = [t.detach().to(config.pipeline_dtype).requires_grad_() for t in
                        (output_tensor if isinstance(output_tensor, list) else [output_tensor])]
            local_send_forward_buffer.append(detached)
            # rank p-1의 chunk0 output이 autocast로 fp32가 되는 경우가 있고(_send_now의
            # dtype 캐스팅과 동일 현상), detach().to(bf16)가 orig을 view로 재분류시켜
            # deallocate의 _base assert에 걸린다. 로컬 전달이라 deallocate 이득이 없으니
            # base가 있으면 건너뛴다 (correctness 무관 — .data 스칼라화 최적화일 뿐).
            if orig._base is None:
                deallocate_output_tensor(
                    orig, config.deallocate_pipeline_outputs)
        else:
            _send_now(output_tensor, chunk, True)
            if orig._base is None:
                deallocate_output_tensor(
                    orig, config.deallocate_pipeline_outputs)

        if not forward_only:
            input_tensors[chunk].append(input_tensor)
            output_tensors[chunk].append(output_tensor)

    def do_backward(node):
        chunk, mb = node.chunk, node.microbatch
        input_tensor = input_tensors[chunk].pop(0)
        output_tensor = output_tensors[chunk].pop(0)

        if vp_last(chunk):
            output_tensor_grad = None       # loss stage
        elif is_last and chunk == 0:
            output_tensor_grad = local_send_backward_buffer.pop(0)   # V꼭짓점 로컬
        else:
            output_tensor_grad = _recv_now(chunk, False)

        if _dbg:
            print(f"[BW rank{rank}] enter backward c{chunk} mb{mb}",
                  file=_sys.stderr, flush=True)
        input_tensor_grad = backward_step_input(
            input_tensor, output_tensor, output_tensor_grad, config, chunk=chunk
        )
        if _dbg:
            print(f"[BW rank{rank}] done backward c{chunk} mb{mb}",
                  file=_sys.stderr, flush=True)

        if vp_first(chunk):
            pass                            # rank0 chunk0: grad 소멸
        elif is_last and chunk == 1:
            local_send_backward_buffer.append(input_tensor_grad)     # V꼭짓점 로컬
        else:
            _send_now(input_tensor_grad, chunk, False)

    def do_weight(node):
        backward_step_weight(chunk=node.chunk)

    # ---- 메인 루프 ----
    n_total = len(nodes)
    for i, node in enumerate(nodes):
        t = node.type.value
        if t == 'F':
            do_forward(node)
        elif t == 'B':
            if not forward_only:
                do_backward(node)
        elif t == 'W':
            if not forward_only:
                do_weight(node)
        else:
            continue                        # 통신 노드: inline 처리하므로 no-op
        _prune_sends()

    # 잔여 send 회수 (다음 iteration의 버퍼 재사용 전에 필요)
    for h, _t in sends:
        h.wait()
    sends.clear()
    assert not local_send_forward_buffer and not local_send_backward_buffer, (
        f"unconsumed V-vertex handoff: fwd={len(local_send_forward_buffer)} "
        f"bwd={len(local_send_backward_buffer)}"
    )

    if not forward_only:
        WeightGradStore.assert_empty()

    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            if isinstance(config.grad_sync_func, list):
                for chunk in range(2):
                    config.grad_sync_func[chunk](model[chunk].parameters())
            else:
                for chunk in range(2):
                    config.grad_sync_func(model[chunk].parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store

# ============================================================================
# Comm-node-driven ZB-V / V-Min / V-Half executor.
#
# REPLACES the previous forward_backward_zbv_pipelining in schedules.py.
#
# WHY the rewrite:
#   The previous executor ignored the SEND_*/RECV_* nodes that run_schedule_passes
#   inserts and *self-derived* p2p from the F/B nodes (blocking recv at the compute
#   node). That happens to match the V-ZB order but NOT the V-Min/V-Half order:
#   a rank blocks on a self-derived recv while the peer's send sits behind other
#   compute, and because the recv is posted late the NCCL/TCP rendezvous never
#   matches -> hang (observed on rank3, 2nd chunk0-F).
#
#   run_schedule_passes already produces a deadlock-free comm order
#   (validate_communication passes). This executor simply FOLLOWS it:
#     RECV_* node  -> post irecv (from the peer/PG the node names) + wait -> queue
#     compute node -> pop its input from the queue, run, stash its output
#     SEND_* node  -> pop the stashed output -> isend (non-blocking)
#   Direction-split PGs (_zbv_dir_groups, 4 groups keyed by (chunk, fwd)) are
#   reused unchanged; only the *placement* of comm moves from F/B nodes to the
#   scheduled comm nodes.
#
# Queue keys are (chunk, fwd) FIFOs. run_schedule_passes places each RECV right
# before its consumer and each SEND right after its producer, in matched order,
# so per-(chunk,fwd) FIFO ordering is exact.
#
# V-vertex (last rank) chunk0<->chunk1 handoff has NO comm node (local); handled
# by local_send_forward_buffer / local_send_backward_buffer as before.
# ============================================================================


def forward_backward_vshape_pipelining(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length=None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step=None,
    adjust_tensor_shapes_fn=None,
    p2p_communicator=None,
    pg_collection=None,
    force_all_reduce=False,
    zbv_mem_setup: str = 'min',
):
    """ZB-V / V-Min / V-Half executor (PP>1, VP=2, V-shape), comm-node-driven.

    zbv_mem_setup: 'min'|'half'|'zb' -> V-ZB (greedy);  'v_min'|'v_half' -> offset.
    """
    assert isinstance(model, list) and len(model) == 2, \
        "ZB-V/V-Min/V-Half expects exactly 2 model chunks (VP=2)"
    assert isinstance(data_iterator, list) and len(data_iterator) == 2, \
        "expects 2 data iterators"

    config = get_model_config(model[0])

    # ---- setup (identical to the other zbv path) ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        assert hasattr(p2p_communicator, 'config')
        assert hasattr(pg_collection, 'tp')
        assert hasattr(pg_collection, 'cp')
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        def multi_no_sync():
            stack = contextlib.ExitStack()
            for f in config.no_sync_func:
                stack.enter_context(f())
            return stack
        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    tensor_shape = (seq_length // cp_size,
                    micro_batch_size, config.hidden_size)
    if config.sequence_parallel:
        tensor_shape = (
            tensor_shape[0] // tp_group.size(), tensor_shape[1], tensor_shape[2])

    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    nodes = build_zbv_schedule(pp_size, num_microbatches, zbv_mem_setup)[rank]

    import sys as _sys
    _dbg = os.environ.get('ZBV_DEBUG') == '1'

    def _log(msg):
        if _dbg:
            print(f"[ZBV rank{rank}] {msg}", file=_sys.stderr, flush=True)

    _log(
        f"start: pp_size={pp_size} M={num_microbatches} nodes={len(nodes)} setup={zbv_mem_setup}")

    # ---- buffers ----
    input_tensors = [[], []]          # per-chunk FIFO for backward (autograd)
    output_tensors = [[], []]
    # V-vertex: chunk0 out -> chunk1 in (rank p-1)
    local_send_forward_buffer = []
    # V-vertex: chunk1 grad -> chunk0 grad (rank p-1)
    local_send_backward_buffer = []
    # comm queues keyed by chunk: filled by RECV_* nodes, drained by compute nodes;
    # filled by compute nodes, drained by SEND_* nodes.
    recv_fwd_q = [[], []]
    recv_bwd_q = [[], []]
    send_fwd_q = [[], []]
    send_bwd_q = [[], []]
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    WeightGradStore.reset()

    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage

    def vp_first(chunk):
        return chunk == 0 and is_first

    def vp_last(chunk):
        return chunk == 1 and is_first          # V-shape: loss at stage0/chunk1

    # ---- direction-split PGs (4 groups, keyed (chunk, fwd)); reused as-is ----
    pgs = _zbv_dir_groups(p2p_communicator, config)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    # [(handle, tensor)] in-flight isend
    sends = []

    def _to_next(node):
        # comm_direction NEXT -> peer is next_rank, PREV -> prev_rank
        return str(node.comm_direction).endswith('NEXT')

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    def do_recv(node, fwd):
        chunk = node.chunk
        src = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        t = torch.empty(tensor_shape, requires_grad=True, device=dev,
                        dtype=config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.irecv, t, src, pg)])[0]
        h.wait()
        (recv_fwd_q if fwd else recv_bwd_q)[chunk].append([t])

    def do_send(node, fwd):
        chunk = node.chunk
        q = (send_fwd_q if fwd else send_bwd_q)[chunk]
        t = q.pop(0)
        x = t[0] if isinstance(t, list) else t
        dst = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        s = x if x.dtype == config.pipeline_dtype else x.to(
            config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.isend, s, dst, pg)])[0]
        sends.append((h, s))
        if fwd and x._base is None:
            deallocate_output_tensor(x, config.deallocate_pipeline_outputs)

    # ---- F / B / W ----
    f_count = [0, 0]

    def do_forward(node):
        chunk, mb = node.chunk, node.microbatch
        if _dbg:
            m = model[chunk]
            print(f"[MODEL rank{rank}] chunk={chunk} "
                  f"pre_process={getattr(m,'pre_process',None)} "
                  f"post_process={getattr(m,'post_process',None)} "
                  f"vp_last={vp_last(chunk)} vp_first={vp_first(chunk)}",
                  file=_sys.stderr, flush=True)
        if vp_first(chunk):
            input_tensor = None
        elif is_last and chunk == 1:
            input_tensor = local_send_forward_buffer.pop(0)   # V-vertex local
        else:
            input_tensor = recv_fwd_q[chunk].pop(
                0)           # from RECV_FORWARD

        if _dbg:
            from megatron.core.utils import get_attr_wrapped_model
            try:
                pre = get_attr_wrapped_model(model[chunk], 'pre_process')
                post = get_attr_wrapped_model(model[chunk], 'post_process')
            except Exception as e:
                pre = post = f'err:{e}'
            print(f"[MODEL2 rank{rank}] chunk={chunk} pre={pre} post={post}",
                  file=_sys.stderr, flush=True)
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator[chunk],
            model[chunk],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, f_count[chunk] == 0
            ),
            current_microbatch=mb,
            vp_stage=chunk,
            is_last_stage=vp_last(chunk),
        )
        f_count[chunk] += 1
        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        orig = output_tensor[0] if isinstance(
            output_tensor, list) else output_tensor
        if vp_last(chunk):
            pass                                              # loss: no send
        elif is_last and chunk == 0:
            # V-vertex: chunk0 out -> chunk1 in (local, no comm node). Detach so
            # chunk1 backward doesn't free chunk0's saved tensor; cast to
            # pipeline_dtype so rank p-1 chunk1 doesn't run fp32.
            detached = [t.detach().to(config.pipeline_dtype).requires_grad_() for t in
                        (output_tensor if isinstance(output_tensor, list) else [output_tensor])]
            local_send_forward_buffer.append(detached)
            if orig._base is None:
                deallocate_output_tensor(
                    orig, config.deallocate_pipeline_outputs)
        else:
            # SEND_FORWARD will send
            send_fwd_q[chunk].append(output_tensor)

        if not forward_only:
            input_tensors[chunk].append(input_tensor)
            output_tensors[chunk].append(output_tensor)

    def do_backward(node):
        chunk, mb = node.chunk, node.microbatch
        input_tensor = input_tensors[chunk].pop(0)
        output_tensor = output_tensors[chunk].pop(0)

        if vp_last(chunk):
            output_tensor_grad = None                          # loss stage seed
        elif is_last and chunk == 0:
            output_tensor_grad = local_send_backward_buffer.pop(
                0)  # V-vertex local
        else:
            output_tensor_grad = recv_bwd_q[chunk].pop(
                0)      # from RECV_BACKWARD

        input_tensor_grad = backward_step_input(
            input_tensor, output_tensor, output_tensor_grad, config, chunk=chunk
        )

        if vp_first(chunk):
            pass                                               # rank0 chunk0: grad vanishes
        elif is_last and chunk == 1:
            local_send_backward_buffer.append(
                input_tensor_grad)    # V-vertex local
        else:
            # SEND_BACKWARD will send
            send_bwd_q[chunk].append(input_tensor_grad)

    def do_weight(node):
        backward_step_weight(chunk=node.chunk)

    # ---- main loop: follow the scheduled node order verbatim ----
    for i, node in enumerate(nodes):
        if _dbg:
            print(f"[NODE rank{rank}] i={i}/{len(nodes)} {node.type.value} "
                  f"c{node.chunk} mb{node.microbatch}", file=_sys.stderr, flush=True)
        t = node.type.value
        if t == 'F':
            do_forward(node)
        elif t == 'RECV_FORWARD':
            do_recv(node, fwd=True)
        elif t == 'SEND_FORWARD':
            do_send(node, fwd=True)
        elif t == 'B':
            if not forward_only:
                do_backward(node)
        elif t == 'RECV_BACKWARD':
            if not forward_only:
                do_recv(node, fwd=False)
        elif t == 'SEND_BACKWARD':
            if not forward_only:
                do_send(node, fwd=False)
        elif t == 'W':
            if not forward_only:
                do_weight(node)
        else:
            pass                                               # POST_VALIDATION etc: unused
        _prune_sends()

    # drain remaining sends before buffers are reused next iteration
    for h, _t in sends:
        h.wait()
    sends.clear()
    assert not local_send_forward_buffer and not local_send_backward_buffer, (
        f"unconsumed V-vertex handoff: fwd={len(local_send_forward_buffer)} "
        f"bwd={len(local_send_backward_buffer)}"
    )
    for c in (0, 1):
        assert not recv_fwd_q[c] and not recv_bwd_q[c] and not send_fwd_q[c] and not send_bwd_q[c], (
            f"unconsumed comm queue rank{rank} chunk{c}: "
            f"rf={len(recv_fwd_q[c])} rb={len(recv_bwd_q[c])} "
            f"sf={len(send_fwd_q[c])} sb={len(send_bwd_q[c])}"
        )

    if not forward_only:
        WeightGradStore.assert_empty()

    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            if isinstance(config.grad_sync_func, list):
                for chunk in range(2):
                    config.grad_sync_func[chunk](model[chunk].parameters())
            else:
                for chunk in range(2):
                    config.grad_sync_func(model[chunk].parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store

# ============================================================================
# APPEND THIS TO THE END OF megatron/core/pipeline_parallel/schedules.py
# ============================================================================
# Chimera (Li & Hoefler, SC'21): bidirectional pipelines, comm-node-driven.
#
# RELATION TO THE EXISTING EXECUTORS
#   Structurally this is forward_backward_vshape_pipelining MINUS two things and
#   PLUS one:
#     - no W nodes            (Chimera does not split the backward)
#     - no V-vertex handoff   (each replica's loss is on its own last stage, so
#                              the forward->backward turn is an ordinary local
#                              one, not a chunk0->chunk1 handoff)
#     + a microbatch router   (see below)
#   The (chunk, fwd) -> wire-direction table is IDENTICAL to ZB-V, so
#   _zbv_dir_groups (the 4 direction-split PGs) is reused unchanged.
#
#   forward_backward_zbv_pipelining and forward_backward_vshape_pipelining are
#   NOT touched: their measurements stay reproducible.
#
# WHY THE ROUTER
#   A microbatch is processed by exactly ONE replica, but by TWO ranks: replica0
#   reads mb tokens on rank0/chunk0 and computes its loss on rank(d-1)/chunk0.
#   Those two ranks visit the chunks in different orders --
#       rank0   : F0.0 F0.1 F1.2 F1.3 ...
#       rank d-1: F1.2 F1.3 F0.0 F0.1 ...
#   -- so a plain sequential iterator hands rank0/chunk0 stream items {0,1} and
#   rank(d-1)/chunk0 items {2,3}: the labels no longer belong to the tokens.
#   Nothing crashes; the loss is simply wrong. _ChimeraBatchRouter indexes the
#   stream by GLOBAL microbatch id instead, which both ranks agree on because
#   (DP=1, same seed, same sampler) they see the same stream.
#
# LOGGED LOSS IS CURRENTLY HALF -- KNOWN GAP
#   Chimera has two loss stages (rank0/chunk1 and rank(d-1)/chunk0), each holding
#   M/2 microbatches, and training_step divides by num_microbatches. So each of
#   the two ranks reports half of the true average and print_rank_last shows
#   rank0's half. Gradients are unaffected (they go through the stage-replica
#   all-reduce in chimera_replica.py), so wgrad verification is still valid.
#   Fixing the log needs a SUM across {0, d-1} in training_step's loss reduction.


class _ChimeraBatchRouter:
    """Serves the underlying data stream by GLOBAL microbatch id.

    Passed to forward_step as the data_iterator for BOTH chunks; the executor
    calls select(mb) immediately before each forward. Items are pulled from the
    base iterator lazily and cached, so the stream is consumed in order and each
    item exactly once. drain() at the end of the iteration guarantees the base
    iterator advances by exactly num_microbatches, keeping the next iteration
    aligned with the other rank.
    """

    def __init__(self, base_iterator, num_microbatches):
        # None on ranks that hold neither an embedding nor a loss head: megatron
        # does not build a data iterator for them, and pretrain_gpt's get_batch
        # returns early before touching it. The router must tolerate that.
        self._base = base_iterator
        self._M = num_microbatches
        self._cache = {}
        self._cursor = 0
        self._want = None

    def select(self, mb):
        assert 0 <= mb < self._M, f"microbatch {mb} out of range [0,{self._M})"
        self._want = mb

    def __iter__(self):
        return self

    def __next__(self):
        assert self._base is not None, (
            "chimera: this rank has no data iterator, but forward_step asked for "
            "a batch. The first/last-stage gate is wrong -- a middle rank is "
            "being treated as a loss or embedding stage."
        )
        assert self._want is not None, (
            "chimera: data requested without select(); the executor must call "
            "router.select(mb) before every forward_step"
        )
        mb = self._want
        self._want = None
        while self._cursor <= mb:
            self._cache[self._cursor] = next(self._base)
            self._cursor += 1
        return self._cache[mb]

    def drain(self):
        """Consume any microbatches this rank never asked for.

        Ranks 0 and d-1 request all M (each holds one embedding and one loss
        head), so this is normally a no-op; it exists so a future change in
        who-reads-what cannot desynchronise the two streams. Ranks with no
        iterator have nothing to drain.
        """
        if self._base is None:
            return
        while self._cursor < self._M:
            next(self._base)
            self._cursor += 1
        self._cache.clear()
        self._want = None


def forward_backward_chimera_pipelining(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length=None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step=None,
    adjust_tensor_shapes_fn=None,
    p2p_communicator=None,
    pg_collection=None,
    force_all_reduce=False,
):
    """Chimera executor (PP even >= 4, VP == 2, two model replicas)."""
    from megatron.core.pipeline_parallel.chimera_schedule import build_chimera_schedule
    from megatron.core.pipeline_parallel.chimera_replica import (
        eager_chunk, eager_sync_enabled, start_eager_sync)

    assert isinstance(model, list) and len(model) == 2, \
        "Chimera (f=1) expects exactly 2 model chunks (VP=2)"
    assert isinstance(data_iterator, list) and len(data_iterator) == 2, \
        "Chimera expects 2 data iterators"

    config = get_model_config(model[0])

    # ---- setup (same shape as the other comm-node-driven executors) ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = parallel_state.get_pipeline_model_parallel_group()
        pg_collection.embd = parallel_state.get_embedding_group(
            check_initialized=False)
        pg_collection.pos_embd = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        def multi_no_sync():
            stack = contextlib.ExitStack()
            for f in config.no_sync_func:
                stack.enter_context(f())
            return stack
        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    tensor_shape = (seq_length // cp_size,
                    micro_batch_size, config.hidden_size)
    if config.sequence_parallel:
        tensor_shape = (tensor_shape[0] // tp_group.size(),
                        tensor_shape[1], tensor_shape[2])

    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    nodes = build_chimera_schedule(pp_size, num_microbatches)[rank]
    if os.environ.get('PIPELINE_SCHEDULE') == 'tessel_x':
        from megatron.core.pipeline_parallel.tessel_schedule import (
            build_tessel_schedule)
        nodes = build_tessel_schedule(pp_size, num_microbatches)[rank]
    else:
        nodes = build_chimera_schedule(pp_size, num_microbatches)[rank]

    import sys as _sys
    _dbg = os.environ.get('CHIMERA_DEBUG') == '1'

    def _log(msg):
        if _dbg:
            print(f"[CHIMERA rank{rank}] {msg}", file=_sys.stderr, flush=True)

    _log(f"start: pp={pp_size} M={num_microbatches} nodes={len(nodes)}")

    # ---- microbatch router: one per rank, shared by both chunks ----
    # Both chunks index the SAME stream by global mb id (see header). Using
    # data_iterator[0] as the base and never touching [1] keeps ranks 0 and d-1
    # reading identical items for identical mb ids.
    router = _ChimeraBatchRouter(data_iterator[0], num_microbatches)
    chunk_iters = [router, router]

    # ---- buffers ----
    input_tensors = [[], []]
    output_tensors = [[], []]
    recv_fwd_q = [[], []]
    recv_bwd_q = [[], []]
    send_fwd_q = [[], []]
    send_bwd_q = [[], []]
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    is_first = p2p_communicator.is_pp_first_stage        # rank == 0
    is_last = p2p_communicator.is_pp_last_stage          # rank == d-1

    def vp_first(chunk):
        """Holds its replica's stage 0 -> owns the embedding, receives no input."""
        return (chunk == 0 and is_first) or (chunk == 1 and is_last)

    def vp_last(chunk):
        """Holds its replica's stage d-1 -> owns the loss head, sends no output."""
        return (chunk == 0 and is_last) or (chunk == 1 and is_first)

    # ---- direction-split PGs: (chunk, fwd) table is identical to ZB-V ----
    pgs = _zbv_dir_groups(p2p_communicator, config)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    sends = []

    def _to_next(node):
        return str(node.comm_direction).endswith('NEXT')

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    def do_recv(node, fwd):
        chunk = node.chunk
        src = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        t = torch.empty(tensor_shape, requires_grad=True, device=dev,
                        dtype=config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.irecv, t, src, pg)])[0]
        h.wait()
        (recv_fwd_q if fwd else recv_bwd_q)[chunk].append([t])

    def do_send(node, fwd):
        chunk = node.chunk
        q = (send_fwd_q if fwd else send_bwd_q)[chunk]
        t = q.pop(0)
        x = t[0] if isinstance(t, list) else t
        dst = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        s = x if x.dtype == config.pipeline_dtype else x.to(
            config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.isend, s, dst, pg)])[0]
        sends.append((h, s))
        # `_base is None` guard: an autocast fp32 output re-viewed by .to() would
        # trip deallocate_output_tensor's `assert out._base is None`.
        if fwd and x._base is None:
            deallocate_output_tensor(x, config.deallocate_pipeline_outputs)

    f_count = [0, 0]
    b_count = [0, 0]
    # Eager gradient sync (paper Sec 3.2 / Fig 4b): the chunk holding the larger
    # global stage id finishes its backward ~2 compute nodes before the end, so
    # its replica reduction can overlap that tail. The other chunk completes on
    # the very last node and cannot be hidden -- the paper makes the same
    # observation for middle stages.
    mb_per_chunk = num_microbatches // 2
    _eager_c = eager_chunk() if (eager_sync_enabled() and not forward_only) else None

    def do_forward(node):
        chunk, mb = node.chunk, node.microbatch
        if vp_first(chunk):
            input_tensor = None
        else:
            input_tensor = recv_fwd_q[chunk].pop(0)

        router.select(mb)          # <-- global-mb-id addressing; see header
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            chunk_iters[chunk],
            model[chunk],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, f_count[chunk] == 0
            ),
            current_microbatch=mb,
            vp_stage=chunk,
            is_last_stage=vp_last(chunk),
        )
        f_count[chunk] += 1
        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        if not vp_last(chunk):
            send_fwd_q[chunk].append(output_tensor)

        if not forward_only:
            input_tensors[chunk].append(input_tensor)
            output_tensors[chunk].append(output_tensor)

    def do_backward(node):
        chunk, mb = node.chunk, node.microbatch
        # FIFO is exact: within a chunk both F and B run in ascending mb order.
        input_tensor = input_tensors[chunk].pop(0)
        output_tensor = output_tensors[chunk].pop(0)

        if vp_last(chunk):
            output_tensor_grad = None                     # loss stage seeds itself
        else:
            output_tensor_grad = recv_bwd_q[chunk].pop(0)

        input_tensor_grad = backward_step(
            input_tensor, output_tensor, output_tensor_grad, config)

        if not vp_first(chunk):
            send_bwd_q[chunk].append(input_tensor_grad)

        b_count[chunk] += 1
        if chunk == _eager_c and b_count[chunk] == mb_per_chunk:
            start_eager_sync(model)

    # ---- main loop: follow the scheduled node order verbatim ----
    for i, node in enumerate(nodes):
        t = node.type.value
        if _dbg:
            print(f"[NODE rank{rank}] {i}/{len(nodes)} {t} c{node.chunk} "
                  f"mb{node.microbatch}", file=_sys.stderr, flush=True)
        if t == 'F':
            do_forward(node)
        elif t == 'RECV_FORWARD':
            do_recv(node, fwd=True)
        elif t == 'SEND_FORWARD':
            do_send(node, fwd=True)
        elif t == 'B':
            if not forward_only:
                do_backward(node)
        elif t == 'RECV_BACKWARD':
            if not forward_only:
                do_recv(node, fwd=False)
        elif t == 'SEND_BACKWARD':
            if not forward_only:
                do_send(node, fwd=False)
        elif t == 'W':
            raise AssertionError("Chimera schedule must not contain W nodes")
        _prune_sends()

    for h, _t in sends:
        h.wait()
    sends.clear()
    router.drain()

    for c in (0, 1):
        assert not recv_fwd_q[c] and not recv_bwd_q[c] \
            and not send_fwd_q[c] and not send_bwd_q[c], (
            f"unconsumed comm queue rank{rank} chunk{c}: "
            f"rf={len(recv_fwd_q[c])} rb={len(recv_bwd_q[c])} "
            f"sf={len(send_fwd_q[c])} sb={len(send_bwd_q[c])}")
        if not forward_only:
            assert not input_tensors[c] and not output_tensors[c], (
                f"unconsumed activations rank{rank} chunk{c}: "
                f"in={len(input_tensors[c])} out={len(output_tensors[c])}")

    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            if isinstance(config.grad_sync_func, list):
                for chunk in range(2):
                    config.grad_sync_func[chunk](model[chunk].parameters())
            else:
                for chunk in range(2):
                    config.grad_sync_func(model[chunk].parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        # NOTE: config.finalize_model_grads_func is wrapped in training.py to run
        # chimera_replica.allreduce_stage_replica_grads() first. Without that
        # wrapper each replica keeps only its own half of the batch gradient.
        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store

# ============================================================================
# APPEND THIS TO THE END OF megatron/core/pipeline_parallel/schedules.py
# ============================================================================
# BitPipe (Wu, Chen, Yu, AAAI'25): two V-shaped interleaved pipelines in opposite
# directions. 4 model chunks per rank, comm-node-driven.
#
# RELATION TO THE EXISTING EXECUTORS
#   forward_backward_vshape_pipelining : 1 replica, 2 chunks, W nodes, 1 V-vertex
#   forward_backward_chimera_pipelining: 2 replicas, 2 chunks, no W, no V-vertex
#   this                               : 2 replicas, 4 chunks, no W, 2 V-vertices
#
#   Neither of those two is modified: their measurements stay reproducible.
#
# THE FOUR DIFFERENCES FROM chimera, all of which come from "2 chunks -> 4"
#
#   (1) EIGHT direction-split PGs, not four. wire_pred() gives the wire direction
#       per (chunk, fwd):  c0-F and c3-F run r->r+1 ; c1-F and c2-F run r->r-1 ;
#       backward reverses each. So four independent chains share each wire, and on
#       a single communicator an irecv posted for one chain can match another
#       chain's isend. One PG per (chunk, fwd) keeps them separate.
#
#   (2) TWO V-vertex local handoffs, on DIFFERENT ranks.
#           rank p-1 : down c0 (stage p-1) -> down c1 (stage p)
#           rank 0   : up   c2 (stage p-1) -> up   c3 (stage p)
#       The ZB-V executor hard-codes `is_last and chunk == 0/1`; that cannot
#       express "on rank 0 for one replica and on rank p-1 for the other", so the
#       test is written against the GLOBAL STAGE instead:
#           stage == p-1  -> its F output and its B input are local
#           stage == p    -> its F input and its B output are local
#       Those are the same two conditions the dry-run in
#       verify_bitpipe_passes.py replays, so the code and the check agree by
#       construction.
#
#   (3) EMBEDDING AND LOSS ARE ON THE SAME RANK, per replica. Both ends of a V
#       land on one device:
#           rank 0   : down embedding (c0, stage 0) + down loss (c1, stage 2p-1)
#           rank p-1 : up   embedding (c2, stage 0) + up   loss (c3, stage 2p-1)
#       Consequence for the data feed: rank 0 asks the router for the DOWN
#       replica's M/2 ids only (it needs tokens for c0 and labels for c1, same
#       ids), so router.drain() must consume the OTHER M/2 to keep the stream
#       aligned with rank p-1. In chimera drain() was a documented no-op; here it
#       is load-bearing. If it is skipped, the two ranks' streams drift by M/2 per
#       iteration and the loss is silently computed against the wrong tokens.
#
#   (4) EAGER SYNC IS PER CHUNK. Each chunk's replica reduction is issued the
#       moment that chunk's last backward lands, so up to N_CHUNKS-1 overlap the
#       tail. bitpipe_replica.preflight_check() must run BEFORE the first backward
#       (NCCL needs a matching issue order across the pair, and the completion
#       order is not the ascending-stage order).
#
# LOGGED LOSS: two loss heads (rank 0 down, rank p-1 up), each holding M/2
# microbatches. training_step divides by the actual number of entries, so the
# printed value is a correct average over M/2 -- noisier, not wrong. Same as
# chimera; _is_loss_rank() points print_rank_last at rank 0.


# Cached {(chunk, fwd): pg} for BitPipe. Eight independent chains; see wire_pred.
_BITPIPE_DIR_GROUPS = None


def _bitpipe_dir_groups(p2p_communicator, config):
    """One NCCL communicator per (chunk, direction) chain -- eight of them.

    Same rationale as _zbv_dir_groups, one level up: with 4 chunks, four chains
    share the r -> r+1 wire (c0-F, c3-F, c1-B, c2-B) and four share r -> r-1.
    Sharing a communicator would let them cross-match AND serialise on that PG's
    internal NCCL stream.

    Deliberately a separate cache from _ZBV_DIR_GROUPS: a run is one policy, and
    sharing the global would hand ZB-V's 4-group dict to BitPipe (KeyError on
    chunk 2) or vice versa.
    """
    global _BITPIPE_DIR_GROUPS
    if _BITPIPE_DIR_GROUPS is not None:
        return _BITPIPE_DIR_GROUPS

    from megatron.core.pipeline_parallel.bitpipe_schedule import (
        N_CHUNKS, wire_pred)

    pp_group = p2p_communicator.pp_group
    ranks = torch.distributed.get_process_group_ranks(pp_group)
    groups = {}
    # new_group() is collective over the default group: same order on every rank.
    for chunk in range(N_CHUNKS):
        for fwd in (True, False):
            groups[(chunk, fwd)] = torch.distributed.new_group(ranks)

    dev = torch.cuda.current_device()
    dt = config.pipeline_dtype
    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank

    def _warm(pg, pred):
        # NCCL connects a peer pair lazily inside ncclGroupEnd(), and that connect
        # blocks until the peer posts the matching op. Warm each pg in the exact
        # direction it will be used or the first real op wedges there.
        ops = []
        if pred:
            if not is_first:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
            if not is_last:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
        else:
            if not is_last:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
            if not is_first:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
        if ops:
            for r in _dist.batch_isend_irecv(ops):
                r.wait()
        torch.cuda.synchronize()

    for (chunk, fwd), pg in groups.items():
        _warm(pg, wire_pred(chunk, fwd))

    if os.environ.get('BITPIPE_DEBUG') == '1':
        _r = torch.distributed.get_rank()
        for (chunk, fwd), pg in groups.items():
            print(f"[PG rank{_r}] key=(c{chunk},fwd={fwd}) "
                  f"pred={wire_pred(chunk, fwd)} name={pg.group_name}", flush=True)

    _BITPIPE_DIR_GROUPS = groups
    return _BITPIPE_DIR_GROUPS


class _BitPipeBatchRouter:
    """Serves the underlying data stream by GLOBAL microbatch id.

    Identical to _ChimeraBatchRouter; duplicated so chimera's file is untouched.

    Why global-id addressing is still required even though a replica's embedding
    and loss live on the SAME rank: that rank visits its two data-consuming
    chunks interleaved (c0 for mb a, c0 for mb b, then c1 for mb a, c1 for mb b),
    and each mb must yield the SAME item to both. A plain iterator would hand c1
    items c0 already consumed.

    drain() is load-bearing here (unlike in chimera): rank 0 only ever asks for
    the down replica's M/2 ids, so the remaining M/2 must be consumed to keep
    this rank's stream aligned with rank p-1's.
    """

    def __init__(self, base_iterator, num_microbatches, expect_ids=None,
                 expect_times=0):
        # None on ranks that hold neither an embedding nor a loss head: megatron
        # does not build a data iterator for them, and pretrain_gpt's get_batch
        # returns early before touching it. The router must tolerate that.
        self._base = base_iterator
        self._M = num_microbatches
        self._cache = {}
        self._cursor = 0
        self._want = None
        # AUDIT. A duplicated or skipped microbatch is the one wrong-data failure
        # mode that survives every other check: the gradient still has the right
        # magnitude (so grad norm matches) and the right number of terms (so no
        # count assertion fires), it is just summed over the wrong multiset. It
        # shows up as cos ~ 0.99 and rel ~ 1/M against a reference schedule --
        # far too large for fp32 reassociation, far too small to look broken.
        self._expect_ids = set(expect_ids) if expect_ids is not None else None
        self._expect_times = expect_times
        self._served = {}

    def select(self, mb):
        assert 0 <= mb < self._M, f"microbatch {mb} out of range [0,{self._M})"
        self._want = mb

    def __iter__(self):
        return self

    def __next__(self):
        assert self._base is not None, (
            "bitpipe: this rank has no data iterator, but forward_step asked for "
            "a batch. The first/last-stage gate is wrong -- a middle rank is "
            "being treated as a loss or embedding stage."
        )
        assert self._want is not None, (
            "bitpipe: data requested without select(); the executor must call "
            "router.select(mb) before every forward_step"
        )
        mb = self._want
        self._want = None
        while self._cursor <= mb:
            self._cache[self._cursor] = next(self._base)
            self._cursor += 1
        self._served[mb] = self._served.get(mb, 0) + 1
        return self._cache[mb]

    def audit(self):
        """Every expected id served, each exactly expect_times, nothing else."""
        if self._expect_ids is None:
            return
        got = set(self._served)
        counts = sorted(set(self._served.values()))
        assert got == self._expect_ids and counts in ([], [self._expect_times]), (
            f"bitpipe router audit failed.\n"
            f"  expected ids {sorted(self._expect_ids)}, each served "
            f"{self._expect_times}x (one per data-consuming chunk)\n"
            f"  actually served {dict(sorted(self._served.items()))}\n"
            f"  missing={sorted(self._expect_ids - got)} "
            f"extra={sorted(got - self._expect_ids)}\n"
            f"A duplicated or skipped id keeps the gradient's magnitude and term "
            f"count correct while summing the wrong multiset -- it looks like "
            f"cos~0.99 / rel~1/M against a reference schedule, not like a crash."
        )

    def drain(self):
        """Consume any microbatches this rank never asked for."""
        self.audit()
        if self._base is None:
            return
        while self._cursor < self._M:
            next(self._base)
            self._cursor += 1
        self._cache.clear()
        self._want = None


def forward_backward_bitpipe_pipelining(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length=None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step=None,
    adjust_tensor_shapes_fn=None,
    p2p_communicator=None,
    pg_collection=None,
    force_all_reduce=False,
):
    """BitPipe executor (PP even >= 4, VP == 4, two model replicas in a V)."""
    from megatron.core.pipeline_parallel.bitpipe_schedule import (
        N_CHUNKS, bitpipe_microbatch_split, build_bitpipe_schedule, replica_of,
        stage_of)
    from megatron.core.pipeline_parallel.bitpipe_replica import (
        eager_sync_enabled, preflight_check, start_eager_sync_chunk)

    assert isinstance(model, list) and len(model) == N_CHUNKS, (
        f"BitPipe expects exactly {N_CHUNKS} model chunks (VP=4), got "
        f"{len(model) if isinstance(model, list) else type(model)}")
    assert isinstance(data_iterator, list) and len(data_iterator) == N_CHUNKS, (
        f"BitPipe expects {N_CHUNKS} data iterators")

    config = get_model_config(model[0])

    # ---- setup (same shape as the other comm-node-driven executors) ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = parallel_state.get_pipeline_model_parallel_group()
        pg_collection.embd = parallel_state.get_embedding_group(
            check_initialized=False)
        pg_collection.pos_embd = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        def multi_no_sync():
            stack = contextlib.ExitStack()
            for f in config.no_sync_func:
                stack.enter_context(f())
            return stack
        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    tensor_shape = (seq_length // cp_size,
                    micro_batch_size, config.hidden_size)
    if config.sequence_parallel:
        tensor_shape = (tensor_shape[0] // tp_group.size(),
                        tensor_shape[1], tensor_shape[2])

    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    nodes = build_bitpipe_schedule(pp_size, num_microbatches)[rank]

    import sys as _sys
    _dbg = os.environ.get('BITPIPE_DEBUG') == '1'

    def _log(msg):
        if _dbg:
            print(f"[BITPIPE rank{rank}] {msg}", file=_sys.stderr, flush=True)

    # ---- position predicates, ALL derived from the global stage id ----
    # This is the only place the four roles are decided, and stage_of() is the
    # single source of truth shared with the patches and the verifiers.
    def gstage(c):
        return stage_of(pp_size, rank, c)

    def vp_first(c):
        """Holds its replica's stage 0 -> owns the embedding, receives no input."""
        return gstage(c) == 0

    def vp_last(c):
        """Holds its replica's stage 2p-1 -> owns the loss head, sends no output."""
        return gstage(c) == 2 * pp_size - 1

    def at_vertex_in(c):
        """Stage p-1: F output goes to the local buffer, B input comes from it."""
        return gstage(c) == pp_size - 1

    def at_vertex_out(c):
        """Stage p: F input comes from the local buffer, B output goes to it."""
        return gstage(c) == pp_size

    _log(f"start: pp={pp_size} M={num_microbatches} nodes={len(nodes)} "
         f"stages={[gstage(c) for c in range(N_CHUNKS)]}")

    # ---- microbatch router: one per rank, shared by all four chunks ----
    # At most one replica has data roles on any given rank (both ends of that
    # replica's V), so a single router indexed by global mb id suffices.
    #
    # DO NOT use data_iterator[0]. megatron builds ONE iterator per chunk and
    # leaves it None for chunks with no data role, and BitPipe's data-carrying
    # chunks are not always the low indices:
    #     rank 0    -> c0 (stage 0, embedding) + c1 (stage 2p-1, loss)
    #     rank p-1  -> c2 (stage 0, embedding) + c3 (stage 2p-1, loss)
    #     middle    -> none
    # So on rank p-1 data_iterator[0] is None. chimera got away with index 0
    # because both of ITS data ranks happened to carry the role on chunk0
    # (replica0's embedding on rank 0, replica0's loss on rank d-1) -- a
    # coincidence of the mirror layout that the V layout does not reproduce.
    _want_data = [c for c in range(N_CHUNKS) if vp_first(c) or vp_last(c)]
    _has_data = [c for c in range(N_CHUNKS) if data_iterator[c] is not None]
    assert set(_want_data) <= set(_has_data), (
        f"bitpipe rank{rank}: chunks {_want_data} carry a data role "
        f"(stages {[gstage(c) for c in _want_data]}; 0 = embedding, "
        f"{2 * pp_size - 1} = loss) but megatron built iterators only for "
        f"{_has_data}. The dataset gate in pretrain_gpt "
        f"(is_dataset_built_on_rank / is_first_or_last_pipeline_stage) is not "
        f"resolving BitPipe's per-chunk roles -- check that it passes "
        f"ignore_virtual=False with vp_stage."
    )
    # All of this rank's iterators are over the SAME stream at the same consumed
    # offset, so any one of them will do; take the first data-carrying chunk so
    # the choice is derived from the layout rather than assumed.
    _base_it = data_iterator[_want_data[0]] if _want_data else None
    # Which global ids this rank must see, and how many times. Every data chunk
    # on a rank belongs to the SAME replica (both ends of that replica's V), so
    # they all want that replica's id set, once each.
    if _want_data:
        _down_mb, _up_mb = bitpipe_microbatch_split(pp_size, num_microbatches)
        _rep = replica_of(_want_data[0])
        assert all(replica_of(c) == _rep for c in _want_data), (
            f"bitpipe rank{rank}: data chunks {_want_data} span both replicas; "
            f"one router cannot serve two disjoint id sets")
        _expect = _down_mb if _rep == 0 else _up_mb
    else:
        _expect = None
    router = _BitPipeBatchRouter(_base_it, num_microbatches, expect_ids=_expect,
                                 expect_times=len(_want_data))
    chunk_iters = [router] * N_CHUNKS
    _log(f"router base = data_iterator[{_want_data[0] if _want_data else None}] "
         f"(data chunks {_want_data}, built {_has_data}, "
         f"expect ids {_expect} x{len(_want_data)})")

    # ---- buffers ----
    input_tensors = [[] for _ in range(N_CHUNKS)]
    output_tensors = [[] for _ in range(N_CHUNKS)]
    recv_fwd_q = [[] for _ in range(N_CHUNKS)]
    recv_bwd_q = [[] for _ in range(N_CHUNKS)]
    send_fwd_q = [[] for _ in range(N_CHUNKS)]
    send_bwd_q = [[] for _ in range(N_CHUNKS)]
    # V-vertex handoffs, one per REPLICA (down on rank p-1, up on rank 0).
    # Indexed by replica, not by chunk: the producing and consuming chunks differ.
    local_fwd = [[], []]
    local_bwd = [[], []]
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    # ---- eight direction-split PGs ----
    pgs = _bitpipe_dir_groups(p2p_communicator, config)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    sends = []

    def _to_next(node):
        return str(node.comm_direction).endswith('NEXT')

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    def do_recv(node, fwd):
        chunk = node.chunk
        src = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        t = torch.empty(tensor_shape, requires_grad=True, device=dev,
                        dtype=config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.irecv, t, src, pg)])[0]
        h.wait()
        (recv_fwd_q if fwd else recv_bwd_q)[chunk].append([t])

    def do_send(node, fwd):
        chunk = node.chunk
        q = (send_fwd_q if fwd else send_bwd_q)[chunk]
        t = q.pop(0)
        x = t[0] if isinstance(t, list) else t
        dst = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        s = x if x.dtype == config.pipeline_dtype else x.to(
            config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.isend, s, dst, pg)])[0]
        sends.append((h, s))
        # `_base is None` guard: an autocast fp32 output re-viewed by .to() would
        # trip deallocate_output_tensor's `assert out._base is None`.
        if fwd and x._base is None:
            deallocate_output_tensor(x, config.deallocate_pipeline_outputs)

    f_count = [0] * N_CHUNKS
    b_count = [0] * N_CHUNKS
    mb_per_replica = num_microbatches // 2      # each chunk sees this many F and B
    _eager = eager_sync_enabled() and not forward_only

    # Pre-flight BEFORE any compute: NCCL needs the pair to agree on the order in
    # which the per-chunk reductions are issued, and with 4 chunks that order is
    # not the ascending-stage order, so it is checked rather than argued.
    if _eager:
        preflight_check(num_microbatches)

    def do_forward(node):
        chunk, mb = node.chunk, node.microbatch
        rep = replica_of(chunk)
        if vp_first(chunk):
            input_tensor = None
        elif at_vertex_out(chunk):
            input_tensor = local_fwd[rep].pop(0)          # V-vertex local
        else:
            input_tensor = recv_fwd_q[chunk].pop(0)

        router.select(mb)          # global-mb-id addressing; see the router
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            chunk_iters[chunk],
            model[chunk],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, f_count[chunk] == 0
            ),
            current_microbatch=mb,
            vp_stage=chunk,
            is_last_stage=vp_last(chunk),
        )
        f_count[chunk] += 1
        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        orig = output_tensor[0] if isinstance(
            output_tensor, list) else output_tensor
        if vp_last(chunk):
            pass                                          # loss: no send
        elif at_vertex_in(chunk):
            # V-vertex: stage p-1 out -> stage p in, same device, no comm node.
            # Detach so the next chunk's backward does not free this chunk's saved
            # tensors, and cast to pipeline_dtype so the consumer does not run fp32.
            detached = [t.detach().to(config.pipeline_dtype).requires_grad_() for t in
                        (output_tensor if isinstance(output_tensor, list) else [output_tensor])]
            local_fwd[rep].append(detached)
            if orig._base is None:
                deallocate_output_tensor(
                    orig, config.deallocate_pipeline_outputs)
        else:
            # SEND_FORWARD will send
            send_fwd_q[chunk].append(output_tensor)

        if not forward_only:
            input_tensors[chunk].append(input_tensor)
            output_tensors[chunk].append(output_tensor)

    def do_backward(node):
        chunk, mb = node.chunk, node.microbatch
        rep = replica_of(chunk)
        # FIFO is exact: within a chunk both F and B run in ascending mb order.
        # verify_bitpipe_passes.py asserts this against the generated schedule.
        input_tensor = input_tensors[chunk].pop(0)
        output_tensor = output_tensors[chunk].pop(0)

        if vp_last(chunk):
            output_tensor_grad = None                     # loss stage seeds itself
        elif at_vertex_in(chunk):
            output_tensor_grad = local_bwd[rep].pop(0)    # V-vertex local
        else:
            output_tensor_grad = recv_bwd_q[chunk].pop(0)

        input_tensor_grad = backward_step(
            input_tensor, output_tensor, output_tensor_grad, config)

        if vp_first(chunk):
            pass                                          # embedding: grad vanishes
        elif at_vertex_out(chunk):
            local_bwd[rep].append(input_tensor_grad)      # V-vertex local
        else:
            send_bwd_q[chunk].append(input_tensor_grad)

        b_count[chunk] += 1
        # This chunk's gradients are final: BitPipe has no W nodes, so nothing
        # later touches this chunk's parameters.
        if _eager and b_count[chunk] == mb_per_replica:
            start_eager_sync_chunk(model, chunk)

    # ---- main loop: follow the scheduled node order verbatim ----
    for i, node in enumerate(nodes):
        t = node.type.value
        if _dbg:
            print(f"[NODE rank{rank}] {i}/{len(nodes)} {t} c{node.chunk} "
                  f"s{gstage(node.chunk)} mb{node.microbatch}",
                  file=_sys.stderr, flush=True)
        if t == 'F':
            do_forward(node)
        elif t == 'RECV_FORWARD':
            do_recv(node, fwd=True)
        elif t == 'SEND_FORWARD':
            do_send(node, fwd=True)
        elif t == 'B':
            if not forward_only:
                do_backward(node)
        elif t == 'RECV_BACKWARD':
            if not forward_only:
                do_recv(node, fwd=False)
        elif t == 'SEND_BACKWARD':
            if not forward_only:
                do_send(node, fwd=False)
        elif t == 'W':
            raise AssertionError("BitPipe schedule must not contain W nodes")
        else:
            raise AssertionError(
                f"unexpected node type {t!r} in BitPipe schedule")
        _prune_sends()

    for h, _t in sends:
        h.wait()
    sends.clear()
    router.drain()          # load-bearing here: see the router's docstring

    for c in range(N_CHUNKS):
        assert not recv_fwd_q[c] and not recv_bwd_q[c] \
            and not send_fwd_q[c] and not send_bwd_q[c], (
            f"unconsumed comm queue rank{rank} c{c} (stage {gstage(c)}): "
            f"rf={len(recv_fwd_q[c])} rb={len(recv_bwd_q[c])} "
            f"sf={len(send_fwd_q[c])} sb={len(send_bwd_q[c])}")
        if not forward_only:
            assert not input_tensors[c] and not output_tensors[c], (
                f"unconsumed activations rank{rank} c{c}: "
                f"in={len(input_tensors[c])} out={len(output_tensors[c])}")
    for rep in (0, 1):
        assert not local_fwd[rep] and not local_bwd[rep], (
            f"unconsumed V-vertex handoff rank{rank} replica{rep}: "
            f"fwd={len(local_fwd[rep])} bwd={len(local_bwd[rep])}")

    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            if isinstance(config.grad_sync_func, list):
                for chunk in range(N_CHUNKS):
                    config.grad_sync_func[chunk](model[chunk].parameters())
            else:
                for chunk in range(N_CHUNKS):
                    config.grad_sync_func(model[chunk].parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        # NOTE: config.finalize_model_grads_func is wrapped in training.py to run
        # bitpipe_replica.allreduce_stage_replica_grads() first. Without that
        # wrapper each replica keeps only its own half of the batch gradient.
        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store

# ============================================================================
# DualPipeV executor.
#
# PROVENANCE. DualPipeV has no paper. It is Sea AI Lab's "cut-in-half" reduction
# of DeepSeek-V3's DualPipe, credited in the deepseek-ai/DualPipe README, and the
# reference implementation (dualpipe/dualpipev.py) is its only definition. The
# schedule lives in dualpipev_schedule.py; see the PROVENANCE block there for
# what that costs us in verification and how it is compensated.
#
# WHY A COPY OF forward_backward_vshape_pipelining AND NOT A `variant` OF IT.
# The layouts are identical, so a shared function would need one extra branch --
# tempting, and wrong. zb_v / v_min / v_half have 120 measured cells each that
# must stay byte-reproducible; a shared executor puts all of them behind every
# future DualPipeV edit. Copying costs ~400 duplicated lines and buys the
# guarantee that a DualPipeV bug cannot regress three shipped policies.
#
# THE COMPLETE DIFF FROM THE ORIGINAL (nothing else was touched):
#   1. function name
#   2. `zbv_mem_setup` parameter dropped (DualPipeV has no variants)
#   3. docstring / the len(model)==2 assert message
#   4. nodes <- build_dualpipev_schedule, plus an M >= 2*PP guard at the entry
#   5. DUALPIPEV_DEBUG / DUALPIPEV_FUSE_BW instead of ZBV_DEBUG
#   6. a 'BW' branch in the node switch
#   7. do_backward(node, split=True) -- split=False routes to backward_step
#
# NOT DIFFERENT, deliberately: the four direction-split PGs (_zbv_dir_groups,
# shared cache included), vp_first / vp_last, both V-vertex local buffers, the
# per-chunk WeightGradStore usage, comm placement, and the RECV/SEND queue
# discipline. If any of those needed to change, the claim that DualPipeV reuses
# the ZB-V layout would be false and the seven model-placement switches would
# need revisiting too.
#
# UNVERIFIED ON HARDWARE. Written from the schedule and the original executor;
# no run yet. The first smoke test must check, in this order: (a) the M >= 2*PP
# guard fires on an M=4 cell, (b) validate_communication passes inside
# run_schedule_passes, (c) one iteration completes without a hang -- the ZB-H2
# deadlock was an NCCL eager-buffer effect no static check models, and DualPipeV
# has a comm pattern no policy here has run before, and (d) wgrad vs ZB-V at
# --rtol 0.
# ============================================================================


# ============================================================================
# DualPipeV executor.
#
# PROVENANCE. DualPipeV has no paper. It is Sea AI Lab's "cut-in-half" reduction
# of DeepSeek-V3's DualPipe, credited in the deepseek-ai/DualPipe README, and the
# reference implementation (dualpipe/dualpipev.py) is its only definition. The
# schedule lives in dualpipev_schedule.py; see the PROVENANCE block there for
# what that costs us in verification and how it is compensated.
#
# WHY A COPY OF forward_backward_vshape_pipelining AND NOT A `variant` OF IT.
# The layouts are identical, so a shared function would need one extra branch --
# tempting, and wrong. zb_v / v_min / v_half have 120 measured cells each that
# must stay byte-reproducible; a shared executor puts all of them behind every
# future DualPipeV edit. Copying costs ~400 duplicated lines and buys the
# guarantee that a DualPipeV bug cannot regress three shipped policies.
#
# THE COMPLETE DIFF FROM THE ORIGINAL (nothing else was touched):
#   1. function name
#   2. `zbv_mem_setup` parameter dropped (DualPipeV has no variants)
#   3. docstring / the len(model)==2 assert message
#   4. nodes <- build_dualpipev_schedule (local import, chimera-style),
#      plus an M >= 2*PP guard at the entry
#   5. DUALPIPEV_DEBUG / DUALPIPEV_FUSE_BW instead of ZBV_DEBUG
#   6. a 'BW' branch in the node switch
#   7. do_backward(node, split=True) -- split=False routes to backward_step
#
# NOT DIFFERENT, deliberately: the four direction-split PGs (_zbv_dir_groups,
# shared cache included), vp_first / vp_last, both V-vertex local buffers, the
# per-chunk WeightGradStore usage, comm placement, and the RECV/SEND queue
# discipline. If any of those needed to change, the claim that DualPipeV reuses
# the ZB-V layout would be false and the seven model-placement switches would
# need revisiting too.
#
# UNVERIFIED ON HARDWARE. Written from the schedule and the original executor;
# no run yet. The first smoke test must check, in this order: (a) the M >= 2*PP
# guard fires on an M=4 cell, (b) validate_communication passes inside
# run_schedule_passes, (c) one iteration completes without a hang -- the ZB-H2
# deadlock was an NCCL eager-buffer effect no static check models, and DualPipeV
# has a comm pattern no policy here has run before, and (d) wgrad vs ZB-V at
# --rtol 0.
# ============================================================================


def forward_backward_dualpipev_pipelining(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length=None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step=None,
    adjust_tensor_shapes_fn=None,
    p2p_communicator=None,
    pg_collection=None,
    force_all_reduce=False,
):
    """DualPipeV executor (PP>1, VP=2, V-shape), comm-node-driven.

    A COPY of forward_backward_vshape_pipelining, not a shared generalisation.
    v_min / v_half / zb_v measurements must stay byte-reproducible (hard
    constraint), so that function is not touched; only the schedule source and
    the BW branch differ. Everything structural is identical because DualPipeV's
    LAYOUT is identical: one replica, 2p stages in a V, chunk0 -> stage r,
    chunk1 -> stage 2p-1-r, loss on (rank0, chunk1), V vertex on rank p-1.

    Consequences of that, spelled out because each is a place a reader may expect
    a difference and find none:
      - _zbv_dir_groups is REUSED, cache and all. The four (chunk, fwd) keys and
        their wire directions are the same; bitpipe needed its own 8-PG table
        only because it has 4 chunks. Sharing the module-level cache is safe
        because exactly one policy runs per process.
      - vp_first / vp_last / the two local_send_*_buffer handoffs are unchanged.
      - WeightGradStore is used per chunk exactly as before.

    What DOES differ:
      - nodes come from build_dualpipev_schedule (an 8-phase transcription of
        deepseek-ai/DualPipe dualpipev.py), not from build_zbv_schedule.
      - M >= 2*PP is required; see the assert below.
      - a BW node may appear when DUALPIPEV_FUSE_BW=1, which the V-shape
        schedules never emit.
    """
    assert isinstance(model, list) and len(model) == 2, \
        "DualPipeV expects exactly 2 model chunks (VP=2)"
    assert isinstance(data_iterator, list) and len(data_iterator) == 2, \
        "expects 2 data iterators"

    config = get_model_config(model[0])

    # ---- setup (identical to the other zbv path) ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        assert hasattr(p2p_communicator, 'config')
        assert hasattr(pg_collection, 'tp')
        assert hasattr(pg_collection, 'cp')
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        def multi_no_sync():
            stack = contextlib.ExitStack()
            for f in config.no_sync_func:
                stack.enter_context(f())
            return stack
        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    tensor_shape = (seq_length // cp_size,
                    micro_batch_size, config.hidden_size)
    if config.sequence_parallel:
        tensor_shape = (
            tensor_shape[0] // tp_group.size(), tensor_shape[1], tensor_shape[2])

    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    # The generator asserts this too, but failing HERE names the sweep-level
    # cause instead of surfacing as a step_4 < 1 assert from inside a cached
    # schedule build. M=4 at PP=4 is a legal cell for every other policy.
    # Local import, matching the chimera / bitpipe executors rather than the
    # top-level `from ...zbv_schedule import build_zbv_schedule`. Two reasons:
    # it keeps the patch surface to this one appended block (no edit to
    # schedules.py's header), and dualpipev_schedule imports megatron lazily so a
    # top-level import here would be the only thing forcing it to resolve at
    # module load.
    from megatron.core.pipeline_parallel.dualpipev_schedule import (
        build_dualpipev_schedule,
    )

    assert num_microbatches >= 2 * pp_size, (
        f"DualPipeV requires M >= 2*PP (got M={num_microbatches}, PP={pp_size}). "
        f"This is the reference's `num_chunks >= num_ranks * 2`; the DeepSeek-V3 "
        f"report's 'divisible by 2' claim does not hold for the implementation. "
        f"Filter these cells out in sweep_pp.cells()."
    )
    nodes = build_dualpipev_schedule(pp_size, num_microbatches)[rank]

    import sys as _sys
    # Separate env from ZBV_DEBUG: turning on ZB-V tracing to debug DualPipeV
    # would silently also change nothing, and vice versa -- two policies sharing
    # one debug switch is how a trace gets attributed to the wrong executor.
    _dbg = os.environ.get('DUALPIPEV_DEBUG') == '1'
    _fuse_bw = os.environ.get('DUALPIPEV_FUSE_BW', '0') == '1'

    def _log(msg):
        if _dbg:
            print(f"[DPV rank{rank}] {msg}", file=_sys.stderr, flush=True)

    _log(f"start: pp_size={pp_size} M={num_microbatches} "
         f"nodes={len(nodes)} fuse_bw={_fuse_bw}")

    # ---- buffers ----
    input_tensors = [[], []]          # per-chunk FIFO for backward (autograd)
    output_tensors = [[], []]
    # V-vertex: chunk0 out -> chunk1 in (rank p-1)
    local_send_forward_buffer = []
    # V-vertex: chunk1 grad -> chunk0 grad (rank p-1)
    local_send_backward_buffer = []
    # comm queues keyed by chunk: filled by RECV_* nodes, drained by compute nodes;
    # filled by compute nodes, drained by SEND_* nodes.
    recv_fwd_q = [[], []]
    recv_bwd_q = [[], []]
    send_fwd_q = [[], []]
    send_bwd_q = [[], []]
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    WeightGradStore.reset()

    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage

    def vp_first(chunk):
        return chunk == 0 and is_first

    def vp_last(chunk):
        return chunk == 1 and is_first          # V-shape: loss at stage0/chunk1

    # ---- direction-split PGs (4 groups, keyed (chunk, fwd)); reused as-is ----
    pgs = _zbv_dir_groups(p2p_communicator, config)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    # [(handle, tensor)] in-flight isend
    sends = []

    def _to_next(node):
        # comm_direction NEXT -> peer is next_rank, PREV -> prev_rank
        return str(node.comm_direction).endswith('NEXT')

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    def do_recv(node, fwd):
        chunk = node.chunk
        src = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        t = torch.empty(tensor_shape, requires_grad=True, device=dev,
                        dtype=config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.irecv, t, src, pg)])[0]
        h.wait()
        (recv_fwd_q if fwd else recv_bwd_q)[chunk].append([t])

    def do_send(node, fwd):
        chunk = node.chunk
        q = (send_fwd_q if fwd else send_bwd_q)[chunk]
        t = q.pop(0)
        x = t[0] if isinstance(t, list) else t
        dst = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        s = x if x.dtype == config.pipeline_dtype else x.to(
            config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.isend, s, dst, pg)])[0]
        sends.append((h, s))
        if fwd and x._base is None:
            deallocate_output_tensor(x, config.deallocate_pipeline_outputs)

    # ---- F / B / W ----
    f_count = [0, 0]

    def do_forward(node):
        chunk, mb = node.chunk, node.microbatch
        if _dbg:
            m = model[chunk]
            print(f"[MODEL rank{rank}] chunk={chunk} "
                  f"pre_process={getattr(m,'pre_process',None)} "
                  f"post_process={getattr(m,'post_process',None)} "
                  f"vp_last={vp_last(chunk)} vp_first={vp_first(chunk)}",
                  file=_sys.stderr, flush=True)
        if vp_first(chunk):
            input_tensor = None
        elif is_last and chunk == 1:
            input_tensor = local_send_forward_buffer.pop(0)   # V-vertex local
        else:
            input_tensor = recv_fwd_q[chunk].pop(
                0)           # from RECV_FORWARD

        if _dbg:
            from megatron.core.utils import get_attr_wrapped_model
            try:
                pre = get_attr_wrapped_model(model[chunk], 'pre_process')
                post = get_attr_wrapped_model(model[chunk], 'post_process')
            except Exception as e:
                pre = post = f'err:{e}'
            print(f"[MODEL2 rank{rank}] chunk={chunk} pre={pre} post={post}",
                  file=_sys.stderr, flush=True)
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator[chunk],
            model[chunk],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, f_count[chunk] == 0
            ),
            current_microbatch=mb,
            vp_stage=chunk,
            is_last_stage=vp_last(chunk),
        )
        f_count[chunk] += 1
        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        orig = output_tensor[0] if isinstance(
            output_tensor, list) else output_tensor
        if vp_last(chunk):
            pass                                              # loss: no send
        elif is_last and chunk == 0:
            # V-vertex: chunk0 out -> chunk1 in (local, no comm node). Detach so
            # chunk1 backward doesn't free chunk0's saved tensor; cast to
            # pipeline_dtype so rank p-1 chunk1 doesn't run fp32.
            detached = [t.detach().to(config.pipeline_dtype).requires_grad_() for t in
                        (output_tensor if isinstance(output_tensor, list) else [output_tensor])]
            local_send_forward_buffer.append(detached)
            if orig._base is None:
                deallocate_output_tensor(
                    orig, config.deallocate_pipeline_outputs)
        else:
            # SEND_FORWARD will send
            send_fwd_q[chunk].append(output_tensor)

        if not forward_only:
            input_tensors[chunk].append(input_tensor)
            output_tensors[chunk].append(output_tensor)

    def do_backward(node, split=True):
        """split=True: dgrad only, wgrad deferred to a W node (every V-shape
        policy, and DualPipeV's default). split=False: one fused full backward,
        used only for BW nodes under DUALPIPEV_FUSE_BW=1.

        The two paths must NOT both touch WeightGradStore for the same node:
        backward_step_input() enters the split_bw context and then flush()es a
        queue entry, so calling it for a BW node would leave an unpopped entry
        and trip WeightGradStore.assert_empty() at iteration end -- which is the
        good outcome. The bad outcome is the reverse: backward_step() for a node
        the schedule emitted as B, which silently computes wgrad immediately and
        then leaves the matching W node to pop an entry belonging to a LATER
        microbatch. Same tensor shapes, no crash, wrong gradient.
        """
        chunk, mb = node.chunk, node.microbatch
        input_tensor = input_tensors[chunk].pop(0)
        output_tensor = output_tensors[chunk].pop(0)

        if vp_last(chunk):
            output_tensor_grad = None                          # loss stage seed
        elif is_last and chunk == 0:
            output_tensor_grad = local_send_backward_buffer.pop(
                0)  # V-vertex local
        else:
            output_tensor_grad = recv_bwd_q[chunk].pop(
                0)      # from RECV_BACKWARD

        if split:
            input_tensor_grad = backward_step_input(
                input_tensor, output_tensor, output_tensor_grad, config, chunk=chunk
            )
        else:
            input_tensor_grad = backward_step(
                input_tensor, output_tensor, output_tensor_grad, config
            )

        if vp_first(chunk):
            pass                                               # rank0 chunk0: grad vanishes
        elif is_last and chunk == 1:
            local_send_backward_buffer.append(
                input_tensor_grad)    # V-vertex local
        else:
            # SEND_BACKWARD will send
            send_bwd_q[chunk].append(input_tensor_grad)

    def do_weight(node):
        backward_step_weight(chunk=node.chunk)

    # ---- main loop: follow the scheduled node order verbatim ----
    for i, node in enumerate(nodes):
        if _dbg:
            print(f"[NODE rank{rank}] i={i}/{len(nodes)} {node.type.value} "
                  f"c{node.chunk} mb{node.microbatch}", file=_sys.stderr, flush=True)
        t = node.type.value
        if t == 'F':
            do_forward(node)
        elif t == 'RECV_FORWARD':
            do_recv(node, fwd=True)
        elif t == 'SEND_FORWARD':
            do_send(node, fwd=True)
        elif t == 'B':
            if not forward_only:
                do_backward(node)
        elif t == 'RECV_BACKWARD':
            if not forward_only:
                do_recv(node, fwd=False)
        elif t == 'SEND_BACKWARD':
            if not forward_only:
                do_send(node, fwd=False)
        elif t == 'BW':
            # Only reachable with DUALPIPEV_FUSE_BW=1: one fused full backward
            # instead of B + an immediate W. Assert rather than tolerate, because
            # a BW arriving unexpectedly means the schedule and the executor
            # disagree about which backwards are split -- and the run would still
            # produce a plausible loss curve.
            assert _fuse_bw, (
                "BW node in a DualPipeV schedule but DUALPIPEV_FUSE_BW is not "
                "set: the schedule was built with fuse_bw=True while the "
                "executor was not. Both read the same env var, so this means the "
                "schedule came from a stale lru_cache entry built in an earlier "
                "process state."
            )
            if not forward_only:
                do_backward(node, split=False)
        elif t == 'W':
            if not forward_only:
                do_weight(node)
        else:
            pass                                               # POST_VALIDATION etc: unused
        _prune_sends()

    # drain remaining sends before buffers are reused next iteration
    for h, _t in sends:
        h.wait()
    sends.clear()
    assert not local_send_forward_buffer and not local_send_backward_buffer, (
        f"unconsumed V-vertex handoff: fwd={len(local_send_forward_buffer)} "
        f"bwd={len(local_send_backward_buffer)}"
    )
    for c in (0, 1):
        assert not recv_fwd_q[c] and not recv_bwd_q[c] and not send_fwd_q[c] and not send_bwd_q[c], (
            f"unconsumed comm queue rank{rank} chunk{c}: "
            f"rf={len(recv_fwd_q[c])} rb={len(recv_bwd_q[c])} "
            f"sf={len(send_fwd_q[c])} sb={len(send_bwd_q[c])}"
        )

    if not forward_only:
        WeightGradStore.assert_empty()

    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            if isinstance(config.grad_sync_func, list):
                for chunk in range(2):
                    config.grad_sync_func[chunk](model[chunk].parameters())
            else:
                for chunk in range(2):
                    config.grad_sync_func(model[chunk].parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store


# Cached {(chunk, fwd): pg} for Hanayo. 4W independent chains; see wire_pred.
_HANAYO_DIR_GROUPS = None


# ============================================================================
# Hanayo executor + its direction-split process groups.
#
# Liu, Cheng, Zhou, You. *Hanayo: Harnessing Wave-like Pipeline Parallelism for
# Enhanced Large Model Training Efficiency.* SC '23.
#
# PROVENANCE. Hanayo has no closed form in the paper and no public reference
# implementation. The schedule in hanayo_schedule.py was DERIVED from Chimera via
# the block swap the paper documents (Fig 5) and then verified character for
# character against every schedule figure in the paper -- Fig 3(d), Fig 6(a),
# and both panels of Fig 6(b): 20 device rows over four (P, W, M) settings. See
# hanayo_fig3d_fixture.md.
#
# WHY A COPY OF forward_backward_vshape_pipelining. W is a SWEPT axis, so
# vp_size = 2W is variable, and every V branch in the tree asserts vp_size == 2.
# Generalising them would delete that assert from under zb_v / v_min / v_half /
# dualpipev, which have measured cells that must stay byte-reproducible. Copying
# costs ~400 duplicated lines and buys the guarantee that a Hanayo bug cannot
# regress four shipped policies.
#
# THE COMPLETE DIFF FROM THE PARENT (nothing else was touched):
#   1  function name
#   2  zbv_mem_setup parameter dropped
#   3  docstring, chunk-count asserts, local imports from hanayo_schedule
#   4  nodes <- build_hanayo_schedule(pp_size, W, M)
#   5  HANAYO_DEBUG instead of ZBV_DEBUG
#   6  all per-chunk buffers sized 2W; roles and V vertices derived from the
#      GLOBAL stage; local handoff buffers keyed by producing chunk; 4W PGs
#   7  forward input:  vertex_before(chunk)  instead of  is_last and chunk == 1
#   8  forward output: vertex_after(chunk)   instead of  is_last and chunk == 0
#   9  backward grad-in:  vertex_after(chunk)
#  10  B is a FULL backward_step, not backward_step_input
#  11  backward grad-out: vertex_before(chunk)
#  12  do_weight removed
#  13  a W node is now an AssertionError, not a dispatch target
#  14  vertex-leak assert reports per-chunk counts
#  15  comm-queue drain loops over 2W chunks, not 2
#  16  WeightGradStore.assert_empty kept, reframed as a no-split guard
#  17  grad_sync_func loops over 2W chunks, not 2
#
# NOT DIFFERENT, deliberately: comm placement (the shared ZB passes), the
# RECV/SEND queue discipline, vp_first / vp_last semantics, and the ASAP timing
# model. Those are what make the cross-policy comparison fair.
#
# UNVERIFIED ON HARDWARE. The first smoke test must check, in order:
#   (a) the vertex_after / local_hops cross-check assert does not fire at W=1
#       (where it degenerates to the parent's single vertex) NOR at W=3;
#   (b) validate_communication passes inside run_schedule_passes for 4W PGs --
#       BitPipe's 8-PG table is the precedent, and a cross-matched irecv there is
#       silent, not fatal;
#   (c) one iteration completes without a hang at a payload above NCCL_BUFFSIZE;
#   (d) wgrad vs zb_v at --rtol 0 for W=1 (same layout, single replica, so
#       bit-identical is the expectation), then W=3 against the same reference.
# ============================================================================


def _hanayo_dir_groups(p2p_communicator, config, W):
    """One NCCL communicator per (chunk, direction) chain: 4W of them.

    wire_pred(chunk, fwd) is (chunk % 2 == 0) == fwd -- even chunks descend a
    wave, odd chunks ascend it -- so chunk c's forward shares a wire with chunk
    c+1's backward. On one communicator those cross-match AND serialise on the
    PG's internal NCCL stream.

    Its OWN cache, not _ZBV_DIR_GROUPS. Sharing that one would hand a four-entry
    dict to a policy that indexes chunk 2, which is the KeyError BitPipe hit when
    it went from 2 chunks to 4. Keyed by W as well as by nothing else, because a
    process runs exactly one policy at one W.
    """
    global _HANAYO_DIR_GROUPS
    if _HANAYO_DIR_GROUPS is not None:
        return _HANAYO_DIR_GROUPS

    from megatron.core.pipeline_parallel.hanayo_schedule import wire_pred

    pp_group = p2p_communicator.pp_group
    ranks = torch.distributed.get_process_group_ranks(pp_group)
    groups = {}
    # new_group() is collective over the default group: same order on every rank.
    for chunk in range(2 * W):
        for fwd in (True, False):
            groups[(chunk, fwd)] = torch.distributed.new_group(ranks)

    dev = torch.cuda.current_device()
    dt = config.pipeline_dtype
    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank

    def _warm(pg, pred):
        # NCCL connects a peer pair lazily inside ncclGroupEnd(), and that connect
        # blocks until the peer posts the matching op. Warm each pg in the exact
        # direction it will be used or the first real op wedges there.
        ops = []
        if pred:
            if not is_first:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
            if not is_last:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
        else:
            if not is_last:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
            if not is_first:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
        if ops:
            for r in _dist.batch_isend_irecv(ops):
                r.wait()
        torch.cuda.synchronize()

    for (chunk, fwd), pg in groups.items():
        _warm(pg, wire_pred(chunk, fwd))

    import os as _os
    if _os.environ.get('HANAYO_DEBUG') == '1':
        _r = torch.distributed.get_rank()
        for (chunk, fwd), pg in groups.items():
            print(f"[PG rank{_r}] key=(c{chunk},fwd={fwd}) "
                  f"pred={wire_pred(chunk, fwd)} name={pg.group_name}", flush=True)

    _HANAYO_DIR_GROUPS = groups
    return _HANAYO_DIR_GROUPS


# Cached {(chunk, fwd): pg} for Hanayo. 4W independent chains; see wire_pred.
_HANAYO_DIR_GROUPS = None


# ============================================================================
# Hanayo executor + its direction-split process groups.
#
# Liu, Cheng, Zhou, You. *Hanayo: Harnessing Wave-like Pipeline Parallelism for
# Enhanced Large Model Training Efficiency.* SC '23.
#
# PROVENANCE. Hanayo has no closed form in the paper and no public reference
# implementation. The schedule in hanayo_schedule.py was DERIVED from Chimera via
# the block swap the paper documents (Fig 5) and then verified character for
# character against every schedule figure in the paper -- Fig 3(d), Fig 6(a),
# and both panels of Fig 6(b): 20 device rows over four (P, W, M) settings. See
# hanayo_fig3d_fixture.md.
#
# WHY A COPY OF forward_backward_vshape_pipelining. W is a SWEPT axis, so
# vp_size = 2W is variable, and every V branch in the tree asserts vp_size == 2.
# Generalising them would delete that assert from under zb_v / v_min / v_half /
# dualpipev, which have measured cells that must stay byte-reproducible. Copying
# costs ~400 duplicated lines and buys the guarantee that a Hanayo bug cannot
# regress four shipped policies.
#
# THE COMPLETE DIFF FROM THE PARENT (nothing else was touched):
#   1  function name
#   2  zbv_mem_setup parameter dropped
#   3  docstring, chunk-count asserts, local imports from hanayo_schedule
#   4  nodes <- build_hanayo_schedule(pp_size, W, M)
#   5  HANAYO_DEBUG instead of ZBV_DEBUG
#   6  all per-chunk buffers sized 2W; roles and V vertices derived from the
#      GLOBAL stage; local handoff buffers keyed by producing chunk; 4W PGs
#   7  forward input:  vertex_before(chunk)  instead of  is_last and chunk == 1
#   8  forward output: vertex_after(chunk)   instead of  is_last and chunk == 0
#   9  backward grad-in:  vertex_after(chunk)
#  10  B is a FULL backward_step, not backward_step_input
#  11  backward grad-out: vertex_before(chunk)
#  12  do_weight removed
#  13  a W node is now an AssertionError, not a dispatch target
#  14  vertex-leak assert reports per-chunk counts
#  15  comm-queue drain loops over 2W chunks, not 2
#  15b f_count sized 2W, not [0, 0] -- missed in the first pass, IndexError at W>=2
#  16  WeightGradStore.assert_empty kept, reframed as a no-split guard
#  17  grad_sync_func loops over 2W chunks, not 2
#
# NOT DIFFERENT, deliberately: comm placement (the shared ZB passes), the
# RECV/SEND queue discipline, vp_first / vp_last semantics, and the ASAP timing
# model. Those are what make the cross-policy comparison fair.
#
# UNVERIFIED ON HARDWARE. The first smoke test must check, in order:
#   (a) the vertex_after / local_hops cross-check assert does not fire at W=1
#       (where it degenerates to the parent's single vertex) NOR at W=3;
#   (b) validate_communication passes inside run_schedule_passes for 4W PGs --
#       BitPipe's 8-PG table is the precedent, and a cross-matched irecv there is
#       silent, not fatal;
#   (c) one iteration completes without a hang at a payload above NCCL_BUFFSIZE;
#   (d) wgrad vs zb_v at --rtol 0 for W=1 (same layout, single replica, so
#       bit-identical is the expectation), then W=3 against the same reference.
# ============================================================================


def _hanayo_dir_groups(p2p_communicator, config, W):
    """One NCCL communicator per (chunk, direction) chain: 4W of them.

    wire_pred(chunk, fwd) is (chunk % 2 == 0) == fwd -- even chunks descend a
    wave, odd chunks ascend it -- so chunk c's forward shares a wire with chunk
    c+1's backward. On one communicator those cross-match AND serialise on the
    PG's internal NCCL stream.

    Its OWN cache, not _ZBV_DIR_GROUPS. Sharing that one would hand a four-entry
    dict to a policy that indexes chunk 2, which is the KeyError BitPipe hit when
    it went from 2 chunks to 4. Keyed by W as well as by nothing else, because a
    process runs exactly one policy at one W.
    """
    global _HANAYO_DIR_GROUPS
    if _HANAYO_DIR_GROUPS is not None:
        return _HANAYO_DIR_GROUPS

    from megatron.core.pipeline_parallel.hanayo_schedule import wire_pred

    pp_group = p2p_communicator.pp_group
    ranks = torch.distributed.get_process_group_ranks(pp_group)
    groups = {}
    # new_group() is collective over the default group: same order on every rank.
    for chunk in range(2 * W):
        for fwd in (True, False):
            groups[(chunk, fwd)] = torch.distributed.new_group(ranks)

    dev = torch.cuda.current_device()
    dt = config.pipeline_dtype
    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank

    def _warm(pg, pred):
        # NCCL connects a peer pair lazily inside ncclGroupEnd(), and that connect
        # blocks until the peer posts the matching op. Warm each pg in the exact
        # direction it will be used or the first real op wedges there.
        ops = []
        if pred:
            if not is_first:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
            if not is_last:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
        else:
            if not is_last:
                ops.append(_dist.P2POp(_dist.irecv,
                                       torch.zeros(1, dtype=dt, device=dev), next_rank, pg))
            if not is_first:
                ops.append(_dist.P2POp(_dist.isend,
                                       torch.zeros(1, dtype=dt, device=dev), prev_rank, pg))
        if ops:
            for r in _dist.batch_isend_irecv(ops):
                r.wait()
        torch.cuda.synchronize()

    for (chunk, fwd), pg in groups.items():
        _warm(pg, wire_pred(chunk, fwd))

    import os as _os
    if _os.environ.get('HANAYO_DEBUG') == '1':
        _r = torch.distributed.get_rank()
        for (chunk, fwd), pg in groups.items():
            print(f"[PG rank{_r}] key=(c{chunk},fwd={fwd}) "
                  f"pred={wire_pred(chunk, fwd)} name={pg.group_name}", flush=True)

    _HANAYO_DIR_GROUPS = groups
    return _HANAYO_DIR_GROUPS


def forward_backward_hanayo_pipelining(
    *,
    forward_step_func,
    data_iterator,
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length=None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step=None,
    adjust_tensor_shapes_fn=None,
    p2p_communicator=None,
    pg_collection=None,
    force_all_reduce=False,
):
    """Hanayo executor (PP>1, VP=2W, wave-like V stack), comm-node-driven.

    A COPY of forward_backward_vshape_pipelining, not a shared generalisation.
    zb_v / v_min / v_half / dualpipev have measured cells that must stay
    byte-reproducible, and generalising their branch means deleting its
    `vp_size == 2` assert -- exactly the kind of edit that puts four shipped
    policies behind every future Hanayo change.

    THREE THINGS DIFFER, all because W is a swept axis:
      1. 2W chunks per device, not 2. Every per-chunk buffer is sized 2W.
      2. 2W-1 V vertices, not 1, ALTERNATING between device p-1 (inside a wave)
         and device 0 (between waves). The original hardcodes
         `is_last and chunk == 0/1`, which cannot express that. Here every handoff
         is derived from the GLOBAL stage via hanayo_schedule.stage_of, and the
         local buffers are keyed by the PRODUCING CHUNK so one device can hold
         several vertices -- device p-1 holds W of them.
      3. 4W direction-split PGs, not 4, on their own cache. Sharing
         _ZBV_DIR_GROUPS would hand ZB-V's four-entry dict to a policy that
         indexes chunk 2 -- the KeyError BitPipe hit when it went to 8 PGs.

    AND ONE THING IS REMOVED: Hanayo does not split the backward. The paper's
    figures show exactly two block classes per device and never a third, so there
    are no W nodes, no WeightGradStore, and B is a full backward_step -- closer to
    the chimera executor than to this one's parent in that respect.
    """
    from megatron.core.pipeline_parallel.hanayo_schedule import (
        build_hanayo_schedule, device_of, local_hops, stage_of,
    )
    assert isinstance(model, list) and len(model) % 2 == 0 and len(model) >= 2, (
        f"Hanayo expects an even number of model chunks (2W), got {len(model)}"
    )
    n_chunks_local = len(model)
    W = n_chunks_local // 2
    assert isinstance(data_iterator, list) and len(data_iterator) == n_chunks_local, \
        f"expects {n_chunks_local} data iterators, got {len(data_iterator)}"

    config = get_model_config(model[0])

    # ---- setup (identical to the other zbv path) ----
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        tp_group = parallel_state.get_tensor_model_parallel_group()
        cp_group = parallel_state.get_context_parallel_group()
        cp_size = cp_group.size()
        embd_group = parallel_state.get_embedding_group(
            check_initialized=False)
        pos_emb_group = parallel_state.get_position_embedding_group(
            check_initialized=False)
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        pg_collection = ProcessGroupCollection()
        pg_collection.tp = tp_group
        pg_collection.pp = pp_group
        pg_collection.embd = embd_group
        pg_collection.pos_embd = pos_emb_group
        pg_collection.cp = cp_group
        pg_collection.dp_cp = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
    else:
        assert hasattr(p2p_communicator, 'config')
        assert hasattr(pg_collection, 'tp')
        assert hasattr(pg_collection, 'cp')
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward',
                      log_level=1).start(barrier=config.barrier_with_L1_time)

    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):
        def multi_no_sync():
            stack = contextlib.ExitStack()
            for f in config.no_sync_func:
                stack.enter_context(f())
            return stack
        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    tensor_shape = (seq_length // cp_size,
                    micro_batch_size, config.hidden_size)
    if config.sequence_parallel:
        tensor_shape = (
            tensor_shape[0] // tp_group.size(), tensor_shape[1], tensor_shape[2])

    pp_size = p2p_communicator.total_stages
    rank = p2p_communicator.current_stage
    S_stages = 2 * pp_size * W
    nodes = build_hanayo_schedule(pp_size, W, num_microbatches)[rank]

    import sys as _sys
    # Own debug switch: two policies sharing one is how a trace gets attributed
    # to the wrong executor.
    _dbg = os.environ.get('HANAYO_DEBUG') == '1'

    def _log(msg):
        if _dbg:
            print(f"[HANAYO rank{rank}] {msg}", file=_sys.stderr, flush=True)

    _log(f"start: pp_size={pp_size} W={W} S={S_stages} M={num_microbatches} "
         f"nodes={len(nodes)}")

    # ---- buffers, all sized 2W ----
    nc = n_chunks_local
    input_tensors = [[] for _ in range(nc)]   # per-chunk FIFO for backward
    output_tensors = [[] for _ in range(nc)]
    # V-vertex handoffs keyed by the PRODUCING chunk c (the c -> c+1 handoff).
    # A dict, not one shared list: device p-1 holds W vertices and device 0 holds
    # W-1, so a single buffer would interleave two different vertices' tensors and
    # hand chunk c+1 an activation from another wave. The shapes match, so nothing
    # would crash.
    local_fwd = {}
    local_bwd = {}
    recv_fwd_q = [[] for _ in range(nc)]
    recv_bwd_q = [[] for _ in range(nc)]
    send_fwd_q = [[] for _ in range(nc)]
    send_bwd_q = [[] for _ in range(nc)]
    forward_data_store = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    # No WeightGradStore: Hanayo does not split the backward.

    is_first = p2p_communicator.is_pp_first_stage
    is_last = p2p_communicator.is_pp_last_stage

    # ---- roles, decided by GLOBAL stage only (BitPipe lesson 3) ----
    def gstage(chunk):
        return stage_of(pp_size, W, rank, chunk)

    def vp_first(chunk):
        return gstage(chunk) == 0                       # embedding, no input

    def vp_last(chunk):
        return gstage(chunk) == S_stages - 1            # loss, no output

    def vertex_after(chunk):
        """Does chunk's forward output hand off LOCALLY to chunk+1?"""
        return (chunk + 1 < nc) and gstage(chunk) + 1 == gstage(chunk + 1)

    def vertex_before(chunk):
        """Does chunk's forward input arrive LOCALLY from chunk-1?"""
        return chunk > 0 and vertex_after(chunk - 1)

    # Cross-check against the schedule module's own list. If these two disagree the
    # executor and the verifier are describing different schedules, and the run
    # would still complete.
    _mine = [(s, s1) for s, s1 in local_hops(pp_size, W)
             if device_of(pp_size, s) == rank]
    _found = [c for c in range(nc) if vertex_after(c)]
    assert len(_found) == len(_mine), (
        f"rank {rank}: vertex_after finds {len(_found)} local handoffs "
        f"(after chunks {_found}) but local_hops says {len(_mine)} ({_mine})"
    )
    _log(f"stages={[gstage(c) for c in range(nc)]} local-after={_found} "
         f"first={[c for c in range(nc) if vp_first(c)]} "
         f"last={[c for c in range(nc) if vp_last(c)]}")

    # ---- direction-split PGs: 4W groups, keyed (chunk, fwd), OWN cache ----
    pgs = _hanayo_dir_groups(p2p_communicator, config, W)
    prev_rank = p2p_communicator.prev_rank
    next_rank = p2p_communicator.next_rank
    dev = torch.cuda.current_device()
    # [(handle, tensor)] in-flight isend
    sends = []

    def _to_next(node):
        # comm_direction NEXT -> peer is next_rank, PREV -> prev_rank
        return str(node.comm_direction).endswith('NEXT')

    def _prune_sends():
        sends[:] = [(h, t) for h, t in sends if not h.is_completed()]

    def do_recv(node, fwd):
        chunk = node.chunk
        src = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        t = torch.empty(tensor_shape, requires_grad=True, device=dev,
                        dtype=config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.irecv, t, src, pg)])[0]
        h.wait()
        (recv_fwd_q if fwd else recv_bwd_q)[chunk].append([t])

    def do_send(node, fwd):
        chunk = node.chunk
        q = (send_fwd_q if fwd else send_bwd_q)[chunk]
        t = q.pop(0)
        x = t[0] if isinstance(t, list) else t
        dst = next_rank if _to_next(node) else prev_rank
        pg = pgs[(chunk, fwd)]
        s = x if x.dtype == config.pipeline_dtype else x.to(
            config.pipeline_dtype)
        h = _dist.batch_isend_irecv([_dist.P2POp(_dist.isend, s, dst, pg)])[0]
        sends.append((h, s))
        if fwd and x._base is None:
            deallocate_output_tensor(x, config.deallocate_pipeline_outputs)

    # ---- F / B ----
    # Sized 2W like every other per-chunk structure. This one was MISSED in the
    # first pass: the buffers above were converted by name, and `range(2)` was
    # found by grep, but a bare two-element literal `[0, 0]` matched neither. It
    # is invisible at W=1 -- exactly 2 chunks -- and IndexError's on the first
    # forward of chunk 2 at W>=2. The lesson generalises: when copying a
    # 2-chunk executor, the thing to search for is not `range(2)` but every
    # container indexed by `chunk`.
    f_count = [0] * nc

    def do_forward(node):
        chunk, mb = node.chunk, node.microbatch
        if _dbg:
            m = model[chunk]
            print(f"[MODEL rank{rank}] chunk={chunk} "
                  f"pre_process={getattr(m,'pre_process',None)} "
                  f"post_process={getattr(m,'post_process',None)} "
                  f"vp_last={vp_last(chunk)} vp_first={vp_first(chunk)}",
                  file=_sys.stderr, flush=True)
        if vp_first(chunk):
            input_tensor = None
        elif vertex_before(chunk):
            input_tensor = local_fwd[chunk - 1].pop(0)        # V-vertex local
        else:
            input_tensor = recv_fwd_q[chunk].pop(
                0)           # from RECV_FORWARD

        if _dbg:
            from megatron.core.utils import get_attr_wrapped_model
            try:
                pre = get_attr_wrapped_model(model[chunk], 'pre_process')
                post = get_attr_wrapped_model(model[chunk], 'post_process')
            except Exception as e:
                pre = post = f'err:{e}'
            print(f"[MODEL2 rank{rank}] chunk={chunk} pre={pre} post={post}",
                  file=_sys.stderr, flush=True)
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator[chunk],
            model[chunk],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, f_count[chunk] == 0
            ),
            current_microbatch=mb,
            vp_stage=chunk,
            is_last_stage=vp_last(chunk),
        )
        f_count[chunk] += 1
        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        orig = output_tensor[0] if isinstance(
            output_tensor, list) else output_tensor
        if vp_last(chunk):
            pass                                              # loss: no send
        elif vertex_after(chunk):
            # V-vertex: chunk out -> chunk+1 in (local, no comm node). Detach so
            # chunk+1's backward does not free this chunk's saved tensor; cast to
            # pipeline_dtype so the consumer does not run fp32.
            detached = [t.detach().to(config.pipeline_dtype).requires_grad_() for t in
                        (output_tensor if isinstance(output_tensor, list) else [output_tensor])]
            local_fwd.setdefault(chunk, []).append(detached)
            if orig._base is None:
                deallocate_output_tensor(
                    orig, config.deallocate_pipeline_outputs)
        else:
            # SEND_FORWARD will send
            send_fwd_q[chunk].append(output_tensor)

        if not forward_only:
            input_tensors[chunk].append(input_tensor)
            output_tensors[chunk].append(output_tensor)

    def do_backward(node):
        chunk, mb = node.chunk, node.microbatch
        input_tensor = input_tensors[chunk].pop(0)
        output_tensor = output_tensors[chunk].pop(0)

        if vp_last(chunk):
            output_tensor_grad = None                          # loss stage seed
        elif vertex_after(chunk):
            output_tensor_grad = local_bwd[chunk].pop(0)       # V-vertex local
        else:
            output_tensor_grad = recv_bwd_q[chunk].pop(
                0)      # from RECV_BACKWARD

        # FULL backward: Hanayo has no W nodes. backward_step_input would defer
        # the wgrad into a queue nothing ever pops, so WeightGradStore.assert_empty
        # would fire -- the safe failure. The dangerous direction does not exist
        # here because there is no W node to mis-pair with.
        input_tensor_grad = backward_step(
            input_tensor, output_tensor, output_tensor_grad, config
        )

        if vp_first(chunk):
            pass                                               # rank0 chunk0: grad vanishes
        elif vertex_before(chunk):
            local_bwd.setdefault(chunk - 1, []).append(
                input_tensor_grad)                             # V-vertex local
        else:
            # SEND_BACKWARD will send
            send_bwd_q[chunk].append(input_tensor_grad)

    # ---- main loop: follow the scheduled node order verbatim ----
    for i, node in enumerate(nodes):
        if _dbg:
            print(f"[NODE rank{rank}] i={i}/{len(nodes)} {node.type.value} "
                  f"c{node.chunk} mb{node.microbatch}", file=_sys.stderr, flush=True)
        t = node.type.value
        if t == 'F':
            do_forward(node)
        elif t == 'RECV_FORWARD':
            do_recv(node, fwd=True)
        elif t == 'SEND_FORWARD':
            do_send(node, fwd=True)
        elif t == 'B':
            if not forward_only:
                do_backward(node)
        elif t == 'RECV_BACKWARD':
            if not forward_only:
                do_recv(node, fwd=False)
        elif t == 'SEND_BACKWARD':
            if not forward_only:
                do_send(node, fwd=False)
        elif t == 'W':
            raise AssertionError(
                "Hanayo emitted a W node. It does not split the backward -- the "
                "paper's figures show two block classes per device and never a "
                "third -- so a W node means the generator and this executor "
                "disagree about which policy is running.")
        else:
            pass                                               # POST_VALIDATION etc: unused
        _prune_sends()

    # drain remaining sends before buffers are reused next iteration
    for h, _t in sends:
        h.wait()
    sends.clear()
    assert not any(local_fwd.values()) and not any(local_bwd.values()), (
        f"unconsumed V-vertex handoff on rank {rank}: "
        f"fwd={ {c: len(v) for c, v in local_fwd.items() if v} } "
        f"bwd={ {c: len(v) for c, v in local_bwd.items() if v} }. With 2W-1 "
        f"vertices a leak means a handoff produced by chunk c was consumed as if "
        f"it came from a different chunk."
    )
    for c in range(nc):
        assert not recv_fwd_q[c] and not recv_bwd_q[c] and not send_fwd_q[c] and not send_bwd_q[c], (
            f"unconsumed comm queue rank{rank} chunk{c}: "
            f"rf={len(recv_fwd_q[c])} rb={len(recv_bwd_q[c])} "
            f"sf={len(send_fwd_q[c])} sb={len(send_bwd_q[c])}"
        )

    if not forward_only:
        # Still meaningful for a policy with NO W nodes: the store must be
        # untouched. If a future edit routes a B through backward_step_input, the
        # wgrad lands in a queue nothing pops and this fires -- which is the
        # failure we want, since silently deferring a wgrad forever would just
        # drop it from the gradient.
        WeightGradStore.assert_empty()

    if not forward_only:
        enable_grad_sync()
        if config.grad_sync_func is not None:
            # range(nc), not range(2): with 2W chunks the hardcoded 2 would sync
            # only the first wave's gradients and silently leave the rest
            # un-reduced. At DP=1 grad_sync_func is usually None, so this would
            # not show up until the first data-parallel run.
            if isinstance(config.grad_sync_func, list):
                for chunk in range(nc):
                    config.grad_sync_func[chunk](model[chunk].parameters())
            else:
                for chunk in range(nc):
                    config.grad_sync_func(model[chunk].parameters())

    if config.finalize_model_grads_func is not None and not forward_only:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if config.timers is not None:
        config.timers('forward-backward').stop()

    return forward_data_store
