"""Logical pipeline position layer.

PROBLEM (see REDESIGN_NOTES.txt): Megatron assumes the physical last PP stage
(rank == world-1) is where output/loss lives. ZB-V places the true last layer on
rank0's second chunk, so everything keyed on is_pp_last_stage points to the wrong
device. This module introduces a schedule-aware notion of which (rank, vp_stage)
is logically FIRST (input/embedding) and LAST (output/loss).

DESIGN
- The active schedule is read from the existing PIPELINE_SCHEDULE env (the same
  signal sweep_pp/measure_pp/gate already use to select a policy). No new global.
- Standard schedules delegate to the real is_pp_first/last_stage => identity, so
  the four baselines + H1/H2 stay BIT-IDENTICAL (this is the gate).
- V-shape schedules (zb_v, and later dualpipe/bitpipe/hanayo) register their own
  rule. ZB-V: chunk0 down / chunk1 up; the loss lives on (rank0, last vp_stage),
  the input/embedding on (rank0, vp_stage 0).

USAGE
  from megatron.core.pipeline_parallel.logical_position import (
      logical_is_first_stage, logical_is_last_stage)
  # replaces is_pp_first_stage / is_pp_last_stage at the call-sites in
  # REDESIGN_NOTES dependency map A/B/C.

The functions accept the same (ignore_virtual, vp_stage) shape as the Megatron
is_pp_first/last_stage in core_v0.17, so call-sites change only the function name.
"""
import os

# Imported lazily inside functions to avoid import cycles with parallel_state.
# from megatron.core import parallel_state as ps


def _active_schedule():
    """The policy string driving this run (same env the harnesses set)."""
    return os.environ.get("PIPELINE_SCHEDULE", "").strip()


# ----------------------------------------------------------------------------
# Per-schedule rules. Each is (first_fn, last_fn) taking (vp_stage, ignore_virtual).
# A rule returns True iff this (rank, vp_stage) is the logical first / last stage.
# ----------------------------------------------------------------------------

def _standard_first(vp_stage, ignore_virtual):
    from megatron.core import parallel_state as ps
    return ps.is_pipeline_first_stage(ignore_virtual=ignore_virtual, vp_stage=vp_stage)


def _standard_last(vp_stage, ignore_virtual):
    from megatron.core import parallel_state as ps
    return ps.is_pipeline_last_stage(ignore_virtual=ignore_virtual, vp_stage=vp_stage)


# NOTE: core_v0.17.1 is_pipeline_first/last_stage default to ignore_virtual=True.
# We mirror that default below so swapping is_pipeline_*_stage -> logical_*_stage
# at a call-site is behavior-preserving for standard schedules (the gate).


def _zbv_first(vp_stage, ignore_virtual):
    """ZB-V input/embedding lives on rank0, first chunk (vp_stage 0)."""
    from megatron.core import parallel_state as ps
    r = ps.get_pipeline_model_parallel_rank()
    if ignore_virtual:
        return r == 0
    return r == 0 and vp_stage == 0


def _zbv_last(vp_stage, ignore_virtual):
    """ZB-V output/loss lives on rank0, last chunk (vp_stage == last)."""
    from megatron.core import parallel_state as ps
    r = ps.get_pipeline_model_parallel_rank()
    if ignore_virtual:
        return r == 0
    last_vp = ps.get_virtual_pipeline_model_parallel_world_size()
    last_vp = (last_vp - 1) if last_vp else 0
    return r == 0 and vp_stage == last_vp


def _chimera_first(vp_stage, ignore_virtual):
    from megatron.core import parallel_state as ps
    r = ps.get_pipeline_model_parallel_rank()
    last_r = ps.get_pipeline_model_parallel_world_size() - 1
    if ignore_virtual or vp_stage is None:
        return r == 0 or r == last_r
    return (r == 0 and vp_stage == 0) or (r == last_r and vp_stage == 1)


def _chimera_last(vp_stage, ignore_virtual):
    from megatron.core import parallel_state as ps
    r = ps.get_pipeline_model_parallel_rank()
    last_r = ps.get_pipeline_model_parallel_world_size() - 1
    if ignore_virtual or vp_stage is None:
        return r == 0 or r == last_r
    return (r == last_r and vp_stage == 0) or (r == 0 and vp_stage == 1)


def _bitpipe_first(vp_stage, ignore_virtual):
    from megatron.core import parallel_state as ps
    r = ps.get_pipeline_model_parallel_rank()
    p = ps.get_pipeline_model_parallel_world_size()
    if ignore_virtual or vp_stage is None:
        return r == 0 or r == p - 1
    from megatron.core.pipeline_parallel.bitpipe_schedule import stage_of
    return stage_of(p, r, vp_stage) == 0


def _bitpipe_last(vp_stage, ignore_virtual):
    from megatron.core import parallel_state as ps
    r = ps.get_pipeline_model_parallel_rank()
    p = ps.get_pipeline_model_parallel_world_size()
    if ignore_virtual or vp_stage is None:
        return r == 0 or r == p - 1
    from megatron.core.pipeline_parallel.bitpipe_schedule import stage_of
    return stage_of(p, r, vp_stage) == 2 * p - 1


_RULES = {
    "zb_v":   (_zbv_first, _zbv_last),
    "v_min":  (_zbv_first, _zbv_last),
    "v_half": (_zbv_first, _zbv_last),
    "dualpipev": (_zbv_first, _zbv_last),
    "chimera": (_chimera_first, _chimera_last),   # mirror layout, 2 replicas
    "tessel_x": (_chimera_first, _chimera_last),
    "bitpipe": (_bitpipe_first, _bitpipe_last),
    "hanayo": (_zbv_first, _zbv_last),
}


_STANDARD = (_standard_first, _standard_last)


def _rule():
    return _RULES.get(_active_schedule(), _STANDARD)


def logical_is_first_stage(ignore_virtual=True, vp_stage=None):
    return _rule()[0](vp_stage, ignore_virtual)


def logical_is_last_stage(ignore_virtual=True, vp_stage=None):
    return _rule()[1](vp_stage, ignore_virtual)


def logical_is_first_or_last_stage(ignore_virtual=True, vp_stage=None):
    """Convenience for pretrain_gpt get_batch gate (REDESIGN_NOTES map A).

    NOTE: pretrain_gpt's existing is_first_or_last_pipeline_stage(vp_stage) helper
    is called positionally with vp_stage; it must internally pass ignore_virtual=False
    so VP schedules are resolved per-chunk. This logical version takes vp_stage as a
    keyword and resolves with ignore_virtual=False when vp_stage is provided.
    """
    iv = ignore_virtual and vp_stage is None
    return (logical_is_first_stage(ignore_virtual=iv, vp_stage=vp_stage)
            or logical_is_last_stage(ignore_virtual=iv, vp_stage=vp_stage))


def active_schedule_is_vshape():
    """True if the active schedule overrides logical position (non-identity)."""
    return _active_schedule() in _RULES
