# Copyright (c) 2025. Tessel (X-Shape) schedule generation.
#
# Tessel: Boosting Distributed Execution of Large DNN Models via Flexible
# Schedule Search (Lin, Miao, Xu, Li, Saarikivi, Maleki, Yang, HPCA'24).
# Reference implementation: https://github.com/zhiqi-0/Tessel (MIT).
#
# ============================================================================
# WHAT IS AND IS NOT BEING MEASURED
# ============================================================================
# Tessel is a search system, not a schedule, so "tessel" is not a policy name.
# What is integrated is ONE searched artifact: the time-optimal schedule Tessel
# finds for the X-Shape operator placement -- which is Chimera's placement --
# under a given memory budget. Hence `tessel_x`.
#
# The placement is byte-identical to chimera's, which is the whole point:
#
#     chimera   X-Shape placement + the paper's handcrafted closed form
#     tessel_x  X-Shape placement + Z3-searched schedule
#
# Same two replicas, same 2 chunks per worker, same wire directions, same
# stage-replica all-reduce, same parameter memory, same p2p volume. The ONLY
# difference is the order the nodes run in. That makes tessel_x a controlled
# experiment on the question "is Chimera's deficit on this box scheduling or
# communication?", which the allreduce decomposition already answered
# partially (fixed 158-221 ms replica reduction + directional link contention,
# and Chimera ~13% FASTER than 1F1B once the allreduce is removed at
# mbs=1/M=64). If tessel_x removes the bubbles and still does not win, the
# answer is settled.
#
# WHAT IT COSTS. Measured on the searched artifacts at PP=4, F span 1,
# B span 2:
#
#     chimera-direct   peak 2 chunk-activations per device, constant in M
#     tessel_x mem=8   peak [4, 5, 5, 4], zero-bubble repetend
#
# Zero bubble is bought with 2-2.5x the activation memory. On 4x A30 (24 GB)
# where 52 cells of the existing sweep are already all-OOM, tessel_x WILL OOM
# in cells chimera survives. That is not a defect to fix, it is the axis this
# policy contributes: it is the only policy here whose memory budget is an
# INPUT. Sweep it like v_min / v_half.
#
# ============================================================================
# WHY THERE IS NO NEW EXECUTOR AND NO NEW PG TABLE
# ============================================================================
# forward_backward_chimera_pipelining is comm-node-driven: it walks `nodes` and
# dispatches on node.type, with no assumption about the order beyond one FIFO
# invariant (below). The placement is unchanged, so the four direction-split
# process groups from _zbv_dir_groups are still correct -- (chunk, fwd) maps to
# the same wire. The complete integration diff is one line:
#
#     nodes = build_chimera_schedule(pp_size, num_microbatches)[rank]
#   ->nodes = (build_tessel_schedule if _sched == 'tessel_x'
#              else build_chimera_schedule)(pp_size, num_microbatches)[rank]
#
# chimera_replica.py is reused verbatim: chunk_order, the pair all-reduce, the
# batch router and preflight all key on the placement, not the order.
#
# THE ONE INVARIANT. do_backward() pops input_tensors[chunk] and
# output_tensors[chunk] with pop(0), and do_forward() pops recv_fwd_q[chunk]
# the same way, because in chimera "within a chunk both F and B run in
# ascending mb order". Tessel guarantees this by construction -- Property 4.1
# de-duplicates symmetric schedules down to the ones where micro-batch indices
# increase monotonically over time per block, and MicroPicker enforces it. It
# is still ASSERTED in _emit() below, because if it ever failed the executor
# would pair the wrong activation with the wrong gradient: all stages are
# uniform, so the shapes match and nothing raises.
#
# ============================================================================
# MICROBATCH ACCOUNTING -- the easiest thing here to get wrong
# ============================================================================
# A Tessel micro-batch under X-Shape is a PAIR: 4p blocks, one chain through
# each replica. So a plan unrolled to K Tessel micro-batches drives 2K megatron
# micro-batches, and the guards are
#
#     M % p == 0          (as chimera: the unit is p micro-batches)
#     M % 2 == 0          (a pair per Tessel index)
#     M // 2 >= NR        (cannot unroll below the artifact's own size)
#
# At PP=4 with the NR=4 artifact that is M >= 8, so the M=4 cell chimera runs
# is legitimately absent for tessel_x. Record it as SKIP, not OOM and not ERROR
# -- the two must stay distinguishable (the NVML incident cost ~130 mislabelled
# cells).
#
# The pair-to-id mapping reuses chimera_microbatch_split unchanged, so the data
# feed, the prefetch order on ranks 0 / p-1 and the wgrad comparison all line up
# with chimera's. Both returned lists are ascending, which is what keeps the
# FIFO invariant above intact after translation.
#
# ============================================================================
# LAYER-GROUP CONVENTION
# ============================================================================
# Identical to chimera: layer_group_idx = stage within the replica (0..p-1) and
# GraphConfig(max_chunks=1) => num_layer_groups() == p. Safe only because the
# two replicas own disjoint microbatch ids, so no two nodes collide on a
# NodeKey. Do not widen lgi to 2p -- add_send_recv_peer_stage would wire down
# stage p-1 to up stage 0.

import functools
import os as _os
from typing import List

from megatron.core.pipeline_parallel.zbv_schedule import (
    F,
    B,
    GraphConfig,
    ScheduledNode,
    run_schedule_passes,
)
from megatron.core.pipeline_parallel.comm_placement import defer_recv_nodes
from megatron.core.pipeline_parallel.chimera_schedule import (
    chimera_microbatch_split,
)
from megatron.core.pipeline_parallel import tessel_plan as _tp

__all__ = [
    "DEFAULT_BSPAN",
    "DEFAULT_BUDGET",
    "tessel_plan_for",
    "build_tessel_order",
    "build_tessel_schedule",
]

# The searched schedule is a function of the forward:backward cost ratio, and
# this is the weakest provenance point of the policy -- state it in the writeup.
# Upstream's cases_tessel.py uses span 3, which is the recompute figure
# (backward ~3x forward when every transformer layer is recomputed). This
# harness does NOT enable recompute, so backward is dgrad + wgrad ~= 2x forward.
# Override with TESSEL_BSPAN for the sensitivity study; a different value needs
# a differently-searched artifact, so the value is part of the filename.
DEFAULT_BSPAN = 2

# Smallest budget for which the search returned a zero-bubble repetend at PP=4.
# Budget is in units of one chunk-activation, matching the Block.memory model
# (+1 per forward, -1 per backward).
DEFAULT_BUDGET = 8

PLACEMENT = "xshape"


def _bspan() -> int:
    return int(_os.environ.get("TESSEL_BSPAN", DEFAULT_BSPAN))


def _budget() -> int:
    return int(_os.environ.get("TESSEL_MEM_BUDGET", DEFAULT_BUDGET))


def _validate(p: int, m: int, nmids: int):
    assert p % 2 == 0, f"Tessel X-Shape requires an even PP, got PP={p}"
    assert p >= 4, (
        f"Tessel X-Shape generator requires PP>=4 (got {p}). Same constraint as "
        f"chimera_schedule: at PP=2 the ZB comm pass reads stage0<->stage(p-1) "
        f"as a ring wraparound and mis-assigns the send direction.")
    assert m % p == 0, (
        f"Tessel X-Shape needs M divisible by PP (got M={m}, PP={p}); the "
        f"scheduling unit is p micro-batches, as in chimera.")
    assert m % 2 == 0, (
        f"Tessel X-Shape pairs one down and one up micro-batch per Tessel "
        f"index, so M must be even (got M={m}).")
    assert m // 2 >= nmids, (
        f"M={m} is below this artifact's own size: it already schedules "
        f"{nmids} Tessel micro-batches, i.e. M >= {2 * nmids}. Record the cell "
        f"as SKIP -- it is neither OOM nor an error.")


@functools.lru_cache(maxsize=None)
def tessel_plan_for(p: int, bspan: int, budget: int):
    """(roles, successors, plan) for a committed artifact. Cached: reading and
    parsing JSON is cheap but it is still per-iteration work if left uncached,
    and 'cheap python in the measured path' is exactly the bias this codebase
    has had to remove twice."""
    path = _tp.plan_path(PLACEMENT, p, bspan, budget)
    if not _os.path.exists(path):
        import glob
        have = sorted(_os.path.basename(x) for x in glob.glob(
            _os.path.join(_os.path.dirname(path), f"{PLACEMENT}_p{p}_*.json")))
        raise FileNotFoundError(
            f"no searched Tessel artifact at {path}.\n"
            f"Available for PP={p}: {have or '(none)'}\n"
            f"Generate one offline with tools/tessel_search/search_placements.py "
            f"-- never at runtime: the Z3 search takes 20 s to hours and would "
            f"land straight in median_ms.")
    roles = _tp.block_roles(PLACEMENT, p, bspan)
    succ = _tp.successors(roles)
    plan = _tp.load_plan(path)
    assert plan.ndevs == p, f"{path} is for PP={plan.ndevs}, not {p}"
    _tp.restore_dependencies(plan, succ)
    return roles, succ, plan


def build_tessel_order(p: int, m: int, bspan: int = None,
                       budget: int = None) -> List[List[ScheduledNode]]:
    """Compute-only per-worker execution order (F/B; no W nodes).

    Feed to run_schedule_passes(...) to get SEND/RECV nodes and timing, exactly
    like chimera -- comm placement therefore stays identical across policies,
    which is what keeps the comparison fair.
    """
    bspan = _bspan() if bspan is None else bspan
    budget = _budget() if budget is None else budget
    roles, _succ, plan = tessel_plan_for(p, bspan, budget)
    _validate(p, m, plan.nmids)

    unrolled = _tp.unroll(plan, m // 2)
    down_mbs, up_mbs = chimera_microbatch_split(p, m)
    assert len(down_mbs) == len(up_mbs) == m // 2

    local_order = [[] for _ in range(p)]
    for r in range(p):
        # steps are unique per device (exclusive execution, asserted in unroll),
        # so sorting by step is a total order and no tie-break rule is needed
        last = {}
        for blk in unrolled.by_device(r):
            role = roles[blk.gid]
            assert role.device == r, (
                f"gid{blk.gid} claims device {role.device} but the plan put it "
                f"on {r}: the artifact and the placement table disagree")
            mb = (down_mbs if role.chunk == _tp.C_DOWN else up_mbs)[blk.mid]

            # the chimera executor's FIFO invariant -- see the header
            key = (role.chunk, role.btype)
            prev = last.get(key)
            assert prev is None or mb > prev, (
                f"tessel_x rank{r} chunk{role.chunk} {role.btype}: microbatch "
                f"{mb} scheduled after {prev}. The chimera executor pops "
                f"input_tensors / recv queues FIFO and would pair the wrong "
                f"activation with the wrong gradient -- shapes match, nothing "
                f"raises. Regenerate the artifact.")
            last[key] = mb

            local_order[r].append(
                ScheduledNode(
                    type=F if role.btype == _tp.FW else B,
                    stage=r,                      # physical worker
                    microbatch=mb,                # GLOBAL megatron id
                    chunk=role.chunk,             # 0 = down replica, 1 = up
                    layer_group_idx=role.stage,   # stage within the replica
                    seq_split_idx=0,
                )
            )

    # every (chunk, stage, mb) exactly once, and nothing left over
    seen = set()
    for nodes in local_order:
        for n in nodes:
            k = (n.type, n.chunk, n.layer_group_idx, n.microbatch)
            assert k not in seen, f"duplicate node {k}"
            seen.add(k)
    assert len(seen) == 4 * p * (m // 2), (
        f"expected {4 * p * (m // 2)} compute nodes for PP={p} M={m}, got "
        f"{len(seen)}; the unrolled plan is incomplete")
    return local_order


@functools.lru_cache(maxsize=None)
def _build_tessel_cached(p, m, bspan, budget, validate, recv_placement):
    """Pure function: (p, m, bspan, budget, validate, recv_placement) -> order.

    CACHED because the executor calls it EVERY iteration. Unroll is O(M) and
    run_schedule_passes + validate_communication is O(M^2) python, all of it
    serial before any GPU work is enqueued, so it lands directly in median_ms
    and biases the measurement along the swept M axis -- the defect removed for
    zb_v / v_min / v_half / chimera.

    Safe because the executor only READS the returned nodes. ScheduledNode is a
    mutable dataclass: an executor that mutates one in place corrupts every
    later iteration.
    """
    cfg = GraphConfig(
        mem_f=[1.0] * p,
        mem_b=[-1.0] * p,
        mem_w=[0.0] * p,            # no W nodes; kept to satisfy f+b+w == 0
        max_mem=None,
        cost_f=[1.0] * p,
        cost_b=[1.0] * p,
        cost_w=[0.0] * p,
        cost_comm=0.0,
        n_stages=p,
        n_micro=m,
        max_chunks=1,               # => num_layer_groups() == p (see header)
    )
    local_order = build_tessel_order(p, m, bspan, budget)
    # NOTE. validate=True is load-bearing for this policy in a way it is not
    # for the others. Tessel searches with communication EXCLUDED from the
    # model -- the paper drops it explicitly ("the communication between
    # data-dependent blocks incurs a relatively small cost ... Hence, we have
    # omitted it"). Chimera's order is provably rendezvous-safe; a searched
    # order is not. validate_communication() is the only thing standing between
    # a fresh artifact and a hang on the box.
    sched = run_schedule_passes(
        cfg, local_order, post_validation=False, validate=validate
    )
    if recv_placement == "lazy":
        sched = defer_recv_nodes(sched, validate=validate)
    return sched


def build_tessel_schedule(p: int, m: int, validate: bool = True,
                          recv_placement: str = None):
    """Full schedule (F/B + SEND/RECV + times), indexed by physical rank.

    recv_placement: 'asap' (default) keeps the placement produced by
    run_schedule_passes; 'lazy' moves each RECV to just before its consumer.
    'asap' is the default for EVERY comm-node-driven policy on this box (lazy
    measured 4% slower for v_half over TCP and made no difference for chimera),
    so uniform asap keeps the comparison fair. Override with PP_RECV_PLACEMENT.
    """
    # env is resolved OUTSIDE the cached function: it is not part of the key.
    if recv_placement is None:
        recv_placement = _os.environ.get("PP_RECV_PLACEMENT", "asap")
    assert recv_placement in ("lazy", "asap"), (
        f"PP_RECV_PLACEMENT must be 'asap' or 'lazy', got {recv_placement!r}")
    bspan, budget = _bspan(), _budget()
    if _os.environ.get("PP_SCHED_CACHE", "1") == "0":
        return _build_tessel_cached.__wrapped__(
            p, m, bspan, budget, validate, recv_placement)
    return _build_tessel_cached(p, m, bspan, budget, validate, recv_placement)
