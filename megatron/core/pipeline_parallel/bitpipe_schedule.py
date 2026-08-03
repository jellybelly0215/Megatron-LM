# Copyright (c) 2025. BitPipe schedule generation.
#
# BitPipe: Bidirectional Interleaved Pipeline Parallelism for Accelerating Large
# Models Training (Wu, Chen, Yu, AAAI 2025).
#
# ============================================================================
# WHY A SEPARATE FILE (not chimera_schedule.py, not zbv_schedule.py)
# ============================================================================
#   ZB-V family : ONE model, 2D stages in a V,  2 chunks/device, 1 replica
#   Chimera     : TWO replicas, D stages straight, 2 chunks/device
#   BitPipe     : TWO replicas, 2D stages in a V, 4 chunks/device
#
# So BitPipe is Chimera's replica idea applied to ZB-V's V layout. It shares the
# replica machinery with Chimera (pair all-reduce, init weight sync, microbatch
# router) and the wire-direction structure with ZB-V, but it is the FIRST policy
# with more than 2 model chunks per device, and that is what breaks reuse: every
# `vp_size == 2` assertion in the tree, `_chunk_order()`'s 2-element special
# case, and `_zbv_dir_groups`' 4-PG table all assume 2.
#
# Existing schedules are NOT touched: chimera / zb_v / v_min / v_half
# measurements must stay reproducible (hard constraint).
#
# ============================================================================
# TOPOLOGY (d = PP, even, >= 4; worker r holds 4 chunks)
# ============================================================================
#   down replica: stage s -> worker  s        (s <  d)
#                                   2d-1-s   (s >= d)
#   up   replica: stage s -> worker  d-1-s    (s <  d)
#                                   s-d      (s >= d)
#
#   worker r:  c0 = down stage r        c1 = down stage 2d-1-r
#              c2 = up   stage d-1-r    c3 = up   stage d+r
#
#   KEY IDENTITY:  {up stages on worker r} == {down stages on worker d-1-r}
#   The up replica is the down replica read through the worker mirror
#   r <-> d-1-r. Everything else follows from this:
#     - the merged grid on worker r is (down row of r) + (down row of d-1-r)
#     - the stage-replica all-reduce group is {r, d-1-r}: same as Chimera
#
#   ROLES
#     worker 0    : down embedding (c0) + down loss (c1) + up   V-vertex c2->c3
#     worker d-1  : up   embedding (c2) + up   loss (c3) + down V-vertex c0->c1
#     middle      : pure relay; no embedding, no loss, no local copy
#
#   Wire direction per (chunk, forward) is a 4-row table, see wire_pred(). The
#   executor therefore needs EIGHT direction-split PGs, not ZB-V's four.
#
# ============================================================================
# THE SCHEDULE (closed form; no greedy search)
# ============================================================================
# Chimera's grid, one level up: (d stages, period 2d) -> (2d stages, period 4d).
# Unit index k, intra-unit microbatch j, n = d/2 microbatches per replica per unit:
#
#     F(stage s, mb j) @ 4dk + s          + 2j
#     B(stage s, mb j) @ 4dk + (4d-1-s)   + 2j
#
# B is the mirror of F about the loss turn: at s = 2d-1, B lands exactly one slot
# after F (the loss turn); at s = d-1 -> d the wire is a same-worker local copy
# (the V vertex). Conflict-freedom is Chimera's parity argument one level up; it
# is VERIFIED exhaustively by verify_bitpipe.py rather than argued here, because
# the argument is the easy part to get subtly wrong.
#
# MEASURED (verify_bitpipe.py, d in {4,6,8,10}, m in {d..16d}):
#     bubbles    = d-2 slots TOTAL, independent of m
#                  (unit span 5d-3 > period 4d, so units overlap and no
#                  intermediate bubble appears; the paper's direct concatenation
#                  has them and its Appendix-B early forwarding removes them --
#                  we match the latter's bubble count)
#     peak       = 2d live chunk-activations = d*Ma == 1F1B's peak
#     weights    = 2*Mtheta                        == Chimera
#     cross p2p  = 4(d-1) messages per microbatch  == 2x 1F1B == 2x Chimera
#                  (2d-1 forward hops, exactly 1 local, x2 for backward)
#
# NOT IMPLEMENTED (deliberate, document in the writeup):
#   - v > 2 chunks per replica (paper Appendix A)
#   - the paper's literal direct concatenation (we are strictly better on bubbles)
#
# ============================================================================
# LAYER-GROUP CONVENTION (this is what makes the ZB passes work unchanged)
# ============================================================================
# The ZB passes derive the whole dependency graph from get_prev_key():
#       F(lgi)  <- F(lgi-1)
#       B(lgi)  <- B(lgi+1), or F(lgi) when lgi == num_layer_groups-1
#
# We set  layer_group_idx = stage-within-replica (0..2d-1)  and
#         GraphConfig(max_chunks=2)  =>  num_layer_groups() == 2d.
# Both replicas reuse the same lgi range, which is safe ONLY because the two
# pipelines get DISJOINT microbatch ids, so no two nodes collide on a NodeKey.
# Do not widen lgi to 4d to "separate the replicas": add_send_recv_peer_stage
# would then believe the up pipeline continues the down pipeline and would wire
# down-stage 2d-1 to up-stage 0.

import functools
import os as _os
from typing import List, Tuple

from megatron.core.pipeline_parallel.zbv_schedule import (
    F,
    B,
    GraphConfig,
    ScheduledNode,
    run_schedule_passes,
)
from megatron.core.pipeline_parallel.comm_placement import defer_recv_nodes

__all__ = [
    "C_DOWN0",
    "C_DOWN1",
    "C_UP0",
    "C_UP1",
    "N_CHUNKS",
    "replica_of",
    "stage_of",
    "chunk_order",
    "worker_of",
    "wire_pred",
    "bitpipe_microbatch_split",
    "bitpipe_reference_times",
    "build_bitpipe_order",
    "build_bitpipe_schedule",
]

# Local model-chunk indices. These ARE the vp_stage values megatron will use, so
# the order matters: model[0..3] is built in this order in training.get_model().
C_DOWN0, C_DOWN1, C_UP0, C_UP1 = 0, 1, 2, 3
N_CHUNKS = 4

CHUNK_NAME = {C_DOWN0: "d0", C_DOWN1: "d1", C_UP0: "u0", C_UP1: "u1"}


# ---------------------------------------------------------------------------
# geometry -- ONE source of truth, imported by the executor, the replica module,
# the layer-offset patch and the layout verifier. Duplicating any of these four
# formulas is how a silent wrong-rank bug gets in.
# ---------------------------------------------------------------------------
def replica_of(chunk: int) -> int:
    """0 = down pipeline, 1 = up pipeline."""
    assert 0 <= chunk < N_CHUNKS, chunk
    return 0 if chunk in (C_DOWN0, C_DOWN1) else 1


def stage_of(p: int, r: int, chunk: int) -> int:
    """Stage id WITHIN the chunk's own replica, 0..2p-1. Also the layer_group_idx."""
    return {
        C_DOWN0: r,
        C_DOWN1: 2 * p - 1 - r,
        C_UP0: p - 1 - r,
        C_UP1: p + r,
    }[chunk]


def worker_of(p: int, replica: int, s: int) -> int:
    """Which worker holds stage s of this replica."""
    if replica == 0:
        return s if s < p else 2 * p - 1 - s
    return p - 1 - s if s < p else s - p


def chunk_order(p: int, r: int) -> List[int]:
    """Local chunks sorted by ascending global stage id.

    Generalises chimera_replica._chunk_order to 4 chunks. Worker r and its
    partner p-1-r hold the SAME four global stages, so this order produces the
    same stage sequence on both ranks -- which is exactly what makes the pair
    all-reduce line up. Get it wrong and worker r's stage-r gradient is summed
    into its partner's stage-(p-1-r) gradient: the shapes still match (uniform
    stages!), so there is no crash, only corruption.
    """
    return sorted(range(N_CHUNKS), key=lambda c: stage_of(p, r, c))


def wire_pred(chunk: int, fwd: bool) -> bool:
    """True  -> this chain flows low->high rank (send next, recv prev)
       False -> this chain flows high->low rank (send prev, recv next)

       c0 (down, stages 0..p-1)  forward runs r -> r+1
       c1 (down, stages p..2p-1) forward runs r -> r-1
       c2 (up,   stages 0..p-1)  forward runs r -> r-1
       c3 (up,   stages p..2p-1) forward runs r -> r+1
       backward reverses each.

    Same shape as schedules._zbv_pred, but keyed on 4 chunks instead of 2, which
    is why the executor needs 8 PGs: (c0,F) and (c1,B) share the r->r+1 wire and
    would cross-match on one communicator, and now (c3,F) and (c2,B) join them.
    """
    assert 0 <= chunk < N_CHUNKS, chunk
    return (chunk in (C_DOWN0, C_UP1)) == fwd


# ---------------------------------------------------------------------------
# schedule
# ---------------------------------------------------------------------------
def _validate(p: int, m: int):
    assert p % 2 == 0, f"BitPipe requires an even number of stages, got PP={p}"
    assert p >= 4, (
        f"BitPipe generator requires PP>=4 (got {p}). At PP=2 the ZB comm pass "
        f"treats stage0<->stage(p-1) as a ring wraparound and mis-assigns the "
        f"send direction. Same constraint as chimera_schedule."
    )
    assert m % p == 0, (
        f"BitPipe needs num_microbatches divisible by PP (got M={m}, PP={p}): "
        f"the basic scheduling unit is p microbatches, p/2 to each of the two "
        f"pipelines."
    )


def bitpipe_microbatch_split(p: int, m: int) -> Tuple[List[int], List[int]]:
    """Which global microbatch ids each pipeline owns.

    Returns (down_mbs, up_mbs). Unit k owns ids [k*p, (k+1)*p); the first half
    goes down, the second half up. Identical convention to
    chimera_microbatch_split, so the data-feed cache on workers 0 / p-1 can
    prefetch in natural order.
    """
    _validate(p, m)
    n = p // 2
    down, up = [], []
    for k in range(m // p):
        down.extend(range(k * p, k * p + n))
        up.extend(range(k * p + n, (k + 1) * p))
    return down, up


def bitpipe_reference_times(p: int, m: int):
    """The ideal grid the generator is derived from:
    {worker: [(t, type, chunk, mb, stage)]}.

    Exposed for tests / plotting. The runtime does NOT use these times: add_time
    recomputes ASAP timings from the emitted order, exactly like every other
    policy, so comm placement stays identical across policies (fairness).
    """
    _validate(p, m)
    n = p // 2
    down, up = bitpipe_microbatch_split(p, m)
    cells = {r: [] for r in range(p)}
    for k in range(m // p):
        base = 4 * p * k
        for j in range(n):
            mb_d = down[k * n + j]
            mb_u = up[k * n + j]
            for s in range(2 * p):
                tf = base + s + 2 * j
                tb = base + (4 * p - 1 - s) + 2 * j
                rd = worker_of(p, 0, s)
                ru = worker_of(p, 1, s)
                cd = C_DOWN0 if s < p else C_DOWN1
                cu = C_UP0 if s < p else C_UP1
                cells[rd].append((tf, F, cd, mb_d, s))
                cells[rd].append((tb, B, cd, mb_d, s))
                cells[ru].append((tf, F, cu, mb_u, s))
                cells[ru].append((tb, B, cu, mb_u, s))
    return cells


def build_bitpipe_order(p: int, m: int) -> List[List[ScheduledNode]]:
    """Compute-only per-worker execution order (F/B; BitPipe has no W nodes).

    Feed to run_schedule_passes(...) to get SEND/RECV nodes and timing.
    """
    cells = bitpipe_reference_times(p, m)
    local_order = [[] for _ in range(p)]

    for r in range(p):
        times = [c[0] for c in cells[r]]
        assert len(times) == len(set(times)), (
            f"BitPipe slot collision on worker {r} (PP={p}, M={m}). The merge of "
            f"the two V pipelines is only conflict-free for even PP; check "
            f"_validate. Run verify_bitpipe.py for the per-slot dump."
        )
        # unique times => total order, no tie-break rule needed
        for (_t, typ, chunk, mb, stage) in sorted(cells[r], key=lambda c: c[0]):
            assert stage_of(p, r, chunk) == stage, (
                f"chunk/stage disagreement on worker {r}: chunk {chunk} claims "
                f"stage {stage} but stage_of says {stage_of(p, r, chunk)}"
            )
            local_order[r].append(
                ScheduledNode(
                    type=typ,
                    stage=r,                    # physical worker
                    microbatch=mb,
                    chunk=chunk,                # 0..3, local model chunk
                    layer_group_idx=stage,      # stage WITHIN the replica, 0..2p-1
                    seq_split_idx=0,
                )
            )
    return local_order


@functools.lru_cache(maxsize=None)
def _build_bitpipe_cached(p, m, validate, recv_placement):
    """Pure function: (p, m, validate, recv_placement) -> local_order.

    CACHED because the executor calls it EVERY iteration. Generation is
    run_schedule_passes + validate_communication, which is O(M^2) python and
    lands directly in median_ms (serial python before any GPU work is enqueued).
    It is not a property of the schedule, so leaving it in biases the
    measurement along the swept M axis -- the defect found and removed for
    zb_v / v_min / v_half / chimera. BitPipe has 2x the nodes of chimera at the
    same M, so the uncached cost is worse here than anywhere else.

    Safe because the executor only READS the returned nodes. ScheduledNode is a
    mutable dataclass: if any future executor mutates one in place it will
    corrupt every later iteration.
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
        max_chunks=2,               # => num_layer_groups() == 2p  (see header)
    )
    local_order = build_bitpipe_order(p, m)
    sched = run_schedule_passes(
        cfg, local_order, post_validation=False, validate=validate
    )
    if recv_placement == "lazy":
        sched = defer_recv_nodes(sched, validate=validate)
    return sched


def build_bitpipe_schedule(p: int, m: int, validate: bool = True,
                           recv_placement: str = None):
    """Full schedule (F/B + SEND/RECV + times), indexed by physical rank.

    recv_placement: 'asap' (default) keeps the placement produced by
    run_schedule_passes; 'lazy' moves each RECV to just before its consumer.
    'asap' is the default for EVERY comm-node-driven policy on this box: lazy
    measured 4% slower for v_half (TCP transport, comm-bound) and made no
    difference for chimera, so uniform asap keeps the comparison fair.
    Override with env PP_RECV_PLACEMENT.
    """
    # env is resolved OUTSIDE the cached function: it is not part of the key.
    if recv_placement is None:
        recv_placement = _os.environ.get("PP_RECV_PLACEMENT", "asap")
    assert recv_placement in ("lazy", "asap"), (
        f"PP_RECV_PLACEMENT must be 'asap' or 'lazy', got {recv_placement!r}"
    )
    if _os.environ.get("PP_SCHED_CACHE", "1") == "0":
        return _build_bitpipe_cached.__wrapped__(p, m, validate, recv_placement)
    return _build_bitpipe_cached(p, m, validate, recv_placement)
