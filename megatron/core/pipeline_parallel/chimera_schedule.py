# Copyright (c) 2025. Chimera schedule generation.
#
# Chimera: Efficiently Training Large-Scale Neural Networks with Bidirectional
# Pipelines (Li & Hoefler, SC'21).
#
# ============================================================================
# WHY A SEPARATE FILE (not zbv_schedule.py)
# ============================================================================
# Every schedule implemented so far (gpipe / 1f1b / interleaved / looped_bfs /
# zb_h1 / zb_h2 / zb_v / v_min / v_half) partitions ONE model into layer groups.
# Chimera does not: it keeps TWO MODEL REPLICAS, a "down" pipeline (stage s on
# worker s) and an "up" pipeline (stage s on worker d-1-s). The two chunks on a
# worker are the same layers of different replicas, so:
#
#   - the layer-group chain has length d, NOT 2d (contrast: V-shape uses 2d)
#   - a microbatch belongs to exactly ONE replica; it never crosses
#   - weights must be all-reduced across stage replicas after the backward
#     (handled outside this file, in chimera_replica.py)
#
# This file only produces the schedule. It reuses the validated ZB passes
# (add_send_recv_peer_stage -> add_time -> add_communication_nodes) verbatim so
# that comm placement / validation is identical to every other policy: fairness.
#
# ============================================================================
# TOPOLOGY (d = PP, even; worker r holds 2 chunks)
# ============================================================================
#   chunk 0  =  replica0 ("down"), stage r        -> forward flows r -> r+1
#   chunk 1  =  replica1 ("up"),   stage d-1-r    -> forward flows r -> r-1
#
#   pre_process  : chunk0 iff r == 0     ; chunk1 iff r == d-1
#   post_process : chunk0 iff r == d-1   ; chunk1 iff r == 0
#
# NOTE the wire directions per (chunk, fwd) are IDENTICAL to ZB-V, so
# schedules._zbv_pred / _zbv_dir_groups (4 direction-split PGs) are reused
# unchanged by the executor.
#
# ============================================================================
# THE SCHEDULE (closed form; no greedy search needed)
# ============================================================================
# The paper's Fig.3 merge is reproducible in closed form. With n = d/2
# microbatches per pipeline per unit, unit period 2d, unit index k:
#
#   down:  F(stage s, mb j) @ 2dk + s          + 2j     on worker s
#          B(stage s, mb j) @ 2dk + (2d-1-s)   + 2j     on worker s
#   up  :  same times, on worker d-1-s
#
# Conflict-freedom is structural, not accidental. On worker r the four blocks
# carry alternating parity (d even):
#     down-F parity r      : [r,        r+d-2      ]
#     up-B   parity r      : [d+r,      2d-2+r     ]   starts after down-F ends
#     up-F   parity r+1    : [d-1-r,    2d-3-r     ]
#     down-B parity r+1    : [2d-1-r,   3d-3-r     ]   starts after up-F ends
# so same-parity blocks are time-disjoint and different-parity blocks can never
# land on the same integer slot. Span = 3d-2, busy = 2d, bubbles = d-2. This is
# exactly the paper's (D-2)/(2N+D-2) bubble ratio.
#
# For N > d we use DIRECT CONCATENATION with period exactly 2d (Sec 3.5 (1)).
# Under the paper's equal-workload assumption this packs with no intermediate
# bubbles and preserves the closed-form ratio for every K. Forward doubling /
# backward halving (Sec 3.5 (2),(3)) equalize F and B cost instead; they are
# deliberately NOT implemented here and would be separate variants
# ('chimera_fd' / 'chimera_bh') to keep this path minimal and verified.
#
# ============================================================================
# LAYER-GROUP CONVENTION (this is what makes the ZB passes work unchanged)
# ============================================================================
# NodeKey = (type, layer_group_idx, microbatch, seq_split_idx) and the ZB passes
# derive the whole dependency graph from get_prev_key():
#       F(lgi)  <- F(lgi-1)
#       B(lgi)  <- B(lgi+1), or F(lgi) when lgi == num_layer_groups-1
#
# We set  layer_group_idx = stage-within-replica (0..d-1)  and
#         GraphConfig(max_chunks=1)  =>  num_layer_groups() == d.
# Both replicas therefore reuse the same lgi range, which is safe ONLY because
# the two pipelines get DISJOINT microbatch ids -- so no two nodes can ever
# collide on a NodeKey. Do not "fix" this by widening lgi to 2d: that would make
# add_send_recv_peer_stage believe the up pipeline is a continuation of the down
# pipeline and wire stage d-1 of replica0 to stage 0 of replica1.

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

__all__ = [
    "chimera_microbatch_split",
    "build_chimera_order",
    "build_chimera_schedule",
    "chimera_reference_times",
]


def chimera_microbatch_split(p: int, m: int):
    """Which global microbatch ids each pipeline owns.

    Returns (down_mbs, up_mbs). Unit k owns ids [k*p, (k+1)*p); the first half
    goes down, the second half goes up. Any bijection works for correctness;
    this one keeps ids contiguous per unit so the data-feed cache on ranks
    0 / d-1 can prefetch in natural order.
    """
    _validate(p, m)
    n = p // 2
    down, up = [], []
    for k in range(m // p):
        down.extend(range(k * p, k * p + n))
        up.extend(range(k * p + n, (k + 1) * p))
    return down, up


def _validate(p: int, m: int):
    assert p % 2 == 0, f"Chimera requires an even number of stages, got PP={p}"
    assert p >= 4, (
        f"Chimera generator requires PP>=4 (got {p}). At PP=2 the ZB comm pass "
        f"treats stage0<->stage(p-1) as a ring wraparound and mis-assigns the "
        f"send direction; PP=2 is also degenerate (zero bubbles) so it is not "
        f"worth special-casing."
    )
    assert m % p == 0, (
        f"Chimera needs num_microbatches divisible by PP (got M={m}, PP={p}): "
        f"each of the two pipelines takes exactly M/2 microbatches and the "
        f"basic scheduling unit is p microbatches."
    )


def chimera_reference_times(p: int, m: int):
    """The ideal grid the generator is derived from: {worker: [(t, type, chunk,
    mb, stage)]}. Exposed for tests / plotting; the runtime does NOT use these
    times (add_time recomputes ASAP timings from the emitted order, exactly like
    every other policy)."""
    _validate(p, m)
    n = p // 2
    cells = {r: [] for r in range(p)}
    for k in range(m // p):
        base = 2 * p * k
        for j in range(n):
            mb_down = k * p + j
            mb_up = k * p + n + j
            for s in range(p):
                tf = base + s + 2 * j
                tb = base + (2 * p - 1 - s) + 2 * j
                cells[s].append((tf, F, 0, mb_down, s))
                cells[s].append((tb, B, 0, mb_down, s))
                w = p - 1 - s
                cells[w].append((tf, F, 1, mb_up, s))
                cells[w].append((tb, B, 1, mb_up, s))
    return cells


def build_chimera_order(p: int, m: int) -> List[List[ScheduledNode]]:
    """Compute-only per-rank execution order (F/B; Chimera has no W nodes).

    Feed to run_schedule_passes(...) to get SEND/RECV nodes and timing.
    """
    cells = chimera_reference_times(p, m)
    local_order = [[] for _ in range(p)]

    for r in range(p):
        times = [c[0] for c in cells[r]]
        assert len(times) == len(set(times)), (
            f"Chimera slot collision on worker {r} (PP={p}, M={m}). The merge of "
            f"the two pipelines is only conflict-free for even PP; check _validate."
        )
        # unique times => total order, no tie-break rule needed
        for (_t, typ, chunk, mb, stage) in sorted(cells[r], key=lambda c: c[0]):
            local_order[r].append(
                ScheduledNode(
                    type=typ,
                    stage=r,                    # physical worker
                    microbatch=mb,
                    chunk=chunk,                # 0 = down replica, 1 = up replica
                    # stage WITHIN the replica (0..p-1)
                    layer_group_idx=stage,
                    seq_split_idx=0,
                )
            )
    return local_order


@functools.lru_cache(maxsize=None)
def _build_chimera_cached(p, m, validate, recv_placement):
    """Pure function: (p, m, validate, recv_placement) -> local_order.

    CACHED because the executor calls it EVERY iteration. Generation is
    run_schedule_passes + validate_communication, which is O(M^2) python:
    ~7 ms at M=8 but ~250 ms at M=64. That cost lands directly in
    median_ms (serial python before any GPU work is enqueued) and it is
    NOT a property of the schedule, so leaving it in biases the
    measurement along the swept M axis -- the same defect that was found
    and removed for zb_v / v_min / v_half.

    Safe because the executor only READS the returned nodes. ScheduledNode
    is a mutable dataclass: if any future executor mutates one in place it
    will corrupt every later iteration.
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
        max_chunks=1,               # => num_layer_groups() == p  (see header)
    )
    local_order = build_chimera_order(p, m)
    sched = run_schedule_passes(
        cfg, local_order, post_validation=False, validate=validate
    )
    if recv_placement == "lazy":
        sched = defer_recv_nodes(sched, validate=validate)
    return sched


def build_chimera_schedule(p: int, m: int, validate: bool = True,
                           recv_placement: str = None):
    """Full schedule (F/B + SEND/RECV + times), indexed by physical rank.

    recv_placement: 'asap' (default) keeps the placement produced by
    run_schedule_passes; 'lazy' moves each RECV to just before its consumer.
    Default is 'asap' for EVERY comm-node-driven policy: lazy measured 4%
    slower for v_half on this box (TCP transport, comm-bound) and made no
    difference at all for chimera, so uniform asap keeps the comparison fair.
    Override with env PP_RECV_PLACEMENT.
    """
    # env is resolved OUTSIDE the cached function: it is not part of the key.
    if recv_placement is None:
        recv_placement = _os.environ.get("PP_RECV_PLACEMENT", "asap")
    assert recv_placement in ("lazy", "asap"), (
        f"PP_RECV_PLACEMENT must be 'asap' or 'lazy', got {recv_placement!r}"
    )
    if _os.environ.get("PP_SCHED_CACHE", "1") == "0":
        return _build_chimera_cached.__wrapped__(p, m, validate, recv_placement)
    return _build_chimera_cached(p, m, validate, recv_placement)
