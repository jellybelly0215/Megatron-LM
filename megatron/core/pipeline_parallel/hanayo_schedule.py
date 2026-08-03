# Copyright (c) 2025. Hanayo schedule generation.
#
# Liu, Cheng, Zhou, You. *Hanayo: Harnessing Wave-like Pipeline Parallelism for
# Enhanced Large Model Training Efficiency.* SC '23.
#
# ============================================================================
# PROVENANCE -- the weakest of any policy here, and how that was compensated
# ============================================================================
# Hanayo has NO closed form in the paper (figures plus an "action list"
# abstraction) and NO public reference implementation (GitHub search: 0 results;
# ColossalAI, from the same group, ships interleaved / 1f1b / zero-bubble-V and
# no Hanayo). So neither of the two routes used for the other policies was
# available: there was nothing to derive from and nothing to diff against.
#
# What made it tractable is that the paper states the construction:
#
#   §3.2 "if we swap all the Pipe_bright blocks on devices P2 and P3 with the
#         corresponding Pipe_dark blocks located at symmetrical positions on
#         devices P0 and P1, we obtain two identical wave-like pipeline
#         structures. Since the order of computation remains unchanged and the
#         communication overhead is reduced due to the local communication
#         introduced by this swap operation ..."
#   Fig 5  a 4-stage Chimera pipeline == two one-wave Hanayo pipelines on half
#          the devices, with the replica becoming ordinary data parallelism.
#
# Worked out: Chimera on d = 2p devices puts replica0 stage q and replica1 stage
# 2p-1-q on device q. Swapping device q's up-chunk (q >= p) with device 2p-1-q's
# down-chunk exchanges two chunks holding the SAME stage index in DIFFERENT
# replicas -- that is what "corresponding ... at symmetrical positions" means.
# Afterwards {0..p-1} host one replica entirely and {p..2p-1} the other, i.e. two
# independent p-device pipelines. Device r ends up with stages {r, 2p-1-r}, which
# is ZB-V's layout, and because the swap moves blocks between DEVICES without
# moving them in TIME, Hanayo's times ARE Chimera's times re-indexed by device.
#
# That turns an unverifiable schedule into a consequence of Chimera's closed form,
# which is already verified against both the Chimera paper and the ParCIS
# reference implementation.
#
# VERIFIED against every schedule figure in the paper, character for character,
# by extracting the microbatch digits from the PDF text layer (exact, not OCR --
# see hanayo_fig3d_fixture.md for the method):
#
#     Fig 3(d)        p=4 W=1 M=4    4/4 device rows
#     Fig 6(b) left   p=4 W=2 M=4    4/4
#     Fig 6(b) right  p=4 W=4 M=4    4/4
#     Fig 6(a)        p=8 W=2 M=8    8/8   (64 blocks per device)
#
# 20 device rows over four (p, W, M) settings. This is a stronger pin than any
# other policy here had before its first run.
#
# ============================================================================
# TOPOLOGY -- the V layout generalised to W waves
# ============================================================================
#   S = 2*p*W stages, 2W chunks per device, ONE model replica (Mtheta).
#
#   chunk c on device r  ->  global stage  c*p + (r if c even else p-1-r)
#   device holding stage s: loc = s mod 2p ;  loc if loc < p else 2p-1-loc
#
#   W = 1 reduces to ZB-V / v_min / v_half / dualpipev exactly.
#
#   Wave w = stages [2pw, 2p(w+1)): a "down" half r = 0..p-1 then an "up" half
#   p-1..0. W of those stacked = the W "V"s the paper counts as waves.
#
#   LOCAL (same-device) stage hops -- there are 2W-1, and they ALTERNATE:
#       loc = p-1 -> p        on device p-1     (W of these, within a wave)
#       loc = 2p-1 -> 0       on device 0       (W-1 of these, between waves)
#   The executor must derive these from the global stage, never from the local
#   chunk index. At W=1 there is exactly one, on device p-1, which is why the
#   ZB-V executor could hardcode it.
#
#   embedding = stage 0        -> chunk 0 on device 0
#   loss      = stage S-1      -> chunk 2W-1 on device 0   (odd chunk, r=0)
#   So both ends are on device 0, as in the whole V-shape family.
#
# ============================================================================
# THE SCHEDULE (closed form)
# ============================================================================
#   unit period T = 2S = 4pW ;  n = p microbatches per unit ;  j in [0, p)
#   microbatch id = k*p + j
#       F(stage s, mb) @ 2Sk + s          + 2j
#       B(stage s, mb) @ 2Sk + (2S-1-s)   + 2j
#   requires m % p == 0
#
# n = p, NOT p*W. A device executes 4W*n slots per unit and the unit is T slots
# wide, so n = T/(4W) = p, independent of the wave count. Setting n = p*W (the
# obvious guess, scaling microbatches with waves) collides on device 0 for every
# W >= 2 -- caught by the slot-uniqueness assert in build_hanayo_order, which is
# why that assert is not decoration.
#
# MEASURED (verify_hanayo.py; p in {4,6,8} x W in {1,2,3,4}):
#   idle       = 2(p-1) SLOTS per device, constant in W. A slot is 1/(2W) of a
#                full forward, so the WALL-CLOCK bubble is (p-1)/W and halves
#                exactly as W doubles -- the paper's central claim. Quote the
#                wall-clock form: in slots the bubble looks W-independent and the
#                halving is missed.
#   peak       = p full-stage units for EVERY W, identical to 1F1B. Matches the
#                paper's "Ma remains consistent with mainstream methods".
#   weights    = 1*Mtheta                        (contrast chimera / bitpipe)
#   cross p2p  = 2*(S - 2W) messages per microbatch: S-1 forward hops of which
#                2W-1 are local, x2 for backward. W=1 gives 4(p-1), the ZB-V
#                family's figure -- as it must, W=1 IS that layout.
#
#   REPEATING BUBBLE -- the most consequential property for this box.
#     idle = 2(p-1) * [1 + (cb - cf) * M / p]  slots
#   The closed form puts F and B on a UNIFORM grid pitch, which assumes
#   T_B = T_F. As soon as the backward is longer the grid cannot absorb the
#   excess and the surplus recurs every unit, so the bubble grows LINEARLY in the
#   microbatch count. At p=4, cb/cf=2: idle = 12 / 18 / 30 / 54 slots for
#   M = 4 / 8 / 16 / 32. Verified p in {4,6} x W in {1,2} x cb in {1.5,2,3}.
#
#   This is V-Min's repeating bubble (Qi et al., Controllable Memory §3.3), and
#   the paper's own ratio (2P-2)/(3PW+P-1) does not model it -- there is no
#   microbatch count in it, although its derivation assumes T_B = 2 T_F. So:
#   do NOT quote that ratio for this box, and PREDICT that Hanayo degrades as M
#   grows, which is the opposite direction from most policies here. Falsifiable
#   in the sweep, where M spans 8..64.
#
#   NOT balanced across devices, and this is worth stating: peak per device at
#   p=4 is [2.50, 3.00, 3.50, 4.00] full-stage units for W=1 and
#   [3.62, 3.75, 3.88, 4.00] for W=4 -- the maximum always sits on device p-1
#   (the V vertex) and the profile only APPROACHES uniform as W grows. V-Min and
#   V-Half force balance through the delta constraints in Qi et al.; Hanayo
#   inherits Chimera's order instead, and Chimera balances across its two
#   REPLICAS -- a symmetry the cut-in-half destroys.
#
# ============================================================================
# DELIBERATE DEVIATIONS / NOT IMPLEMENTED
# ============================================================================
# 1. No B/W split. The figures show exactly two block classes per device
#    (F and B, never a third), and the paper never mentions splitting the
#    backward. Hanayo is not a zero-bubble schedule.
# 2. No prefetching / async comm (paper §4.2). Comm placement comes from the
#    shared ZB passes so that it is IDENTICAL across every policy here; that is
#    the fairness constraint the whole comparison rests on. The paper's
#    prefetching is a runtime optimisation, and adopting it for Hanayo alone
#    would make its number incomparable.
# 3. D > 1 (replicated pipelines) is data parallelism, out of scope at DP=1.
#
# ============================================================================
# LAYER-GROUP CONVENTION
# ============================================================================
#   layer_group_idx = global stage (0 .. 2pW-1)
#   GraphConfig(max_chunks=2W)  =>  num_layer_groups() == p * 2W == S
# One replica, so microbatch ids are shared across chunks and (lgi, mb) is unique
# -- the same situation as ZB-V, not chimera/bitpipe's disjoint-id trick.

import functools
import os as _os
from typing import Dict, List, Tuple

# megatron is imported LAZILY (see dualpipev_schedule.py for the reasoning):
# hanayo_reference_times / build_hanayo_order below are the single source of truth
# for the schedule, and verify_hanayo.py must import them with no torch and no
# megatron on the path. A verifier holding its own copy of the schedule validates
# something the executor does not run.

__all__ = [
    "_PERTURBATIONS",
    "stage_of",
    "device_of",
    "n_chunks",
    "wire_pred",
    "local_hops",
    "hanayo_reference_times",
    "build_hanayo_order",
    "build_hanayo_schedule",
]


# VERIFICATION ONLY. verify_hanayo.py sets this to inject a specific error and
# confirm the suite actually catches it. build_hanayo_order() REFUSES to run while
# it is set, so a perturbed order can never reach the executor. Inert as shipped.
#
# The perturbations are the wrong answers that were actually plausible while
# deriving this: n = p*W (scaling microbatches with waves), the V parity the other
# way round, forgetting the mirror in device_of, and a unit period of S instead
# of 2S.
_PERTURB = None
_PERTURBATIONS = ("n_mul_W", "parity_flip", "no_mirror", "period_half",
                  "b_off_by_one", "mb_reverse")
# mb_reverse relabels the microbatches within a unit and changes NOTHING else:
# every count, every timing, every structural invariant survives it. It exists to
# prove the paper's figure fixtures are load-bearing -- they are the only thing
# that can see it, and without them a microbatch permutation would ship silently.


# ---------------------------------------------------------------------------
# geometry -- ONE source of truth. Duplicating any of these is how a silent
# wrong-rank bug gets in (BitPipe lesson 3: judge roles by GLOBAL stage).
# ---------------------------------------------------------------------------
def n_chunks(W: int) -> int:
    """Model chunks per device. These ARE the vp_stage values."""
    assert W >= 1, W
    return 2 * W


def stage_of(p: int, W: int, r: int, chunk: int) -> int:
    """Global stage of local `chunk` on device `r`. Also the layer_group_idx."""
    assert 0 <= chunk < 2 * W, (chunk, W)
    even = (chunk % 2 == 0) if _PERTURB != "parity_flip" else (chunk % 2 == 1)
    return chunk * p + (r if even else p - 1 - r)


def device_of(p: int, s: int) -> int:
    """Inverse of stage_of over the whole V stack."""
    loc = s % (2 * p)
    if _PERTURB == "no_mirror":
        return loc % p
    return loc if loc < p else 2 * p - 1 - loc


def wire_pred(chunk: int, fwd: bool) -> bool:
    """True -> this chain flows low->high device (send next, recv prev).

    Even chunks are the descending half of a wave (forward r -> r+1), odd chunks
    the ascending half (forward r -> r-1); backward reverses each. Same shape as
    schedules._zbv_pred but keyed on parity instead of `chunk == 0`, so it holds
    for any number of chunks. The executor therefore needs 2 * 2W direction-split
    PGs: at W=1 that is ZB-V's four, at W=3 it is twelve.
    """
    return (chunk % 2 == 0) == fwd


def local_hops(p: int, W: int) -> List[Tuple[int, int]]:
    """The (stage, stage+1) pairs that live on the SAME device -- the V vertices.

    2W-1 of them, alternating between device p-1 (inside a wave) and device 0
    (between waves). Exposed so the executor and the verifier agree on one list
    instead of each re-deriving it.
    """
    return [(s, s + 1) for s in range(2 * p * W - 1)
            if device_of(p, s) == device_of(p, s + 1)]


def _validate(p: int, W: int, m: int):
    assert p >= 2, f"Hanayo needs at least 2 devices, got PP={p}"
    assert W >= 1, f"wave count must be >= 1, got {W}"
    assert m % p == 0, (
        f"Hanayo needs num_microbatches divisible by PP (got M={m}, PP={p}). The "
        f"basic unit is p microbatches -- inherited from Chimera on 2p devices, "
        f"whose m % d == 0 becomes m % p == 0 after the cut-in-half. Note this is "
        f"NOT the divisibility by 2W one might expect: n = p, independent of W."
    )
    if p == 2:
        raise AssertionError(
            "Hanayo generator is not validated at PP=2: stage 0 and stage 2p-1 "
            "then live on the same device as its only two neighbours and "
            "add_send_recv_peer_stage cannot tell a wraparound from a neighbour "
            "hop (the same constraint that forced PP>=4 on chimera / bitpipe). "
            "Our sweep runs PP=4."
        )


# ---------------------------------------------------------------------------
# the closed form
# ---------------------------------------------------------------------------
def hanayo_reference_times(p: int, W: int, m: int) -> Dict[int, list]:
    """{device: [(t, kind, chunk, mb, stage)]} -- the ideal grid.

    Exposed for tests and for the figure diff. The runtime does NOT use these
    times: add_time recomputes ASAP timings from the emitted order, exactly as for
    every other policy, so comm placement stays identical across policies.
    """
    _validate(p, W, m)
    S = 2 * p * W
    n = p * W if _PERTURB == "n_mul_W" else p        # NOT p*W -- see the header
    if m % n:
        raise AssertionError(f"perturbed n={n} does not divide M={m}")
    period = S if _PERTURB == "period_half" else 2 * S
    b_top = 2 * S if _PERTURB == "b_off_by_one" else 2 * S - 1
    cells: Dict[int, list] = {r: [] for r in range(p)}
    for k in range(m // n):
        base = period * k
        for j in range(n):
            mb = k * n + (n - 1 - j if _PERTURB == "mb_reverse" else j)
            for s in range(S):
                r = device_of(p, s)
                c = s // p
                assert stage_of(p, W, r, c) == s, (
                    f"geometry inconsistency: stage {s} lands on device {r} "
                    f"chunk {c}, but stage_of says {stage_of(p, W, r, c)}"
                )
                cells[r].append((base + s + 2 * j, "F", c, mb, s))
                cells[r].append((base + (b_top - s) + 2 * j, "B", c, mb, s))
    # Slot uniqueness lives HERE, not in build_hanayo_order: that one imports
    # megatron, so the assert was unreachable from the torch-free path and
    # verify_hanayo.py could not see a collision at all. Four of five negative
    # controls went UNCAUGHT for exactly that reason.
    for r in range(p):
        ts = [c[0] for c in cells[r]]
        assert len(ts) == len(set(ts)), (
            f"Hanayo slot collision on device {r} (PP={p}, W={W}, M={m}). The "
            f"usual cause is n = p*W instead of n = p: a device runs 4W*n slots "
            f"per unit and the unit is 4pW wide, so n must be p regardless of W."
        )
    return cells


def build_hanayo_order(p: int, W: int, m: int) -> List[list]:
    """Compute-only per-device execution order (F / B; Hanayo has no W nodes).

    Feed to run_schedule_passes(...) to get SEND/RECV nodes and timing.
    """
    from megatron.core.pipeline_parallel import zbv_schedule as z

    assert _PERTURB is None, (
        f"_PERTURB={_PERTURB!r} is set. That is a verification artefact and must "
        f"never reach the executor: it produces a schedule that is wrong in a way "
        f"nothing downstream would notice."
    )
    cells = hanayo_reference_times(p, W, m)
    local_order: List[list] = [[] for _ in range(p)]
    for r in range(p):
        # slot uniqueness and chunk/stage consistency are asserted inside
        # hanayo_reference_times, which is the torch-free path the verifier uses
        for (_t, kind, chunk, mb, stage) in sorted(cells[r], key=lambda c: c[0]):
            local_order[r].append(
                z.ScheduledNode(
                    type=z.F if kind == "F" else z.B,
                    stage=r,                    # physical device
                    microbatch=mb,
                    chunk=chunk,                # 0 .. 2W-1, local model chunk
                    layer_group_idx=stage,      # GLOBAL stage, 0 .. 2pW-1
                    seq_split_idx=0,
                )
            )
    return local_order


@functools.lru_cache(maxsize=None)
def _build_hanayo_cached(p, W, m, validate, recv_placement):
    """Pure function: (p, W, m, validate, recv_placement) -> local_order.

    CACHED because the executor calls it EVERY iteration. Generation is
    run_schedule_passes + validate_communication, O(M^2) python running serially
    before any GPU work is enqueued, so it lands directly in median_ms and biases
    the measurement along the swept M axis -- the defect found and removed for
    zb_v / v_min / v_half / chimera / bitpipe / dualpipev. Hanayo is the worst
    case so far: compute nodes are 4*W*M per device, so W=4 has 8x v_half's node
    count at the same M. PP_SCHED_CACHE=0 reproduces the uncached behaviour.

    Safe because the executor only READS the returned nodes. ScheduledNode is a
    mutable dataclass: an executor that mutates one in place corrupts every later
    iteration.
    """
    from megatron.core.pipeline_parallel import zbv_schedule as z

    cfg = z.GraphConfig(
        mem_f=[1.0] * p,
        mem_b=[-1.0] * p,
        mem_w=[0.0] * p,            # no W nodes; kept so f + b + w == 0
        max_mem=None,               # peak is p full-stage units, not a fixed
                                    # multiple of the chunk count; a wrong
                                    # ceiling here would be a false statement
        cost_f=[1.0] * p,
        cost_b=[1.0] * p,
        cost_w=[0.0] * p,
        cost_comm=0.0,
        n_stages=p,
        n_micro=m,
        max_chunks=2 * W,           # => num_layer_groups() == 2pW == S
    )
    local_order = build_hanayo_order(p, W, m)
    sched = z.run_schedule_passes(
        cfg, local_order, post_validation=False, validate=validate
    )
    if recv_placement == "lazy":
        from megatron.core.pipeline_parallel.comm_placement import defer_recv_nodes
        sched = defer_recv_nodes(sched, validate=validate)
    return sched


def build_hanayo_schedule(p: int, W: int, m: int, validate: bool = True,
                          recv_placement: str = None):
    """Full schedule (F/B + SEND/RECV + times), indexed by physical device.

    recv_placement: 'asap' (default) keeps run_schedule_passes' placement; 'lazy'
    moves each RECV to just before its consumer. 'asap' is the default for EVERY
    comm-node-driven policy on this box -- lazy measured 4% slower for v_half
    (TCP transport, comm-bound) and made no difference for chimera -- so uniform
    asap keeps the comparison fair. Override with PP_RECV_PLACEMENT.

    NOTE the paper prefetches receives (§4.2) and batches cross-communication to
    avoid deadlock. We do neither: comm placement is the shared ZB passes' job so
    that it is identical across policies. PP_RECV_PLACEMENT=lazy is the closest
    available A/B against the paper's runtime.
    """
    if recv_placement is None:
        recv_placement = _os.environ.get("PP_RECV_PLACEMENT", "asap")
    assert recv_placement in ("lazy", "asap"), (
        f"PP_RECV_PLACEMENT must be 'asap' or 'lazy', got {recv_placement!r}"
    )
    if _os.environ.get("PP_SCHED_CACHE", "1") == "0":
        return _build_hanayo_cached.__wrapped__(p, W, m, validate, recv_placement)
    return _build_hanayo_cached(p, W, m, validate, recv_placement)
