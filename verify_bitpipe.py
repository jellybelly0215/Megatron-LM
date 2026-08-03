#!/usr/bin/env python3
# Copyright (c) 2025. BitPipe closed-form grid -- standalone verifier.
#
# BitPipe: Bidirectional Interleaved Pipeline Parallelism (Wu, Chen, Yu, AAAI'25).
#
# No torch, no megatron, no GPU. Run before writing bitpipe_schedule.py:
#     python3 verify_bitpipe.py
#
# ============================================================================
# WHAT BITPIPE IS, IN TERMS OF WHAT WE ALREADY HAVE
# ============================================================================
#   Chimera   = 2 model replicas, each a  D-stage  STRAIGHT pipeline (1 chunk/dev)
#   ZB-V      = 1 model         , one    2D-stage  V pipeline        (2 chunks/dev)
#   BitPipe   = 2 model replicas, each a 2D-stage  V pipeline        (4 chunks/dev)
#
# So the layer geometry is Chimera's replica idea applied to ZB-V's V layout.
# Nothing else is new: the merge trick, the pair all-reduce group, the layer_group
# convention that lets the ZB comm passes run unmodified -- all identical to
# Chimera, just with 2D stages instead of D.
#
# ============================================================================
# LAYOUT (D = PP, even, >= 4)
# ============================================================================
#   down replica: stage s -> device  s        (s <  D)
#                                   2D-1-s   (s >= D)
#   up   replica: stage s -> device  D-1-s    (s <  D)
#                                   s-D      (s >= D)
#
#   device r holds 4 chunks:
#       c0 = down stage r          c1 = down stage 2D-1-r
#       c2 = up   stage D-1-r      c3 = up   stage D+r
#
#   KEY IDENTITY (this is what makes everything else work):
#       {up stages on device r} == {down stages on device D-1-r}
#   i.e. the up replica is the down replica read through the device mirror
#   r <-> D-1-r. Two consequences:
#       (a) the merged grid on device r  =  down row of r  +  down row of D-1-r
#       (b) the stage-replica all-reduce group is {r, D-1-r}  -- exactly Chimera's
#
#   ROLES (verified below):
#       rank 0    : down embedding (c0) + down loss (c1) + up   V-vertex (c2->c3)
#       rank D-1  : up   embedding (c2) + up   loss (c3) + down V-vertex (c0->c1)
#       middle    : pure relay, 4 chunks, no embedding / no loss / no local copy
#
# ============================================================================
# THE GRID (closed form; unit index k, intra-unit microbatch j, period 4D)
# ============================================================================
#       F(stage s, mb j) @ 4Dk + s          + 2j
#       B(stage s, mb j) @ 4Dk + (4D-1-s)   + 2j        j = 0 .. D/2-1
#
# This is Chimera's grid verbatim with (d stages, period 2d) -> (2D stages,
# period 4D). The B times are the mirror of the F times about the loss turn:
# at s = 2D-1, B lands exactly 1 slot after F, which is the loss turn; at
# s = D-1 -> D the wire is a same-device local copy (the V vertex).
#
# WHY IT MERGES WITHOUT CONFLICT: identical to Chimera's parity argument, one
# level up. Verified exhaustively below instead of argued, because the argument
# is the part that is easy to get subtly wrong.
#
# ============================================================================
# MEASURED PROPERTIES (see main())
# ============================================================================
#   bubbles      = D-2 slots TOTAL, independent of M   (units concatenate with no
#                  intermediate bubble; paper's direct concatenation has them,
#                  paper's Appendix-B "early forwarding" removes them)
#   peak         = 2D live chunk-activations = D * Ma  == 1F1B's peak
#                  (a chunk is 1/(2D) of the model, so 2 chunks == 1 Ma)
#   weights      = 2 * Mtheta  (two replicas)          == Chimera
#   cross-dev p2p= 4(D-1) messages per microbatch      == 2x 1F1B == 2x Chimera
#                  (2D-1 forward hops, 1 of them local, x2 for backward)
#
# ============================================================================
# DELIBERATE DEVIATIONS FROM THE PAPER (must be documented in the writeup)
# ============================================================================
#   1. Concatenation. Paper Sec "Scale to More Micro-Batches" uses direct
#      concatenation, which leaves intermediate bubbles (their Fig 7b); their
#      Appendix B removes them with "early forwarding". The closed form above
#      has span 5D-3 per unit against a period of 4D, so consecutive units
#      OVERLAP and no intermediate bubble ever appears -- bubbles stay at D-2
#      for every M. Bubble-wise this matches Appendix B, not Sec 3.5.
#   2. Min-over-devices activation. Paper Table 2 gives [(D+3)/2 Ma, D Ma].
#      We hit the D*Ma upper bound exactly and the lower bound exactly at D=4;
#      for D>=6 our min is a bit above (D+3)/2 (warmup is not hand-tightened).
#      Irrelevant for OOM feasibility, which is set by the max.
#   3. v > 2 (more chunks per replica) and the forward-doubling / backward-
#      halving variants are NOT implemented, same call as chimera_fd/chimera_bh.

import sys

C_D0, C_D1, C_U0, C_U1 = 0, 1, 2, 3
CHUNK_NAME = {C_D0: 'd0', C_D1: 'd1', C_U0: 'u0', C_U1: 'u1'}
REPLICA_OF = {C_D0: 0, C_D1: 0, C_U0: 1, C_U1: 1}


def validate(D, M):
    assert D % 2 == 0 and D >= 4, (
        f"BitPipe needs even PP >= 4, got {D}. At PP=2 the ZB comm pass reads "
        f"stage0<->stage(p-1) as a ring wraparound and mis-assigns the send "
        f"direction (same constraint as chimera_schedule._validate).")
    assert M % D == 0, (
        f"BitPipe needs M % PP == 0 (basic unit = D microbatches, D/2 per "
        f"replica), got M={M}, PP={D}.")


def split(D, M):
    """(down_mbs, up_mbs): unit-contiguous, same convention as chimera."""
    n = D // 2
    down, up = [], []
    for k in range(M // D):
        down.extend(range(k * D, k * D + n))
        up.extend(range(k * D + n, (k + 1) * D))
    return down, up


def stage_of(D, r, chunk):
    """Global stage id (within its replica, 0..2D-1) of a local chunk."""
    return {C_D0: r, C_D1: 2 * D - 1 - r,
            C_U0: D - 1 - r, C_U1: D + r}[chunk]


def chunk_order(D, r):
    """Local chunks sorted by ascending global stage id.

    Generalises chimera_replica._chunk_order to 4 chunks. Rank r and its partner
    D-1-r hold the SAME four global stages, so this order yields the same stage
    sequence on both -- which is what makes the pair all-reduce line up. Getting
    it wrong adds stage r's gradient to stage (D-1-r)'s: shapes still match
    (uniform stages), so there is no crash, only corruption.
    """
    return sorted(range(4), key=lambda c: stage_of(D, r, c))


def device_of(D, replica, s):
    if replica == 0:
        return s if s < D else 2 * D - 1 - s
    return D - 1 - s if s < D else s - D


def wire_dir(chunk, fwd):
    """True -> low->high rank (send next / recv prev); False -> the other way.

    c0 (down, stages 0..D-1)  forward runs r -> r+1
    c1 (down, stages D..2D-1) forward runs r -> r-1
    c2 (up,   stages 0..D-1)  forward runs r -> r-1
    c3 (up,   stages D..2D-1) forward runs r -> r+1
    Backward reverses each. So the executor needs 8 direction-split PGs keyed by
    (chunk, fwd), the 4-group _zbv_dir_groups table one level up.
    """
    return (chunk in (C_D0, C_U1)) == fwd


def grid(D, M):
    """{device r: [(t, kind, chunk, global_mb, stage)]} sorted by t."""
    validate(D, M)
    n = D // 2
    down, up = split(D, M)
    cells = {r: [] for r in range(D)}
    for k in range(M // D):
        base = 4 * D * k
        for j in range(n):
            mb_d, mb_u = down[k * n + j], up[k * n + j]
            for s in range(2 * D):
                tf = base + s + 2 * j
                tb = base + (4 * D - 1 - s) + 2 * j
                rd, ru = device_of(D, 0, s), device_of(D, 1, s)
                cd = C_D0 if s < D else C_D1
                cu = C_U0 if s < D else C_U1
                cells[rd] += [(tf, 'F', cd, mb_d, s), (tb, 'B', cd, mb_d, s)]
                cells[ru] += [(tf, 'F', cu, mb_u, s), (tb, 'B', cu, mb_u, s)]
    for r in range(D):
        ts = [c[0] for c in cells[r]]
        dups = sorted({t for t in ts if ts.count(t) > 1})
        assert not dups, (
            f"BitPipe slot collision on device {r} (PP={D}, M={M}) at t={dups[:8]}. "
            f"The merge of the two pipelines is only conflict-free for even PP.")
        cells[r].sort()
    return cells


def check(D, M, verbose=True):
    g = grid(D, M)
    # ---- 1. node count: 4 chunks x M/2 microbatches x (F+B) ----
    for r in range(D):
        assert len(g[r]) == 4 * M, (r, len(g[r]), 4 * M)
    # ---- 2. chunk <-> stage consistency ----
    for r in range(D):
        for (_t, _k, c, _mb, s) in g[r]:
            assert stage_of(D, r, c) == s, (r, c, s)
    # ---- 3. every dependency edge lands strictly earlier ----
    tmap = {}
    for r, cells in g.items():
        for (t, k, c, mb, s) in cells:
            tmap[(REPLICA_OF[c], mb, s, k)] = t
    for (rep, mb, s, k), t in tmap.items():
        dep = ((rep, mb, s - 1, 'F') if s > 0 else None) if k == 'F' else (
            (rep, mb, s + 1, 'B') if s < 2 * D - 1 else (rep, mb, s, 'F'))
        if dep is not None:
            assert tmap[dep] < t, f"causality violated: {dep} !< {(rep,mb,s,k)}"
    # ---- 4. adjacency: the ZB comm pass only accepts +-1 peers (or ring) ----
    for rep in (0, 1):
        for s in range(2 * D - 1):
            a, b = device_of(D, rep, s), device_of(D, rep, s + 1)
            assert abs(a - b) <= 1, (rep, s, a, b)
            assert not (min(a, b) == 0 and max(a, b) == D - 1), (
                f"rep{rep} stage{s}->{s+1} spans rank0<->rank{D-1}: the ZB pass "
                f"would read that as a ring wraparound")
    # ---- 5. peak live chunk-activations ----
    peak = {}
    for r in range(D):
        live = pk = 0
        for (_t, k, _c, _mb, _s) in g[r]:
            live += 1 if k == 'F' else -1
            pk = max(pk, live)
        peak[r] = pk
    # ---- 6. span / bubbles ----
    span = max(c[0] for cells in g.values() for c in cells) + 1
    busy = 4 * M
    # ---- 7. p2p accounting ----
    cross = sum(1 for rep in (0, 1) for s in range(2 * D - 1)
                if device_of(D, rep, s) != device_of(D, rep, s + 1)) // 2
    if verbose:
        print(f"PP={D:2d} M={M:3d}  span={span:5d} busy={busy:5d} "
              f"bubbles={span-busy:2d}  peak={max(peak.values()):3d} chunks "
              f"(={max(peak.values())/2:.1f} Ma)  per-dev={list(peak.values())}  "
              f"p2p/mb={2*cross}")
    return span, busy, peak


def roles(D):
    print(f"\n=== roles, PP={D} ===")
    print("rank  chunk stage  pre(embed) post(loss)  local-copy   allreduce-order")
    for r in range(D):
        for c in range(4):
            s = stage_of(D, r, c)
            pre = (s == 0)
            post = (s == 2 * D - 1)
            lc = ''
            if s == D - 1:
                lc = f'-> c{C_D1 if c == C_D0 else C_U1} (V vertex, send)'
            if s == D:
                lc = f'<- c{C_D0 if c == C_D1 else C_U0} (V vertex, recv)'
            oc = chunk_order(D, r) if c == 0 else None
            print(f"{r:4d}  {CHUNK_NAME[c]:5s} {s:5d}  {str(pre):10s} {str(post):10s} "
                  f"{lc:28s} {oc if oc is not None else ''}")
        print(f"      partner rank (stage-replica all-reduce) = {D-1-r}")


def gantt(D, M, width=None):
    g = grid(D, M)
    sym = {(C_D0, 'F'): 'a', (C_D1, 'F'): 'A', (C_U0, 'F'): 'b', (C_U1, 'F'): 'B',
           (C_D0, 'B'): '1', (C_D1, 'B'): '2', (C_U0, 'B'): '3', (C_U1, 'B'): '4'}
    w = width or max(c[0] for cells in g.values() for c in cells) + 1
    out = []
    for r in range(D):
        row = ['.'] * w
        for (t, k, c, _mb, _s) in g[r]:
            if t < w:
                row[t] = sym[(c, k)]
        out.append(f"P{r} " + ''.join(row))
    return '\n'.join(out)


def order_str(D, M, r):
    return ' '.join(f"{k}{CHUNK_NAME[c]}.{mb}" for (_t, k, c, mb, _s) in grid(D, M)[r])


def main():
    print("=== invariants across (PP, M) ===")
    for D in (4, 6, 8, 10):
        for M in [D * k for k in (1, 2, 4, 8, 16)]:
            span, busy, peak = check(D, M)
            assert span - busy == D - \
                2, f"expected D-2 bubbles, got {span-busy}"
            assert max(peak.values()) == 2 * \
                D, f"expected 2D peak, got {max(peak.values())}"
    print("\nOK: bubbles == PP-2 (independent of M), peak == 2*PP chunks == PP*Ma")

    roles(4)

    print("\n=== PP=4, M=4 (one basic unit) ===")
    print(gantt(4, 4))
    print("\n=== PP=4, M=8 (two units; note zero intermediate bubbles) ===")
    print(gantt(4, 8))
    print("legend  forward: a=down-c0 A=down-c1 b=up-c0 B=up-c1")
    print("        backward: 1=down-c0 2=down-c1 3=up-c0 4=up-c1")

    print("\n=== per-rank execution order, PP=4 M=8 ===")
    for r in range(4):
        print(f"P{r}: {order_str(4, 8, r)}")

    print("\n=== negative controls (must all raise) ===")
    for D, M, why in ((5, 20, 'odd PP'), (2, 8, 'PP=2'), (4, 6, 'M % PP != 0')):
        try:
            grid(D, M)
        except AssertionError as e:
            print(f"  PP={D} M={M} ({why}): raised OK")
        else:
            print(f"  PP={D} M={M} ({why}): DID NOT RAISE  <-- BUG")
            sys.exit(1)
    print("\nall checks passed")


if __name__ == '__main__':
    main()
