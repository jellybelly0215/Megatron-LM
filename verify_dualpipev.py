#!/usr/bin/env python3
"""Structural verification for the DualPipeV schedule generator.

    python3 verify_dualpipev.py                  # positive suite
    python3 verify_dualpipev.py --negative       # + perturb each of the 8 steps
    python3 verify_dualpipev.py --dump 4 8       # per-device order for eyeballing

NO torch, NO megatron. It imports dualpipev_action_order() -- the SAME function
the executor's schedule is built from -- and nothing else. It deliberately does
NOT contain its own copy of the eight-phase machine: a verifier holding a second
copy of the schedule is the zb_h2 / zb_h2_exec failure mode, where the check
passes because it is checking something the executor never runs.

WHY THIS FILE EXISTS AT ALL. DualPipeV has no paper; the reference implementation
(deepseek-ai/DualPipe, dualpipe/dualpipev.py) is the only definition, so
transcription IS the implementation and diffing against the reference proves
nothing about the transcription. These invariants are the substitute: they are
derived from the LAYOUT (a 2p-stage V on p devices), not from the reference, so
they can catch a transcription error the reference comparison cannot.

WHAT IS *NOT* CHECKED HERE, and must not be assumed from a PASS:
  - numerical correctness of gradients. That is the wgrad comparison against
    ZB-V at --rtol 0 (bit-identical; DualPipeV is a single replica so fp32
    reassociation cannot occur). This file cannot see it.
  - rendezvous deadlock freedom. The dependency graph here treats communication
    as instantaneous. validate_communication() inside run_schedule_passes models
    the fused comm groups; even that does not model NCCL eager-buffer
    thresholds, which is what actually deadlocked ZB-H2. A hardware smoke test
    is still required.
  - anything about the executor. A correct schedule fed to a wrong executor is
    still wrong.
"""
import argparse
import itertools
import sys

import dualpipev_schedule as DP
from dualpipev_schedule import (
    C_DOWN,
    C_UP,
    deferred_backwards,
    dualpipev_action_order,
    dualpipev_step_counts,
    stage_of,
)

# ---------------------------------------------------------------------------
# geometry helpers -- derived from the LAYOUT, independent of the generator
# ---------------------------------------------------------------------------


def device_of(p, stage):
    """Inverse of stage_of: which (device, chunk) owns this global stage."""
    assert 0 <= stage < 2 * p, stage
    return (stage, C_DOWN) if stage < p else (2 * p - 1 - stage, C_UP)


def edges(p, m):
    """The full dependency graph, built from the V layout only.

    Yields (src, dst) with node = (kind, device, chunk, microbatch).
      F(s)      <- F(s-1)                 for s > 0
      B(s)      <- B(s+1)                 for s < 2p-1
      B(2p-1)   <- F(2p-1)                the loss turn, same device
      W(c, mb)  <- B(c, mb)               same device
    """
    for mb in range(m):
        for s in range(2 * p):
            r, c = device_of(p, s)
            if s > 0:
                pr, pc = device_of(p, s - 1)
                yield ("F", pr, pc, mb), ("F", r, c, mb)
            if s < 2 * p - 1:
                nr, nc = device_of(p, s + 1)
                yield ("B", nr, nc, mb), ("B", r, c, mb)
            else:
                yield ("F", r, c, mb), ("B", r, c, mb)
            yield ("B", r, c, mb), ("W", r, c, mb)


def positions(order):
    """{(kind, device, chunk, mb): index within that device's list}."""
    pos = {}
    for r, acts in order.items():
        for i, (kind, c, mb, _d) in enumerate(acts):
            key = (kind, r, c, mb)
            assert key not in pos, f"duplicate node {key}"
            pos[key] = i
    return pos


def weighted_asap(p, m, order, cf=1.0, cb=1.0, cw=1.0, fuse=False):
    """In-order-per-device ASAP simulation over the true dependency graph.

    fuse=True merges each non-deferred B with its immediately following W into a
    single node of duration cb+cw -- what add_time charges for FuncType.BW. Total
    work per device is then identical in both modes, so a span difference between
    them is real and not a cost-model artefact.

    Returns (span, {device: idle}) or None if the order cannot be executed.
    """
    seq = {}
    for r, acts in order.items():
        out, i = [], 0
        while i < len(acts):
            kind, c, mb, deferred = acts[i]
            if fuse and kind == "B" and not deferred:
                assert acts[i + 1] == ("W", c, mb, False)
                out.append(("B", c, mb, cb + cw))
                out.append(("W", c, mb, 0.0))     # zero-cost placeholder: the
                i += 2                            # dependency still exists
            else:
                out.append((kind, c, mb, {"F": cf, "B": cb, "W": cw}[kind]))
                i += 1
        seq[r] = out

    preds = {}
    for src, dst in edges(p, m):
        preds.setdefault(dst, []).append(src)

    ptr = {r: 0 for r in range(p)}
    avail = {r: 0.0 for r in range(p)}
    busy = {r: 0.0 for r in range(p)}
    fin = {}
    total = sum(len(v) for v in seq.values())
    guard = 0
    while len(fin) < total:
        guard += 1
        if guard > total + 8:
            return None                            # deadlock
        moved = False
        for r in range(p):
            while ptr[r] < len(seq[r]):
                kind, c, mb, dur = seq[r][ptr[r]]
                key = (kind, r, c, mb)
                dep = preds.get(key, [])
                if not all(k in fin for k in dep):
                    break
                t0 = max([avail[r]] + [fin[k] for k in dep])
                fin[key] = t0 + dur
                avail[r] = t0 + dur
                busy[r] += dur
                ptr[r] += 1
                moved = True
        if not moved and len(fin) < total:
            return None
    span = max(avail.values())
    return span, {r: round(span - busy[r], 6) for r in range(p)}


def peak_mem(p, m, order, release_at):
    """Peak live chunk-activations per device.

    release_at='W' is the framework's model -- GraphConfig for the V-shape family
    is mem_f=+1, mem_b=0, mem_w=-1, because the wgrad GEMM still needs the
    forward input, so the activation is not freeable until W runs.
    release_at='B' is the naive count. Both are reported because they disagree
    for deferred backwards, and the README's "PP+1" figure has to be matched
    against a stated convention before it means anything.
    """
    out = {}
    for r, acts in order.items():
        live = pk = 0
        for kind, _c, _mb, _d in acts:
            if kind == "F":
                live += 1
                pk = max(pk, live)
            elif kind == release_at:
                live -= 1
        assert live == 0, f"device {r}: {live} activations leaked ({release_at})"
        out[r] = pk
    return out


# ---------------------------------------------------------------------------
# checks. each: (p, m, order) -> list of failure strings (empty == pass)
# ---------------------------------------------------------------------------


def chk_action_total(p, m, order):
    """Total actions per device == 6m: 2 chunks x {F, B, W} x m.

    This is the cheapest test that the eight step counts sum correctly. It is not
    implied by the per-chunk counts inside the generator's own _selfcheck,
    because a compensating pair of errors (Step 3 short, Step 5 long) preserves
    the per-chunk totals while moving work between phases.
    """
    bad = []
    for r, acts in order.items():
        if len(acts) != 6 * m:
            bad.append(f"device {r}: {len(acts)} actions, expected {6*m}")
    return bad


def chk_deferred_w(p, m, order):
    """Deferred wgrad count == 2p - r - 1: 2(p-r-1) from Steps 3/7, r+1 from 8."""
    bad = []
    for r, acts in order.items():
        n = sum(1 for a in acts if a[0] == "W" and a[3])
        exp = 2 * p - r - 1
        if n != exp:
            bad.append(f"device {r}: {n} deferred W, expected {exp}")
    return bad


def chk_step_counts(p, m, order):
    """The eight counts must be non-negative and reproduce 6m actions.

    dualpipev_step_counts is the table a reader diffs against dualpipev.py, so
    keep it honest: F emissions = step_1 + step_2 (F0) ... etc. Only the totals
    are asserted, because the per-phase split is what the table itself states.
    """
    bad = []
    for r in range(p):
        c = dualpipev_step_counts(p, r, m)
        for k, v in c.items():
            if v < 0:
                bad.append(f"device {r}: {k} = {v} < 0")
        # F0 emissions: step_1 + step_2 + step_4 ;  F1: step_2 + step_3 + step_4 + step_5
        f0 = c["step_1"] + c["step_2"] + c["step_4"]
        f1 = c["step_2"] + c["step_3"] + c["step_4"] + c["step_5"]
        if f0 != m:
            bad.append(
                f"device {r}: step table gives {f0} chunk0 F, expected {m}")
        if f1 != m:
            bad.append(
                f"device {r}: step table gives {f1} chunk1 F, expected {m}")
        # deferred W: step_3 + step_7 + step_8 pops
        w = c["step_3"] + c["step_7"] + c["step_8"]
        if w != 2 * p - r - 1:
            bad.append(f"device {r}: step table gives {w} W pops, "
                       f"expected {2*p-r-1}")
    return bad


def chk_causality(p, m, order):
    """Every dependency edge must point strictly backwards in the emitted order.

    Cross-device edges are checked by the ASAP simulation (chk_deadlock); this
    one catches SAME-device violations, e.g. a W emitted before its B, which the
    simulation would silently fix by stalling instead of flagging.
    """
    pos = positions(order)
    bad = []
    for src, dst in edges(p, m):
        if src[1] != dst[1]:
            continue                               # cross-device: see chk_deadlock
        if src not in pos or dst not in pos:
            bad.append(f"missing node for edge {src} -> {dst}")
            continue
        if pos[src] >= pos[dst]:
            bad.append(f"same-device edge out of order: {src} -> {dst}")
    return bad[:8]


def chk_adjacency(p, m, order):
    """Every cross-device hop is +-1 device, and never device 0 <-> device p-1.

    The second half is the constraint that forced PP>=4 on chimera and bitpipe:
    add_send_recv_peer_stage cannot tell a ring wraparound from a neighbour hop,
    so a 0 <-> p-1 edge silently gets the wrong send direction.
    """
    bad = []
    seen = set()
    for src, dst in edges(p, m):
        a, b = src[1], dst[1]
        if a == b:
            continue
        if abs(a - b) != 1:
            key = (a, b)
            if key not in seen:
                seen.add(key)
                bad.append(
                    f"non-adjacent hop device {a} -> {b} ({src}->{dst})")
        if {a, b} == {0, p - 1} and p > 2:
            bad.append(f"ring-wraparound hop device {a} <-> {b}")
    return bad[:8]


def chk_v_vertex(p, m, order):
    """Exactly one device carries local (same-device) stage hops, and it is p-1.

    A local hop is an edge between stage p-1 and stage p. Per microbatch there
    must be exactly two: F(p-1)->F(p) and B(p)->B(p-1). Everything else on a
    device is a loss turn (stage 2p-1) or a W edge, which this excludes by
    construction.
    """
    bad = []
    locals_by_dev = {r: 0 for r in range(p)}
    for mb in range(m):
        for s in (p - 1,):
            r0, c0 = device_of(p, s)
            r1, c1 = device_of(p, s + 1)
            if r0 != r1:
                bad.append(f"V vertex split across devices {r0} and {r1}")
            else:
                locals_by_dev[r0] += 2             # forward hop + backward hop
    hosts = [r for r, n in locals_by_dev.items() if n]
    if hosts != [p - 1]:
        bad.append(f"V vertex on device(s) {hosts}, expected [{p-1}]")
    elif locals_by_dev[p - 1] != 2 * m:
        bad.append(f"device {p-1}: {locals_by_dev[p-1]} local hops, "
                   f"expected {2*m}")
    return bad


def chk_deadlock(p, m, order):
    """The emitted order must be executable: in-order per device, ASAP starts."""
    for fuse in (False, True):
        if weighted_asap(p, m, order, fuse=fuse) is None:
            return [f"deadlock / unexecutable order (fuse={fuse})"]
    return []


def chk_p2p_count(p, m, order):
    """Cross-device messages per microbatch == 4(p-1).

    2p-1 forward hops of which exactly one is local, times 2 for backward.
    Must equal the ZB-V family (same layout) and 2x 1F1B. A mismatch means the
    layout, not the order, is wrong -- which would invalidate reusing the four
    direction-split PGs and the seven placement switches.
    """
    n = sum(1 for src, dst in edges(p, m)
            if src[1] != dst[1] and src[0] != "B" or
            (src[1] != dst[1] and src[0] == "B"))
    # recount plainly: any edge whose endpoints live on different devices
    n = sum(1 for src, dst in edges(p, m) if src[1] != dst[1])
    exp = 4 * (p - 1) * m
    return [] if n == exp else [
        f"{n} cross-device edges, expected {exp} (= 4(p-1)*m)"]


def chk_blog_table1(p, m, order):
    """Blog Table 1 (Sea AI Lab, 27 Feb 2025), the primary source. D = devices.

        bubble ((D-1)/2)(F&B + B - 3W) | parameter 1x | activation +1/2 | PP comm 2x

    ASSERTED, unlike before: the blog is independent of the reference code, so
    these are the second witness the PROVENANCE block calls for. Three of the
    four columns are checked here; parameter (1x) is a property of the layout,
    not of the order, and is checked by verify_dualpipev_layout instead.

    The bubble column is asserted ONLY at the ZB literature's canonical cost
    ratio F : B_dgrad : W = 1 : 1 : 1 (so B_full = 2F, W = F), with the
    no-overlap substitution F&B := F + B_full. Away from that ratio the closed
    form and the ASAP measurement diverge because the critical path recomposes;
    see the cost sweep in dualpipev_schedule.py. Asserting it elsewhere would
    encode a model as a fact.
    """
    bad = []
    res = weighted_asap(p, m, order, 1.0, 1.0, 1.0)
    if res is None:
        return ["unexecutable at the canonical cost ratio"]
    _span, idle = res
    got = sorted(set(idle.values()))
    want = ((p - 1) / 2) * (3 + 2 - 3)          # = p - 1
    if got != [want]:
        bad.append(f"bubble: idle {got}, blog Table 1 gives {want} "
                   f"(= ((D-1)/2)(F&B+B-3W) at F=1,B_full=2,W=1). Note the "
                   f"DualPipe README's DualPipeV row gives {2*want}, which is "
                   f"2x and does not match the blog.")

    # activation: blog says "+1/2" over 1F1B, in units of ONE FULL 1F1B stage's
    # activation for one microbatch. Our chunks are half-stages, so peak/2.
    pk = sorted(set(peak_mem(p, m, order, "W").values()))
    if len(pk) != 1:
        bad.append(f"activation not uniform: {pk}")
    else:
        full_units = pk[0] / 2.0
        if abs(full_units - (p + 0.5)) > 1e-9:
            bad.append(f"activation: {pk[0]} half-stage chunks = {full_units} "
                       f"full-stage units, blog Table 1 gives D + 1/2 = {p+0.5}")

    # PP communication: blog says 2x. 1F1B is 2(p-1) messages per microbatch.
    n = sum(1 for src, dst in edges(p, m) if src[1] != dst[1])
    if n != 2 * (2 * (p - 1) * m):
        bad.append(f"PP comm: {n} messages, blog Table 1 gives 2x 1F1B "
                   f"= {2*(2*(p-1)*m)}")
    return bad


def chk_defer_pattern(p, m, order):
    """WHICH backwards defer their wgrad, against the closed form.

    The only check in this suite that is not count-based, and therefore the only
    one that can see a Step 6 zb-boundary error: such an error preserves every
    F/B/W total and every per-chunk ordering, so it does not crash and does not
    change the gradient -- it moves wgrad GEMMs and shifts median_ms. Run
    --negative to confirm this check, and only this check, catches it.
    """
    bad = []
    for r in range(p):
        got = {(c, mb) for k, c, mb, d in order[r] if k == "B" and d}
        exp = deferred_backwards(p, m, r)
        if got != exp:
            miss = sorted(exp - got)[:4]
            extra = sorted(got - exp)[:4]
            bad.append(f"device {r}: deferred set differs "
                       f"(missing {miss}, unexpected {extra})")
    return bad


def chk_fuse_equivalence(p, m, order):
    """all-split (B + immediate W) must be timeline-identical to fused BW.

    This is the DEVIATIONS-2 claim in dualpipev_schedule.py, made permanent.
    Two cost vectors, because equality under F=B=W=1 alone could be an accident
    of the uniform weights.
    """
    bad = []
    for cf, cb, cw in ((1.0, 1.0, 1.0), (1.0, 1.5, 0.5)):
        a = weighted_asap(p, m, order, cf, cb, cw, fuse=True)
        b = weighted_asap(p, m, order, cf, cb, cw, fuse=False)
        if a is None or b is None:
            bad.append(f"cost=({cf},{cb},{cw}): unexecutable")
        elif a != b:
            bad.append(f"cost=({cf},{cb},{cw}): fused {a} != all-split {b}")
    return bad


# --- invariants that need several m per p; run by the driver, not per-cell ---


def inv_peak(p, results):
    """peak must be uniform across devices and independent of m."""
    bad = []
    for release in ("B", "W"):
        vals = {m: set(r[f"peak_{release}"].values())
                for m, r in results.items()}
        for m, v in vals.items():
            if len(v) != 1:
                bad.append(
                    f"release@{release}: peak not uniform at m={m}: {v}")
        allv = set().union(*vals.values())
        if len(allv) != 1:
            bad.append(f"release@{release}: peak depends on m: "
                       f"{ {m: sorted(v) for m, v in vals.items()} }")
    return bad


def inv_idle(p, results):
    """idle must be uniform across devices and independent of m."""
    bad = []
    vals = {m: set(r["idle"].values()) for m, r in results.items()}
    for m, v in vals.items():
        if len(v) != 1:
            bad.append(f"idle not uniform at m={m}: {sorted(v)}")
    allv = set().union(*vals.values())
    if len(allv) != 1:
        bad.append(
            f"idle depends on m: { {m: sorted(v) for m, v in vals.items()} }")
    return bad


CHECKS = [
    ("action_total", chk_action_total),
    ("step_counts", chk_step_counts),
    ("deferred_w", chk_deferred_w),
    ("causality", chk_causality),
    ("adjacency", chk_adjacency),
    ("v_vertex", chk_v_vertex),
    ("deadlock", chk_deadlock),
    ("p2p_count", chk_p2p_count),
    ("defer_pattern", chk_defer_pattern),
    ("blog_table1", chk_blog_table1),
    ("fuse_equiv", chk_fuse_equivalence),
]

INVARIANTS = [("peak_invariance", inv_peak), ("idle_invariance", inv_idle)]


# ---------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------


def run_cell(p, m, deltas=None, selfcheck=True, parity_flip=False):
    """Returns (failures, metrics). Generator exceptions count as failures.

    selfcheck=False disables the generator's OWN _selfcheck so that the negative
    controls test THIS suite instead of it. Without that split, every
    perturbation is caught by _selfcheck and the verifier's checks are never
    exercised at all -- a suite that has never fired is a suite of unknown
    sensitivity.
    """
    prev_sc, prev_pf = DP._SELFCHECK, DP._STEP6_PARITY_FLIP
    DP._SELFCHECK, DP._STEP6_PARITY_FLIP = selfcheck, parity_flip
    try:
        return _run_cell_inner(p, m, deltas)
    finally:
        DP._SELFCHECK, DP._STEP6_PARITY_FLIP = prev_sc, prev_pf


def _run_cell_inner(p, m, deltas=None):
    try:
        order = dualpipev_action_order(p, m, deltas)
    except AssertionError as e:
        # With _SELFCHECK off this can only be one of the generator's ALWAYS-ON
        # integrity asserts (Wpop underflow, leftover wq, step_4 >= 1). Those are
        # not checks that might miss something -- they make the malformed
        # schedule unconstructible, which is strictly stronger. Keep the two
        # sources distinguishable in the report.
        src = "gen_assert" if not DP._SELFCHECK else "gen_or_selfcheck"
        return [f"{src}: {str(e).splitlines()[0]}"], None
    fails = []
    for name, fn in CHECKS:
        try:
            for msg in fn(p, m, order):
                fails.append(f"{name}: {msg}")
        except AssertionError as e:
            fails.append(f"{name}: raised {str(e).splitlines()[0]}")
    # Metrics must not be able to raise out of here: on a perturbed order they
    # legitimately will (peak_mem asserts activations balance), and an escaped
    # AssertionError would abort the whole negative sweep instead of being
    # recorded as one more catch.
    try:
        span, idle = weighted_asap(p, m, order) or (float("nan"), {})
        metrics = dict(span=span, idle=idle,
                       peak_B=peak_mem(p, m, order, "B"),
                       peak_W=peak_mem(p, m, order, "W"))
    except AssertionError as e:
        fails.append(f"metrics: raised {str(e).splitlines()[0]}")
        metrics = None
    return fails, metrics


def positive(pps, mults):
    print("=" * 78)
    print("POSITIVE SUITE")
    print("=" * 78)
    total_fail = 0
    for p in pps:
        results = {}
        print(f"\n--- PP={p} devices, {2*p} stages ---")
        print(f"{'M':>5} {'span':>8} {'idle':>8} {'peak@B':>7} {'peak@W':>7}  "
              f"checks")
        for mult in mults:
            m = p * mult
            fails, met = run_cell(p, m)
            total_fail += len(fails)
            if met is None:
                print(f"{m:>5} {'-':>8} {'-':>8} {'-':>7} {'-':>7}  ABORT")
                for f in fails:
                    print(f"        {f}")
                continue
            results[m] = met
            pk_b = sorted(set(met["peak_B"].values()))
            pk_w = sorted(set(met["peak_W"].values()))
            idl = sorted(set(met["idle"].values()))
            print(f"{m:>5} {met['span']:>8.1f} "
                  f"{str(idl if len(idl) > 1 else idl[0]):>8} "
                  f"{str(pk_b if len(pk_b) > 1 else pk_b[0]):>7} "
                  f"{str(pk_w if len(pk_w) > 1 else pk_w[0]):>7}  "
                  f"{'ok' if not fails else 'FAIL'}")
            for f in fails:
                print(f"        {f}")
        for name, fn in INVARIANTS:
            bad = fn(p, results)
            total_fail += len(bad)
            print(f"      {name}: {'ok' if not bad else 'FAIL'}")
            for b in bad:
                print(f"        {b}")
        # expected closed forms, printed so a reader can check them by eye
        print(f"      expected: idle = p-1 = {p-1}   "
              f"peak@B = 2p+1 = {2*p+1}   "
              f"cross p2p/mb = 4(p-1) = {4*(p-1)}   "
              f"deferred W = 2p-r-1 = {[2*p-r-1 for r in range(p)]}")
    return total_fail


def blog_vs_readme(pps, mults):
    """Record the resolved bubble question and show WHERE the closed form stops.

    Printed, not asserted, because the point is the boundary of validity. The
    single valid point (canonical cost ratio) IS asserted, in chk_blog_table1.
    """
    print()
    print("=" * 78)
    print("BUBBLE: blog vs DualPipe README vs measurement  (RESOLVED)")
    print("=" * 78)
    print("  blog   (primary):  ((D-1)/2)(F&B + B - 3W),  D = devices  -> (p-1)")
    print("  README (DualPipeV row): (PP/2-1)(...), PP = stages = 2p   -> 2(p-1)")
    print("  The two tables agree on the DualPipe row, so the F&B convention is")
    print("  shared and the DualPipeV row is 2x. Measurement below picks a side.")
    print(f"  {'p':>3} {'blog':>7} {'README':>8} {'measured':>10}")
    for p in pps:
        _f, met = run_cell(p, 2 * p)
        if met is None:
            continue
        meas = sorted(set(met["idle"].values()))[0]
        print(f"  {p:>3} {p-1:>7} {2*(p-1):>8} {meas:>10}  "
              f"-> {'blog' if abs(meas-(p-1)) < 1e-9 else 'NEITHER'}")
    print()
    print("  ... but only at F : B_dgrad : W = 1 : 1 : 1. Cost sweep:")
    print(f"  {'(cf,cb,cw)':>16} {'p':>3} {'blog form':>10} {'measured':>9}")
    for cf, cb, cw in ((1, 1, 1), (1, 2, 1), (1, 1.5, 0.5), (1, 3, 1)):
        for p in pps:
            m = 4 * p
            order = dualpipev_action_order(p, m)
            res = weighted_asap(p, m, order, cf, cb, cw)
            if res is None:
                continue
            meas = sorted(set(res[1].values()))
            form = ((p - 1) / 2) * (cf + 2 * cb - cw)
            flag = "" if (len(meas) == 1 and abs(
                meas[0] - form) < 1e-9) else "  <- diverges"
            print(f"  {str((cf,cb,cw)):>16} {p:>3} {form:>10.2f} "
                  f"{meas[0]:>9.2f}{flag}")
    print("  The slope in cb depends on cw, so the ASAP critical path recomposes")
    print("  with the cost ratio. The closed form is a statement at the canonical")
    print("  ratio, not an identity: on this box B_full/F is measured, so quote")
    print("  the ASAP idle with its cost model stated, never the formula.")


def negative(pps, mults):
    """Perturb one step count at a time; every perturbation must be caught."""
    print()
    print("=" * 78)
    print("NEGATIVE CONTROLS")
    print("=" * 78)
    print("Column 1: does the generator refuse the perturbation with _selfcheck ON.")
    print("Column 2: what catches it with _selfcheck OFF -- either the generator's")
    print("          always-on integrity asserts (the perturbation cannot be built")
    print("          at all, which is stronger than being detected), or the named")
    print("          checks of THIS file, or nothing.")
    print("Without the split, every row reads 'caught by _selfcheck' and this")
    print("suite's own sensitivity is never measured.")
    print()
    uncaught = []
    for p in pps:
        m = p * max(mults)
        print(f"--- PP={p}, M={m} ---")
        print(f"  {'perturbation':>18}  {'_selfcheck':<12} {'verifier alone':<34}")
        cases = [({s: d}, False, f"{s}{d:+d}")
                 for s, d in itertools.product(
                     [f"step_{i}" for i in range(1, 9)], (-1, +1))]
        # Count-preserving perturbation: moves the Step 6 zb boundary only.
        cases.append((None, True, "step6_parity_flip"))
        for deltas, flip, tag in cases:
            with_sc, _ = run_cell(
                p, m, deltas, selfcheck=True, parity_flip=flip)
            no_sc, _ = run_cell(
                p, m, deltas, selfcheck=False, parity_flip=flip)
            sc_hit = any(f.startswith("gen_or_selfcheck") for f in with_sc)
            gen_hit = any(f.startswith("gen_assert") for f in no_sc)
            v_hits = [f.split(":", 1)[0] for f in no_sc
                      if not f.startswith(("gen_assert", "gen_or_selfcheck"))]
            if gen_hit:
                v_txt = "unconstructible (gen_assert)"
            elif v_hits:
                v_txt = ", ".join(sorted(set(v_hits)))
            else:
                v_txt = "*** UNCAUGHT ***"
            print(f"  {tag:>18}  {'caught' if sc_hit else '-':<12} {v_txt:<44}")
            if not with_sc and not no_sc:
                uncaught.append((p, m, tag))

        # Wiring test for chk_defer_pattern. Every perturbation that actually
        # changes WHICH backwards defer also unbalances the W FIFO, so the
        # generator refuses to build it and chk_defer_pattern never gets to fire.
        # A check that has never fired has unknown sensitivity, so flip the
        # verifier's OWN oracle against a correct schedule and confirm it does.
        import dualpipev_schedule as _dp
        real = _dp.deferred_backwards
        globals()["deferred_backwards"] = (
            lambda pp, mm, rr: real(pp, mm, rr) ^ {(C_UP, 0)})
        try:
            fails, _ = run_cell(p, m, selfcheck=False)
            hit = [f for f in fails if f.startswith("defer_pattern")]
            print(f"  {'[oracle flip]':>18}  {'n/a':<12} "
                  f"{('defer_pattern fires' if hit else '*** CHECK IS DEAD ***'):<44}")
            if not hit:
                uncaught.append((p, m, "defer_pattern check is dead"))
        finally:
            globals()["deferred_backwards"] = real
        print()
    return uncaught


def dump(p, m):
    order = dualpipev_action_order(p, m)
    print(f"--- DualPipeV order, PP={p}, M={m}  (chunk0=down, chunk1=up, "
          f"* = deferred wgrad) ---")
    for r in range(p):
        print(f"  stages on device {r}: chunk0 -> {stage_of(p, r, C_DOWN)}, "
              f"chunk1 -> {stage_of(p, r, C_UP)}")
    print()
    for r in range(p):
        s = " ".join(f"{k}{c}:{mb}{'*' if k == 'W' and d else ''}"
                     for k, c, mb, d in order[r])
        print(f"device{r}: {s}")
    print()
    for r in range(p):
        print(f"device{r} step counts: {dualpipev_step_counts(p, r, m)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--m-mult", type=int, nargs="+", default=[2, 3, 4, 8],
                    help="M = PP * mult; the reference requires M >= 2*PP")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--dump", type=int, nargs=2, metavar=("PP", "M"))
    a = ap.parse_args()

    if a.dump:
        dump(*a.dump)
        return 0

    assert min(a.m_mult) >= 2, "M >= 2*PP is a hard constraint of the schedule"
    nfail = positive(a.pp, a.m_mult)
    blog_vs_readme(a.pp, a.m_mult)
    unc = negative(a.pp, a.m_mult) if a.negative else []

    print("=" * 78)
    print(f"positive failures: {nfail}")
    if a.negative:
        print(f"uncaught perturbations: {len(unc)}"
              + (f" -> {unc}" if unc else ""))
    ok = nfail == 0 and not unc
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
