#!/usr/bin/env python3
"""Model-placement verification for Hanayo. Closes the one column of the
Sea AI Lab blog's Table 1 that verify_hanayo.py cannot see: **parameter 1x**.

    python3 verify_hanayo_layout.py --dry              # expectations only, no megatron
    python3 verify_hanayo_layout.py                    # real: calls megatron
    python3 verify_hanayo_layout.py --negative         # is the patch even applied?

WHY A SECOND VERIFIER. verify_hanayo.py checks the ORDER; it has no idea which
layers live where. The order can be perfect while the model is half the size it
should be, or while two chunks overlap instead of tiling -- and neither crashes.
That was the most expensive class of defect in the BitPipe work (the "2x trap"),
and it is invisible to every schedule-level check, to the loss curve, and to
grad-norm.

THE CLAIM BEING TESTED, and it is a strong one:

    Hanayo's layout is BYTE-IDENTICAL to ZB-V's.

Both are one model replica in a 2p-stage V with chunk0 -> stage r and
chunk1 -> stage 2p-1-r, chunk = L/(2p) layers. If that holds, then all seven
model-placement switches need no Hanayo-specific code -- only the label added
to the existing V-shape conditions -- and forward_backward_hanayo's reuse of
_zbv_dir_groups, logical_position._zbv_first/_zbv_last and the V-vertex buffers
is justified. If it does NOT hold, that reuse is unsound and this file is where
we find out, before a 80-cell sweep is spent.

Concretely, in the shipped tree only ONE of the two functions needs an edit:
  transformer_block.get_num_layers_to_build   -> NO EDIT. vp_size == 2 and
      num_layers_per_pipeline_rank % 2 == 0, so the generic `else` branch already
      yields L/(p*vp) = L/(2p). The chimera branch (L/p) and the bitpipe branch
      (L/(2p) but with 4 chunks) must NOT be reached.
  transformer_layer.get_transformer_layer_offset -> add 'hanayo' to the
      ('zb_v', 'v_min', 'v_half') tuple. Without it the generic `else` gives the
      INTERLEAVED STAIRCASE offset, which tiles the layers legally and is
      therefore silent. See --negative for the discriminator.

WHAT THIS FILE STILL CANNOT SEE: whether the weights are correct, only where they
are. Numerical correctness is the wgrad comparison against ZB-V at --rtol 0,
which for Hanayo must be BIT-IDENTICAL (single replica, no cross-device
re-summation of a stage gradient, and per-chunk wgrad accumulation in ascending
microbatch order -- asserted in hanayo_schedule._selfcheck).
"""
import argparse
import os
import sys

# ---------------------------------------------------------------------------
# expectations -- pure python, derived from the layout, no megatron
# ---------------------------------------------------------------------------

# (layers per chunk as a function of (L, p, vp), stage_of(p, r, chunk), n_chunks)


def vp_candidates(L, p):
    """Same rule sweep_pp.py uses: vp in 2..L/p with L % (p*vp) == 0."""
    return [vp for vp in range(2, L // p + 1) if L % (p * vp) == 0]


# Each policy declares the vp values it can legally run at, as a FUNCTION of
# (L, p). This was a dict in the DualPipeV version, and that was a defect waiting
# to happen: Hanayo's vp = 2W is a SWEPT axis, so a fixed table would query W=3 at
# vp=2, the tree's assert would fire, and the check would be recorded as
# "(skipped)" -- an unrun check counted as a pass. That exact hole let bitpipe's
# regression go unexercised in the DualPipeV run.
LAYOUTS = {
    # one replica, 2pW stages stacked as W V's, 2W chunks
    "hanayo": dict(
        coverage=1,
        vps=lambda L, p: [vp for vp in vp_candidates(L, p) if vp % 2 == 0],
        lpc=lambda L, p, vp: L // (p * vp),
        stage=lambda p, vp, r, c: c * p + (r if c % 2 == 0 else p - 1 - r),
    ),
    # one replica, 2p stages in a single V -- Hanayo at W=1, and the reference
    # every layout row is diffed against
    "zb_v": dict(
        coverage=1, vps=lambda L, p: [2],
        lpc=lambda L, p, vp: L // (p * 2),
        stage=lambda p, vp, r, c: c * p + (r if c % 2 == 0 else p - 1 - r),
    ),
    "dualpipev": dict(
        coverage=1, vps=lambda L, p: [2],
        lpc=lambda L, p, vp: L // (p * 2),
        stage=lambda p, vp, r, c: c * p + (r if c % 2 == 0 else p - 1 - r),
    ),
    # two replicas, p straight stages each -> every global layer covered TWICE
    "chimera": dict(
        coverage=2, vps=lambda L, p: [2],
        lpc=lambda L, p, vp: L // p,
        stage=lambda p, vp, r, c: r if c == 0 else p - 1 - r,
    ),
    # two replicas, 2p stages in a V each -> 4 chunks, coverage 2
    "bitpipe": dict(
        coverage=2, vps=lambda L, p: [4],
        lpc=lambda L, p, vp: L // (2 * p),
        stage=lambda p, vp, r, c: {0: r, 1: 2 * p - 1 - r,
                                   2: p - 1 - r, 3: p + r}[c],
    ),
    # one replica, p*vp stages, CYCLIC. Not expressible as stage*lpc, so it keeps
    # its own offset rule -- see expected().
    "interleaved_1f1b": dict(
        coverage=1, vps=vp_candidates,
        lpc=lambda L, p, vp: L // (p * vp),
        stage=None,
    ),
}


def vps_of(sched, L, p):
    return LAYOUTS[sched]["vps"](L, p)


# Module paths are printed once per run. Declared HERE and not inside actual():
# an earlier revision replaced the whole LAYOUTS..expected() region and took this
# line with it, leaving `global _PATHS_SHOWN` referring to nothing. Every layout
# query then died with NameError and was reported as "hanayo layout raised" --
# a defect in this file dressed up as a defect in the tree, which is the §3.2
# mislabelling trap again.
_PATHS_SHOWN = False


def expected(sched, L, p, vp):
    """{(rank, chunk): (n_layers, offset)} the tree SHOULD produce."""
    spec = LAYOUTS[sched]
    lpc = spec["lpc"](L, p, vp)
    n_chunks = vp
    out = {}
    for r in range(p):
        for c in range(n_chunks):
            if spec["stage"] is None:                 # cyclic
                off = c * (L // vp) + r * lpc
            else:
                off = spec["stage"](p, vp, r, c) * lpc
            out[(r, c)] = (lpc, off)
    return out


def coverage(layout, L):
    """How many times each global layer index is claimed."""
    cnt = {i: 0 for i in range(L)}
    for (_r, _c), (n, off) in layout.items():
        for i in range(off, off + n):
            assert i in cnt, f"layer {i} out of range 0..{L-1} (offset {off}, n {n})"
            cnt[i] += 1
    return cnt


def check_expectations(L, p, verbose=True):
    """Everything this file asserts about Hanayo, checkable with no megatron.

    Runs over EVERY valid vp = 2W, not a fixed one. W is a swept axis, so a
    single-vp check would leave W>1 untested while looking like a pass.
    """
    fails = []
    for vp in vps_of("hanayo", L, p):
        W = vp // 2
        hy = expected("hanayo", L, p, vp)
        lpc = L // (p * vp)
        S = 2 * p * W
        st = LAYOUTS["hanayo"]["stage"]

        # (1) W == 1 must be byte-identical to ZB-V -- the claim that lets the
        #     executor reuse vp_first / vp_last semantics and lets
        #     logical_position alias _zbv_first / _zbv_last.
        if W == 1:
            zbv = expected("zb_v", L, p, 2)
            if hy != zbv:
                diff = {k: (hy[k], zbv[k]) for k in hy if hy[k] != zbv[k]}
                fails.append(f"vp={vp}: W=1 layout differs from zb_v: {diff}")

        # (2) chunk size and per-rank total -> weights = 1*Mtheta
        for (r, c), (n, _o) in hy.items():
            if n != lpc:
                fails.append(f"vp={vp} rank{r} chunk{c}: {n} layers, expected "
                             f"L/(p*vp) = {lpc}")
        for r in range(p):
            tot = sum(n for (rr, _c), (n, _o) in hy.items() if rr == r)
            if tot != L // p:
                fails.append(f"vp={vp} rank{r}: {tot} layers total, expected "
                             f"L/p = {L//p} (1*Mtheta; 2*L/p would mean a "
                             f"replica branch was hit)")

        # (3) coverage exactly ONCE -- single replica
        cov = coverage(hy, L)
        bad = {i: n for i, n in cov.items() if n != 1}
        if bad:
            fails.append(f"vp={vp}: coverage != 1 for layers {bad}")

        # (4) embedding and loss, by GLOBAL stage
        firsts = [(r, c) for r in range(p) for c in range(vp)
                  if st(p, vp, r, c) == 0]
        lasts = [(r, c) for r in range(p) for c in range(vp)
                 if st(p, vp, r, c) == S - 1]
        if firsts != [(0, 0)]:
            fails.append(f"vp={vp}: stage 0 on {firsts}, expected [(0, 0)]")
        if lasts != [(0, vp - 1)]:
            fails.append(f"vp={vp}: stage {S-1} on {lasts}, expected "
                         f"[(0, {vp-1})]")

        # (5) 2W-1 V vertices, alternating device p-1 / device 0
        verts = []
        for c in range(vp - 1):
            for r in range(p):
                if st(p, vp, r, c) + 1 == st(p, vp, r, c + 1):
                    verts.append((r, c))
        if len(verts) != 2 * W - 1:
            fails.append(f"vp={vp}: {len(verts)} V vertices, expected 2W-1 = "
                         f"{2*W-1} ({verts})")
        want = [p - 1 if i % 2 == 0 else 0 for i in range(2 * W - 1)]
        if [r for r, _c in verts] != want:
            fails.append(f"vp={vp}: vertices on devices "
                         f"{[r for r,_c in verts]}, expected {want}")

        if verbose:
            print(f"=== hanayo  L={L} PP={p} vp={vp} (W={W}, S={S}) ===")
            print(f"{'rank':>5} {'chunk':>6} {'stage':>6} {'#layers':>8} "
                  f"{'layer range':>13}" + ("   vs zb_v" if W == 1 else ""))
            for (r, c) in sorted(hy):
                n, off = hy[(r, c)]
                extra = ""
                if W == 1:
                    extra = ("   same" if hy[(r, c)] == expected("zb_v", L, p, 2)[(r, c)]
                             else "   DIFFERS")
                print(f"{r:>5} {c:>6} {st(p,vp,r,c):>6} {n:>8} "
                      f"{f'{off}-{off+n-1}':>13}{extra}")
            cv = set(cov.values())
            print(f"  layers/rank = {L//p} (= L/p, 1*Mtheta)   "
                  f"coverage x{cv.pop() if len(cv)==1 else sorted(cov.values())}: "
                  f"{'complete' if not bad else 'BROKEN'}   "
                  f"V vertices {verts}")
            print()
    return fails


# ---------------------------------------------------------------------------
# the real thing -- needs megatron
# ---------------------------------------------------------------------------


class SetupError(Exception):
    """Constructing the TransformerConfig failed.

    Kept distinct from a layout failure ON PURPOSE. The first version of this
    file omitted `pipeline_dtype`, TransformerConfig rejected the config, and the
    result was reported as "hanayo layout raised ValueError" -- i.e. a defect
    in the VERIFIER was reported as a defect in the thing under test. That is the
    §3.2 failure class from the BitPipe writeup ("reported a failure, but not in
    the target code"), and it is worse than a missed check: it sends you to debug
    correct code. A SetupError means NOTHING was verified, so the run reports
    INCONCLUSIVE rather than FAIL.
    """


def _make_config(L, p, vp):
    """Minimal TransformerConfig that mcore will accept.

    pipeline_dtype is required whenever pipeline_model_parallel_size > 1, even
    though NOTHING about the layer layout depends on it -- get_num_layers_to_build
    and get_transformer_layer_offset only read num_layers, the pp/vp sizes and
    PIPELINE_SCHEDULE. It is here to satisfy validation, nothing more.

    If a future mcore adds another required field, the fix belongs HERE, not in
    the tree, and the SetupError path is what tells you so.
    """
    try:
        import torch
        from megatron.core.transformer.transformer_config import TransformerConfig
        return TransformerConfig(
            num_layers=L,
            hidden_size=64,
            num_attention_heads=4,
            pipeline_model_parallel_size=p,
            virtual_pipeline_model_parallel_size=vp,
            pipeline_dtype=torch.bfloat16,
        )
    except Exception as e:
        raise SetupError(f"{type(e).__name__}: {e}") from e


def actual(sched, L, p, vp):
    """{(rank, chunk): (n_layers, offset)} the tree ACTUALLY produces.

    Both functions take pp_rank as an argument, so one process can walk every
    (rank, chunk) without launching a job -- the same trick verify_bitpipe_layout
    uses. PIPELINE_SCHEDULE is set per call because both switches read it from the
    environment at call time.
    """
    # Import failures are SETUP, not layout: a missing/shadowed megatron means
    # nothing was tested. Same mislabelling trap as the pipeline_dtype omission.
    try:
        from megatron.core.transformer.transformer_block import get_num_layers_to_build
        from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
        import megatron.core.transformer.transformer_block as _tb
        import megatron.core.transformer.transformer_layer as _tl
    except Exception as e:
        raise SetupError(
            f"cannot import megatron: {type(e).__name__}: {e}") from e

    # Print module paths. A site-packages megatron shadowing the working tree is
    # the single most common cause of "the patch is not applied" -- BitPipe
    # lesson #1. Without this the failure looks like a logic bug.
    global _PATHS_SHOWN
    if not _PATHS_SHOWN:
        print(f"  transformer_block  <- {_tb.__file__}")
        print(f"  transformer_layer  <- {_tl.__file__}")
        _PATHS_SHOWN = True

    prev = os.environ.get("PIPELINE_SCHEDULE")
    os.environ["PIPELINE_SCHEDULE"] = sched
    try:
        cfg = _make_config(L, p, vp)
        n_chunks = vp
        out = {}
        for r in range(p):
            for c in range(n_chunks):
                try:
                    n = get_num_layers_to_build(cfg, vp_stage=c, pp_rank=r)
                    off = get_transformer_layer_offset(
                        cfg, vp_stage=c, pp_rank=r)
                except ModuleNotFoundError as e:
                    # The branch is wired but the module it imports is absent.
                    # That is SETUP -- N1 (copying hanayo_schedule.py into
                    # megatron/core/pipeline_parallel/) has not been done -- and
                    # reporting it as "hanayo layout raised" would send you to
                    # debug a branch that is correct.
                    raise SetupError(
                        f"{e}. The policy branch is present but its schedule "
                        f"module is not importable. Apply N1: "
                        f"cp hanayo_schedule.py "
                        f"megatron/core/pipeline_parallel/") from e
                out[(r, c)] = (n, off)
        return out
    finally:
        if prev is None:
            os.environ.pop("PIPELINE_SCHEDULE", None)
        else:
            os.environ["PIPELINE_SCHEDULE"] = prev


def run_real(Ls, p, regress):
    """Query the tree for EVERY valid vp of every policy under test."""
    fails = []
    for L in Ls:
        for vp in vps_of("hanayo", L, p):
            W = vp // 2
            print(f"\n=== ACTUAL  hanayo L={L} PP={p} vp={vp} (W={W}) ===")
            try:
                got = actual("hanayo", L, p, vp)
            except SetupError:
                raise
            except Exception as e:
                fails.append(f"L={L} vp={vp}: hanayo layout raised "
                             f"{type(e).__name__}: {e}")
                print(f"  RAISED: {type(e).__name__}: {e}")
                continue
            exp = expected("hanayo", L, p, vp)
            ref = actual("zb_v", L, p, 2) if W == 1 else None
            print(f"{'rank':>5} {'chunk':>6} {'#layers':>8} {'offset':>7} "
                  f"{'range':>10}  {'vs expected':>12}" +
                  ("  vs zb_v" if ref else ""))
            for k in sorted(got):
                n, off = got[k]
                ok_e = "ok" if got[k] == exp[k] else f"WANT {exp[k]}"
                ok_r = ""
                if ref:
                    ok_r = ("  same" if got[k] == ref[k]
                            else f"  DIFFERS {ref[k]}")
                print(f"{k[0]:>5} {k[1]:>6} {n:>8} {off:>7} "
                      f"{f'{off}-{off+n-1}':>10}  {ok_e:>12}{ok_r}")
                if got[k] != exp[k]:
                    fails.append(f"L={L} vp={vp} rank{k[0]} chunk{k[1]}: got "
                                 f"{got[k]}, expected {exp[k]}")
                if ref and got[k] != ref[k]:
                    fails.append(f"L={L} vp={vp} rank{k[0]} chunk{k[1]}: hanayo "
                                 f"{got[k]} != zb_v {ref[k]} -- the W=1 "
                                 f"layout-reuse claim is FALSE")
            cov = coverage(got, L)
            bad = {i: n for i, n in cov.items() if n != 1}
            lpr = {r: sum(n for (rr, _c), (n, _o) in got.items() if rr == r)
                   for r in range(p)}
            print(f"  layers/rank={list(lpr.values())} (want {L//p} = L/p)   "
                  f"coverage: {'x1 complete' if not bad else f'BROKEN {bad}'}")
            if any(got[k] != exp[k] for k in got) and not bad \
                    and set(lpr.values()) == {L // p}:
                print("  ^^ NOTE: both of those PASSED while the offsets are wrong.")
                print("     At W=1 the staircase is a mirror permutation of the V,")
                print("     so it covers every layer once and gives the same")
                print("     layers/rank. Only the per-rank offset column is")
                print("     decisive. (At W>=2 the multisets differ too.)")
            if bad:
                fails.append(f"L={L} vp={vp}: coverage {bad}")
            if set(lpr.values()) != {L // p}:
                fails.append(f"L={L} vp={vp}: layers/rank {lpr}, want {L//p}")

        for other in regress:
            for ovp in vps_of(other, L, p):
                try:
                    g = actual(other, L, p, ovp)
                except SetupError:
                    raise
                except Exception as e:
                    # NOT a skip. A regression check that cannot run tells us
                    # nothing, and printing "(skipped)" while counting the run as
                    # PASS is how an unrun check becomes an assumed one.
                    print(f"  [regress] {other} vp={ovp}: DID NOT RUN -- "
                          f"{type(e).__name__}: {e}")
                    fails.append(f"L={L}: regression for {other} vp={ovp} did "
                                 f"not run ({type(e).__name__}); it verified "
                                 f"nothing")
                    continue
                e_ = expected(other, L, p, ovp)
                ok = g == e_
                print(f"  [regress] {other} vp={ovp}: "
                      f"{'ok' if ok else 'CHANGED'}")
                if not ok:
                    diff = {k: (g[k], e_[k]) for k in g if g[k] != e_[k]}
                    fails.append(
                        f"L={L}: REGRESSION in {other} vp={ovp}: {diff}")
    return fails


def negative(L, p, query_tree=True):
    """Is the transformer_layer branch actually applied?

    "An assert fired" proves nothing: without a hanayo branch the generic `else`
    produces the interleaved STAIRCASE offset, which tiles the layers legally and
    asserts nothing. So use a VALUE discriminator, per vp.
    """
    st = LAYOUTS["hanayo"]["stage"]
    fails = []
    for vp in vps_of("hanayo", L, p):
        W, lpc = vp // 2, L // (p * vp)
        print(
            f"\n=== NEGATIVE discriminator  L={L} PP={p} vp={vp} (W={W}) ===")
        print(
            f"  {'rank':>5} {'patched (V stack)':>28} {'unpatched (staircase)':>28}")
        pv_all, us_all, dist = [], [], True
        for r in range(p):
            pv = [st(p, vp, r, c) * lpc for c in range(vp)]
            us = [c * (L // vp) + r * lpc for c in range(vp)]
            pv_all += pv
            us_all += us
            if pv == us:
                dist = False
            print(f"  {r:>5} {str(pv):>28} {str(us):>28}"
                  f"{'' if pv != us else '   NO -- BLIND SPOT'}")
        if not dist:
            print("  Some rank cannot tell a patched tree from an unpatched one.")
        if sorted(pv_all) == sorted(us_all):
            print(
                f"  NOTE: the two offset MULTISETS coincide at vp={vp}. The V and")
            print("  the staircase cover the same layers and differ only in WHICH")
            print("  rank gets which -- a mirror permutation. coverage and")
            print("  layers/rank both PASS on the unpatched tree; only the")
            print("  per-rank column decides.")
        else:
            print(f"  (multisets DIFFER at vp={vp}: W>=2 is a stronger "
                  f"discriminator than W=1)")
        if query_tree:
            try:
                got = actual("hanayo", L, p, vp)
            except SetupError:
                raise                     # main() reports INCONCLUSIVE
            except Exception as e:
                print(
                    f"  -> could not query the tree: {type(e).__name__}: {e}")
                fails.append(f"L={L} vp={vp}: negative mode could not query the "
                             f"tree ({type(e).__name__}); the discriminator above "
                             f"is still valid but nothing was tested against it")
                continue
            verdict = all(got[(r, c)][1] == st(p, vp, r, c) * lpc
                          for r in range(p) for c in range(vp))
            print(f"  -> tree reports rank0 offsets "
                  f"{[got[(0,c)][1] for c in range(vp)]}: "
                  f"{'PATCHED' if verdict else 'NOT PATCHED'}")
            if not verdict:
                fails.append(f"L={L} vp={vp}: transformer_layer hanayo branch is "
                             f"NOT applied")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", type=int, default=4)
    ap.add_argument("--layers", type=int, nargs="+", default=[24, 32],

                    help="24 and 32 are the sweep's V-shape-capable layer counts. "
                         "24 gives W in {1,3} and 32 gives W in {1,2,4}, so both "
                         "are needed to exercise W>1 at all. A single-layer chunk "
                         "HIDES offset-unit errors (BitPipe lesson), which is why "
                         "L=8 alone is not enough.")
    ap.add_argument("--dry", action="store_true",
                    help="expectations only; no megatron import")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--regress", nargs="*",
                    default=["zb_v", "dualpipev", "chimera", "bitpipe",
                             "interleaved_1f1b"])
    a = ap.parse_args()

    fails = []
    for L in a.layers:
        if not vps_of("hanayo", L, a.pp):
            print(f"skip L={L}: no even vp (= 2W) satisfies L % (PP*vp) == 0")
            continue
        fails += [f"L={L}: {m}" for m in check_expectations(L, a.pp)]

    if not a.dry:
        try:
            fails += run_real([L for L in a.layers
                               if vps_of("hanayo", L, a.pp)], a.pp, a.regress)
            if a.negative:
                for L in a.layers:
                    if vps_of("hanayo", L, a.pp):
                        fails += negative(L, a.pp)
        except SetupError as e:
            print("\n" + "=" * 70)
            print(f"  SETUP FAILED: {e}")
            print(
                "  This is an environment or verifier problem (a missing/shadowed")
            print("  megatron, or a TransformerConfig field _make_config does not")
            print("  set) -- NOT a layout defect. No layout query ran, so nothing")
            print("  was tested. The expectation checks above are unaffected.")
            print("RESULT: INCONCLUSIVE")
            return 2
    elif a.negative:
        # The table alone is worth printing without megatron: it answers "is this
        # L a usable discriminator at all", which is a property of the two layouts
        # and not of the tree.
        for L in a.layers:
            if vps_of("hanayo", L, a.pp):
                negative(L, a.pp, query_tree=False)

    print("\n" + "=" * 70)
    for f in fails:
        print("  FAIL:", f)
    print(f"failures: {len(fails)}")
    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
