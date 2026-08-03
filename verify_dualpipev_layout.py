#!/usr/bin/env python3
"""Model-placement verification for DualPipeV. Closes the one column of the
Sea AI Lab blog's Table 1 that verify_dualpipev.py cannot see: **parameter 1x**.

    python3 verify_dualpipev_layout.py --dry              # expectations only, no megatron
    python3 verify_dualpipev_layout.py                    # real: calls megatron
    python3 verify_dualpipev_layout.py --negative         # is the patch even applied?

WHY A SECOND VERIFIER. verify_dualpipev.py checks the ORDER; it has no idea which
layers live where. The order can be perfect while the model is half the size it
should be, or while two chunks overlap instead of tiling -- and neither crashes.
That was the most expensive class of defect in the BitPipe work (the "2x trap"),
and it is invisible to every schedule-level check, to the loss curve, and to
grad-norm.

THE CLAIM BEING TESTED, and it is a strong one:

    DualPipeV's layout is BYTE-IDENTICAL to ZB-V's.

Both are one model replica in a 2p-stage V with chunk0 -> stage r and
chunk1 -> stage 2p-1-r, chunk = L/(2p) layers. If that holds, then all seven
model-placement switches need no DualPipeV-specific code -- only the label added
to the existing V-shape conditions -- and forward_backward_dualpipev's reuse of
_zbv_dir_groups, logical_position._zbv_first/_zbv_last and the V-vertex buffers
is justified. If it does NOT hold, that reuse is unsound and this file is where
we find out, before a 80-cell sweep is spent.

Concretely, in the shipped tree only ONE of the two functions needs an edit:
  transformer_block.get_num_layers_to_build   -> NO EDIT. vp_size == 2 and
      num_layers_per_pipeline_rank % 2 == 0, so the generic `else` branch already
      yields L/(p*vp) = L/(2p). The chimera branch (L/p) and the bitpipe branch
      (L/(2p) but with 4 chunks) must NOT be reached.
  transformer_layer.get_transformer_layer_offset -> add 'dualpipev' to the
      ('zb_v', 'v_min', 'v_half') tuple. Without it the generic `else` gives the
      INTERLEAVED STAIRCASE offset, which tiles the layers legally and is
      therefore silent. See --negative for the discriminator.

WHAT THIS FILE STILL CANNOT SEE: whether the weights are correct, only where they
are. Numerical correctness is the wgrad comparison against ZB-V at --rtol 0,
which for DualPipeV must be BIT-IDENTICAL (single replica, no cross-device
re-summation of a stage gradient, and per-chunk wgrad accumulation in ascending
microbatch order -- asserted in dualpipev_schedule._selfcheck).
"""
import argparse
import os
import sys

# ---------------------------------------------------------------------------
# expectations -- pure python, derived from the layout, no megatron
# ---------------------------------------------------------------------------

# (layers per chunk as a function of (L, p, vp), stage_of(p, r, chunk), n_chunks)
LAYOUTS = {
    # one replica, 2p stages in a V
    "dualpipev": dict(n_chunks=2, coverage=1,
                      lpc=lambda L, p, vp: L // (2 * p),
                      stage=lambda p, r, c: r if c == 0 else 2 * p - 1 - r),
    "zb_v": dict(n_chunks=2, coverage=1,
                 lpc=lambda L, p, vp: L // (2 * p),
                 stage=lambda p, r, c: r if c == 0 else 2 * p - 1 - r),
    # two replicas, p straight stages each
    "chimera": dict(n_chunks=2, coverage=2,
                    lpc=lambda L, p, vp: L // p,
                    stage=lambda p, r, c: r if c == 0 else p - 1 - r),
    # two replicas, 2p stages in a V each -> 4 chunks
    "bitpipe": dict(n_chunks=4, coverage=2,
                    lpc=lambda L, p, vp: L // (2 * p),
                    stage=lambda p, r, c: {0: r, 1: 2 * p - 1 - r,
                                           2: p - 1 - r, 3: p + r}[c]),
    # one replica, p*vp stages, cyclic ("staircase")
    "interleaved_1f1b": dict(n_chunks=None, coverage=1,
                             lpc=lambda L, p, vp: L // (p * vp),
                             stage=lambda p, r, c: None),   # see expected()
}


# Each policy declares its OWN vp_size, because the tree asserts on it:
# chimera/V-shape require 2, bitpipe requires 4. Calling every policy with vp=2
# made the bitpipe regression raise AssertionError and get "(skipped)" -- i.e. a
# check that never ran was being counted as a pass. §3.3 of the BitPipe writeup.
# A regression check that cannot run is a FAILURE, not a skip; see run_real.
POLICY_VP = {
    "dualpipev": 2, "zb_v": 2, "v_min": 2, "v_half": 2,
    "chimera": 2, "bitpipe": 4, "interleaved_1f1b": 2,
}

_PATHS_SHOWN = False


def vp_of(sched, default=2):
    return POLICY_VP.get(sched, default)


def expected(sched, L, p, vp):
    """{(rank, chunk): (n_layers, offset)} the tree SHOULD produce."""
    spec = LAYOUTS[sched]
    lpc = spec["lpc"](L, p, vp)
    n_chunks = spec["n_chunks"] or vp
    out = {}
    for r in range(p):
        for c in range(n_chunks):
            if sched == "interleaved_1f1b":
                # cyclic: offset = c * (L // vp) + r * lpc
                off = c * (L // vp) + r * lpc
            else:
                off = spec["stage"](p, r, c) * lpc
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


def check_expectations(L, p, vp=2, verbose=True):
    """Everything this file asserts about DualPipeV, checkable with no megatron."""
    fails = []
    dpv = expected("dualpipev", L, p, vp)
    zbv = expected("zb_v", L, p, vp)

    # (1) byte-identical to ZB-V -- THE claim
    if dpv != zbv:
        diff = {k: (dpv[k], zbv[k]) for k in dpv if dpv[k] != zbv[k]}
        fails.append(f"layout differs from zb_v: {diff}")

    # (2) chunk size and per-rank total  -> blog Table 1 "parameter 1x"
    lpc = L // (2 * p)
    for (r, c), (n, _off) in dpv.items():
        if n != lpc:
            fails.append(
                f"rank{r} chunk{c}: {n} layers, expected L/(2p) = {lpc}")
    for r in range(p):
        tot = sum(n for (rr, _c), (n, _o) in dpv.items() if rr == r)
        if tot != L // p:
            fails.append(f"rank{r}: {tot} layers total, expected L/p = {L//p} "
                         f"(this is the 'parameter 1x' column: 2*L/p would be "
                         f"chimera/bitpipe's 2*Mtheta)")

    # (3) coverage exactly ONCE -- single replica. chimera/bitpipe are 2.
    cov = coverage(dpv, L)
    bad = {i: n for i, n in cov.items() if n != 1}
    if bad:
        fails.append(f"coverage != 1 for layers {bad} -- DualPipeV is a SINGLE "
                     f"replica; x2 would mean the chimera/bitpipe branch was hit")

    # (4) the two special stages land where the executor assumes
    #     stage 0 -> (rank0, chunk0) = embedding ; stage 2p-1 -> (rank0, chunk1) = loss
    st = LAYOUTS["dualpipev"]["stage"]
    firsts = [(r, c) for r in range(p) for c in (0, 1) if st(p, r, c) == 0]
    lasts = [(r, c) for r in range(p)
             for c in (0, 1) if st(p, r, c) == 2 * p - 1]
    if firsts != [(0, 0)]:
        fails.append(f"stage 0 on {firsts}, expected [(0, 0)]")
    if lasts != [(0, 1)]:
        fails.append(f"stage 2p-1 on {lasts}, expected [(0, 1)]")

    # (5) V vertex: stages p-1 and p on the SAME device, and it is device p-1
    v = {r for r in range(p) for c in (0, 1) if st(p, r, c) in (p - 1, p)}
    if v != {p - 1}:
        fails.append(f"V vertex spans devices {sorted(v)}, expected {{{p-1}}}")

    if verbose:
        print(f"=== dualpipev expectations  L={L} PP={p} VP={vp} ===")
        print(f"{'rank':>5} {'chunk':>6} {'stage':>6} {'#layers':>8} "
              f"{'layer range':>13}   vs zb_v")
        for (r, c) in sorted(dpv):
            n, off = dpv[(r, c)]
            same = "same" if dpv[(r, c)] == zbv[(r, c)] else "DIFFERS"
            rng = f"{off}-{off+n-1}" if n else "-"
            print(f"{r:>5} {c:>6} {st(p, r, c):>6} {n:>8} {rng:>13}   {same}")
        cv = set(cov.values())
        print(f"  layers/rank = {L//p} (= L/p, parameter 1x)   "
              f"coverage x{cv.pop() if len(cv) == 1 else sorted(cov.values())}: "
              f"{'complete' if not bad else 'BROKEN'}")
    return fails


# ---------------------------------------------------------------------------
# the real thing -- needs megatron
# ---------------------------------------------------------------------------


class SetupError(Exception):
    """Constructing the TransformerConfig failed.

    Kept distinct from a layout failure ON PURPOSE. The first version of this
    file omitted `pipeline_dtype`, TransformerConfig rejected the config, and the
    result was reported as "dualpipev layout raised ValueError" -- i.e. a defect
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
        n_chunks = LAYOUTS[sched]["n_chunks"] or vp
        out = {}
        for r in range(p):
            for c in range(n_chunks):
                n = get_num_layers_to_build(cfg, vp_stage=c, pp_rank=r)
                off = get_transformer_layer_offset(cfg, vp_stage=c, pp_rank=r)
                out[(r, c)] = (n, off)
        return out
    finally:
        if prev is None:
            os.environ.pop("PIPELINE_SCHEDULE", None)
        else:
            os.environ["PIPELINE_SCHEDULE"] = prev


def run_real(Ls, p, vp, regress):
    fails = []
    for L in Ls:
        print(f"\n=== ACTUAL  L={L} PP={p} VP={vp} ===")
        try:
            got = actual("dualpipev", L, p, vp)
        except SetupError:
            raise                                  # handled by main(): INCONCLUSIVE
        except Exception as e:
            fails.append(
                f"L={L}: dualpipev layout raised {type(e).__name__}: {e}")
            print(f"  RAISED: {type(e).__name__}: {e}")
            continue
        exp = expected("dualpipev", L, p, vp)
        zbv = actual("zb_v", L, p, vp)
        print(f"{'rank':>5} {'chunk':>6} {'#layers':>8} {'offset':>7} "
              f"{'range':>10}  {'vs expected':>12}  {'vs zb_v':>8}")
        for k in sorted(got):
            n, off = got[k]
            ok_e = "ok" if got[k] == exp[k] else f"WANT {exp[k]}"
            ok_z = "same" if got[k] == zbv[k] else f"DIFFERS {zbv[k]}"
            print(f"{k[0]:>5} {k[1]:>6} {n:>8} {off:>7} "
                  f"{f'{off}-{off+n-1}':>10}  {ok_e:>12}  {ok_z:>8}")
            if got[k] != exp[k]:
                fails.append(f"L={L} rank{k[0]} chunk{k[1]}: got {got[k]}, "
                             f"expected {exp[k]}")
            if got[k] != zbv[k]:
                fails.append(f"L={L} rank{k[0]} chunk{k[1]}: dualpipev {got[k]} "
                             f"!= zb_v {zbv[k]} -- the layout-reuse claim is FALSE")
        cov = coverage(got, L)
        bad = {i: n for i, n in cov.items() if n != 1}
        lpr = {r: sum(n for (rr, _c), (n, _o) in got.items() if rr == r)
               for r in range(p)}
        print(f"  layers/rank={list(lpr.values())} (want {L//p} = L/p)   "
              f"coverage: {'x1 complete' if not bad else f'BROKEN {bad}'}")
        if any(got[k] != exp[k] for k in got) and not bad \
                and set(lpr.values()) == {L // p}:
            print("  ^^ NOTE: both of those PASSED while the offsets are wrong. The")
            print("     staircase is a mirror permutation of the V, so it covers "
                  "every")
            print("     layer exactly once and gives the same layers/rank. Only the")
            print("     per-rank offset column above is decisive.")
        if bad:
            fails.append(f"L={L}: coverage {bad}")
        if set(lpr.values()) != {L // p}:
            fails.append(f"L={L}: layers/rank {lpr}, want {L//p}")

        for other in regress:
            ovp = vp_of(other)
            try:
                g = actual(other, L, p, ovp)
            except SetupError:
                raise
            except Exception as e:
                # NOT a skip. A regression check that cannot run tells us nothing
                # about whether that policy's layout still holds, and printing
                # "(skipped)" while counting the run as PASS is how an unrun check
                # becomes an assumed one.
                print(f"  [regress] {other} (vp={ovp}): DID NOT RUN -- "
                      f"{type(e).__name__}: {e}")
                fails.append(f"L={L}: regression check for {other} did not run "
                             f"({type(e).__name__}: {e}); it verified nothing")
                continue
            e_ = expected(other, L, p, ovp)
            ok = g == e_
            print(
                f"  [regress] {other} (vp={ovp}): {'ok' if ok else 'CHANGED'}")
            if not ok:
                diff = {k: (g[k], e_[k]) for k in g if g[k] != e_[k]}
                fails.append(f"L={L}: REGRESSION in {other}: {diff}")
    return fails


def negative(L, p, vp):
    """Is the transformer_layer patch actually applied?

    'An assert fired' proves nothing: without a dualpipev branch the generic
    `else` produces the interleaved STAIRCASE offset, which tiles the layers
    legally and asserts nothing. So use a VALUE discriminator.
    """
    lpc = L // (2 * p)
    print(
        f"\n=== NEGATIVE / patch-application discriminator  L={L} PP={p} ===")
    print(f"  patched   (V):         rank r chunk1 offset = (2p-1-r)*L/(2p)")
    print(f"  unpatched (staircase): rank r chunk1 offset = L/2 + r*L/(2p)")
    print(f"  {'rank':>5} {'patched':>9} {'unpatched':>11}  distinguishable")
    ok = True
    for r in range(p):
        pv = (2 * p - 1 - r) * lpc
        us = (L // vp) + r * lpc
        d = pv != us
        ok &= d
        print(f"  {r:>5} {pv:>9} {us:>11}  {'yes' if d else 'NO -- BLIND SPOT'}")
    if not ok:
        print("  At this L the two layouts coincide on some rank: that rank cannot")
        print("  tell a patched tree from an unpatched one. Use a different L.")
    pv_set = sorted((2 * p - 1 - r) * lpc for r in range(p))
    us_set = sorted((L // vp) + r * lpc for r in range(p))
    if pv_set == us_set:
        print(
            f"  NOTE: the two offset MULTISETS are identical ({pv_set}). The V")
        print("  and the staircase cover the same layers and differ only in WHICH")
        print("  rank gets which -- a mirror permutation. Any check that compares")
        print("  the set of offsets, or that only verifies 'every layer covered")
        print("  exactly once', passes on the unpatched tree. Only the per-rank")
        print("  comparison above distinguishes them, and only the wgrad compare")
        print("  against ZB-V would catch it at runtime.")
    got = actual("dualpipev", L, p, vp_of(
        "dualpipev"))   # SetupError -> main()
    try:
        verdict = all(got[(r, 1)][1] == (2 * p - 1 - r)
                      * lpc for r in range(p))
        print(f"  -> tree reports chunk1 offsets "
              f"{[got[(r,1)][1] for r in range(p)]}: "
              f"{'PATCHED' if verdict else 'NOT PATCHED'}")
        return [] if verdict else ["transformer_layer offset patch is NOT applied"]
    except Exception as e:
        print(f"  -> could not query the tree: {type(e).__name__}: {e}")
        return [f"negative mode could not run: {e}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", type=int, default=4)
    ap.add_argument("--vp", type=int, default=2)
    ap.add_argument("--layers", type=int, nargs="+", default=[8, 16, 24, 32],
                    help="L=8 gives ONE layer per chunk, which HIDES offset-unit "
                         "errors; always include a larger L (BitPipe lesson)")
    ap.add_argument("--dry", action="store_true",
                    help="expectations only; no megatron import")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--regress", nargs="*",
                    default=["zb_v", "chimera", "bitpipe", "interleaved_1f1b"])
    a = ap.parse_args()

    fails = []
    for L in a.layers:
        if L % (2 * a.pp):
            print(f"skip L={L}: needs L % (2*PP) == 0")
            continue
        fails += [f"L={L}: {m}" for m in check_expectations(L, a.pp, a.vp)]
        print()

    if not a.dry:
        try:
            fails += run_real([L for L in a.layers if L % (2 * a.pp) == 0],
                              a.pp, a.vp, a.regress)
            if a.negative:
                fails += negative(max(a.layers), a.pp, a.vp)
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
        negative(max(a.layers), a.pp, a.vp)

    print("\n" + "=" * 70)
    for f in fails:
        print("  FAIL:", f)
    print(f"failures: {len(fails)}")
    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
