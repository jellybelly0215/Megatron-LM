#!/usr/bin/env python3
# Copyright (c) 2025. BitPipe layer geometry -- in-process verification.
#
# Checks placement switches #1 (get_num_layers_to_build) and #2
# (get_transformer_layer_offset) for EVERY (pp_rank, vp_stage) in a SINGLE
# process: both functions take pp_rank as an argument, so no torchrun, no GPU
# and no data are needed. Same trick as verify_chimera_layout.py.
#
#   python3 verify_bitpipe_layout.py                 # all schedules
#   python3 verify_bitpipe_layout.py --self-test     # pure geometry only, no megatron
#
# THE TWO NUMBERS THAT MATTER
#   layers/rank == 2L/PP     -- half of that means patch #1 did not take effect
#                               and you are SILENTLY BUILDING HALF A MODEL
#   coverage x2: complete    -- every global layer index appears exactly twice
#                               = both replicas fully present.
#                               x1 -> one replica is missing entirely
#                               x3+ -> the stage mapping overlaps
#
# Run zb_v / interleaved_1f1b / chimera too: those must stay at their old
# geometry (x1 with L/(2d) chunks, x1 with L/(d*vp), x2 with L/d).

import argparse
import os
import sys

REF = {}          # (schedule) -> callable(p, vp, L, r, c) -> (stage_like, lpc)


# ---------------------------------------------------------------------------
# pure reference geometry -- what we EXPECT megatron to produce
# ---------------------------------------------------------------------------
def _ref_bitpipe(p, vp, L, r, c):
    from megatron.core.pipeline_parallel.bitpipe_schedule import stage_of
    assert vp == 4
    return stage_of(p, r, c), L // (2 * p)


def _ref_zbv(p, vp, L, r, c):
    assert vp == 2
    return (r if c == 0 else 2 * p - 1 - r), L // (p * vp)


def _ref_chimera(p, vp, L, r, c):
    assert vp == 2
    return (r if c == 0 else p - 1 - r), L // p


def _ref_interleaved(p, vp, L, r, c):
    # offset = vp_stage * (L // vp) + pp_rank * (L // (p*vp))
    lpc = L // (p * vp)
    return (c * (L // vp) + r * lpc) // lpc, lpc


REF = {
    # (fn, vp_size, expected coverage)
    'bitpipe': (_ref_bitpipe, 4, 2),
    'zb_v': (_ref_zbv, 2, 1),
    'v_min': (_ref_zbv, 2, 1),
    'v_half': (_ref_zbv, 2, 1),
    'chimera': (_ref_chimera, 2, 2),
    'interleaved_1f1b': (_ref_interleaved, 2, 1),
}


class FakeConfig:
    """Duck-typed TransformerConfig: only the fields the two functions read."""

    def __init__(self, L, p, vp):
        self.num_layers = L
        self.pipeline_model_parallel_size = p
        self.virtual_pipeline_model_parallel_size = vp
        self.pipeline_model_parallel_layout = None
        self.num_layers_in_first_pipeline_stage = None
        self.num_layers_in_last_pipeline_stage = None
        # #1/#2 both branch on these; the sweep leaves them off and bitpipe's
        # vp resolution is wrong if they are on (see the patches doc).
        self.account_for_embedding_in_pipeline_split = False
        self.account_for_loss_in_pipeline_split = False


# ---------------------------------------------------------------------------
def run(schedule, L, p, verbose=True):
    ref_fn, vp, want_cov = REF[schedule]
    os.environ['PIPELINE_SCHEDULE'] = schedule

    from megatron.core.transformer.transformer_block import get_num_layers_to_build
    from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

    cfg = FakeConfig(L, p, vp)
    assert not cfg.account_for_embedding_in_pipeline_split
    assert not cfg.account_for_loss_in_pipeline_split

    cover = {}                 # global layer idx -> [(rank, chunk), ...]
    per_rank = {r: 0 for r in range(p)}
    rows = []
    fail = []

    for r in range(p):
        for c in range(vp):
            n = get_num_layers_to_build(cfg, vp_stage=c, pp_rank=r)
            off = get_transformer_layer_offset(cfg, vp_stage=c, pp_rank=r)
            exp_stage, exp_lpc = ref_fn(p, vp, L, r, c)
            exp_off = exp_stage * exp_lpc
            ok = (n == exp_lpc and off == exp_off)
            if not ok:
                fail.append((r, c, n, exp_lpc, off, exp_off))
            per_rank[r] += n
            for i in range(off, off + n):
                cover.setdefault(i, []).append((r, c))
            rows.append((r, c, exp_stage, n, off, off + n - 1, ok))

    if verbose:
        print(f"\n=== {schedule}  (L={L}, PP={p}, VP={vp}) ===")
        print("rank chunk stage  #layers   layer range   vs reference")
        for (r, c, s, n, lo, hi, ok) in rows:
            print(f"{r:4d} {c:5d} {s:5d} {n:8d} {f'{lo}-{hi}':>13}   "
                  f"{'ok' if ok else 'MISMATCH'}")

    # ---- the two headline invariants ----
    lpr = set(per_rank.values())
    counts = sorted({len(v) for v in cover.values()})
    total = sum(per_rank.values())
    cov_str = (f"x{counts[0]}: complete" if len(counts) == 1 and
               set(cover) == set(range(L)) else f"BROKEN counts={counts} "
               f"missing={sorted(set(range(L)) - set(cover))}")
    if verbose:
        print(f"L={L:3d}: layers/rank={sorted(lpr)} total={total:3d}  "
              f"coverage {cov_str}")

    errs = []
    if fail:
        errs.append(f"{len(fail)} (rank,chunk) disagree with the reference: "
                    f"first={fail[0]}")
    if len(lpr) != 1:
        errs.append(f"layers/rank is not uniform: {sorted(lpr)}")
    exp_lpr = want_cov * L // p
    if lpr != {exp_lpr}:
        errs.append(f"layers/rank == {sorted(lpr)}, expected {exp_lpr} "
                    f"(= {want_cov}L/PP). Half of it means patch #1 did not take "
                    f"effect and you are silently building a partial model.")
    if len(counts) != 1 or counts[0] != want_cov or set(cover) != set(range(L)):
        errs.append(f"coverage is {cov_str}, expected x{want_cov} complete")
    # within a rank the chunks must TILE, not overlap
    for r in range(p):
        seen = [i for i, v in cover.items() for (rr, _c) in v if rr == r]
        if len(seen) != len(set(seen)):
            dup = sorted({i for i in seen if seen.count(i) > 1})
            errs.append(f"rank {r} has overlapping chunks at layers {dup[:6]} -- "
                        f"the offset unit is wrong (the L/(4d) vs L/(2d) trap)")
    return errs


# ---------------------------------------------------------------------------
def self_test():
    """Pure geometry only: no megatron import. Sanity-checks the reference model
    itself, so a bug here cannot masquerade as a megatron bug."""
    try:
        from megatron.core.pipeline_parallel.bitpipe_schedule import (
            stage_of, worker_of, chunk_order, N_CHUNKS)
    except ImportError:      # running from inside pipeline_parallel/
        from bitpipe_schedule import stage_of, worker_of, chunk_order, N_CHUNKS
    for p in (4, 6, 8):
        for L in (2 * p, 4 * p):
            lpc = L // (2 * p)
            cover = {}
            for r in range(p):
                stages = [stage_of(p, r, c) for c in range(N_CHUNKS)]
                assert len(set(stages)) == 4, (r, stages)
                for c in range(N_CHUNKS):
                    s = stage_of(p, r, c)
                    for i in range(s * lpc, (s + 1) * lpc):
                        cover.setdefault(i, []).append((r, c))
            assert set(cover) == set(range(L)), sorted(
                set(range(L)) - set(cover))
            assert {len(v) for v in cover.values()} == {2}, \
                sorted({len(v) for v in cover.values()})
            # every stage of every replica lives on exactly one worker
            for rep in (0, 1):
                for s in range(2 * p):
                    w = worker_of(p, rep, s)
                    c = [c for c in range(N_CHUNKS)
                         if stage_of(p, w, c) == s and (c < 2) == (rep == 0)]
                    assert len(c) == 1, (rep, s, w, c)
            # partner ranks agree on the stage sequence (pair all-reduce)
            for r in range(p):
                a = [stage_of(p, r, c) for c in chunk_order(p, r)]
                b = [stage_of(p, p - 1 - r, c)
                     for c in chunk_order(p, p - 1 - r)]
                assert a == b, (r, a, b)
            print(f"  PP={p:2d} L={L:3d}: 4 chunks tile 0..{L-1} exactly twice, "
                  f"lpc={lpc}, partner stage order matches")
    print("self-test OK")


# ---------------------------------------------------------------------------
def check_patch():
    """Did patches #1 and #2 actually take effect, in the tree being imported?

    A plain "an AssertionError was raised" test is WORTHLESS here: with the
    bitpipe branch absent, control falls through to mcore's own
    `assert num_layers_per_pipeline_rank % vp_size == 0`, which also raises for
    most (L, PP, VP) -- that false positive is exactly how the first version of
    this check fooled itself. So instead:
      (a) print WHICH file is imported -- the #1 cause of "my patch did nothing",
      (b) use a VALUE discriminator whose patched and unpatched answers differ,
      (c) confirm the guard messages are OURS, by substring.
    """
    os.environ['PIPELINE_SCHEDULE'] = 'bitpipe'
    from megatron.core.transformer import transformer_block as tb
    from megatron.core.transformer import transformer_layer as tl
    try:
        from megatron.core.pipeline_parallel import bitpipe_schedule as bs
        bs_path = bs.__file__
    except Exception as e:
        bs_path = f'IMPORT FAILED: {e}'

    print("resolved modules (must be your working tree, not site-packages):")
    print(f"  transformer_block   {tb.__file__}")
    print(f"  transformer_layer   {tl.__file__}")
    print(f"  bitpipe_schedule    {bs_path}")

    bad = []

    # ---- (b) patch #1: value discriminator -------------------------------
    # L=16 PP=4 VP=4:  patched -> L/(2d) = 2 ;  unpatched -> L/(d*vp) = 1
    print("\npatch #1  get_num_layers_to_build, PIPELINE_SCHEDULE=bitpipe:")
    try:
        got = tb.get_num_layers_to_build(
            FakeConfig(16, 4, 4), vp_stage=0, pp_rank=0)
    except AssertionError as e:
        got = f'AssertionError({str(e)[:60]})'
    verdict = ('PATCHED' if got == 2 else
               'NOT PATCHED' if got == 1 else 'UNEXPECTED')
    print(f"  L=16 PP=4 VP=4 -> {got}   "
          f"(patched=2 [L/2d], unpatched=1 [L/4d])  {verdict}")
    if verdict != 'PATCHED':
        bad.append("patch #1 (transformer_block.get_num_layers_to_build) is not in "
                   "effect in the imported tree")

    # L=8 PP=4 VP=4: patched -> 1 ; unpatched -> raises (2 % 4 != 0)
    try:
        got8 = tb.get_num_layers_to_build(
            FakeConfig(8, 4, 4), vp_stage=0, pp_rank=0)
    except AssertionError as e:
        got8 = f'AssertionError({str(e)[:60]})'
    print(
        f"  L= 8 PP=4 VP=4 -> {got8}   (patched=1, unpatched=AssertionError)")

    # ---- (c) our guards, identified by message ---------------------------
    print("\nguards (the message must name BitPipe, else it is mcore's own assert):")
    for (L, p_, vp, why) in ((8, 4, 2, 'vp_size != 4'),
                             (12, 4, 4, 'L % (2*PP) != 0')):
        try:
            tb.get_num_layers_to_build(FakeConfig(
                L, p_, vp), vp_stage=0, pp_rank=0)
        except AssertionError as e:
            msg = str(e)
            mine = 'BitPipe' in msg
            print(f"  L={L:3d} VP={vp} ({why}): raised, ours={mine}")
            if not mine:
                print(f"      -> mcore's assert, not ours: {msg[:90]}")
                bad.append(f"guard for '{why}' is mcore's, not patch #1's")
        else:
            print(f"  L={L:3d} VP={vp} ({why}): DID NOT RAISE")
            bad.append(f"guard for '{why}' missing")

    # ---- patch #2: offset discriminator ---------------------------------
    # L=8 PP=4 VP=4 rank0: patched offsets = stage_of = [0, 7, 3, 4]
    #                      unpatched       = c*(L//vp) + r*(L//(p*vp)) = [0, 2, 4, 6]
    print("\npatch #2  get_transformer_layer_offset, L=8 PP=4 VP=4 rank0:")
    cfg = FakeConfig(8, 4, 4)
    try:
        offs = [tl.get_transformer_layer_offset(cfg, vp_stage=c, pp_rank=0)
                for c in range(4)]
    except AssertionError as e:
        offs = f'AssertionError({str(e)[:60]})'
    print(f"  offsets per chunk -> {offs}   "
          f"(patched=[0, 7, 3, 4] = stage_of, unpatched=[0, 2, 4, 6])")
    if offs != [0, 7, 3, 4]:
        bad.append("patch #2 (transformer_layer.get_transformer_layer_offset) is "
                   "not in effect")

    print()
    for b in bad:
        print(f"FAIL: {b}")
    print("RESULT:", "PATCHES IN EFFECT" if not bad else "PATCH MISSING")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true',
                    help='pure geometry only, no megatron needed')
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--pp', type=int, default=4)
    ap.add_argument('--only', default=None, help='one schedule name')
    ap.add_argument('--negative', action='store_true',
                    help='negative controls: the asserts in patches #1/#2 must fire')
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if args.negative:
        check_patch()
        return

    todo = [args.only] if args.only else list(REF)
    bad = {}
    for sch in todo:
        if sch == 'bitpipe' and args.layers % (2 * args.pp):
            print(f"\n=== bitpipe: SKIP (L={args.layers} not divisible by 2*PP="
                  f"{2*args.pp}) -- this is the real constraint, not a bug ===")
            continue
        if sch != 'bitpipe' and sch != 'chimera' and args.layers % (args.pp * 2):
            print(f"\n=== {sch}: SKIP (L not divisible by PP*VP) ===")
            continue
        errs = run(sch, args.layers, args.pp)
        if errs:
            bad[sch] = errs

    print()
    for sch, errs in bad.items():
        print(f"FAIL {sch}:")
        for e in errs:
            print(f"  - {e}")
    print("RESULT:", "PASS" if not bad else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
