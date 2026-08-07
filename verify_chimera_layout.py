#!/usr/bin/env python3
"""Verify Chimera layer geometry: get_num_layers_to_build (#1) + get_transformer_layer_offset (#2).

No torchrun, no GPU, no distributed init: both functions take pp_rank explicitly,
so every (rank, chunk) can be evaluated in one process.

WHAT IS CHECKED
  chunk0 = replica0 stage r        -> layers [r*L/d, (r+1)*L/d)
  chunk1 = replica1 stage d-1-r    -> layers [(d-1-r)*L/d, (d-r)*L/d)
  every chunk holds exactly L/d layers  (NOT L/(d*vp) -- Chimera is not interleaving)
  every global layer index appears EXACTLY TWICE across all ranks (two replicas)

Run from the Megatron-LM root:
    PIPELINE_SCHEDULE=chimera python3 verify_chimera_layout.py
    PIPELINE_SCHEDULE=zb_v     python3 verify_chimera_layout.py   # regression check
"""
import os
import sys

import torch

from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

SCHED = os.environ.get('PIPELINE_SCHEDULE', '<unset>')
PP, VP = 4, 2
CASES = [8, 16, 24, 32]          # num_layers; all divisible by PP*VP


def expected(sched, L, d, r, chunk):
    """Independent re-derivation, so this is a real check and not a tautology."""
    if sched in ('chimera', 'tessel_x'):
        n = L // d                                   # full stage per chunk
        stage = r if chunk == 0 else (d - 1 - r)
    elif sched in ('zb_v', 'v_min', 'v_half'):
        # V-shape: half stage per chunk
        n = L // (d * 2)
        stage = r if chunk == 0 else (2 * d - 1 - r)
    else:                                            # stock interleaved
        n = L // (d * 2)
        stage = chunk * d + r
    return n, stage * n


def run(L):
    cfg = TransformerConfig(
        num_layers=L, hidden_size=512, num_attention_heads=8,
        pipeline_model_parallel_size=PP,
        virtual_pipeline_model_parallel_size=VP,
        # required by ModelParallelConfig.__post_init__ whenever PP > 1.
        # Irrelevant to layer geometry, but matches the sweep's --bf16.
        pipeline_dtype=torch.bfloat16,
    )
    rows, fail = [], []
    coverage = {}
    for r in range(PP):
        for chunk in (0, 1):
            n = get_num_layers_to_build(cfg, vp_stage=chunk, pp_rank=r)
            off = get_transformer_layer_offset(cfg, vp_stage=chunk, pp_rank=r)
            en, eoff = expected(SCHED, L, PP, r, chunk)
            ok = (n == en and off == eoff)
            if not ok:
                fail.append(f"L={L} rank{r} chunk{chunk}: "
                            f"got n={n} off={off}, expected n={en} off={eoff}")
            rows.append((r, chunk, n, off, en, eoff, ok))
            for i in range(off, off + n):
                coverage[i] = coverage.get(i, 0) + 1
    return rows, fail, coverage


def main():
    if SCHED == '<unset>':
        print("PIPELINE_SCHEDULE is not set; set it to 'chimera' (or 'zb_v').")
        return 2

    print(f"PIPELINE_SCHEDULE={SCHED}  PP={PP}  VP={VP}\n")
    all_fail = []
    for L in CASES:
        rows, fail, coverage = run(L)
        all_fail += fail
        if L == CASES[0]:
            print(f"--- num_layers={L} (detail) ---")
            print(f"{'rank':>4} {'chunk':>5} {'stage':>5} {'#layers':>8} "
                  f"{'layer range':>13} {'expect':>13}  ok")
            for (r, c, n, off, en, eoff, ok) in rows:
                stage = r if c == 0 else (PP - 1 - r)
                rng = f"{off}-{off+n-1}" if n else "(none)"
                erng = f"{eoff}-{eoff+en-1}" if en else "(none)"
                print(f"{r:>4} {c:>5} {stage:>5} {n:>8} {rng:>13} {erng:>13}  "
                      f"{'ok' if ok else 'FAIL'}")

        # every global layer must be covered; twice for Chimera (2 replicas)
        want = 2 if SCHED in ('chimera', 'tessel_x') else 1
        missing = [i for i in range(L) if coverage.get(i, 0) != want]
        total = sum(n for (_r, _c, n, *_x) in rows)
        want_total = L * (2 if SCHED in ('chimera', 'tessel_x') else 1)
        tag = "ok" if (not missing and total ==
                       want_total and not fail) else "FAIL"
        print(f"L={L:>3}: layers/rank={total//PP:>3} total={total:>4} "
              f"(want {want_total})  coverage x{want}: "
              f"{'complete' if not missing else f'BROKEN {missing[:6]}'}  -> {tag}")
        if not missing and SCHED in ('chimera', 'tessel_x'):
            pass

    print()
    if all_fail:
        print(f"{len(all_fail)} FAILURES")
        for f in all_fail[:12]:
            print("  " + f)
        return 1
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())
